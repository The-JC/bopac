"""`bopac-run` console-reporter selection (`cli._make_reporter`) and
`--repeat N` (parallel-subprocess launch, `cli._run_repeated`)."""

import importlib.util
import io
import shlex
import signal
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

from bopac import cli, launch, term
from bopac.problems.booth import Booth
from bopac.procstats import ProcStats


def _fake_stdout(*, tty: bool) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        isatty=lambda: tty, write=lambda *a, **k: None, flush=lambda: None
    )


class _FakeStats(ProcStats):
    """`ProcStats` stand-in that hands back a scripted sequence of
    `(rss_bytes, cpu_pct)` samples, one per `sample()` call -- so a test can
    assert *when* a reporter re-samples (every `trial()`? every `Live`
    refresh tick?) without touching the real process tree."""

    def __init__(self, samples: list[tuple[int, float]]) -> None:
        self._samples = iter(samples)

    def sample(self) -> tuple[int, float]:
        return next(self._samples)


def test_rich_reporter_only_with_a_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_RICH", True)
    monkeypatch.delenv("BOPAC_PLAIN", raising=False)

    monkeypatch.setattr(sys, "stdout", _fake_stdout(tty=True))
    assert isinstance(cli._make_reporter(Booth(), 0, 5), cli._RichReporter)

    monkeypatch.setattr(sys, "stdout", _fake_stdout(tty=False))
    assert isinstance(cli._make_reporter(Booth(), 0, 5), cli._PlainReporter)


def test_plain_forced_by_flag_or_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_RICH", True)
    monkeypatch.setattr(sys, "stdout", _fake_stdout(tty=True))

    monkeypatch.delenv("BOPAC_PLAIN", raising=False)
    assert isinstance(cli._make_reporter(Booth(), 0, 5, plain=True), cli._PlainReporter)

    monkeypatch.setenv("BOPAC_PLAIN", "1")
    assert isinstance(cli._make_reporter(Booth(), 0, 5), cli._PlainReporter)

    monkeypatch.setenv("BOPAC_PLAIN", "0")  # explicit off -> rich still wins
    assert isinstance(cli._make_reporter(Booth(), 0, 5), cli._RichReporter)


def test_plain_reporter_survey_done_reports_feasible(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rep = cli._PlainReporter(Booth(), survey_n=25, trials=5)
    with rep:
        rep.survey_done(seeded=25, abandoned=0, feasible=3, elapsed=90.0)
    out = capsys.readouterr().out
    assert "25 seeded" in out and "3 feasible" in out


def test_rich_reporter_trial_count_includes_the_survey() -> None:
    """The 'N/M trials done' line counts survey seeds against survey+BO, not
    against the BO budget alone (regression: showed 130/80)."""
    from rich.console import Console

    console = Console(record=True, width=120)
    rep = cli._RichReporter(Booth(), survey_n=8, trials=5, console=console)
    with rep:
        rep.survey_done(seeded=8, abandoned=0, feasible=6, elapsed=1.0)
        for i in range(5):
            rep.trial(8 + i, "MBM", float(i), False, True, 0.0, 0.1, 0.1, 1.0, 1.0)

    assert rep._completed == 13 and rep._total == 13
    assert "13/13 trials done" in console.export_text()


def test_plain_reporter_when_rich_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: None if name == "rich" else real_find_spec(name, *a, **k),
    )
    # re-probe the flag the way the module does at import time
    monkeypatch.setattr(cli, "_RICH", importlib.util.find_spec("rich") is not None)
    monkeypatch.setattr(sys, "stdout", _fake_stdout(tty=True))

    rep = cli._make_reporter(Booth(), 0, 5)
    assert isinstance(rep, cli._PlainReporter)
    # selection logic stays crash-free
    with rep:
        rep.trial(0, "BO", 1.23, False, True, 1.23, 0.1, 0.2, 0.3, 0.4)


def test_plain_reporter_reproduces_the_key_line(capsys: pytest.CaptureFixture[str]) -> None:
    rep = cli._PlainReporter(Booth(), survey_n=0, trials=5)
    with rep:
        rep.trial(3, "BO", 4.2e-3, False, True, 4.2e-3, 1.0, 2.0, 3.0, 4.0)
    out = capsys.readouterr().out
    assert "[  1/5]" in out and "trial 3" in out and "booth=4.2m" in out


def test_plain_reporter_includes_resource_usage(capsys: pytest.CaptureFixture[str]) -> None:
    stats = _FakeStats([(2_100_000_000, 340.0)])
    rep = cli._PlainReporter(Booth(), survey_n=0, trials=5, stats=stats)
    with rep:
        rep.trial(3, "BO", 4.2e-3, False, True, 4.2e-3, 1.0, 2.0, 3.0, 4.0)
    out = capsys.readouterr().out
    assert "rss 2.1GB" in out and "cpu 340%" in out


def test_rich_reporter_resource_line_updates_on_live_refresh_without_a_trial() -> None:
    """The resource line must be sampled off `Live`'s own refresh tick, not
    only when a `trial()`/`survey_done()` call rebuilds the renderable --
    that's what lets it keep moving while a single trial is stuck for tens
    of minutes (the exact scenario this feature exists for). Two explicit
    `Live.refresh()` calls with *no* trial in between must show two
    different sampled values."""
    from rich.console import Console

    # `force_terminal=True`: a plain `record=True` console isn't a real tty,
    # and `Live.refresh()` is a no-op except at `stop()` unless
    # `console.is_terminal` -- without this the test would only ever observe
    # the single render `stop()` does, defeating the point of the test.
    console = Console(record=True, width=120, force_terminal=True)
    # a third value absorbs the extra render `Live.stop()` does on `__exit__`
    stats = _FakeStats([(1_000_000_000, 10.0), (9_000_000_000, 950.0), (9_000_000_000, 950.0)])
    rep = cli._RichReporter(Booth(), survey_n=0, trials=1, console=console, stats=stats)
    first, second = "", ""
    with rep:
        rep._live.refresh()
        first = console.export_text(clear=True)
        rep._live.refresh()
        second = console.export_text(clear=True)
    assert "rss 1GB" in first and "cpu 10%" in first
    assert "rss 9GB" in second and "cpu 950%" in second


def test_config_overrides_objective_and_constraints(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`objective:` / `outcome_constraints:` in the YAML override the Problem
    class -- how a multi-objective run is set up without a new problem."""
    cfg = tmp_path / "moo.yaml"
    cfg.write_text(
        "problem: booth\ntrials: 3\ncache: false\n"
        "objective: 'booth, -1 * slack'\n"
        "outcome_constraints: ['g >= 0']\n"
    )
    seen: dict = {}
    monkeypatch.setattr(cli, "run_campaign", lambda problem, **kw: seen.update(
        objective=problem.objective, constraints=list(problem.outcome_constraints)))
    monkeypatch.setattr("sys.argv", ["bopac-run", "--config", str(cfg)])

    assert cli.main() == 0
    assert seen["objective"] == "booth, -1 * slack"
    assert seen["constraints"] == ["g >= 0"]


def test_default_point_is_the_midpoint_linear_and_log() -> None:
    from ax.api.configs import RangeParameterConfig

    class _P:
        parameters = [
            RangeParameterConfig(name="x", bounds=(-10.0, 10.0), parameter_type="float"),
            RangeParameterConfig(
                name="w", bounds=(1.0, 100.0), parameter_type="float", scaling="log"
            ),
        ]

    point = cli._default_point(_P())  # type: ignore[arg-type]  # _P is a structural stand-in, not a Problem subclass
    assert point["x"] == pytest.approx(0.0)  # arithmetic mean
    assert point["w"] == pytest.approx(10.0)  # geometric mean


def test_parse_set_overrides_parses_and_rejects_malformed() -> None:
    assert cli._parse_set_overrides(["x1=3", "x2=-2.5"]) == {"x1": 3.0, "x2": -2.5}
    with pytest.raises(SystemExit, match="NAME=VALUE"):
        cli._parse_set_overrides(["no_equals_sign"])
    with pytest.raises(SystemExit, match="isn't a number"):
        cli._parse_set_overrides(["x1=not_a_float"])


def test_parse_fix_overrides_parses_and_rejects_malformed() -> None:
    assert cli._parse_fix_overrides(["x1=3", "x2=-2.5"]) == {"x1": 3.0, "x2": -2.5}
    with pytest.raises(SystemExit, match="NAME=VALUE"):
        cli._parse_fix_overrides(["no_equals_sign"])
    with pytest.raises(SystemExit, match="isn't a number"):
        cli._parse_fix_overrides(["x1=not_a_float"])


def test_apply_fixed_params_no_overrides_returns_same_instance() -> None:
    p = Booth()
    assert cli._apply_fixed_params(p, {}) is p


def test_apply_fixed_params_wraps_and_drops_the_dimension() -> None:
    wrapped = cli._apply_fixed_params(Booth(), {"x2": 3.5})
    assert [c.name for c in wrapped.parameters] == ["x1"]
    assert wrapped.evaluate({"x1": 1.0}) == Booth().evaluate({"x1": 1.0, "x2": 3.5})


def test_apply_fixed_params_rejects_unknown_name() -> None:
    with pytest.raises(SystemExit, match="not in booth's parameters"):
        cli._apply_fixed_params(Booth(), {"nope": 1.0})


def test_run_eval_prints_resolved_params_and_metrics(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = cli._run_eval(Booth(), {"x1": 1.0})
    out = capsys.readouterr().out
    assert code == 0
    assert "x1 = 1" in out and "x2 = 0" in out  # x1 overridden, x2 defaults to its midpoint
    assert "booth" in out


def test_run_eval_warns_on_unknown_set_name(capsys: pytest.CaptureFixture[str]) -> None:
    cli._run_eval(Booth(), {"x1": 1.0, "typo_name": 5.0})
    out = capsys.readouterr().out
    assert "typo_name" in out and "not in this problem's parameters" in out


def test_run_eval_reports_failure_when_evaluate_returns_none(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class _DeadProblem(Booth):
        def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
            return None

    code = cli._run_eval(_DeadProblem(), {})
    out = capsys.readouterr().out
    assert code == 1
    assert "No metrics" in out


class _NetlistBooth(Booth):
    """Booth + a trivial `_netlist_params` (SpectreProblem's own identity
    default), since Booth itself is a plain `Problem` and doesn't have one
    -- needed to exercise --push-maestro's `problem._netlist_params(point)`
    call without pulling in a real circuit problem."""

    def _netlist_params(self, parameters: dict[str, float]) -> dict[str, float]:
        return parameters


def test_run_eval_push_maestro_sends_the_same_netlist_sizing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from bopac import virtuoso

    sent: dict = {}
    monkeypatch.setattr(virtuoso, "connect", lambda port: (object(), "session"))
    monkeypatch.setattr(
        virtuoso, "set_design_variables", lambda client, variables: sent.update(variables)
    )

    code = cli._run_eval(_NetlistBooth(), {"x1": 3.0}, push_maestro=True, maestro_port=65432)
    out = capsys.readouterr().out

    assert code == 0
    assert sent == {"x1": "3", "x2": "0"}  # the exact point just evaluated, finger-split identity
    assert "Set 2 design variable(s)" in out


def test_run_eval_push_maestro_still_pushes_on_a_failed_evaluate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failed point is often exactly the one worth a closer look in
    Virtuoso -- the push happens regardless, though the exit code still
    reflects the failed evaluate()."""
    from bopac import virtuoso

    class _DeadNetlistProblem(_NetlistBooth):
        def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
            return None

    sent: dict = {}
    monkeypatch.setattr(virtuoso, "connect", lambda port: (object(), "session"))
    monkeypatch.setattr(
        virtuoso, "set_design_variables", lambda client, variables: sent.update(variables)
    )

    code = cli._run_eval(_DeadNetlistProblem(), {}, push_maestro=True)
    assert code == 1
    assert sent == {"x1": "0", "x2": "0"}


def test_run_eval_push_maestro_reports_no_open_session(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from bopac import virtuoso

    def _no_session(port: int) -> tuple:
        raise RuntimeError("No open Maestro session found.")

    monkeypatch.setattr(virtuoso, "connect", _no_session)

    code = cli._run_eval(_NetlistBooth(), {}, push_maestro=True)
    out = capsys.readouterr().out
    assert code == 1
    assert "Couldn't push to Maestro" in out and "No open Maestro session" in out


def test_main_push_maestro_without_eval_errors(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "eval.yaml"
    cfg.write_text("problem: booth\ntrials: 3\ncache: false\n")
    monkeypatch.setattr("sys.argv", ["bopac-run", "--config", str(cfg), "--push-maestro"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()
    assert exc_info.value.code == 2  # argparse's own error exit code
    assert "--push-maestro only makes sense with --eval" in capsys.readouterr().err


def test_main_eval_flag_short_circuits_before_run_campaign(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "eval.yaml"
    cfg.write_text("problem: booth\ntrials: 3\ncache: false\n")
    monkeypatch.setattr(
        cli, "run_campaign", lambda *a, **kw: pytest.fail("--eval must not run a campaign")
    )
    monkeypatch.setattr(
        "sys.argv", ["bopac-run", "--config", str(cfg), "--eval", "--set", "x1=2"]
    )

    assert cli.main() == 0
    out = capsys.readouterr().out
    assert "x1 = 2" in out and "booth" in out
    assert "Using on-disk simulation cache" not in out


def test_strip_flag_space_and_equals_forms() -> None:
    rest, val = cli._strip_flag(["--config", "x.yaml", "--seed", "7", "--trials", "5"], "--seed")
    assert rest == ["--config", "x.yaml", "--trials", "5"] and val == "7"

    rest, val = cli._strip_flag(["--config", "x.yaml", "--seed=7"], "--seed")
    assert rest == ["--config", "x.yaml"] and val == "7"

    rest, val = cli._strip_flag(["--config", "x.yaml"], "--seed")
    assert rest == ["--config", "x.yaml"] and val is None


class _FakeProc:
    """Stand-in for `subprocess.Popen` that never actually runs anything --
    just records the command it would have launched."""

    def __init__(self, cmd: list[str], **kw) -> None:
        self.cmd = cmd

    def wait(self) -> int:
        return 0

    def poll(self) -> int | None:
        return 0


def test_run_repeated_builds_per_child_threads_and_seed_offset(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--threads gets floor-divided N ways (not passed through raw), and an
    explicit --seed is offset per child (0, 1, 2, ...) so --repeat with a
    fixed seed still gives N distinct Sobol draws instead of N identical
    ones. Verified by intercepting subprocess.Popen -- no real subprocesses,
    no real campaign."""
    monkeypatch.chdir(tmp_path)
    seen_cmds: list[list[str]] = []

    def fake_popen(cmd, **kw):
        seen_cmds.append(cmd)
        return _FakeProc(cmd)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    argv = ["--config", "configs/booth.yaml", "--seed", "100", "--threads", "9", "--repeat", "3"]

    code = cli._run_repeated(argv, repeat=3, threads=9)

    assert code == 0
    assert len(seen_cmds) == 3
    for i, cmd in enumerate(seen_cmds):
        assert "--repeat" not in cmd  # never re-forwarded -- children run one campaign each
        assert cmd[cmd.index("--threads") + 1] == "3"  # 9 // 3, not the raw 9
        assert cmd[cmd.index("--seed") + 1] == str(100 + i)
        assert "--plain" in cmd
    assert (tmp_path / "runs").is_dir()
    assert len(list((tmp_path / "runs").glob("repeat_*.log"))) == 3


def test_run_repeated_reports_failure_without_raising(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    class _FailingProc(_FakeProc):
        def wait(self) -> int:
            return 1

    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: _FailingProc(cmd))
    code = cli._run_repeated(
        ["--config", "configs/booth.yaml", "--repeat", "2"], repeat=2, threads=None
    )
    assert code == 1  # not every child succeeded, but no exception either


def test_repeat_end_to_end_real_subprocesses(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A real `--repeat 2` against the offline `booth` problem -- actual
    `python -m bopac.cli` subprocesses, actual campaigns, actual log files.
    Slower than the mocked tests above but the only one that proves the
    wiring genuinely works end to end -- including that each child's output
    is both logged *and* relayed live to the parent's own stdout (not just
    visible after the fact in the log file)."""
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "booth.yaml"
    cfg.write_text("problem: booth\ntrials: 2\ncache: false\n")
    monkeypatch.setattr(
        "sys.argv",
        ["bopac-run", "--config", str(cfg), "--out", str(tmp_path / "results"),
         "--no-cache", "--repeat", "2"],
    )

    assert cli.main() == 0
    logs = sorted((tmp_path / "runs").glob("repeat_*.log"))
    assert len(logs) == 2
    for log in logs:
        text = log.read_text()
        assert "Traceback" not in text
        assert text  # a real campaign wrote real trial lines, not an empty file
    run_dirs = list((tmp_path / "results").glob("booth_*"))
    assert len(run_dirs) == 2  # two genuinely separate run directories, no collision

    out = capsys.readouterr().out
    # both children's tagged output landed on the parent's own stdout, not
    # just in their log files -- the live-relay half of the feature.
    assert "[1/2]" in out and "[2/2]" in out
    assert "trial" in out


def test_tag_child_line_colors_by_content(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(term, "_ENABLED", True)
    err = cli._tag_child_line(2, 4, "Traceback (most recent call last):\n")
    assert err.startswith(term.paint("[2/4]", "red"))
    warn = cli._tag_child_line(2, 4, "UserWarning: something odd\n")
    assert warn.startswith(term.paint("[2/4]", "yellow"))
    plain = cli._tag_child_line(2, 4, "trial 3 done\n")
    assert plain.startswith(term.paint("[2/4]", "dim"))
    assert plain.endswith("trial 3 done\n")


class _StreamProc:
    """Stand-in for a `subprocess.Popen` whose `.stdout` is a readable
    stream, for testing `_pump_child` without a real subprocess."""

    def __init__(self, lines: list[str]) -> None:
        self.stdout = io.StringIO("".join(lines))


def _child(proc, log_path, *, host=None) -> "cli._Child":
    # proc/thread are structural stand-ins, not real Popen/Thread instances
    # see cli.py's own equivalent.
    return cli._Child(
        proc=proc, log=log_path.open("w"),
        log_path=log_path, thread=None, # type: ignore[arg-type]
        host=host
        )


def test_pump_child_relays_every_line_to_stdout_and_the_log_file(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    proc = _StreamProc(["trial 1 done\n", "ERROR: boom\n"])
    child = _child(proc, tmp_path / "child.log")
    cli._pump_child(child, 3, 5, threading.Lock())
    child.log.close()

    out = capsys.readouterr().out
    assert "[3/5] trial 1 done" in out
    assert "[3/5] ERROR: boom" in out
    assert child.log_path.read_text() == "trial 1 done\nERROR: boom\n"  # log stays untagged


def test_pump_child_is_a_no_op_when_the_process_has_no_stdout_pipe(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Popen stand-in that never captured output (e.g. `_FakeProc` in the
    mocked --repeat tests above) shouldn't crash the relay thread."""
    child = _child(_FakeProc(["cmd"]), tmp_path / "child.log")
    cli._pump_child(child, 1, 1, threading.Lock())
    child.log.close()
    assert capsys.readouterr().out == ""


def test_pump_child_captures_run_dir_and_remote_pid_markers(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`run_campaign`'s `run_dir: <path>` print and `_remote_command`'s
    `REMOTE_PID:<pid>` echo are scraped off the relayed stream, not just
    passed through -- `_interrupt_children` needs both to signal/clean up a
    child later."""
    proc = _StreamProc([
        "REMOTE_PID:4242\n", "run_dir: /results/miller_fMax_20260101\n", "trial 0 done\n",
    ])
    child = _child(proc, tmp_path / "child.log", host="node3")
    cli._pump_child(child, 1, 1, threading.Lock())
    child.log.close()

    assert child.remote_pid == 4242
    assert child.run_dir == Path("/results/miller_fMax_20260101")
    assert "[1/1 node3] trial 0 done" in capsys.readouterr().out


# -- host distribution (.env.hosts / cload) --------------------------------

def test_candidate_hosts_reads_the_env_file(tmp_path) -> None:
    path = tmp_path / ".env.hosts"
    path.write_text("# comment\nBOPAC_REPEAT_HOSTS=node1, node3 ,node4\n")
    assert cli._candidate_hosts(path) == ["node1", "node3", "node4"]


def test_candidate_hosts_empty_without_a_file() -> None:
    assert cli._candidate_hosts(Path("/nonexistent/.env.hosts")) == []


def test_cload_loads_parses_real_output_and_skips_unreachable_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real `cload node` shape, including an unreachable pool member's
    `rup: ... RPC: Unknown host` line, which must not raise or get parsed as
    a host with a bogus load."""
    sample = (
        "node1                   up 138 days, 22:35,    load average: 41.44 41.32 41.28\n"
        "node3                   up 138 days, 22:36,    load average: 5.84 5.76 5.77\n"
        "rup: node6: RPC: Unknown host\n"
        "node10                  up 138 days, 22:36,    load average: 0.49 0.97 0.79\n"
    )
    monkeypatch.setattr(
        cli.subprocess, "run",
        lambda cmd, **kw: types.SimpleNamespace(stdout=sample, returncode=0),
    )
    loads = cli._cload_loads("node")
    assert loads == {"node1": 41.32, "node3": 5.76, "node10": 0.97}


def test_cload_loads_returns_empty_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(cmd, **kw):
        raise FileNotFoundError("no cload on PATH")

    monkeypatch.setattr(cli.subprocess, "run", boom)
    assert cli._cload_loads("node") == {}


def test_cload_is_not_asked_without_a_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """No pool argument and no $BOPAC_LOAD_POOL: nothing is run, the ranking keeps list order."""
    def boom(cmd, **kw):
        raise AssertionError("cload must not be run")

    monkeypatch.delenv("BOPAC_LOAD_POOL", raising=False)
    monkeypatch.setattr(cli.subprocess, "run", boom)
    assert cli._cload_loads() == {}
    monkeypatch.setenv("BOPAC_LOAD_POOL", "mypool")
    with pytest.raises(AssertionError):
        cli._cload_loads()


def test_rank_hosts_by_load_sorts_ascending_and_pushes_unknown_to_the_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        launch, "_cload_loads", lambda: {"node1": 40.0, "node3": 5.0, "node4": 10.0}
    )
    ranked = cli._rank_hosts_by_load(["node1", "node3", "node4", "node9"])
    assert ranked == ["node3", "node4", "node1", "node9"]  # node9: no cload entry -> last


def test_remote_command_backgrounds_and_echoes_the_remote_pid() -> None:
    cmd = cli._remote_command(
        "node3", Path("/home/j/AnalogBO"), "/home/j/AnalogBO/.venv/bin/python",
        ["--config", "configs/miller.yaml", "--repeat"],
    )
    assert cmd[0] == "ssh"
    assert cmd[-2] == "node3"
    # ONE remote-command word: ssh hands the line to the remote login shell
    # (tcsh on the pool), which must see `bash -lc '<script>'`, not split it
    remote = cmd[-1]
    assert remote.startswith("bash -lc ")
    argv = shlex.split(remote)
    assert argv[:2] == ["bash", "-lc"] and len(argv) == 3
    script = argv[2]
    assert "cd /home/j/AnalogBO &&" in script
    assert "/home/j/AnalogBO/.venv/bin/python -u -m bopac.cli" in script
    assert "echo REMOTE_PID:$pid" in script
    assert script.strip().endswith("wait $pid")


def test_remote_command_survives_paths_with_spaces() -> None:
    cmd = cli._remote_command(
        "node3", Path("/home/j/my repo"), "/opt/py env/bin/python", ["--config", "a b.yaml"],
    )
    script = shlex.split(cmd[-1])[2]
    assert "cd '/home/j/my repo' &&" in script
    assert "'/opt/py env/bin/python' -u -m bopac.cli --config 'a b.yaml'" in script


def test_restore_sigint_reenables_keyboard_interrupt() -> None:
    """A `--repeat` child / `nohup ... &` run starts with SIGINT ignored;
    bopac-run restores Python's handler so `kill -INT` finalizes the run."""
    previous = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        cli._restore_sigint()
        assert signal.getsignal(signal.SIGINT) is cli._on_sigint   # records the request, raises
        signal.signal(signal.SIGINT, signal.default_int_handler)    # Python's default: replaced
        cli._restore_sigint()
        assert signal.getsignal(signal.SIGINT) is cli._on_sigint
        # a handler someone installed on purpose is left alone
        def custom(*_):
            return None
        signal.signal(signal.SIGINT, custom)
        cli._restore_sigint()
        assert signal.getsignal(signal.SIGINT) is custom
    finally:
        signal.signal(signal.SIGINT, previous)


class _InterruptProc:
    """Stand-in for a running `subprocess.Popen` that `_interrupt_children`
    can signal/kill/wait on -- `send_signal`/`kill` flip it to "stopped"."""

    def __init__(self) -> None:
        self.signaled: int | None = None
        self.killed = False
        self._running = True

    def poll(self) -> int | None:
        return None if self._running else 0

    def send_signal(self, sig: int) -> None:
        self.signaled = sig
        self._running = False

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        self.killed = True
        self._running = False


class _FakeThread:
    def join(self, timeout: float | None = None) -> None:
        pass


def test_interrupt_children_signals_local_and_remote_then_prompts_and_deletes(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local child: direct SIGINT. Remote child: `ssh host kill -INT <pid>`
    against the PID `_pump_child` captured -- never the local ssh client's
    own signal. Both stopped, one combined confirm, then both run dirs +
    log files go away (only on 'yes')."""
    ssh_calls: list[list[str]] = []

    def fake_run(cmd, **kw):
        ssh_calls.append(cmd)
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    monkeypatch.setattr(cli, "_confirm", lambda question: True)
    rmtree_calls: list = []
    monkeypatch.setattr(cli.shutil, "rmtree", lambda path, **kw: rmtree_calls.append(path))

    local_run_dir = tmp_path / "results" / "local_run"
    remote_run_dir = tmp_path / "results" / "remote_run"
    local_log = tmp_path / "local.log"
    remote_log = tmp_path / "remote.log"
    local_log.touch()
    remote_log.touch()

    # proc/thread are structural stand-ins (_InterruptProc/_FakeThread), not real
    # Popen/Thread instances -- see cli.py's own equivalent type: ignore.
    local_child = cli._Child(
        proc=_InterruptProc(), log=local_log.open("a"), log_path=local_log,  # type: ignore[arg-type]
        thread=_FakeThread(), host=None, run_dir=local_run_dir,  # type: ignore[arg-type]
    )
    remote_child = cli._Child(
        proc=_InterruptProc(), log=remote_log.open("a"), log_path=remote_log,  # type: ignore[arg-type]
        thread=_FakeThread(), host="node3", run_dir=remote_run_dir, remote_pid=555,  # type: ignore[arg-type]
    )

    cli._interrupt_children([local_child, remote_child])

    assert local_child.proc.signaled == cli.signal.SIGINT  # type: ignore[attr-defined]
    assert any(c[-3:] == ["kill", "-INT", "555"] and c[0] == "ssh" for c in ssh_calls)
    assert set(rmtree_calls) == {local_run_dir, remote_run_dir}
    assert not local_log.exists() and not remote_log.exists()


def test_interrupt_children_keeps_data_when_not_confirmed(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli.subprocess, "run", lambda cmd, **kw: types.SimpleNamespace(returncode=0)
    )
    monkeypatch.setattr(cli, "_confirm", lambda question: False)
    rmtree_calls: list = []
    monkeypatch.setattr(cli.shutil, "rmtree", lambda path, **kw: rmtree_calls.append(path))

    run_dir = tmp_path / "results" / "run"
    log_path = tmp_path / "child.log"
    log_path.touch()
    child = cli._Child(
        proc=_InterruptProc(), log=log_path.open("a"), log_path=log_path,  # type: ignore[arg-type]
        thread=_FakeThread(), host=None, run_dir=run_dir,  # type: ignore[arg-type]
    )

    cli._interrupt_children([child])

    assert rmtree_calls == []
    assert log_path.exists()


def test_each_repeat_launch_gets_its_own_batch_id_and_log_names() -> None:
    from bopac.cli import _new_batch

    rest1, stamp1, batch1 = _new_batch(["--config", "a.yaml"])
    _rest2, stamp2, batch2 = _new_batch(["--config", "a.yaml"])
    assert rest1 == ["--config", "a.yaml"] and batch1 == f"repeat_{stamp1}"
    # launched in the same second, yet distinct: they used to share one batch and one set of logs
    assert stamp1 != stamp2 and batch1 != batch2
    rest3, _stamp3, batch3 = _new_batch(["--config", "a.yaml", "--batch-id", "exp_x_ei"])
    assert batch3 == "exp_x_ei" and "--batch-id" not in rest3      # an explicit name wins
    assert _new_batch(["--batch-id=named"])[2] == "named"

"""Tests for bopac.launch: request validation, argv building, and real
detached local launches of the synthetic `booth` problem (no simulator)."""

from __future__ import annotations

import json
import shlex
import time
from pathlib import Path

import pytest

from bopac import launch
from bopac.launch import Job, LaunchError, LaunchRequest


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "booth.yaml").write_text("problem: booth\ntrials: 3\ncache: false\n")
    (tmp_path / "configs" / "slow.yaml").write_text("problem: booth\ntrials: 400\ncache: false\n")
    (tmp_path / "configs" / "default.yaml").write_text("survey: 2d\n")
    monkeypatch.delenv("BOPAC_REPEAT_HOSTS", raising=False)
    monkeypatch.chdir(tmp_path)  # `.env.hosts` is read relative to cwd
    return tmp_path


def test_list_configs_hides_default(root: Path) -> None:
    assert launch.list_configs(root) == ["booth.yaml", "slow.yaml"]


@pytest.mark.parametrize("bad", ["../etc/passwd", "/etc/passwd", "sub/booth.yaml",
                                 "missing.yaml", "booth.txt", "default.yaml"])
def test_validate_rejects_configs_outside_configs_dir(root: Path, bad: str) -> None:
    with pytest.raises(LaunchError):
        launch.validate(LaunchRequest(config=bad), root)


def test_validate_accepts_a_config_by_name_or_relative_path(root: Path) -> None:
    want = (root / "configs" / "booth.yaml").resolve()
    assert launch.validate(LaunchRequest(config="booth.yaml"), root) == want
    assert launch.validate(LaunchRequest(config="configs/booth.yaml"), root) == want


@pytest.mark.parametrize(("field", "value"), [
    ("trials", 0), ("trials", -3), ("trials", "5"), ("trials", True), ("seed", -1),
    ("threads", 0), ("repeat", 0), ("repeat", 1000), ("batch_size", 0),
    ("survey", "two"), ("survey", -1), ("survey", "2d; rm -rf"),
])
def test_validate_rejects_bad_numbers(root: Path, field: str, value) -> None:
    with pytest.raises(LaunchError):
        launch.validate(LaunchRequest(config="booth.yaml", **{field: value}), root)


def test_validate_survey_forms(root: Path) -> None:
    for ok in (None, 0, 12, "12", "2d", "2*d", "1.5D"):
        launch.validate(LaunchRequest(config="booth.yaml", survey=ok), root)


def test_validate_hosts_must_come_from_the_pool(root: Path) -> None:
    (root / ".env.hosts").write_text("BOPAC_REPEAT_HOSTS=node1,node3\n")
    launch.validate(LaunchRequest(config="booth.yaml", host="node3"), root)
    with pytest.raises(LaunchError, match="not in the configured pool"):
        launch.validate(LaunchRequest(config="booth.yaml", host="evil.example.com"), root)
    with pytest.raises(LaunchError, match="not in the configured pool"):
        launch.validate(LaunchRequest(config="booth.yaml", repeat=2, hosts=["nope"]), root)
    with pytest.raises(LaunchError, match="manager"):
        launch.validate(LaunchRequest(config="booth.yaml", repeat=2, host="node1"), root)


def test_candidate_hosts_env_overrides_file(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (root / ".env.hosts").write_text("BOPAC_REPEAT_HOSTS=node1,node3\n")
    assert launch.candidate_hosts() == ["node1", "node3"]
    monkeypatch.setenv("BOPAC_REPEAT_HOSTS", "node9")
    assert launch.candidate_hosts() == ["node9"]


def test_validate_fix_names(root: Path) -> None:
    launch.validate(LaunchRequest(config="booth.yaml", fix={"c_dd_fF": 100.0}), root)
    with pytest.raises(LaunchError, match="--fix"):
        launch.validate(LaunchRequest(config="booth.yaml", fix={"a b; ls": 1.0}), root)
    with pytest.raises(LaunchError, match="--fix"):
        launch.validate(LaunchRequest(config="booth.yaml", fix={"x": float("nan")}), root)


def test_build_args_only_states_what_was_given() -> None:
    assert launch.build_args(LaunchRequest(config="x.yaml"), "configs/x.yaml") == [
        "--config", "configs/x.yaml", "--plain"]
    args = launch.build_args(
        LaunchRequest(config="x.yaml", trials=50, survey="2d", seed=3, threads=4,
                      batch_size=2, repeat=3, fix={"a": 1.5}), "configs/x.yaml")
    assert args == ["--config", "configs/x.yaml", "--plain", "--trials", "50", "--survey", "2d",
                    "--seed", "3", "--threads", "4", "--batch-size", "2", "--fix", "a=1.5",
                    "--repeat", "3"]


def test_remote_detached_command_is_one_quoted_script() -> None:
    cmd = launch.remote_detached_command(
        "node3", Path("/home/j/my repo"), "/opt/py env/bin/python",
        ["--config", "configs/a b.yaml"], Path("/home/j/my repo/runs/l.log"))
    assert cmd[0] == "ssh" and cmd[-2] == "node3"
    argv = shlex.split(cmd[-1])
    assert argv[:2] == ["bash", "-lc"] and len(argv) == 3
    script = argv[2]
    assert "cd '/home/j/my repo' &&" in script
    assert ("setsid nohup '/opt/py env/bin/python' -u -m bopac.cli "
            "--config 'configs/a b.yaml'") in script
    assert "'/home/j/my repo/runs/l.log' 2>&1 < /dev/null &" in script
    assert script.endswith("echo REMOTE_PID:$!")


def test_job_record_roundtrip_and_ordering(root: Path) -> None:
    d = root / "runs" / "launches"
    d.mkdir(parents=True)
    for jid in ("20260101-000000-aaaa", "20260102-000000-bbbb"):
        j = Job(id=jid, created=jid[:8], config="booth.yaml", args=["--config", "x"], host=None,
                submit_host="h", pid=1, log="l")
        (d / f"{jid}.json").write_text(json.dumps(j.__dict__))
    (d / "broken.json").write_text("{not json")
    ids = [j.id for j in launch.list_jobs(root)]
    assert ids == ["20260102-000000-bbbb", "20260101-000000-aaaa"]


def _wait(cond, timeout: float = 180.0, step: float = 0.5):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = cond()
        if v:
            return v
        time.sleep(step)
    raise AssertionError("timed out waiting for condition")


def test_launch_runs_a_campaign_detached_to_completion(root: Path) -> None:
    job = launch.launch(LaunchRequest(config="booth.yaml", trials=3, survey="2d"), root)
    assert (root / "runs" / "launches" / f"{job.id}.json").is_file()
    assert launch.is_alive(job) is True or Path(job.log).exists()
    _wait(lambda: launch.is_alive(job) is False)
    dirs = launch.run_dirs(job)
    assert len(dirs) == 1 and dirs[0].name.startswith("booth_")
    assert dirs[0].is_absolute() and dirs[0].is_dir()  # printed relative; resolved to the root
    status = json.loads((dirs[0] / "status.json").read_text())
    assert status["state"] == "finished"
    assert "Best result" in launch.log_tail(job, 200)
    assert launch.stop(job) is False  # nothing left to signal


def test_stop_interrupts_and_the_run_is_finalized(root: Path) -> None:
    job = launch.launch(LaunchRequest(config="slow.yaml", survey=2), root)
    run_dir = _wait(lambda: (launch.run_dirs(job) or [None])[0])
    _wait((run_dir / "trials.jsonl").exists)
    assert launch.is_alive(job) is True
    assert launch.stop(job) is True
    _wait(lambda: launch.is_alive(job) is False, timeout=120)
    status = json.loads((run_dir / "status.json").read_text())
    assert status["state"] in ("interrupted", "finished")  # finalized, not left "running"
    assert (run_dir / "manifest.json").is_file()


# -- the board's Launch page ----------------------------------------------------

def test_launch_page_helpers_and_guard(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dash_bootstrap_components as dbc

    import bopac.board.app  # noqa: F401  (builds the Dash app the page registers on)
    from bopac.board.pages import launch as page

    monkeypatch.setenv("BOPAC_ROOT", str(root))
    monkeypatch.delenv("BOPAC_ALLOW_LAUNCH", raising=False)

    monkeypatch.setenv("HOST", "0.0.0.0")
    assert not page.launch_enabled()
    assert isinstance(page.layout(), dbc.Alert)  # refuses to render a launcher

    monkeypatch.setenv("HOST", "127.0.0.1")
    assert page.launch_enabled()
    assert not isinstance(page.layout(), dbc.Alert)
    monkeypatch.setenv("HOST", "0.0.0.0")
    monkeypatch.setenv("BOPAC_ALLOW_LAUNCH", "1")
    assert page.launch_enabled()

    req = page.request_from_form("booth.yaml", 12, " 2d ", None, "", 7.0, None, page._THIS, [])
    assert (req.config, req.trials, req.survey, req.seed, req.repeat, req.host, req.hosts) == (
        "booth.yaml", 12, "2d", 7, 1, None, None)
    req = page.request_from_form("booth.yaml", None, "", 2, 4, None, 3, "", ["node1"])
    assert (req.batch_size, req.threads, req.repeat, req.hosts) == (2, 4, 3, ["node1"])
    assert page.request_from_form("b.yaml", 5.5, None, None, None, None, 1, None, []).trials == 5.5
    with pytest.raises(LaunchError):  # a fractional count reaches validate and is refused
        launch.validate(page.request_from_form("booth.yaml", 5.5, None, None, None, None, 1,
                                               None, []), root)


def test_launch_page_jobs_view_lists_state_runs_and_stop(root: Path) -> None:
    import bopac.board.app  # noqa: F401
    from bopac.board.pages import launch as page

    assert "No launches yet" in str(page.jobs_view([]))
    job = launch.launch(LaunchRequest(config="slow.yaml", survey=2), root)
    try:
        _wait(lambda: launch.run_dirs(job))
        view = str(page.jobs_view([job]))
        assert "running" in view and "slow.yaml" in view and "launch-stop" in view
        assert "launch-remove" in view
        assert "/run/slow_" in view or "/run/booth_" in view  # link to the run page
    finally:
        launch.stop(job)
        _wait(lambda: launch.is_alive(job) is False, timeout=120)
    # an outcome, not the old "exited" (a stop landing before the run is finalized reads "failed")
    view = str(page.jobs_view([job]))
    assert "exited" not in view and any(w in view for w in ("stopped", "finished", "failed"))


def test_eval_launch_validation_and_args(root: Path) -> None:
    ok = LaunchRequest(config="booth.yaml", eval_only=True, json_out="runs/e.json")
    launch.validate(ok, root)
    assert launch.build_args(ok, "configs/booth.yaml") == [
        "--config", "configs/booth.yaml", "--plain", "--eval", "--json", "runs/e.json"]
    for bad in (LaunchRequest(config="booth.yaml", eval_only=True, json_out="../e.json"),
                LaunchRequest(config="booth.yaml", eval_only=True, json_out="runs/sub/e.json"),
                LaunchRequest(config="booth.yaml", eval_only=True, json_out="runs/e.txt"),
                LaunchRequest(config="booth.yaml", eval_only=True, repeat=2),
                LaunchRequest(config="booth.yaml", json_out="runs/e.json")):
        with pytest.raises(LaunchError):
            launch.validate(bad, root)


def test_eval_launch_writes_json(root: Path) -> None:
    job = launch.launch(LaunchRequest(config="booth.yaml", eval_only=True,
                                      json_out="runs/e1.json"), root)
    assert job.kind == "eval" and job.json_out == "runs/e1.json"
    _wait(lambda: launch.is_alive(job) is False)
    res = json.loads((root / "runs" / "e1.json").read_text())
    assert res["ok"] is True and "booth" in res["metrics"] and res["problem"] == "booth"
    assert res["reference"] == {} and res["match"] == {}


def test_remove_forgets_only_stopped_launches_and_keeps_the_runs(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import bopac.board.app  # noqa: F401  (builds the Dash app the page registers on)
    from bopac.board.pages import launch as page

    job = launch.launch(LaunchRequest(config="slow.yaml", survey=2), root)
    run_dir = _wait(lambda: (launch.run_dirs(job) or [None])[0])
    try:
        assert launch.remove_job(root, job.id) is False              # still running
        assert "Disabled" in page._remove_tip(True) and "stop it first" in page._remove_tip(True)
        with monkeypatch.context() as m:
            m.setattr(launch, "is_alive", lambda j, **k: None)       # unreachable host
            assert launch.remove_job(root, job.id) is False          # state unknown: leave it
    finally:
        launch.stop(job)
        _wait(lambda: launch.is_alive(job) is False, timeout=120)
    rec = root / "runs" / "launches" / f"{job.id}.json"
    assert rec.is_file() and Path(job.log).is_file()
    assert launch.remove_job(root, "../../etc/passwd") is False       # not an id
    assert launch.remove_job(root, job.id) is True
    assert not rec.exists() and not Path(job.log).exists()
    assert run_dir.is_dir()                                           # results are kept
    assert launch.list_jobs(root) == [] and launch.remove_job(root, job.id) is False


def test_remove_all_stopped_leaves_running_ones(root: Path) -> None:
    done = launch.launch(LaunchRequest(config="booth.yaml"), root)
    _wait(lambda: launch.is_alive(done) is False)
    live = launch.launch(LaunchRequest(config="slow.yaml", survey=2), root)
    try:
        _wait(lambda: launch.run_dirs(live))
        assert launch.remove_stopped(root) == 1
        assert [j.id for j in launch.list_jobs(root)] == [live.id]
    finally:
        launch.stop(live)
        _wait(lambda: launch.is_alive(live) is False, timeout=120)
    assert launch.remove_stopped(root) == 1 and launch.list_jobs(root) == []


def _job(root: Path, log: str, *, kind: str = "campaign", json_out: str | None = None) -> Job:
    path = root / "runs" / "launch_t.log"
    path.parent.mkdir(exist_ok=True)
    path.write_text(log)
    return Job(id="t", created="c", config="x.yaml", args=[], host=None, submit_host="h", pid=1,
               log=str(path), kind=kind, json_out=json_out)


def _run(root: Path, state: str, trials: int = 3) -> str:
    d = root / "results" / f"x_{state}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "status.json").write_text(json.dumps(
        {"state": state, "trials_planned": 6, "survey_n": 2}))
    (d / "trials.jsonl").write_text("{}\n" * trials)
    return f"run_dir: results/x_{state}\n"


def test_outcome_says_how_a_launch_ended(root: Path) -> None:
    o = launch.outcome(_job(root, _run(root, "finished", 5)), False)
    assert (o.label, o.color, o.detail) == ("finished", "success", "5 trials")
    o = launch.outcome(_job(root, _run(root, "interrupted", 2)), False)
    assert (o.label, o.detail) == ("stopped", "interrupted after 2 trials")
    o = launch.outcome(_job(root, _run(root, "running", 4)), True)
    assert (o.label, o.detail) == ("running", "4 trials so far")
    assert launch.outcome(_job(root, ""), True).detail == "starting"
    assert launch.outcome(_job(root, ""), None).label == "unreachable"


def test_outcome_of_a_failed_launch_shows_the_reason(root: Path) -> None:
    log = ("run_dir: results/none\nTraceback (most recent call last):\n  File \"x.py\", line 1\n"
           "bopac.problems.spec.SpecError: spec 'demo': PSS never locked\n")
    o = launch.outcome(_job(root, log), False)               # no run directory was created
    assert o.label == "failed" and o.color == "danger" and "PSS never locked" in o.detail
    died = launch.outcome(_job(root, _run(root, "running", 4) + log), False)  # never finalized
    assert died.label == "failed" and "PSS never locked" in died.detail
    quiet = launch.outcome(_job(root, "started\n"), False)
    assert quiet.label == "failed" and "see the log" in quiet.detail


def test_outcome_of_a_test_point_job(root: Path) -> None:
    (root / "runs").mkdir(exist_ok=True)
    job = _job(root, "ok\n", kind="eval", json_out="runs/e.json")
    assert launch.outcome(job, False).label == "failed"
    (root / "runs" / "e.json").write_text("{}")
    assert launch.outcome(job, False).label == "finished"


def test_log_text_is_the_whole_log_or_marks_the_cut(root: Path) -> None:
    job = _job(root, "\n".join(f"line {i}" for i in range(2000)))
    assert launch.log_text(job).splitlines()[0] == "line 0"
    cut = launch.log_text(job, max_bytes=200)
    assert cut.startswith("... (earlier output omitted") and cut.rstrip().endswith("line 1999")
    assert launch.log_text(Job(**{**job.__dict__, "log": str(root / "nope.log")})) == "(no log)"


def test_progress_counts_trials_against_the_plan(root: Path) -> None:
    log = _run(root, "running", 5) + "\n"
    job = _job(root, log)                                    # one run: 5 done, plan = 6 + 2
    assert launch.progress(job) == (5, 8)
    o = launch.outcome(job, True)
    assert (o.done, o.total, o.fraction) == (5, 8, 5 / 8)
    # a --repeat manager whose second child has not started yet counts it at the same size
    rep = Job(**{**job.__dict__, "repeat": 2})
    assert launch.progress(rep) == (5, 16)
    # nothing planned yet -> unknown (no bar), never a division by zero
    assert launch.progress(_job(root, "starting\n")) == (0, 0)
    assert launch.outcome(_job(root, "starting\n"), True).fraction is None
    fin = launch.outcome(_job(root, _run(root, "finished", 8)), False)
    assert (fin.done, fin.total, fin.fraction) == (8, 8, 1.0)


def test_progress_bar_renders_only_when_the_plan_is_known() -> None:
    import bopac.board.app  # noqa: F401  (builds the Dash app the page registers on)
    from bopac.board.pages import launch as page

    assert "Progress" not in repr(page.progress_bar(launch.Outcome("running", "success")))
    bar = page.progress_bar(launch.Outcome("running", "success", "", 3, 12))
    assert "Progress" in repr(bar) and "3/12" in repr(bar) and "animated=True" in repr(bar)
    done = page.progress_bar(launch.Outcome("finished", "success", "", 12, 12))
    assert "animated=False" in repr(done) and "value=100" in repr(done)


def test_host_loads_asks_each_host_in_parallel_and_skips_the_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    from types import SimpleNamespace

    lines = {"node3": "node3  up 1 day, 1:00,  load average: 17.63 19.40 17.52\n",
             "node5": "node5  up 1 day, 1:00,  load average: 1.02 1.05 1.07\n",
             "node6": "rup: node6: RPC: Unknown host\n"}
    asked: list[str] = []

    def fake_run(cmd, **kw):
        asked.append(cmd[1])
        return SimpleNamespace(stdout=lines[cmd[1]])

    monkeypatch.setattr(launch.shutil, "which", lambda name: "/usr/bin/rup")
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(launch, "_cload_loads", lambda: {"fallback": 9.0})
    got = launch.host_loads(["node3.example.org", "node5", "node6"])
    assert got == {"node3": 19.4, "node5": 1.05}
    assert sorted(asked) == ["node3", "node5", "node6"]
    assert launch.host_loads(["node6"]) == {"fallback": 9.0}          # nothing readable -> cload
    monkeypatch.setattr(launch.shutil, "which", lambda name: None)
    assert launch.host_loads(["node3"]) == {"fallback": 9.0}          # no rup -> cload


def test_request_from_job_reads_the_setup_back_from_the_recorded_args(root: Path) -> None:
    req = LaunchRequest(config="booth.yaml", trials=7, survey="2d", seed=11, threads=4,
                        batch_size=2, repeat=3, hosts=["node3", "node4"], fix={"x1": 1.5})
    args = launch.build_args(req, "configs/booth.yaml")
    job = Job(id="j", created="c", config="booth.yaml", args=args, host=None, submit_host="h",
              pid=1, log="x", repeat=3, hosts=["node3", "node4"])
    back = launch.request_from_job(job, root)
    assert (back.config, back.trials, back.survey, back.seed, back.threads, back.batch_size) == (
        "booth.yaml", 7, "2d", 11, 4, 2)
    assert (back.repeat, back.hosts, back.host, back.fix) == (3, ["node3", "node4"], None,
                                                              {"x1": 1.5})
    num = launch.request_from_job(Job(**{**job.__dict__, "args": ["--config", "configs/a.yaml",
                                                                  "--plain", "--survey", "12"]}))
    assert num.survey == 12 and num.trials is None and num.seed is None and num.repeat == 3
    remote = launch.request_from_job(Job(**{**job.__dict__, "host": "node5", "repeat": 1,
                                            "hosts": None}))
    assert remote.host == "node5" and remote.hosts is None
    with pytest.raises(ValueError, match="test point"):
        launch.request_from_job(Job(**{**job.__dict__, "kind": "eval"}))


def test_a_variant_launch_loads_the_base_config(root: Path) -> None:
    (root / "configs" / "_exp_x_1.yaml").write_text("extends: booth.yaml\nbo: {sobol_trials: 2}\n")
    job = Job(id="j", created="c", config="_exp_x_1.yaml", args=["--config",
              "configs/_exp_x_1.yaml", "--plain", "--seed", "5"], host=None, submit_host="h",
              pid=1, log="x")
    assert launch.request_from_job(job, root).config == "booth.yaml"
    assert launch.request_from_job(job, root).seed == 5


def test_run_dirs_survive_a_log_that_grows_far_past_the_tail(root: Path) -> None:
    """The campaign prints `run_dir:` once at the start; a long campaign's log is much larger than
    any tail window, which used to turn a nearly finished launch back into "starting"."""
    job = _job(root, "run_dir: results/first\n" + "noise line of the log\n" * 20_000)
    assert Path(job.log).stat().st_size > 400_000
    assert [p.name for p in launch.run_dirs(job)] == ["first"]
    with Path(job.log).open("a") as fh:                       # a --repeat child shows up later
        fh.write("[2/2 node3] run_dir: results/second\n")
    assert [p.name for p in launch.run_dirs(job)] == ["first", "second"]
    with Path(job.log).open("a") as fh:                       # a line split across two reads
        fh.write("tail run_")
    assert [p.name for p in launch.run_dirs(job)] == ["first", "second"]
    with Path(job.log).open("a") as fh:
        fh.write("dir: results/third\n")
    assert [p.name for p in launch.run_dirs(job)] == ["first", "second", "third"]
    Path(job.log).write_text("run_dir: results/other\n")      # replaced (a new launch, same path)
    assert [p.name for p in launch.run_dirs(job)] == ["other"]


def test_fmt_duration() -> None:
    f = launch.fmt_duration
    assert [f(x) for x in (None, -1, 0, 59, 60, 452, 3599, 3600, 4320, 86399, 86400, 270000)] == [
        "—", "—", "0s", "59s", "1m 00s", "7m 32s", "59m 59s", "1h 00m", "1h 12m", "23h 59m",
        "1d 0h", "3d 3h"]


def test_wall_time_runs_until_now_while_alive_and_from_the_runs_when_exited(root: Path) -> None:
    from datetime import datetime, timedelta

    def at(job: Job, **kw) -> Job:
        return Job(**{**job.__dict__, **kw})

    made = datetime.now() - timedelta(minutes=90)             # noqa: DTZ005
    live = at(_job(root, ""), created=made.isoformat(timespec="seconds"))
    assert launch.outcome(live, True).wall == pytest.approx(5400, abs=5)
    assert launch.outcome(live, None).wall == pytest.approx(5400, abs=5)
    # exited: earliest run start -> latest run finish, from status.json (not "now")
    for name, (a, b) in {"r1": ("2026-10-02T10:00:00+00:00", "2026-10-02T10:20:00+00:00"),
                         "r2": ("2026-10-02T10:01:00+00:00", "2026-10-02T10:45:00+00:00")}.items():
        d = root / "results" / name
        d.mkdir(parents=True)
        (d / "status.json").write_text(json.dumps(
            {"state": "finished", "started_at": a, "finished_at": b, "trials_planned": 1}))
    done = at(_job(root, "run_dir: results/r1\nrun_dir: results/r2\n"),
              created=made.isoformat(timespec="seconds"))
    assert launch.outcome(done, False).wall == 45 * 60
    # a run that never wrote a finish time (crashed): the log's last write instead
    d = root / "results" / "r3"
    d.mkdir()
    (d / "status.json").write_text(json.dumps({"state": "running", "started_at": "x"}))
    crashed = at(_job(root, "run_dir: results/r3\n"), created=made.isoformat(timespec="seconds"))
    assert launch.outcome(crashed, False).wall == pytest.approx(5400, abs=10)
    assert launch.outcome(_job(root, ""), False).wall is None  # unparsable `created` -> unknown


def test_a_launch_of_several_runs_lists_each_runs_progress(root: Path) -> None:
    log = _run(root, "finished", 8) + _run(root, "running", 5) + _run(root, "interrupted", 2)
    job = _job(root, log)
    assert launch.per_run_detail(job, launch.run_dirs(job)) == "#1: 8/8 · #2: 5/8 · #3: 2/8"
    o = launch.outcome(job, True)
    assert o.detail == "#1: 8/8 · #2: 5/8 · #3: 2/8" and (o.done, o.total) == (15, 24)
    assert launch.per_run_detail(_job(root, _run(root, "running", 3)), []) == ""
    # a stopped / failed launch reports its trials, not the number of finished runs
    stopped = launch.outcome(_job(root, _run(root, "interrupted", 4)), False)
    assert (stopped.label, stopped.done, stopped.total) == ("stopped", 4, 8)


def test_remove_job_hands_the_runs_to_trash_runs_before_forgetting_the_launch(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _recorded(root, "t1", _run(root, "finished", 3))
    seen: list[list[Path]] = []
    with monkeypatch.context() as m:
        m.setattr(launch, "is_alive", lambda j, **k: True)
        assert launch.remove_job(root, "t1", trash_runs=seen.append) is False
        assert seen == []                                    # refused: nothing handed over
    monkeypatch.setattr(launch, "is_alive", lambda j, **k: False)
    got: list[str] = []
    assert launch.remove_job(
        root, "t1", trash_runs=lambda runs: got.extend(
            f"{r.name}:{Path(job.log).exists()}" for r in runs)) is True
    assert got == ["x_finished:True"]                        # the log (run names) still existed
    assert not Path(job.log).exists()


def _recorded(root: Path, jid: str, log_text: str) -> Job:
    log = root / "runs" / f"launch_{jid}.log"
    log.parent.mkdir(exist_ok=True)
    log.write_text(log_text)
    job = Job(id=jid, created="2026-10-02T10:00:00", config="booth.yaml",
              args=["--config", "configs/booth.yaml"], host=None, submit_host="h", pid=1,
              log=str(log))
    launch._jobs_dir(root).joinpath(f"{jid}.json").write_text(json.dumps(job.__dict__))
    return job


def test_the_remove_buttons_ask_first_and_can_keep_or_trash_the_runs(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import bopac.board.app as board_app
    from _dash_driver import DashDriver

    monkeypatch.setenv("BOPAC_ROOT", str(root))
    monkeypatch.delenv("BOPAC_ALLOW_LAUNCH", raising=False)
    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.setattr(launch, "is_alive", lambda j, **k: False)
    for jid, state in (("a", "finished"), ("b", "interrupted"), ("c", "finished")):
        _recorded(root, jid, _run(root, state, 2))
    drv = DashDriver(board_app.app)
    dep = drv.find("launch-confirm-modal")

    def press(trigger: str, **values):
        clicked = json.loads(trigger.rsplit(".", 1)[0]) if trigger.startswith("{") else {}
        wild = {"launch-remove": [({"kind": "launch-remove", "id": i},
                                   1 if clicked.get("id") == i else None)
                                  for i in ("a", "b", "c")],
                "exp-remove": []}
        base = {"launch-confirm.data": values.pop("pending", None), "launch-bump.data": 0}
        return drv.call(dep, {**base, **values}, wildcards=wild, trigger=trigger)

    ask_a = '{"id":"a","kind":"launch-remove"}.n_clicks'
    asked = press(ask_a, **{ask_a: 1})
    assert asked["launch-confirm-modal.is_open"] is True
    assert asked["launch-confirm.data"] == {"kind": "job", "id": "a"}
    assert "x_finished" in json.dumps(asked["launch-confirm-body.children"])
    assert asked["launch-confirm-trash.disabled"] is False
    assert len(launch.list_jobs(root)) == 3                    # asking changes nothing
    # keep: the launch is forgotten, the run stays where it is
    kept = press("launch-confirm-keep.n_clicks", pending={"kind": "job", "id": "a"},
                 **{"launch-confirm-keep.n_clicks": 1})
    assert kept["launch-confirm-modal.is_open"] is False and kept["launch-bump.data"] == 1
    assert [j.id for j in launch.list_jobs(root)] == ["c", "b"]
    assert (root / "results" / "x_finished").is_dir()
    # trash: remove "b" and move its run to the board's Trash
    press("launch-confirm-trash.n_clicks", pending={"kind": "job", "id": "b"},
          **{"launch-confirm-trash.n_clicks": 1})
    assert [j.id for j in launch.list_jobs(root)] == ["c"]
    assert not (root / "results" / "x_interrupted").exists()
    trashed = [p.name for p in (root / "results" / ".trash").iterdir()]
    assert any(n.startswith("x_interrupted__") for n in trashed)
    # cancel leaves everything
    cancelled = press("launch-confirm-cancel.n_clicks", pending={"kind": "job", "id": "c"},
                      **{"launch-confirm-cancel.n_clicks": 1})
    assert cancelled["launch-confirm-modal.is_open"] is False and len(launch.list_jobs(root)) == 1
    # remove all stopped: the dialog counts the runs, trashing clears them
    clear = press("launch-clear.n_clicks", **{"launch-clear.n_clicks": 1})
    assert clear["launch-confirm.data"] == {"kind": "all", "id": None}
    press("launch-confirm-trash.n_clicks", pending={"kind": "all", "id": None},
          **{"launch-confirm-trash.n_clicks": 1})
    assert launch.list_jobs(root) == []
    again = press("launch-clear.n_clicks", **{"launch-clear.n_clicks": 1})
    assert again["launch-confirm-modal.is_open"] is not True   # nothing stopped: no dialog


def test_a_batch_id_reaches_the_command_line_and_is_validated(root: Path) -> None:
    req = LaunchRequest(config="booth.yaml", repeat=2, batch_id="exp_x_pof")
    launch.validate(req, root)
    args = launch.build_args(req, "configs/booth.yaml")
    assert args[args.index("--batch-id") + 1] == "exp_x_pof" and "--repeat" in args
    assert "--batch-id" not in launch.build_args(LaunchRequest(config="booth.yaml"), "x.yaml")
    for bad in ("", "a b", "x;rm", "../x", "y" * 81):
        with pytest.raises(LaunchError, match="batch id"):
            launch.validate(LaunchRequest(config="booth.yaml", batch_id=bad), root)

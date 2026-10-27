"""Command-line entry point: `bopac-run --config configs/<name>.yaml`."""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

if TYPE_CHECKING:
    from rich.console import Console

from bopac import launch, term
from bopac.config import load_config, resolve_survey
from bopac.optim.progress import ProgressReporter
from bopac.optim.provenance import config_digest
from bopac.optim.runner import _fmt_hms, load_seed_points, run_campaign
from bopac.optim.strategy import BoConfig
from bopac.optim.viz import VizConfig, objective_metric
from bopac.problems import PROBLEMS, CachedProblem
from bopac.problems.base import Problem
from bopac.problems.cache import DEFAULT_CACHE_DIR
from bopac.problems.fixed import FixedProblem
from bopac.procstats import ProcStats

_RICH = importlib.util.find_spec("rich") is not None


def _eng(x: float | None) -> str:
    """SI-suffixed number for the live table ('1.2m', '450n', '3.3k'); mirrors
    `notebooks/analyze.py::_eng`. Kept local -- no dependency, no import cycle."""
    if x is None:
        return "—"
    if x == 0 or not math.isfinite(x):
        return f"{x:g}"
    e = max(-15, min(12, 3 * (math.floor(math.log10(abs(x))) // 3)))
    suffix = {-15: "f", -12: "p", -9: "n", -6: "µ", -3: "m",
              0: "", 3: "k", 6: "M", 9: "G", 12: "T"}[e]
    return f"{x / 10 ** e:g}{suffix}"


def _fmt_resources(rss: int, cpu: float) -> str:
    """`(rss_bytes, cpu_pct)` -> `'rss 2.1GB cpu 340%'` -- shared by both
    reporters so the live table and the plain per-trial log line agree on
    formatting. `cpu` is summed across cores (see `ProcStats`), so 340%
    means ~3.4 cores busy, not a bug."""
    return f"rss {_eng(rss)}B cpu {cpu:.0f}%"


class _PlainReporter:
    """Fallback progress: one line per trial (no `rich`, or stdout not a TTY).
    Reproduces the runner's `[done/N] trial ...` key line so redirected logs and
    pytest captures still carry the per-trial record."""

    def __init__(
        self, problem: Problem, survey_n: int, trials: int, *, stats: ProcStats | None = None
    ) -> None:
        self._obj, _ = objective_metric(problem.objective)
        self._trials = trials
        self._done = 0
        self._skipped = 0
        self._stats = stats if stats is not None else ProcStats()

    def __enter__(self) -> _PlainReporter:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def survey_done(
        self, seeded: int, abandoned: int, feasible: int, elapsed: float,
        skipped: int = 0,
    ) -> None:
        print(term.info(
            f"Survey: {seeded} seeded ({feasible} feasible"
            f"{f', {skipped} DC-skipped' if skipped else ''}), {abandoned} abandoned "
            f"in {_fmt_hms(elapsed)}.\n"
        ))

    def trial(
        self, trial_index: int, node: str, obj_value: float | None, abandoned: bool,
        feasible: bool, best: float | None, t_sim: float, t_bo: float,
        elapsed: float, eta: float, skipped: bool = False,
    ) -> None:
        self._done += 1
        self._skipped += skipped
        verdict = (
            term.bad("abandoned") if abandoned
            else term.warn("DC-skip  ") if skipped
            else term.ok("ok       ") if obj_value is not None
            else term.warn("no obj   ")
        )
        feas = term.ok("✓") if feasible else term.bad("✗")
        head = term.info(f"[{self._done:>3}/{self._trials}]")
        rss, cpu = self._stats.sample()
        detail = term.dim(
            f"(sim {_fmt_hms(t_sim)} | BO {_fmt_hms(t_bo)})  "
            f"elapsed {_fmt_hms(elapsed)}  eta {_fmt_hms(eta)}  "
            f"({_fmt_resources(rss, cpu)})"
        )
        print(
            f"{head} trial {trial_index:<3} {verdict}  {node:<6} "
            f"{self._obj}={_eng(obj_value)} {feas} best={_eng(best)}  {detail}"
        )


class _ResourceLine:
    """Rich renderable wrapping `ProcStats.sample()`, so RSS/CPU is read on
    every `Live` refresh tick (`refresh_per_second=2`, driven by `Live`'s own
    background thread) rather than only when `_render()` is rebuilt from a
    `trial()`/`survey_done()` call. That distinction matters here: a
    pathological trial can hang inside a single `evaluate()` call for tens of
    minutes, during which no `trial()` call happens at all -- a plain string
    baked into the `Group` at `_render()` time would freeze for that whole
    stretch, showing nothing wrong. A `__rich_console__` object re-renders
    live instead, so the number keeps moving (and keeps climbing, if that's
    what's actually happening) while the trial is still stuck."""

    def __init__(self, stats: ProcStats) -> None:
        self._stats = stats

    def __rich_console__(self, console, options):
        rss, cpu = self._stats.sample()
        yield f"[dim]{_fmt_resources(rss, cpu)}[/]"


class _RichReporter:
    """`rich` progress bar + a live, deque-backed table of recent trials, all
    inside `rich.live.Live` -- mirrors `bopac.gmid.cli._rich_progress`."""

    def __init__(
        self,
        problem: Problem,
        survey_n: int,
        trials: int,
        console: Console | None = None,
        *,
        stats: ProcStats | None = None,
    ) -> None:
        self._obj, _ = objective_metric(problem.objective)
        self._name = problem.name
        self._survey_n = survey_n
        self._trials = trials
        self._total = survey_n + trials
        self._rows: deque[tuple[str, ...]] = deque(maxlen=12)
        self._best: float | None = None
        self._completed = 0
        self._skipped = 0
        self._console: Console | None = console  # tests / previews inject a recording Console
        self._stats = stats if stats is not None else ProcStats()

    def __enter__(self) -> _RichReporter:
        from rich import progress as rp
        from rich.console import Console, Group
        from rich.live import Live

        self._Group = Group
        if self._console is None:
            self._console = Console()
        self._bar = rp.Progress(
            rp.TextColumn(f"[bold]bopac {self._name}·{self._obj}"),
            rp.BarColumn(), rp.MofNCompleteColumn(),
            rp.TimeElapsedColumn(), rp.TimeRemainingColumn(),
            console=self._console,
        )
        self._task = self._bar.add_task("trials", total=self._total)
        self._resource_line = _ResourceLine(self._stats)
        # redirect_std* -> BoTorch/Ax warnings render *above* the live region
        # instead of tearing through it (which, on a slow tmux pane, makes rich
        # re-emit the bar every refresh); a low refresh rate keeps redraws rare.
        self._live = Live(
            self._render(), console=self._console, refresh_per_second=2,
            redirect_stdout=True, redirect_stderr=True,
        )
        self._live.start()
        return self

    def __exit__(self, *exc: object) -> bool:
        self._live.stop()
        return False

    def _render(self):
        from rich.table import Table

        table = Table(expand=False)
        for col in ("trial", "node", self._obj, "feas", "best", "sim", "BO"):
            table.add_column(col)
        for row in self._rows:
            table.add_row(*row)
        best_line = (
            f"best feasible {self._obj} = [bold]{_eng(self._best)}[/]   "
            f"({self._completed}/{self._total} trials done)"  # survey + BO
            + (f"   DC-skipped {self._skipped}/{self._completed}" if self._skipped else "")
        )
        return self._Group(self._bar, table, best_line, self._resource_line)

    def survey_done(
        self, seeded: int, abandoned: int, feasible: int, elapsed: float,
        skipped: int = 0,
    ) -> None:
        ran = seeded + abandoned  # an adaptive survey / seed designs can differ from the plan
        if ran != self._survey_n:
            self._total += ran - self._survey_n
            self._survey_n = ran
            self._bar.update(self._task, total=self._total)
        self._bar.advance(self._task, ran)
        self._completed += seeded
        self._skipped += skipped
        drop = f" -{abandoned} abandoned" if abandoned else ""
        self._rows.append((
            "survey", "Sobol", f"{seeded} ok{drop}", f"{feasible}/{seeded}",
            _eng(self._best), _fmt_hms(elapsed), "—",
        ))
        self._live.update(self._render())

    def trial(
        self, trial_index: int, node: str, obj_value: float | None, abandoned: bool,
        feasible: bool, best: float | None, t_sim: float, t_bo: float,
        elapsed: float, eta: float, skipped: bool = False,
    ) -> None:
        self._bar.advance(self._task)
        self._best = best
        self._skipped += skipped
        if not abandoned:
            self._completed += 1
        if abandoned:
            cell = "[red]abandoned[/]"
        elif skipped:
            cell = "[yellow]DC-skip[/]"
        elif obj_value is None:
            cell = "[yellow]no obj[/]"
        else:
            cell = _eng(obj_value)
        self._rows.append((
            str(trial_index), node, cell,
            "[green]✓[/]" if feasible else "[red]✗[/]",
            _eng(best), _fmt_hms(t_sim), _fmt_hms(t_bo),
        ))
        self._live.update(self._render())


def _default_point(problem: Problem) -> dict[str, float]:
    """Midpoint of each parameter's own box -- geometric mean if log-scaled,
    arithmetic mean otherwise -- as a reasonable stand-in "nominal" point for
    `--eval` on whatever `--set` doesn't override. Not validated to be
    feasible (or even sane) for a given problem -- it's a starting point for
    quick sanity checks, not a design recommendation."""
    point: dict[str, float] = {}
    for p in problem.parameters:
        lo, hi = p.bounds
        point[p.name] = math.sqrt(lo * hi) if p.scaling == "log" else (lo + hi) / 2.0
    # a spec problem imported from Maestro carries Maestro's own values
    point.update(getattr(problem, "nominal_point", None) or {})
    return point


def _parse_set_overrides(pairs: list[str]) -> dict[str, float]:
    """`--set NAME=VALUE` (repeatable) -> {NAME: float(VALUE)}. Raises
    SystemExit with a clear message on a malformed pair rather than a bare
    traceback -- this is a hand-typed CLI arg, typos are the common case."""
    overrides: dict[str, float] = {}
    for item in pairs:
        name, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects NAME=VALUE, got {item!r}")
        try:
            overrides[name.strip()] = float(value)
        except ValueError:
            raise SystemExit(f"--set {item!r}: {value!r} isn't a number") from None
    return overrides


def _parse_fix_overrides(pairs: list[str]) -> dict[str, float]:
    """`--fix NAME=VALUE` (repeatable) -> {NAME: float(VALUE)}. Same shape
    and error style as `_parse_set_overrides`."""
    overrides: dict[str, float] = {}
    for item in pairs:
        name, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--fix expects NAME=VALUE, got {item!r}")
        try:
            overrides[name.strip()] = float(value)
        except ValueError:
            raise SystemExit(f"--fix {item!r}: {value!r} isn't a number") from None
    return overrides


def _apply_fixed_params(problem: Problem, overrides: dict[str, float]) -> Problem:
    """`--fix NAME=VALUE` (repeatable): wrap `problem` in `FixedProblem` so
    those names are dropped from the Ax search space entirely (not just
    pinned within it) -- a real dimensionality cut for a quick/cheap test
    campaign, not just a constrained one. A no-op (returns `problem`
    unchanged) when `overrides` is empty. Raises `SystemExit` on an unknown
    name -- a typo here should fail loudly, not silently leave the full
    range in place. Must run before `CachedProblem` wraps the problem (its
    `.parameters` is copied at construction)."""
    if not overrides:
        return problem
    unknown = sorted(set(overrides) - {p.name for p in problem.parameters})
    if unknown:
        raise SystemExit(f"--fix name(s) not in {problem.name}'s parameters: {unknown}")
    return FixedProblem(problem, overrides)


def _run_eval(
    problem: Problem,
    overrides: dict[str, float],
    *,
    push_maestro: bool = False,
    maestro_port: int = 65085,
    json_path: Path | None = None,
) -> int:
    """`--eval`: one point through `problem.evaluate` (no campaign, no BO,
    no cache-wrapper assumptions beyond whatever `main` already applied),
    printing the resolved parameters and the extracted metrics. For
    spot-checking a specific design (`--set`) or just confirming a problem's
    netlist/backend still runs end-to-end, without launching a full run.

    `push_maestro=True` also sets the *same* netlist-ready sizing (what
    `problem._netlist_params` actually simulated, finger-split -- not the
    raw BO parameters) as design variables in an already-open Maestro
    session, via the same renaming (`Problem.maestro_var_names`) `bopac-
    maestro` uses for a finished campaign's best.yaml -- so the exact point
    just checked here can be inspected/re-run in Virtuoso directly. Pushes
    regardless of whether `evaluate()` itself succeeded -- a failed point is
    often exactly the one worth a closer look in Virtuoso."""
    point = _default_point(problem)
    unknown = sorted(set(overrides) - set(point))
    if unknown:
        print(term.warn(f"  --set name(s) not in this problem's parameters: {unknown}"))
    point.update(overrides)

    print(term.info(f"Evaluating {problem.name} at:"))
    for name in sorted(point):
        print(f"  {name} = {point[name]:g}")

    problem.setup()
    try:
        metrics = problem.evaluate(point)
    finally:
        problem.teardown()
    ok = metrics is not None
    ref: dict[str, float] = {}   # Maestro's values; only filled in when the point is comparable
    if metrics is None:
        print(term.bad(
            "\nNo metrics -- evaluate() returned None "
            "(simulation failed, or required PSF data was missing)."
        ))
    else:
        print(term.info("\nMetrics:"))
        width = max(len(k) for k in metrics)
        ref = getattr(problem, "reference", None) or {}
        nominal = getattr(problem, "nominal_point", None) or {}
        # Maestro's results only describe Maestro's own point: once any parameter was
        # moved (--set, a gm/ID conversion, other bounds) a comparison would mislead
        comparable = bool(ref) and set(nominal) == set(point) and all(
            math.isclose(point[k], v, rel_tol=1e-9, abs_tol=1e-15) for k, v in nominal.items())
        if ref and not comparable:
            print(term.dim("\n(reference values not shown: this is not Maestro's nominal point)"))
            ref = {}
        for name in sorted(metrics):
            value = metrics[name]
            line = f"  {name:<{width}} = {_eng(value):>8}   ({value:g})"
            if name in ref:
                r = ref[name]
                rel = abs(value - r) / abs(r) if r else abs(value - r)
                line += f"   maestro {r:g}  " + (term.ok("match") if rel < 2e-3
                                                 else term.warn(f"differs {rel:.1%}"))
            print(line)

    if json_path is not None:
        ref_used = ref if metrics is not None else {}
        json_path.write_text(json.dumps({
            "problem": problem.name, "ok": ok, "point": point, "metrics": metrics,
            "reference": ref_used,
            "not_measured": list(getattr(problem, "last_nil", []) or []),
            "match": {k: math.isclose(metrics[k], r, rel_tol=2e-3, abs_tol=1e-12)
                      for k, r in ref_used.items() if metrics and k in metrics},
        }, indent=2, allow_nan=False, default=float))

    if push_maestro:
        from bopac import virtuoso  # imported here -- --eval alone needs no bridge
        from bopac.maestro_push import sizing_to_maestro_vars

        # Same lookup `runner.py`'s best.yaml sizing uses: `Problem` itself
        # declares neither `_size_params` nor `_netlist_params` (a subclass
        # picks whichever fits its own backend), so a direct attribute
        # access isn't statically valid -- getattr mirrors that instead of
        # assuming every problem is SpectreProblem-shaped.
        sizer = getattr(problem, "_size_params", None) or getattr(problem, "_netlist_params", None)
        if sizer is None:
            print(term.bad(f"\n{problem.name} exposes no _netlist_params/_size_params sizer."))
            return 1
        sizing = sizer(point)
        variables = sizing_to_maestro_vars(sizing, problem.name)
        try:
            client, _session = virtuoso.connect(maestro_port)
            virtuoso.set_design_variables(client, variables)
        except RuntimeError as exc:
            print(term.bad(f"\nCouldn't push to Maestro: {exc}"))
            return 1
        print(term.ok(
            f"\nSet {len(variables)} design variable(s) in the open Maestro session "
            "(same sizing just evaluated above). Run it from the GUI to compare."
        ))

    return 0 if ok else 1


def _make_reporter(
    problem: Problem, survey_n: int, trials: int, *, plain: bool = False
) -> ProgressReporter:
    """The rich live display only when `rich` is importable, stdout is a real
    terminal, and nothing asked for plain output. The plain line-per-trial
    reporter otherwise (pytest, redirected logs, CI, ``--plain`` /
    ``BOPAC_PLAIN=1`` / ``progress: plain``) -- one line per trial, so tmux and
    terminal scrollback keep the whole history instead of a scrolling table."""
    plain = plain or os.environ.get("BOPAC_PLAIN", "") not in ("", "0", "false")
    if _RICH and sys.stdout.isatty() and not plain:
        return _RichReporter(problem, survey_n, trials)
    return _PlainReporter(problem, survey_n, trials)


def _new_batch(rest: list[str]) -> tuple[list[str], str, str]:
    """`(rest without --batch-id, stamp, batch_id)` for a `--repeat` manager. The stamp names the
    children's log files and, unless the caller passed `--batch-id` (the board's experiments name
    their arms that way), the batch. It carries a random suffix: a second-resolution timestamp
    alone gave two launches started in the same second one batch (the board then merged them)
    and one set of log files."""
    rest, explicit = _strip_flag(rest, "--batch-id")
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"  # noqa: DTZ005
    return rest, stamp, explicit or f"repeat_{stamp}"


def _strip_flag(argv: list[str], name: str) -> tuple[list[str], str | None]:
    """Remove `--name X` / `--name=X` from `argv`, returning (rest, X or
    None). Used by `--repeat` to both drop itself and pull `--seed`'s value
    out of what gets forwarded to each child."""
    out: list[str] = []
    value: str | None = None
    it = iter(argv)
    for tok in it:
        if tok == name:
            value = next(it, None)
        elif tok.startswith(name + "="):
            value = tok.split("=", 1)[1]
        else:
            out.append(tok)
    return out, value


def _tag_child_line(i: int, repeat: int, line: str, host: str | None = None) -> str:
    """Prefix one relayed line with `[i/N]` (or `[i/N host]` when the child
    ran remotely), colored by what it looks like -- a child's own colour
    codes never reach us (its stdout isn't a TTY once piped, so `term`
    disables itself there), so highlighting error/warning lines has to
    happen here instead."""
    label = f"{i}/{repeat}" + (f" {host}" if host else "")
    prefix = f"[{label}]"
    lower = line.lower()
    if "traceback" in lower or "fatal" in lower or "error" in lower:
        prefix = term.bad(prefix)
    elif "warn" in lower:
        prefix = term.warn(prefix)
    else:
        prefix = term.dim(prefix)
    return f"{prefix} {line}"


# -- host distribution (`.env.hosts`, `cload`) -- lives in bopac.launch (shared with
# the board's Launch page); the private names stay importable from here.
_HOSTS_ENV_FILE = launch.HOSTS_ENV_FILE
_HOSTS_ENV_VAR = launch.HOSTS_ENV_VAR
_SSH_OPTS = launch.SSH_OPTS
_read_env_var = launch.read_env_var
_candidate_hosts = launch.candidate_hosts
_cload_loads = launch._cload_loads
_short_host = launch.short_host
_rank_hosts_by_load = launch.rank_hosts_by_load
_remote_command = launch.remote_command


def _on_sigint(signum, frame) -> None:
    """Ctrl-C / `bopac.launch.stop` / `_interrupt_children`: remember the request *and* raise.

    The raise alone can be lost -- when the signal lands while Python runs a ctypes callback
    (`threadpoolctl` scans loaded libraries that way on every BO step) the `KeyboardInterrupt`
    cannot propagate, is printed as "Exception ignored" and dropped, and the run carried on to its
    last trial. The campaign loop also checks the flag at every trial boundary."""
    from bopac.optim import runner

    runner.INTERRUPT.set()
    raise KeyboardInterrupt


def _restore_sigint() -> None:
    """Install the interrupt handler (`_on_sigint`), also when this process started with SIGINT
    ignored. A command backgrounded with ``&`` by a non-interactive shell -- every `--repeat` child
    (`_remote_command`), a ``setsid nohup ... &`` launcher -- inherits SIGINT as SIG_IGN, and Python
    then never installs its KeyboardInterrupt handler, so `_interrupt_children`'s ``kill -INT`` (and
    anyone else's) was silently dropped and the run never finalized as "interrupted". A detached run
    has no terminal to catch a stray Ctrl-C from, so installing the handler is safe. A handler
    someone installed on purpose is left alone."""
    if signal.getsignal(signal.SIGINT) in (signal.SIG_IGN, signal.default_int_handler):
        signal.signal(signal.SIGINT, _on_sigint)    # a handler installed on purpose stays
    # `kill` / the queue's cancel send SIGTERM, whose default action ends the process without
    # running any cleanup: the OCEAN interpreters (each holding an ADE licence) were left behind.
    # Treat it like Ctrl-C: stop the campaign, finalize the run, close the pool. (SIGHUP is left
    # alone: `nohup` sets it to ignore on purpose.)
    if signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
        signal.signal(signal.SIGTERM, _on_sigint)


@dataclasses.dataclass
class _Child:
    """One `--repeat` child: the subprocess (local or `ssh`-wrapped), its log
    file, and everything `_pump_child` picks up from its relayed output
    (`run_dir` -- see `run_campaign`'s marker print; `remote_pid` -- see
    `_remote_command` -- `None` for a local child, which needs no separate
    PID to signal)."""

    proc: subprocess.Popen
    log: TextIO
    log_path: Path
    thread: threading.Thread
    host: str | None
    run_dir: Path | None = None
    remote_pid: int | None = None


_RUN_DIR_RE = re.compile(r"^run_dir: (?P<path>.+)$")
_REMOTE_PID_RE = re.compile(r"^REMOTE_PID:(?P<pid>\d+)$")


def _pump_child(child: _Child, i: int, repeat: int, lock: threading.Lock) -> None:
    """Relay one child's merged stdout/stderr live to the parent's terminal
    (tagged/colored via `_tag_child_line`) while also writing the untagged
    line to its own log file -- same text, two destinations, so `--repeat`
    keeps producing one persistent log per child but the terminal no longer
    goes silent until that child exits. Also watches for the two marker
    lines `run_dir: <path>` (`run_campaign`) and `REMOTE_PID:<pid>`
    (`_remote_command`), stashing them on `child` for `_interrupt_children`
    to use later -- scraping stdout is the only channel available here,
    since the run name/remote PID are only decided inside the child.
    `child.proc.stdout` is `None` for a Popen stand-in that doesn't actually
    pipe anything (e.g. a test double); that's a no-op relay, not an error.
    """
    stream = getattr(child.proc, "stdout", None)
    if stream is None:
        return
    for line in iter(stream.readline, ""):
        stripped = line.rstrip("\n")
        m = _RUN_DIR_RE.match(stripped)
        if m:
            child.run_dir = Path(m.group("path"))
        m = _REMOTE_PID_RE.match(stripped)
        if m:
            child.remote_pid = int(m.group("pid"))
        with lock:
            child.log.write(line)
            child.log.flush()
            sys.stdout.write(_tag_child_line(i, repeat, line, child.host))
            sys.stdout.flush()
    stream.close()


def _confirm(question: str) -> bool:
    """Same no-TTY-defaults-to-False behavior as `optim.runner._ask_yes_no`
    (kept as a small local copy rather than reaching into that module's
    private helper) -- used once, by `_interrupt_children`, after every
    child has actually stopped."""
    if not sys.stdin.isatty():
        return False
    try:
        answer = input(term.warn(f"{question} [y/N] ")).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return bool(answer) and answer[0] == "y"


def _interrupt_children(children: list[_Child]) -> None:
    """Ctrl-C during `--repeat`: signal every still-running child, wait for
    it to actually stop, then ask *once* whether to delete the partial run
    data -- not N children each independently prompting on a stdin they all
    inherit and would race for (every child's stdin is `/dev/null`, set at
    launch, specifically so `run_campaign`'s own "discard this run?" prompt
    always resolves to its no-TTY default -- keep -- on its own).

    Local children get a direct `SIGINT` (they're launched with
    `start_new_session=True`, isolated from the parent's own process group,
    so this is the *only* way they hear about the interrupt) so
    `run_campaign`'s own `KeyboardInterrupt` handler stops the BO loop and
    finalizes the run in place. Remote children get `ssh host kill -INT
    <remote_pid>` against the PID `_pump_child` captured -- see
    `_remote_command`'s docstring for why that, not the local `ssh` client
    exiting, is what actually reaches the remote process.
    """
    print(term.warn(f"\nInterrupted -- signaling {len(children)} child(ren) to stop..."))
    for child in children:
        if child.proc.poll() is not None:
            continue
        if child.host is None:
            child.proc.send_signal(signal.SIGINT)
        elif child.remote_pid is not None:
            subprocess.run(
                ["ssh", *_SSH_OPTS, child.host, "kill", "-INT", str(child.remote_pid)],
                check=False, timeout=15,
            )
        # else: a remote child killed before it ever printed REMOTE_PID --
        # nothing to signal remotely; its own ssh client dying below is all
        # that's left to do for it.

    for child in children:
        child.thread.join(timeout=60)
        try:
            child.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            print(term.warn(f"  {child.log_path} didn't stop in time -- killing"))
            child.proc.kill()
            child.proc.wait(timeout=10)
        child.log.close()

    if _confirm(f"\nDelete partial run data for {len(children)} interrupted campaign(s)?"):
        deleted = 0
        for child in children:
            if child.run_dir is not None:
                shutil.rmtree(child.run_dir, ignore_errors=True)
                deleted += 1
            child.log_path.unlink(missing_ok=True)
        print(term.dim(f"Deleted {deleted} run dir(s) (+ logs)."))
    else:
        print(term.dim("Kept partial run data."))


def _run_repeated(argv: list[str], repeat: int, threads: int | None) -> int:
    """`--repeat N`: launch N independent `bopac-run` subprocesses for the
    same config instead of one campaign in this process -- e.g. for a set of
    ablation seeds you want run concurrently rather than one after another.

    Each child is a plain `python -u -m bopac.cli` re-invocation of this same
    command line (minus `--repeat`), so it goes through the exact same
    config-loading / problem-building path as a normal single run -- no
    separate parallel-mode code path to keep in sync. `-u` (unbuffered)
    matters here: a child's stdout is a pipe, not a TTY, so Python would
    otherwise fully buffer it and the parent wouldn't see a line until the
    child's internal buffer filled or it exited -- defeating live streaming.
    `--threads` is split N ways (floor 1) so N children together don't
    oversubscribe a shared host any more than one at threads=8 would have;
    pass `--threads` yourself to override the baseline that gets divided. An
    explicit `--seed` is offset per child (`seed`, `seed+1`, ...) so
    `--repeat` with a fixed seed still gives N distinct, reproducible Sobol
    draws instead of N identical ones -- omit `--seed` and each child's
    default (unseeded) randomness already differs on its own.

    **Host distribution**: if `.env.hosts` sets `BOPAC_REPEAT_HOSTS` (see
    `.env.hosts.example`), each child is `ssh`-launched (`_remote_command`)
    onto one of those hosts instead of running as a local subprocess --
    round-robin over the list ranked least- to most-loaded by `cload`
    (`_rank_hosts_by_load`), so if N > (number of hosts) the least-loaded
    ones pick up the extra child(ren) first. No `.env.hosts` (the default,
    and the only thing a fresh checkout has -- `.env.hosts` itself is
    gitignored): every child runs locally, unchanged from before this
    feature existed.

    Run-directory collisions (two children reaching `open_run` in the same
    second, launched close enough together that import/setup time overlaps)
    are handled by `journal._claim_run_dir`'s retry -- not by anything here.
    Each child's own log still goes to `runs/` (children run with `--plain`
    regardless of the parent's TTY: a live `rich` table per child would just
    interleave into noise across N processes) -- but a background thread per
    child (`_pump_child`) also relays every line to the parent's own stdout,
    tagged `[i/N]` (or `[i/N host]`) and colored by content, so progress
    *and* errors/warnings from all N children are visible here, not just in
    the log files. A Ctrl-C here doesn't just kill children -- see
    `_interrupt_children`.

    Every child also gets `--cpu-slot <k>` (0-based child index, likewise
    hidden): `model: saas` children pin their threads to the k-th
    `per_child`-core slice of the host (`runner._core_slice`), so N children
    sharing one host no longer all pile onto the same first cores.

    Every child also gets `--batch-id repeat_<stamp>` (the same stamp used
    for its log file), an internal flag `run_campaign` forwards into
    `status.json`/`manifest.json` for nothing but the board's home page
    (`bopac.board.pages.home`) to group these N runs together -- not
    documented in `--help` (see `main`'s `argparse.SUPPRESS`), since there's
    no reason to pass it by hand.
    """
    rest, _ = _strip_flag(argv, "--repeat")
    rest, seed_str = _strip_flag(rest, "--seed")
    rest, threads_str = _strip_flag(rest, "--threads")
    base_threads = threads if threads is not None else (int(threads_str) if threads_str else 8)
    per_child = max(1, base_threads // repeat)
    seed0 = int(seed_str) if seed_str is not None else None

    hosts = _candidate_hosts()
    ranked = _rank_hosts_by_load(hosts) if hosts else []
    if ranked:
        print(term.info(
            f"Distributing across {len(ranked)} host(s) from {_HOSTS_ENV_FILE}: "
            f"{', '.join(ranked)}"
        ))

    log_dir = Path("runs")
    log_dir.mkdir(parents=True, exist_ok=True)
    rest, stamp, batch_id = _new_batch(rest)
    cwd = Path.cwd()

    lock = threading.Lock()
    children: list[_Child] = []
    for i in range(1, repeat + 1):
        host = ranked[(i - 1) % len(ranked)] if ranked else None
        cmd_args = [
            *rest, "--threads", str(per_child), "--plain", "--batch-id", batch_id,
            "--cpu-slot", str(i - 1),
        ]
        if seed0 is not None:
            cmd_args += ["--seed", str(seed0 + i - 1)]
        popen_cmd = (
            _remote_command(host, cwd, sys.executable, cmd_args)
            if host is not None
            else [sys.executable, "-u", "-m", "bopac.cli", *cmd_args]
        )
        log_path = log_dir / f"repeat_{stamp}_{i}.log"
        where = f" on {host}" if host else ""
        print(term.info(f"[{i}/{repeat}] launching (threads={per_child}){where} -> {log_path}"))
        log = log_path.open("w")
        proc = subprocess.Popen(
            popen_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, text=True, bufsize=1, start_new_session=True,
        )
        child = _Child(proc=proc, log=log, log_path=log_path, thread=None, host=host)  # type: ignore[arg-type]
        thread = threading.Thread(target=_pump_child, args=(child, i, repeat, lock), daemon=True)
        child.thread = thread
        thread.start()
        children.append(child)

    ok = 0
    try:
        for i, child in enumerate(children, start=1):
            child.thread.join()
            code = child.proc.wait()
            child.log.close()
            verdict = term.ok("done") if code == 0 else term.bad(f"FAILED (exit {code})")
            print(f"[{i}/{repeat}] {verdict} -- {child.log_path}")
            ok += code == 0
    except KeyboardInterrupt:
        _interrupt_children(children)
        raise
    print(term.info(f"\n{ok}/{repeat} campaigns completed successfully."))
    return 0 if ok == repeat else 1


def main() -> int:
    """`bopac-run` entry point: load the campaign YAML, let `--trials` /
    `--survey` / `--threads` / `--no-cache` / `--plain` override its
    matching config keys, build the named `Problem` (wrapped in
    `CachedProblem` unless caching is off), and hand it to `run_campaign`
    with a progress reporter picked for the current terminal.

    `--repeat N` (N > 1) short-circuits all of that and delegates to
    `_run_repeated` instead -- N parallel single-campaign subprocesses,
    not one campaign in this process.

    `--eval` short-circuits it a different way: builds the same `Problem`
    from the same config, but runs exactly one point through `evaluate()`
    (see `_run_eval`) and prints the metrics instead of launching a
    campaign -- `--set NAME=VALUE` (repeatable) overrides specific
    parameters, everything else defaults to its own box's midpoint."""
    _restore_sigint()
    parser = argparse.ArgumentParser(prog="bopac-run")
    parser.add_argument("--config", type=Path, required=True, help="experiment YAML")
    parser.add_argument("--out", type=Path, default=Path("results"), help="results directory")
    parser.add_argument("--trials", type=int, default=None, help="override trials from config")
    parser.add_argument(
        "--survey",
        type=str,
        default=None,
        metavar="N|Nd",
        help="before the BO loop, simulate N Sobol points in parallel and seed "
        "the campaign with them; `2d` = 2 x the number of parameters "
        "(overrides `survey:` in the config)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="campaign seed: the --survey Sobol sample, the dropout/TuRBO generators and every "
        "BO round's ask (same config + seed + code + thread count -> same trials); omitted = "
        "unseeded",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        metavar="N",
        help="cap BoTorch's intra-op thread pool (overrides `threads:` in the "
        "config); lower is usually faster on a shared/loaded machine",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        metavar="N",
        help="ask Ax for N candidate points per BO round instead of one "
        "(overrides `batch_size:` in the config); evaluated concurrently via "
        "the problem's evaluate_batch (e.g. spectre_workers for a SpectreProblem)",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="disable the on-disk simulation cache"
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="one line per trial instead of the live rich table -- keeps the full "
        "run history in terminal / tmux scrollback (also: BOPAC_PLAIN=1, or "
        "progress: plain in the config)",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="on-disk simulation cache dir"
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        metavar="N",
        help="launch N independent campaigns of this config as parallel subprocesses "
        "(e.g. extra seeds for an ablation) instead of one in this process; splits "
        "--threads N ways, offsets an explicit --seed per child, each child's log "
        "goes to runs/. See _run_repeated's docstring for the full behavior.",
    )
    parser.add_argument("--batch-id", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--cpu-slot", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument(
        "--eval",
        action="store_true",
        help="run one point through the problem's evaluate() and print the "
        "resolved parameters + extracted metrics, instead of a full campaign -- "
        "for a quick sanity check of a problem's netlist/backend, or spot-checking "
        "a specific design with --set. Unset parameters default to the midpoint "
        "of their own box (geometric mean if log-scaled).",
    )
    parser.add_argument(
        "--json", type=Path, default=None, metavar="PATH",
        help="with --eval, also write the point, metrics and (if comparable) Maestro "
        "reference values as JSON -- for the board's New tab",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="with --eval, override one parameter (repeatable, e.g. "
        "--set gmid_pass=12 --set l_pass=0.1)",
    )
    parser.add_argument(
        "--fix",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="pin one parameter to a constant value and drop it from the BO "
        "search space entirely (repeatable, e.g. --fix l_tank_pH=200 --fix "
        "c_gg_fF=250) -- for a quick/cheap test campaign over a subset of "
        "the full space, without editing the problem's parameters list",
    )
    parser.add_argument(
        "--push-maestro",
        action="store_true",
        help="with --eval, also set the same (finger-split, netlist-ready) sizing "
        "as design variables in an already-open Maestro session (open the testbench "
        "in ADE Assembler first) -- so the exact point just evaluated here can be "
        "inspected/re-run in Virtuoso. Pushed regardless of whether the bopac "
        "simulation itself succeeded.",
    )
    parser.add_argument(
        "--maestro-port", type=int, default=65085, help="with --push-maestro: virtuoso_bridge port"
    )
    args = parser.parse_args()

    if args.push_maestro and not args.eval:
        parser.error("--push-maestro only makes sense with --eval")
    if args.json is not None and not args.eval:
        parser.error("--json only makes sense with --eval")

    if args.repeat > 1:
        return _run_repeated(sys.argv[1:], args.repeat, args.threads)

    cfg = load_config(args.config)
    # hashed before the pops below: the manifest records what the file resolved to
    config_provenance = {
        "path": str(args.config.resolve()), "sha256": config_digest(cfg), "argv": sys.argv[1:],
    }
    problem_name = cfg.pop("problem")
    cfg_trials = cfg.pop("trials")
    trials = args.trials if args.trials is not None else cfg_trials
    cfg_survey = cfg.pop("survey", 0)
    # `survey: 2d` (a multiple of the BO dimension) is resolved below, once the
    # problem and any --fix are known; an int / --survey N passes straight through
    survey_spec = args.survey if args.survey is not None else cfg_survey
    # adaptive survey / expert seed designs (see run_campaign)
    survey_target_feasible = cfg.pop("survey_target_feasible", None)
    survey_max = cfg.pop("survey_max", None)
    survey_step = cfg.pop("survey_step", 16)
    cfg_seed_points = cfg.pop("seed_points", None)
    # DC operating-point pre-screen (bopac.problems.prescreen): false | abandon | partial
    prescreen = cfg.pop("prescreen", False)
    cfg_threads = cfg.pop("threads", None)
    threads = args.threads if args.threads is not None else cfg_threads
    cfg_batch_size = cfg.pop("batch_size", 1)
    batch_size = args.batch_size if args.batch_size is not None else cfg_batch_size
    bo = BoConfig.from_dict(cfg.pop("bo", None))
    viz = VizConfig.from_dict(cfg.pop("viz", None))
    # `dashboard: true` / BOPAC_DASHBOARD=1 opts into the (large, slow)
    # end-of-run Ax HTML report -- see `run_campaign`'s own docstring.
    dashboard = bool(cfg.pop("dashboard", False)) or os.environ.get("BOPAC_DASHBOARD") == "1"
    plain = args.plain or str(cfg.pop("progress", "")).lower() == "plain"
    # optional overrides of the problem class's objective / constraints -- e.g.
    #   objective: "gbw, -1 * power"     (comma-separated -> Pareto / MOO run)
    #   outcome_constraints: [pm >= 60]
    cfg_objective = cfg.pop("objective", None)
    cfg_constraints = cfg.pop("outcome_constraints", None)
    use_cache = cfg.pop("cache", True) and not args.no_cache and not args.eval
    if use_cache:
        print(f"Using on-disk simulation cache at {args.cache_dir}")

    problem_cls = PROBLEMS.get(problem_name)
    if problem_cls is None:
        print(f"ERROR: unknown problem {problem_name!r}. Available: {sorted(PROBLEMS)}")
        return 1

    problem = problem_cls(**cfg)
    if cfg_objective is not None:
        problem.objective = cfg_objective
    if cfg_constraints is not None:
        problem.outcome_constraints = list(cfg_constraints)
    if prescreen and not args.eval:
        from bopac.problems.prescreen import PrescreenedProblem

        on_skip = "abandon" if prescreen is True else str(prescreen)
        if on_skip == "partial" and bo.strategy != "dropout":
            print("ERROR: prescreen: partial hands the model trials with only their DC "
                  "metrics; it needs bo.strategy: dropout (our missing-data-aware node). "
                  "Use prescreen: abandon with any other strategy.")
            return 1
        problem = PrescreenedProblem(problem, on_skip=on_skip)
        print(f"DC pre-screen on ({on_skip}): skipping the full simulation of points "
              "whose DC operating point already violates a constraint")

    fixed = _parse_fix_overrides(args.fix)
    problem = _apply_fixed_params(problem, fixed)
    survey_n = resolve_survey(survey_spec, len(problem.parameters))
    seed_points = load_seed_points(cfg_seed_points, problem.parameters, ignore=set(fixed))

    if args.eval:
        # Always a fresh simulation -- no CachedProblem wrapper -- a
        # one-off manual check shouldn't silently hand back a stale cached
        # result from before whatever the netlist/backend change being
        # checked here was made.
        return _run_eval(
            problem, _parse_set_overrides(args.set),
            push_maestro=args.push_maestro, maestro_port=args.maestro_port,
            json_path=args.json,
        )

    if use_cache:
        problem = CachedProblem(problem, cache_dir=args.cache_dir)

    run_campaign(
        problem,
        trials=trials,
        out_dir=args.out,
        survey_n=survey_n,
        survey_target_feasible=survey_target_feasible,
        survey_max=survey_max,
        survey_step=survey_step,
        seed_points=seed_points,
        seed=args.seed,
        threads=threads,
        bo=bo,
        viz=viz,
        progress=_make_reporter(problem, survey_n, trials, plain=plain),
        batch_id=args.batch_id,
        batch_size=batch_size,
        cpu_slot=args.cpu_slot,
        dashboard=dashboard,
        provenance={"config": config_provenance},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

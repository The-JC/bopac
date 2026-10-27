"""OCEAN as a measurement evaluator: run Maestro-style output expressions on
the raw results of a standalone Spectre run.

An `OceanWorker` is one long-lived headless `ocean -nograph` process fed over
stdin. Each `evaluate(raw_dir, measurements)` call opens a raw directory and
evaluates the named expressions, so the ~5 s process start is paid once per
worker, not per trial (a warm evaluation of an 80 MB pss/pnoise result is
1-3 s). One worker holds an ADE Assembler licence for as long as it lives.

Safety properties the protocol is built around (a reused interpreter
otherwise silently reports the *previous* trial's numbers):

  * every measurement variable is reset to `nil` before each evaluation,
  * every assignment runs inside `errset`, so a failing expression leaves
    `nil`, not an exception and not a stale value,
  * `openResults` is checked -- if it fails nothing is evaluated,
  * a sentinel line closes each evaluation; a read timeout kills and
    restarts the process rather than hanging the campaign.

Maestro expressions refer to nets by schematic path (`"/g1"`) and to
terminal currents as `"/V2/MINUS"`; the raw written by a standalone Spectre
run has plain `g1` / `V2:p`. `normalize_expr` translates the common forms
(and reports what it could not, so an import never silently produces a
measurement that is `nil` at every point).
"""

from __future__ import annotations

import atexit
import getpass
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from bopac.scratch import scratch_root

#: Where `ocean` lives on the ETH pool when it isn't on PATH (`cds_ic-*` is
#: the SEPP wrapper that sets the Cadence environment).
DEFAULT_OCEAN_CMD = "/usr/sepp/bin/cds_ic-23.10.030 ocean"

_IDENT = re.compile(r"^[A-Za-z_]\w*$")
_RESULT = re.compile(r"@@R (\S+) (.*)$")


class OceanError(RuntimeError):
    """The OCEAN process itself misbehaved (died, timed out, no licence)."""


# -- expression normalisation ---------------------------------------------


@dataclass
class Normalized:
    expr: str
    #: constructs we could not translate; the measurement will likely be nil
    problems: list[str] = field(default_factory=list)


# a current accessor applied to one quoted schematic path: i/I-prefixed
# (itime, ih, IDC, IT, IF, ...) with an optional leading 'analysis symbol
_CURRENT_CALL = re.compile(
    r"""(?P<fn>\b[iI][A-Za-z]*\()
        (?P<pre>\s*(?:'\w+\s+)?)
        "/(?P<path>[^"]+)"
        (?P<post>[^()]*\))""",
    re.VERBOSE,
)
_NET = re.compile(r'"/([^"]+)"')
_OP_CALL = re.compile(r'\bOP\(\s*"/?([^"]+)"\s+"(\w+)"\s*\)')
#: Maestro's OP() field -> what the raw's `dcOpInfo` calls it
_OP_FIELDS = {"vdsat": "vdssat"}


def _op(m: re.Match[str]) -> str:
    """`OP("/I0/N0" "gmoverid")` -> `abs(OP("I0.N0" "gm") / OP("I0.N0" "id"))`; other
    fields keep their name (`vdsat` -> `vdssat`); the instance path becomes dotted."""
    inst, field = m[1].replace("/", "."), m[2]
    if field == "gmoverid":
        return f'abs(OP("{inst}" "gm") / OP("{inst}" "id"))'
    return f'OP("{inst}" "{_OP_FIELDS.get(field, field)}")'
_TWO_TERMINAL = {"PLUS": "", "MINUS": "-1 * "}
_MOS_TERMINALS = {"D", "G", "S", "B"}

_SUBCKT_DEF = re.compile(r"^\s*(?:inline\s+)?subckt\s+(\S+)\s*(.*)$", re.IGNORECASE)
_INSTANCE = re.compile(r"^\s*([A-Za-z_][\w.]*)\s*\([^)]*\)\s*([A-Za-z_]\w*)")


class Hierarchy:
    """What `normalize_expr` needs to know of a Spectre netlist to name a sub-circuit *pin*
    current: which sub-circuit each instance is, and that sub-circuit's port order. (Spectre
    saves the current into pin N of instance `I0` as `I0:N` -- by position, not by pin name.)"""

    def __init__(self, netlist_text: str) -> None:
        self.ports: dict[str, list[str]] = {}
        self._bodies: dict[str, list[str]] = {"": []}     # "" = the top level
        current = ""
        for line in netlist_text.replace("\\\n", " ").splitlines():
            m = _SUBCKT_DEF.match(line)
            if m:
                current = m[1]
                self.ports[current] = m[2].replace("(", " ").replace(")", " ").split()
                self._bodies[current] = []
            elif re.match(r"^\s*ends\b", line, re.IGNORECASE):
                current = ""
            else:
                self._bodies[current].append(line)

    def master_ports(self, instance_path: list[str]) -> list[str] | None:
        """The port list of the sub-circuit the (possibly nested) instance is, else None."""
        context, master = "", ""
        for name in instance_path:
            for line in self._bodies.get(context, []):
                m = _INSTANCE.match(line)
                if m and m[1] == name:
                    master = m[2]
                    break
            else:
                return None
            if master not in self.ports:
                return None
            context = master
        return self.ports.get(master) if instance_path else None

    def pin_signal(self, path: str) -> str | None:
        """`I0/VDD` -> `I0:4` when `I0` is a sub-circuit instance and `VDD` its 4th port."""
        inst, _, pin = path.rpartition("/")
        ports = self.master_ports(inst.split("/")) if inst else None
        if not ports:
            return None
        lowered = [p.lower() for p in ports]
        if pin.lower() not in lowered:
            return None
        return f"{inst.replace('/', '.')}:{lowered.index(pin.lower()) + 1}"


def normalize_expr(expr: str, netlist: str | Hierarchy | None = None) -> Normalized:
    """Maestro schematic-path names -> names present in a standalone raw.

    * `"/g1"` -> `"g1"`;  `"/I0/net5"` -> `"I0.net5"` (any quoted path that
      starts with `/`, incl. `getData("/phaseMargin" ...)`)
    * two-terminal current `itime('pss "/V2/MINUS")` ->
      `(-1 * itime('pss "V2:p"))`; `PLUS` -> `"V2:p"` (the netlist saves the
      `:p` current of a two-terminal element; I(minus) = -I(plus))
    * a pin of a sub-circuit instance (`IDC("/I0/VDD")` with `I0 (...) ota` and `VDD` a port of
      `ota`) -> `"I0:4"`, the 4th port: Spectre saves a pin's current by position. Needs the
      netlist (`netlist=`); without it, or for any other instance path with no terminal, the
      guess is `"I0.VDD:p"` (right for two-terminal elements) -- the nominal-point check at
      import/test time is what catches a wrong one.
    * `OP("/I0/N0" "gmoverid")` -> `abs(OP("I0.N0" "gm") / OP("I0.N0" "id"))` (the raw
      has no `gmoverid`; `vdsat` is called `vdssat`) -- needs the netlist to write
      operating-point info (`dcOpInfo info what=oppoint where=rawfile`).
    Reported in `problems` (left untranslated): MOS terminal currents
    (`"/I0/XMN1/D"`, need an explicit `save`) and `OP("/I0/N0" ...)`.
    """
    out = " ".join(expr.split())  # one line: the OCEAN reader takes one form per line
    problems: list[str] = []
    hier = netlist if isinstance(netlist, Hierarchy) else (Hierarchy(netlist) if netlist else None)

    def _current(m: re.Match[str]) -> str:
        path = m["path"]
        inst, _, term = path.rpartition("/")
        pin = hier.pin_signal(path) if hier is not None and inst else None
        if pin is not None and term.upper() not in _TWO_TERMINAL:
            return f'{m["fn"]}{m["pre"]}"{pin}"{m["post"]}'
        if inst and term.upper() in _TWO_TERMINAL:
            sign = _TWO_TERMINAL[term.upper()]
            call = f'{m["fn"]}{m["pre"]}"{inst.replace("/", ".")}:p"{m["post"]}'
            return f"({sign}{call})" if sign else call
        if term.upper() in _MOS_TERMINALS and inst:
            problems.append(f'device terminal current "/{path}" (needs an explicit save)')
            return m[0]
        if "/" in path:
            # an instance path with no terminal: the element's own (p) current
            call = f'{m["fn"]}{m["pre"]}"{path.replace("/", ".")}:p"{m["post"]}'
            return call
        return m[0]  # a single name: handled as a net below

    out = _CURRENT_CALL.sub(_current, out)
    out = _OP_CALL.sub(_op, out)

    def _net(m: re.Match[str]) -> str:
        return '"' + m[1].replace("/", ".") + '"'

    # leave paths we already flagged alone
    flagged = [pr.split('"')[1] for pr in problems if '"' in pr]
    out = _NET.sub(lambda m: m[0] if m[0].strip('"') in flagged else _net(m), out)
    return Normalized(out, problems)


# -- expression / name sanity -----------------------------------------------

#: not assignable / would end the session (function names are fine: SKILL keeps
#: variable and function bindings apart -- `abs = 5` leaves `abs(-3)` working)
RESERVED_NAMES = frozenset({"t", "nil", "exit", "quit"})  # SKILL constants / interpreter exit


def check_expression(expr: str) -> str | None:
    """A reason this expression would wedge the OCEAN reader, else `None`.
    An unclosed `(` or `"` makes the interpreter wait for more input -- the
    sentinel is never read and the evaluation sits out its whole timeout --
    and a `;` outside a string comments out the closing parentheses."""
    if not expr.strip():
        return "empty expression"
    depth = 0
    in_str = False
    i = 0
    while i < len(expr):
        c = expr[i]
        if in_str:
            if c == "\\":
                i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth < 0:
                return "unbalanced ')'"
        elif c == ";":
            return "';' starts a comment and would swallow the closing parentheses"
        i += 1
    if in_str:
        return "unterminated string"
    if depth:
        return f"{depth} unclosed '('"
    return None


def check_name(name: str) -> str | None:
    """A reason `name` cannot be a measurement variable, else `None`."""
    if not _IDENT.match(name):
        return "not a valid identifier (letters, digits, _; not starting with a digit)"
    if name in RESERVED_NAMES or name.startswith("_bo_"):
        return "reserved name"
    return None


# -- measurement ordering ---------------------------------------------------


def order_measurements(exprs: Mapping[str, str]) -> list[str]:
    """Names ordered so every expression comes after the measurements it
    references (`FoM` uses `PN`, `power_w`, ...). Raises on a cycle."""
    names = [n for n in exprs if _IDENT.match(n)]
    deps = {
        n: {m for m in names
            if m != n and re.search(rf"(?<![\w.]){re.escape(m)}(?![\w])", exprs[n])}
        for n in names
    }
    ordered: list[str] = []
    state: dict[str, int] = {}

    def visit(n: str) -> None:
        if state.get(n) == 2:
            return
        if state.get(n) == 1:
            raise ValueError(f"circular measurement dependency involving {n!r}")
        state[n] = 1
        for d in sorted(deps[n]):
            visit(d)
        state[n] = 2
        ordered.append(n)

    for n in names:
        visit(n)
    return ordered


# -- the worker --------------------------------------------------------------


def resolve_ocean_cmd(cmd: str | None = None) -> list[str]:
    """argv for the ocean launcher: explicit `cmd`, `$BOPAC_OCEAN`, `ocean` on
    PATH, else the ETH SEPP default."""
    chosen = cmd or os.environ.get("BOPAC_OCEAN") or shutil.which("ocean") or DEFAULT_OCEAN_CMD
    return shlex.split(chosen)


_WATCHDOG = (
    # keep our stdin for ocean (an async command otherwise reads /dev/null), then watch the
    # parent: when it is gone -- killed, crashed, SIGKILLed: no handler runs for those -- take
    # the whole session (ocean and its wrappers) down so no interpreter keeps a licence
    # (`kill -9 0` = this shell's process group, i.e. the whole session: the worker starts it
    # with start_new_session. Killing by `-- -$$` left the interpreter alive under CI's /bin/sh.)
    'exec 3<&0; "$@" <&3 3<&- & C=$!; '
    '( while kill -0 {parent} 2>/dev/null; do sleep {poll}; done; kill -9 0 ) '
    '>/dev/null 2>&1 & M=$!; wait $C; R=$?; kill $M 2>/dev/null; exit $R'
)


def _with_parent_watchdog(argv: list[str]) -> list[str]:
    """`argv` run under a shell that kills it when this process dies (`BOPAC_OCEAN_WATCH`
    seconds between checks, default 5; 0 turns the watchdog off)."""
    poll = os.environ.get("BOPAC_OCEAN_WATCH", "5")
    try:
        if float(poll) <= 0:
            return argv
    except ValueError:
        return argv
    script = _WATCHDOG.format(parent=os.getpid(), poll=poll)
    return ["sh", "-c", script, "ocean", *argv]


class OceanWorker:
    """One persistent `ocean -nograph` interpreter. Not thread-safe -- use
    `OceanPool` to share workers between threads."""

    def __init__(
        self,
        *,
        cmd: str | None = None,
        log_dir: Path | None = None,
        start_timeout: float = 90.0,
        eval_timeout: float = 180.0,
        open_retries: int = 3,
        open_backoff: float = 5.0,
    ) -> None:
        self._argv = resolve_ocean_cmd(cmd)
        self._log_dir = Path(log_dir) if log_dir else None
        self._start_timeout = start_timeout
        self._eval_timeout = eval_timeout
        self._open_retries = open_retries
        self._open_backoff = open_backoff
        self.open_retried = 0   # evaluations repeated after the results could not be opened
        self.last_opened = True
        self._proc: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self.evaluations = 0
        #: measurement names of the last evaluation that produced a waveform
        #: (or other non-number) rather than failing -- fine as intermediates
        #: like `PN`, but not usable as an optimisation metric.
        self.last_nonscalar: set[str] = set()

    # lifecycle ---------------------------------------------------------

    def _spawn(self) -> None:
        tag = uuid.uuid4().hex[:8]
        log_dir = self._log_dir or scratch_root()
        log_dir.mkdir(parents=True, exist_ok=True)
        argv = _with_parent_watchdog(
            [*self._argv, "-nograph", "-log", str(log_dir / f"ocean_{tag}.log")])
        self._proc = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, start_new_session=True, cwd=log_dir,
        )
        self._lines = queue.Queue()
        threading.Thread(target=self._pump, args=(self._proc, self._lines), daemon=True).start()
        self._send('printf("@@READY\\n")\ndrain(poport)\n')
        self._read_until("@@READY", self._start_timeout)

    @staticmethod
    def _pump(proc: subprocess.Popen[str], q: queue.Queue[str | None]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            q.put(line.rstrip("\n"))
        q.put(None)

    def _ensure(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._spawn()

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.poll() is not None:
            return
        try:
            assert proc.stdin is not None
            proc.stdin.write("exit()\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self._kill(proc)

    @staticmethod
    def _kill(proc: subprocess.Popen[str]) -> None:
        try:
            os.killpg(proc.pid, 9)
        except (OSError, ProcessLookupError):
            proc.kill()
        proc.wait()

    # protocol ----------------------------------------------------------

    def _send(self, text: str) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        try:
            self._proc.stdin.write(text)
            self._proc.stdin.flush()
        except OSError as exc:
            raise OceanError(f"ocean process is gone: {exc}") from exc

    def _read_until(self, sentinel: str, timeout: float) -> list[str]:
        deadline = time.monotonic() + timeout
        seen: list[str] = []
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise OceanError(f"timed out after {timeout:.0f}s waiting for {sentinel!r}")
            try:
                line = self._lines.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                tail = "\n".join(seen[-8:])
                raise OceanError(f"ocean exited unexpectedly (no licence?). Last output:\n{tail}")
            seen.append(line)
            if sentinel in line:
                return seen

    def evaluate(
        self, raw_dir: str | Path, measurements: Mapping[str, str],
        order: Iterable[str] | None = None,
    ) -> dict[str, float | None]:
        """Open `raw_dir`, evaluate each `name -> expression`. A measurement
        that errors, is non-scalar, or is non-finite comes back `None`.
        If the results directory exists but cannot be opened (typically a licence or
        resource shortage while many campaigns share the hosts: `openResults` then
        returns nil without raising), the interpreter is restarted and the evaluation
        repeated up to `open_retries` times with a growing pause; only then is every value
        `None`. A directory that does not exist is not retried."""
        values = self._evaluate_once(raw_dir, measurements, order)
        attempt = 0
        while not self.last_opened and attempt < self._open_retries and Path(raw_dir).is_dir():
            attempt += 1
            self.open_retried += 1
            print(f"  ocean: could not open {raw_dir}; restarting the interpreter "
                  f"(retry {attempt}/{self._open_retries})", file=sys.stderr, flush=True)
            self.close_hard()
            time.sleep(self._open_backoff * attempt)
            values = self._evaluate_once(raw_dir, measurements, order)
        return values

    def _evaluate_once(
        self, raw_dir: str | Path, measurements: Mapping[str, str],
        order: Iterable[str] | None = None,
    ) -> dict[str, float | None]:
        self._ensure()
        names = list(order) if order is not None else order_measurements(measurements)
        token = uuid.uuid4().hex[:10]
        lines = [f'{n} = nil' for n in names]
        lines += [f'_bo_open = errset(openResults("{raw_dir}") nil)',
                  'printf("@@OPEN %L\\n" _bo_open)', "when(_bo_open"]
        lines += [f"  errset({n} = {measurements[n]} nil)" for n in names]
        lines.append(")")
        lines += [
            f'printf("@@R {n} %L\\n" if(numberp({n}) {n} if({n} "nonscalar" nil)))'
            for n in names
        ]
        lines.append(f'printf("@@END {token}\\n")')
        lines.append("drain(poport)")
        try:
            self._send("\n".join(lines) + "\n")
            out = self._read_until(f"@@END {token}", self._eval_timeout)
        except OceanError:
            self.close_hard()
            raise
        self.evaluations += 1
        opened = any(re.search(r"@@OPEN (?!nil)\S", ln) for ln in out)
        self.last_opened = opened
        values: dict[str, float | None] = dict.fromkeys(measurements)
        self.last_nonscalar = set()
        if not opened:
            return values
        for ln in out:
            m = _RESULT.search(ln)
            if m and m[1] in values:
                if m[2].strip() == '"nonscalar"':
                    self.last_nonscalar.add(m[1])
                    continue
                try:
                    v = float(m[2])
                except ValueError:
                    continue
                values[m[1]] = v if v == v and abs(v) != float("inf") else None
        return values

    def close_hard(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            self._kill(proc)


class OceanPool:
    """A small, lazily-grown pool of workers (default 2 -- an evaluation is
    1-3 s against tens of seconds of simulation, and every worker holds a
    licence for the whole campaign, times `--repeat` children)."""

    def __init__(self, size: int = 2, **worker_kwargs) -> None:
        self._free: queue.Queue[OceanWorker] = queue.Queue()
        self._created = 0
        self._size = max(1, size)
        self._kwargs = worker_kwargs
        self._lock = threading.Lock()
        self._all: list[OceanWorker] = []
        atexit.register(self.close)

    def _acquire(self) -> OceanWorker:
        try:
            return self._free.get_nowait()
        except queue.Empty:
            pass
        with self._lock:
            if self._created < self._size:
                self._created += 1
                w = OceanWorker(**self._kwargs)
                self._all.append(w)
                return w
        return self._free.get()

    def evaluate(self, raw_dir, measurements, order=None):
        """`(values, nonscalar_names)` for one raw directory."""
        w = self._acquire()
        try:
            values = w.evaluate(raw_dir, measurements, order)
            return values, set(w.last_nonscalar)
        finally:
            self._free.put(w)

    def close(self) -> None:
        for w in self._all:
            w.close()


#: the parent pid in a watchdog shell's command line (the loop in `_WATCHDOG`)
_WATCHDOG_PARENT = re.compile(r"\bwhile kill -0 (\d+) 2>/dev/null; do sleep\b")
#: a bopac process that may own an `ocean -nograph`: a campaign (`python -m bopac.cli`, the
#: `bopac-run` console script) or the board / `bopac-new`, whose tool check starts a short-lived one
_BOPAC_ARGS = re.compile(
    r"\bbopac\.(?:cli|board|new)\b|bopac/cli\.py"
    r"|(?:^|[\s/])bopac-(?:run|board|new|queue|gmid|maestro)\b")


@dataclass(frozen=True)
class _Proc:
    """One row of the process table: parent, `ps` state, seconds since start, command line."""

    ppid: int
    state: str
    age: int
    args: str


def _process_table(user: str) -> dict[int, _Proc]:
    """``pid -> _Proc`` for every process of `user`."""
    ps = subprocess.run(
        ["ps", "-ww", "-u", user, "-o", "pid=,ppid=,stat=,etimes=,args="],
        capture_output=True, text=True, check=False)
    if ps.returncode != 0 and ps.stderr.strip():
        raise OceanError(f"ps failed: {ps.stderr.strip()}")
    procs: dict[int, _Proc] = {}
    for ln in ps.stdout.splitlines():
        parts = ln.split(None, 4)
        if len(parts) == 5 and parts[0].isdigit() and parts[1].isdigit() and parts[3].isdigit():
            procs[int(parts[0])] = _Proc(int(parts[1]), parts[2], int(parts[3]), parts[4])
    return procs


def _watchdog_above(pid: int, procs: Mapping[int, _Proc]) -> tuple[_Proc, int] | None:
    """The nearest watchdog shell at or above `pid` and the pid of the campaign it watches."""
    for _ in range(50):
        proc = procs.get(pid)
        if proc is None:
            return None
        m = _WATCHDOG_PARENT.search(proc.args)
        if m:
            return proc, int(m[1])
        pid = proc.ppid
    return None


def _campaign_alive(watcher: _Proc, parent: int, procs: Mapping[int, _Proc]) -> bool:
    """Is process `parent` still the campaign that started `watcher`? Gone, a zombie (the
    watchdog's own `kill -0` still succeeds on one) or clearly *younger* than the watchdog shell
    (its pid was recycled by an unrelated process: a parent is older than its child) is not. The
    ages are whole seconds, so a parent and child started together may read one second apart
    either way; that second goes to the parent."""
    proc = procs.get(parent)
    return proc is not None and not proc.state.startswith("Z") and proc.age + 1 >= watcher.age


def _under_bopac(pid: int, procs: Mapping[int, _Proc]) -> bool:
    """Is there a live bopac process (`_BOPAC_ARGS`) at or above `pid`?"""
    for _ in range(50):
        proc = procs.get(pid)
        if proc is None:
            return False
        if _BOPAC_ARGS.search(proc.args):
            return True
        pid = proc.ppid
    return False


def find_orphans(procs: Mapping[int, _Proc]) -> tuple[list[int], list[int]]:
    """``(interpreters, orphans)`` among the pids of a process table: everything that looks like an
    `ocean -nograph` (an interpreter, its launcher and its watchdog shell) and the part of it whose
    campaign is gone.

    An interpreter started by this version or the previous one runs under a watchdog shell that
    names its campaign's pid (`kill -0 <pid>`): it is orphaned exactly when that process no longer
    is that campaign, whatever the campaign was started as. Only an interpreter without such a
    shell (`BOPAC_OCEAN_WATCH=0`, or started before the watchdog existed) falls back to looking
    for a bopac process (`_BOPAC_ARGS`) in its parent chain."""
    # a real interpreter's innermost process is `virtuoso -ocean -nographE ...`, so this is a
    # substring test on purpose: `-nograph`, not the whole flag
    found = [p for p, proc in procs.items() if "ocean" in proc.args and "-nograph" in proc.args]
    orphans = []
    for pid in found:
        above = _watchdog_above(pid, procs)
        if above is not None:
            alive = _campaign_alive(above[0], above[1], procs)
        else:
            alive = _under_bopac(pid, procs)
        if not alive:
            orphans.append(pid)
    return found, orphans


def reap_orphans(
    *, kill: bool = False, user: str | None = None, confirm_after: float = 0.5,
) -> tuple[int, list[int]]:
    """``(total, orphans)``: this user's `ocean -nograph` processes and the pids among them whose
    campaign is gone (see `find_orphans`).

    `OceanWorker` starts its interpreter in its own session, so a campaign that is killed (or
    crashes before its exit handler runs) leaves its interpreters behind, each still holding a
    Cadence licence; with enough of them new campaigns get no licence and read nothing. With
    ``kill`` the orphans are killed -- only those that are still the same orphans in a second look
    `confirm_after` seconds later, so a process table caught mid-change (a campaign starting, a pid
    recycled) cannot get a live interpreter killed."""
    me = user or os.environ.get("USER") or getpass.getuser()
    procs = _process_table(me)
    found, orphans = find_orphans(procs)
    if kill and orphans:
        time.sleep(confirm_after)
        again = _process_table(me)
        still = set(find_orphans(again)[1])

        def same(p: int) -> bool:
            return (again[p].ppid, again[p].args) == (procs[p].ppid, procs[p].args)

        orphans = [p for p in orphans if p in still and same(p)]
        for p in orphans:
            try:
                os.kill(p, 9)
            except OSError:
                pass
    return len(found), orphans


if __name__ == "__main__":
    n_all, n_orphans = reap_orphans(kill="--kill" in sys.argv)
    print(f"ocean interpreters: {n_all}, orphaned: {len(n_orphans)}"
          + (" (killed)" if "--kill" in sys.argv else ""))

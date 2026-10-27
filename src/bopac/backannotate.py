"""Back-annotate a run's best design into an open ADE Maestro session.

The campaign's best sizing (the Maestro variables a run simulated, see
`analysis.design(run, trial, kind="netlist")`) is written back as the *design variables* of the
testbench it came from, so the design can be inspected and re-simulated in Virtuoso.

Writing into a user's session is deliberate, so it is split in two steps:

* `plan` only *reads*: which Maestro sessions are open (library / cell / tests), which one is the
  run's own testbench, and each variable's current value next to the new one;
* `apply` writes -- only variables the session already has (a name Maestro does not know is
  skipped, never created) -- and reads every one back.

Everything talks to Virtuoso through `virtuoso_bridge` (`VirtuosoClient.local(port=...)`, the
port from `~/.virtuoso-bridge/.env`). Nothing here needs Dash; `bopac.board.backannotate` is the
board's dialog on top.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from bopac.maestro_push import _NOT_A_DESIGN_VAR

_NAME = re.compile(r"[A-Za-z_]\w*\Z")
_QUOTED = re.compile(r'"([^"]*)"')


class BackAnnotateError(RuntimeError):
    """Something the user has to fix (no bridge, no open session, a failed write ...)."""


@dataclass
class Session:
    id: str
    lib: str
    cell: str
    tests: list[str]

    @property
    def label(self) -> str:
        return f"{self.lib}/{self.cell}  [{', '.join(self.tests) or 'no tests'}]"


@dataclass
class Row:
    name: str
    current: str | None       # the Maestro value now (None: the session has no such variable)
    new: str

    @property
    def state(self) -> str:
        if self.current is None:
            return "missing"          # not a Maestro variable: skipped
        return "same" if _same(self.current, self.new) else "changed"


@dataclass
class Plan:
    sessions: list[Session]
    session: Session | None                 # the one chosen (matching the run, or the user's pick)
    expected: tuple[str, str, str] | None   # (lib, cell, test) the run came from, if known
    rows: list[Row] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    blocked: str = ""                       # why applying is refused (shown to the user)

    @property
    def n_changes(self) -> int:
        return sum(r.state == "changed" for r in self.rows)

    @property
    def can_apply(self) -> bool:
        return self.session is not None and not self.blocked and self.n_changes > 0


@dataclass
class Result:
    name: str
    wanted: str
    got: str | None
    skipped: bool = False       # not a variable of the session (never created)
    unchanged: bool = False     # already had this value: not written

    @property
    def ok(self) -> bool:
        return self.skipped or (self.got is not None and _same(self.got, self.wanted))


def _same(a: str, b: str) -> bool:
    """Maestro keeps what was typed ("1.02411"); compare numbers as numbers."""
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=0.0)
    except ValueError:
        return a.strip() == b.strip()


def format_value(v: Any) -> str:
    """A design value as Maestro text: ten significant digits (the `:g` of the CLI keeps six,
    which would move a continuous optimum), integers without a decimal point."""
    f = float(v)
    return str(int(f)) if f == int(f) and abs(f) < 1e15 else format(f, ".10g")


def maestro_variables(values: dict[str, Any], problem: str = "") -> dict[str, str]:
    """`{maestro_var: text}` from a run's netlist values: renamed per the problem's
    `maestro_var_names` (hand-written problems) and without testbench-only knobs."""
    # the problem registry pulls in Ax / torch: not at import time (the board imports this)
    from bopac.problems import PROBLEMS

    cls = PROBLEMS.get(problem)
    rename: dict[str, str] = dict(cls.maestro_var_names) if cls is not None else {}
    out: dict[str, str] = {}
    for key, v in values.items():
        k = str(key)
        if k in _NOT_A_DESIGN_VAR or not isinstance(v, (int, float)) or not math.isfinite(v):
            continue
        name = rename.get(k, k)
        if _NAME.match(name):
            out[name] = format_value(v)
    return out


def expected_source(root: Path, problem: str) -> tuple[str, str, str] | None:
    """`(lib, cell, test)` of the Maestro testbench a `problem: spec` campaign was imported from
    (the config whose `spec.name` is `problem`), or None for a hand-written problem."""
    for path in sorted((Path(root) / "configs").glob("*.yaml")):
        try:
            cfg = yaml.safe_load(path.read_text()) or {}
        except (OSError, yaml.YAMLError):
            continue
        spec = cfg.get("spec") if isinstance(cfg, dict) else None
        if not isinstance(spec, dict) or spec.get("name") != problem:
            continue
        maestro = spec.get("maestro") or {}
        source = str(maestro.get("source") or "")
        if "/" in source:
            lib, cell = source.split("/", 1)
            return lib, cell, str(maestro.get("test") or "")
    return None


# -- talking to Virtuoso ------------------------------------------------------------------


def default_port() -> int:
    from bopac.new import _default_port

    return _default_port()


def connect(port: int | None = None) -> Any:
    try:
        from virtuoso_bridge import VirtuosoClient

        return VirtuosoClient.local(port=port or default_port())
    except Exception as exc:
        raise BackAnnotateError(f"cannot reach Virtuoso on port {port}: {exc}") from exc


def _sk(client: Any, expr: str) -> str:
    try:
        r = client.execute_skill(expr)
    except Exception as exc:
        raise BackAnnotateError(f"Virtuoso did not answer: {exc}") from exc
    if getattr(r, "errors", None):
        raise BackAnnotateError(f"SKILL error in `{expr[:60]}`: {r.errors}")
    return (r.output or "").strip()


def list_sessions(client: Any) -> list[Session]:
    """The open Maestro sessions with their library, cell and test names."""
    out = []
    for sid in _QUOTED.findall(_sk(client, "maeGetSessions()")):
        lib = (_QUOTED.findall(_sk(client, f'axlGetSessionLibName("{sid}")')) or [""])[0]
        cell = (_QUOTED.findall(_sk(client, f'axlGetSessionCellName("{sid}")')) or [""])[0]
        tests = _QUOTED.findall(_sk(client, f'maeGetSetup(?session "{sid}")'))
        out.append(Session(sid, lib, cell, tests))
    return out


def get_var(client: Any, session: str, name: str) -> str | None:
    """A design variable's value in the session, None if it has none."""
    raw = _sk(client, f'maeGetVar("{name}" ?session "{session}")')
    if raw in ("", "nil"):
        return None
    return raw.strip('"')


def _pick(sessions: list[Session], expected: tuple[str, str, str] | None,
          chosen: str | None) -> Session | None:
    if chosen:
        return next((s for s in sessions if s.id == chosen), None)
    if expected:
        lib, cell, _test = expected
        match = [s for s in sessions if (s.lib, s.cell) == (lib, cell)]
        return match[0] if match else None
    return sessions[0] if len(sessions) == 1 else None


def plan(
    variables: dict[str, str], *, expected: tuple[str, str, str] | None = None,
    session: str | None = None, port: int | None = None, client: Any = None,
) -> Plan:
    """Read the open sessions and each variable's current value; write nothing. `session` is the
    user's pick (else the run's own testbench, else the only open session)."""
    client = client or connect(port)
    sessions = list_sessions(client)
    pl = Plan(sessions=sessions, session=None, expected=expected)
    if not sessions:
        pl.blocked = ("No Maestro session is open: open the testbench in ADE Assembler "
                      "first.")
        return pl
    chosen = _pick(sessions, expected, session)
    pl.session = chosen
    if chosen is None:
        where = f"{expected[0]}/{expected[1]}" if expected else "its testbench"
        pl.blocked = (f"None of the open sessions is {where}: open it in ADE Assembler, or "
                      "pick a session yourself.")
        return pl
    if expected and (chosen.lib, chosen.cell) != expected[:2]:
        pl.warnings.append(
            f"This run came from {expected[0]}/{expected[1]} but the selected session is "
            f"{chosen.lib}/{chosen.cell}.")
    if expected and expected[2] and expected[2] not in chosen.tests:
        pl.warnings.append(f"Test {expected[2]!r} is not among the session's tests.")
    if not expected:
        pl.warnings.append("The run's own testbench is unknown (hand-written problem): check "
                           "the session before applying.")
    pl.rows = [Row(n, get_var(client, chosen.id, n), v) for n, v in variables.items()]
    if not any(r.state != "missing" for r in pl.rows):
        pl.blocked = "None of the design's variables exists in this Maestro session."
    return pl


def apply(
    variables: dict[str, str], session: str, *, port: int | None = None, client: Any = None,
) -> list[Result]:
    """Set each variable the session already has and that differs (`maeSetVar`) and read it back.
    A variable the session does not know is skipped, never created; one that already has the
    value is left alone."""
    client = client or connect(port)
    if session not in {s.id for s in list_sessions(client)}:
        raise BackAnnotateError(f"session {session} is no longer open")
    results = []
    for name, value in variables.items():
        if not _NAME.match(name) or not re.fullmatch(r"-?[\d.]+(e[-+]?\d+)?", value, re.IGNORECASE):
            results.append(Result(name, value, None, skipped=True))
            continue
        current = get_var(client, session, name)
        if current is None:
            results.append(Result(name, value, None, skipped=True))
            continue
        if _same(current, value):
            results.append(Result(name, value, current, unchanged=True))
            continue
        _sk(client, f'maeSetVar("{name}" "{value}" ?session "{session}")')
        results.append(Result(name, value, get_var(client, session, name)))
    return results

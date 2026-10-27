"""`SpecProblem` -- a circuit defined entirely by YAML, no `Problem` subclass.

    problem: spec
    spec:
      name: my_vco
      netlist: specs/my_vco/netlist.scs         # Maestro-exported input.scs
      parameters:                                 # what BO searches
        - {name: w_n_um, bounds: [20, 80], scale: log}
        - {name: pmos_ratio, bounds: [1, 2], scale: linear}
      derived: {w_p_um: "w_n_um * pmos_ratio"}    # netlist values computed from them
      fingers: {w_n_um: [wf_n_um, nf_n], w_p_um: [wf_p_um, nf_p]}
      drop: [pmos_ratio]                          # BO-only names the netlist lacks
      fixed: {vc: 0.5}
      measurements:                               # OCEAN expressions on the raw
        - {name: f_osc_hz, expr: "harmonic(xval(getData(\\"g1\\" ?result \\"pss_fd\\")) '1)"}
        - {name: power_w, expr: "...", floor: 1.0}
    objective: "-1 * fom_10m_dbchz"               # as every other config
    outcome_constraints: ["power_w <= 0.05"]

Each trial renders the netlist's `parameters` statement, runs Spectre
(binary PSF, nothing parsed by bopac), then a persistent `ocean` process
evaluates the measurement expressions on the raw directory (`bopac.ocean`).
A measurement that fails (nil) is replaced by its `floor` -- by default a
value on the *infeasible* side of every constraint that uses it, so a failed
trial can never look feasible. An objective metric with no constraint has no
derivable floor and must state one (checked in `setup()`). A required metric
that is nil in every one of the first trials raises instead of flooring the
whole campaign (a mistranslated name looks exactly like that).

`gmid:` derives device widths from gm/ID instead of searching them (the
`gmid_<group>` / `l_<group>` / current convention, docs/agents/convention.md):

    gmid:
      vdd: 0.8                 # assumed VDS = vds_frac * vdd for every group
      vds_frac: 0.33           #   (or `vds:` per group, volts)
      w_bounds_um: [0.05, 5000]
      groups:
        - {name: in,   lut: lut/nfet.h5, gmid: gmid_in, l: l_in,
           current: "ibias / 2", width: w_in}            # current in `unit` (default uA)
        - {name: l2,   like: tail, current: i_s2, width: w_l2}   # shares tail's bias point

A group's `gmid` / `l` / `current` may name a parameter or be a number /
expression; its `width` is the (total, um) value the netlist side then uses
-- feed it through `derived:` / `fingers:` like any searched width. The
by-products `oob_<g>` / `ill_cond_<g>` / `w_clamped_<g>` are reported as
diagnostics (never handed to Ax).

`extract: pkg.module:function` instead of `measurements` keeps today's Python
path: the function gets the parsed PSF dict (`extra_psf` globs name the
sweep files to include) and the BO parameters, as `_extract_metrics` does.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import math
import operator
import os
import re
import shutil
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml
from ax.api.configs import RangeParameterConfig

from bopac import spectre, term
from bopac.gmid import GmidLut
from bopac.ocean import (
    OceanError,
    OceanPool,
    check_expression,
    check_name,
    order_measurements,
)
from bopac.problems.base import SpectreProblem
from bopac.scratch import scratch_root
from bopac.sizing import FINGER_UM, split_fingers
from bopac.spectre import with_oppoint_info

_IDENT = re.compile(r"[A-Za-z_]\w*")
#: functions a DC-determined measurement may use (see `SpecProblem.dc_measure`)
_DC_FUNCS = frozenset({"VDC", "IDC", "abs", "max", "min", "log", "log10", "exp", "sqrt", "pow"})
_CALL = re.compile(r"([A-Za-z_]\w*)\s*\(")
_FREE_IDENT = re.compile(r"(?<![\w.])[A-Za-z_]\w*")
_CONSTRAINT = re.compile(r"^\s*([A-Za-z_]\w*)\s*(<=|>=|<|>)\s*([-+0-9.eE]+)\s*$")
#: after this many evaluations a *required* metric that has never once been
#: measured is a setup error (mistranslated name, missing save), not a floor
_NEVER_MEASURED_AFTER = 20


class SpecError(RuntimeError):
    """A spec that cannot work (not a bad design): aborts the campaign
    instead of abandoning every point."""


_OCEAN_FAILS_BEFORE_ABORT = 3

# -- tiny safe expression evaluator for `derived:` ---------------------------

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod}
_FUNCS = {"log": math.log, "log10": math.log10, "exp": math.exp, "sqrt": math.sqrt,
          "min": min, "max": max, "abs": abs, "pow": pow}


def safe_eval(expr: str, names: Mapping[str, float]) -> float:
    """Arithmetic over `names` (+ - * / ** %, unary minus, log/log10/exp/sqrt/
    min/max/abs/pow). Nothing else parses -- a `derived:` entry comes from a
    YAML file a UI may have written."""

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in names:
                raise ValueError(f"derived expression {expr!r}: unknown name {node.id!r}")
            return names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCS and not node.keywords):
            return _FUNCS[node.func.id](*(ev(a) for a in node.args))
        raise ValueError(f"derived expression {expr!r}: unsupported syntax")

    return ev(ast.parse(expr, mode="eval"))


_STRING = re.compile(r'"([^"]*)"')
_RESULT_NAME = re.compile(r'\?result\s+"([^"]*)"')
_SAVE_OPT = re.compile(r"(saveOptions\b[^\n]*?\bsave=)\w+")


def restrict_saves(
    netlist_text: str, expressions: Mapping[str, str]
) -> tuple[str, list[str]] | None:
    """The netlist with `save=allpub` narrowed to just the signals the
    measurement expressions read, plus that signal list -- or `None` when it
    can't be done safely and the netlist should stay as it is.

    Why: `save=allpub` writes every node for the whole stabilisation
    transient -- 85 MB (301 MB for a long-settling point) against 4.6 MB
    (11.8 MB) for the three signals a VCO's measurements use, with identical
    results and OCEAN's cold evaluation 7 s -> 0.2 s (measured 2026-10-01).

    Applied only if every string literal in the expressions is either an
    analysis-result name (`?result "pss_fd"`) or a signal whose root (before
    any `:`/`.`) occurs in the netlist as a net or instance. Anything else
    (`OP(...)` / `stb` data / a name we can't place) keeps `allpub`."""
    if not _SAVE_OPT.search(netlist_text):
        return None
    signals: list[str] = []
    for expr in expressions.values():
        if re.search(r"\bOP\(|\bopt\(|dcOpInfo|\bstb\b", expr):
            return None
        results = set(_RESULT_NAME.findall(expr))
        for lit in _STRING.findall(expr):
            if lit in results:
                continue
            root = re.split(r"[:.]", lit)[0]
            if not root or not re.search(rf"(?<![\w.]){re.escape(root)}(?![\w])", netlist_text):
                return None
            if lit not in signals:
                signals.append(lit)
    if not signals:
        return None
    text = _SAVE_OPT.sub(r"\1selected", netlist_text, count=1)
    return text.rstrip("\n") + "\nsave " + " ".join(signals) + "\n", signals


def _scratch_root() -> Path:
    return scratch_root()


@dataclass
class _Test:
    """One Maestro test of the testbench: the netlist the user gave, the (possibly staged and
    save-narrowed) netlist that is simulated, and the measurements evaluated on its results."""

    name: str
    source: Path
    run_path: Path
    measure: dict[str, str] = field(default_factory=dict)
    saved: list[str] | None = None


_TEST_NAME = re.compile(r"[A-Za-z0-9_.-]{1,80}\Z")


class SpecProblem(SpectreProblem):
    def __init__(
        self,
        *,
        spec: dict | str | Path,
        ocean_workers: int = 2,
        ocean_cmd: str | None = None,
        ocean_eval_timeout: float = 180.0,
        spectre_keep_raw: bool = False,
        **kwargs: Any,
    ) -> None:
        base_dir = Path.cwd()
        data: dict[str, Any]
        if isinstance(spec, (str, Path)):
            spec_path = Path(spec)
            base_dir = spec_path.resolve().parent
            data = yaml.safe_load(spec_path.read_text())
        else:
            data = spec
        self.spec: dict[str, Any] = dict(data)
        s = self.spec
        for key in ("name", "netlist", "parameters"):
            if key not in s:
                raise ValueError(f"spec: missing required key {key!r}")
        self.name = str(s["name"])  # type: ignore[misc]
        def resolve(raw: str) -> Path:
            nl = Path(raw)
            path = nl if nl.is_absolute() or nl.exists() else base_dir / nl
            if not path.is_file():
                raise FileNotFoundError(f"spec netlist {path} not found")
            return path

        # the primary Maestro test (`netlist:`, named by `maestro.test`) and any further tests of
        # the same testbench (`tests: [{name, netlist}]`); a measurement belongs to the primary
        # test unless it says `test: <name>`
        self.netlist_path = resolve(s["netlist"])
        self._primary = str((s.get("maestro") or {}).get("test") or "main")
        self._test_sources: dict[str, Path] = {self._primary: self.netlist_path}
        for t in s.get("tests") or ():
            tname = str(t.get("name", ""))
            if not _TEST_NAME.match(tname):
                raise ValueError(f"spec tests: bad test name {tname!r} (letters, digits, _ . -)")
            if tname in self._test_sources:
                raise ValueError(f"spec tests: test {tname!r} is defined twice")
            if "netlist" not in t:
                raise ValueError(f"spec tests[{tname!r}]: missing 'netlist'")
            self._test_sources[tname] = resolve(t["netlist"])
        if not _TEST_NAME.match(self._primary):
            raise ValueError(f"spec maestro.test: bad test name {self._primary!r}")
        if s.get("extract") and len(self._test_sources) > 1:
            raise ValueError("spec: `tests:` cannot be combined with an `extract:` hook")

        self.parameters = [  # type: ignore[misc]
            RangeParameterConfig(
                name=p["name"], bounds=(float(p["bounds"][0]), float(p["bounds"][1])),
                parameter_type=p.get("type", "float"),
                scaling=("log" if p.get("scale", "linear") == "log" else "linear"),
            )
            for p in s["parameters"]
        ]
        self.objective = s.get("objective", "")  # type: ignore[misc]
        self.outcome_constraints = list(s.get("outcome_constraints", ()))  # type: ignore[misc]
        self._derived: dict[str, str] = dict(s.get("derived") or {})
        # fingers: {total: [wf, nf]} or {total: [wf, nf, finger_um]}; `finger_um:` is the
        # default target finger width (um) -- a finger count is round(total / finger_um)
        self._finger_um_default = float(s.get("finger_um", FINGER_UM))
        self._fingers: dict[str, tuple[str, str]] = {}
        self._finger_um: dict[str, float] = {}
        for w, row in (s.get("fingers") or {}).items():
            if len(row) not in (2, 3):
                raise ValueError(f"spec fingers[{w!r}]: expected [wf, nf] or [wf, nf, finger_um]")
            self._fingers[w] = (row[0], row[1])
            self._finger_um[w] = float(row[2]) if len(row) == 3 else self._finger_um_default
            if not self._finger_um[w] > 0:
                raise ValueError(f"spec fingers[{w!r}]: finger_um must be positive")
        # Maestro's own values / last-run results (from `bopac-new`): `--eval`
        # starts from `nominal` and prints each metric against `reference`
        names = {p.name for p in self.parameters}
        self.nominal_point: dict[str, float] = {
            k: float(v) for k, v in (s.get("nominal") or {}).items() if k in names}
        self.reference: dict[str, float] = {
            k: float(v) for k, v in (s.get("reference") or {}).items()}
        self._gmid_cfg: dict[str, Any] = dict(s.get("gmid") or {})
        self._gmid_groups: list[dict[str, Any]] = list(self._gmid_cfg.get("groups") or [])
        self._luts: dict[str, GmidLut] = {}
        self._check_gmid_groups()
        self._drop = set(s.get("drop") or ())
        self._fixed: dict[str, float] = dict(s.get("fixed") or {})

        self._hook = None
        self._measure: dict[str, str] = {}
        self._test_of: dict[str, str] = {}
        self._floors: dict[str, float] = {}
        if s.get("extract"):
            mod, _, fn = str(s["extract"]).partition(":")
            self._hook = getattr(importlib.import_module(mod), fn)
            self.spectre_extra_psf = tuple(s.get("extra_psf", ()))
        else:
            for m in s.get("measurements") or ():
                bad_name = check_name(str(m["name"]))
                if bad_name:
                    raise ValueError(f"spec measurement {m['name']!r}: {bad_name}")
                bad_expr = check_expression(" ".join(str(m["expr"]).split()))
                if bad_expr:
                    raise ValueError(f"spec measurement {m['name']!r}: {bad_expr}")
                if m["name"] in self._measure:
                    raise ValueError(f"spec measurement {m['name']!r} is defined twice")
                self._measure[m["name"]] = " ".join(str(m["expr"]).split())
                test_of = str(m.get("test") or self._primary)
                if test_of not in self._test_sources:
                    raise ValueError(
                        f"spec measurement {m['name']!r}: test {test_of!r} is not one of "
                        f"{list(self._test_sources)}")
                self._test_of[m["name"]] = test_of
                if m.get("floor") is not None:
                    self._floors[m["name"]] = float(m["floor"])
            if not self._measure:
                raise ValueError("spec: needs `measurements:` (OCEAN) or `extract:` (Python hook)")
            order_measurements(self._measure)  # cycle check, early
            self.parse_psf = False

        kwargs.setdefault("spectre_psf_format", "psfbin")
        self._stage = _scratch_root() / f"spec_{self.name}_{os.getpid()}"
        # a measurement is evaluated on its own test's results only: one that reads another
        # measurement must live in the same test
        for mname, expr in self._measure.items():
            for ref in set(_IDENT.findall(expr)) & set(self._measure) - {mname}:
                if self._test_of[ref] != self._test_of[mname]:
                    raise ValueError(
                        f"spec measurement {mname!r} (test {self._test_of[mname]!r}) uses "
                        f"{ref!r}, which is measured on test {self._test_of[ref]!r}")
        save_mode = s.get("save", "auto")
        self._tests: list[_Test] = []
        for tname, source in self._test_sources.items():
            measure = {n: e for n, e in self._measure.items() if self._test_of.get(n) == tname}
            if self._hook is None and not measure:
                raise ValueError(f"spec: test {tname!r} has no measurements")
            run_path, saved = source, None
            staged_text = original_text = source.read_text()
            if self._hook is None:
                if any("OP(" in expr for expr in measure.values()):
                    # operating-point measurements need `dcOpInfo` in the raw: add it if the
                    # netlist (e.g. a pss-only Maestro export) doesn't write it
                    staged_text = with_oppoint_info(staged_text)
                if save_mode == "auto":
                    narrowed = restrict_saves(staged_text, measure)
                    if narrowed is not None:
                        staged_text, saved = narrowed
            if staged_text != original_text:
                self._stage.mkdir(parents=True, exist_ok=True)
                run_path = self._stage / (
                    "netlist.scs" if tname == self._primary else f"netlist_{tname}.scs")
                run_path.write_text(staged_text)
            self._tests.append(_Test(tname, source, run_path, measure, saved))
        self._multi = len(self._tests) > 1
        self.saved_signals: list[str] | None = self._tests[0].saved
        run_netlist = self._tests[0].run_path
        user_work_dir = kwargs.get("spectre_work_dir")
        self._keep_raw = bool(user_work_dir) or spectre_keep_raw
        self._work_root: Path | None = None
        if self._hook is None and not user_work_dir:
            self._work_root = self._stage
            kwargs["spectre_work_dir"] = self._work_root
        super().__init__(netlist_path=run_netlist, **kwargs)

        self.cache_version = int(  # type: ignore[misc]
            hashlib.sha1(
                (yaml.safe_dump(self.spec, sort_keys=True)
                 + "".join(t.source.read_text() for t in self._tests)).encode()
            ).hexdigest()[:7], 16)

        self._pool: OceanPool | None = None
        self._pool_kwargs = {"size": ocean_workers, "cmd": ocean_cmd,
                             "eval_timeout": ocean_eval_timeout}
        self._lock = threading.Lock()
        self._n_eval = 0
        self.last_nil: list[str] = []
        self._ever_measured: set[str] = set()
        self._n_clean = 0                     # trials whose Spectre run(s) completed cleanly
        self._test_unclean = {t.name: 0 for t in self._tests}   # per test: runs that did not
        self._ocean_fail_streak = 0

    # -- parameters -> netlist ------------------------------------------------

    # -- gm/ID groups -------------------------------------------------------

    _UNIT_A = {"A": 1.0, "mA": 1e-3, "uA": 1e-6, "nA": 1e-9}

    def _check_gmid_groups(self) -> None:
        names = [g.get("name") for g in self._gmid_groups]
        if len(set(names)) != len(names):
            raise ValueError(f"spec gmid: duplicate group names in {names}")
        for g in self._gmid_groups:
            for key in ("name", "width", "current"):
                if key not in g:
                    raise ValueError(f"spec gmid group {g.get('name', '?')!r}: missing {key!r}")
            if "like" in g:
                if g["like"] not in names or g["like"] == g["name"]:
                    raise ValueError(f"spec gmid group {g['name']!r}: like {g['like']!r} unknown")
                if "like" in next(x for x in self._gmid_groups if x["name"] == g["like"]):
                    raise ValueError(f"spec gmid group {g['name']!r}: `like` must point at a "
                                     "group with its own LUT, not at another tied group")
            else:
                for key in ("lut", "gmid", "l"):
                    if key not in g:
                        raise ValueError(f"spec gmid group {g['name']!r}: missing {key!r}")
            if g.get("unit", "uA") not in self._UNIT_A:
                raise ValueError(f"spec gmid group {g['name']!r}: unit must be one of "
                                 f"{sorted(self._UNIT_A)}")

    def _lut(self, path: str) -> GmidLut:
        lut = self._luts.get(path)
        if lut is None:
            lut = self._luts[path] = GmidLut.load(path)
        return lut

    @staticmethod
    def _value(spec: float | str, names: Mapping[str, float]) -> float:
        return float(spec) if isinstance(spec, (int, float)) else safe_eval(str(spec), names)

    def _gmid_widths(
        self, p: Mapping[str, float]
    ) -> tuple[dict[str, float], dict[str, dict[str, float]], dict[str, bool]]:
        """`(widths_um, by_gmid ops, clamped)` per group for parameters `p`."""
        cfg = self._gmid_cfg
        lo, hi = cfg.get("w_bounds_um", (0.05, 5000.0))
        vds_default = float(cfg.get("vds_frac", 0.33)) * float(cfg.get("vdd", 1.0))
        ops: dict[str, dict[str, float]] = {}
        for g in self._gmid_groups:
            if "like" in g:
                continue
            ops[g["name"]] = self._lut(g["lut"]).by_gmid(
                self._value(g["gmid"], p), L=self._value(g["l"], p) * 1e-6,
                vds=float(g.get("vds", vds_default)), vsb=float(g.get("vsb", 0.0)))
        widths: dict[str, float] = {}
        clamped: dict[str, bool] = {}
        for g in self._gmid_groups:
            op = ops[g.get("like", g["name"])]
            i_a = self._value(g["current"], p) * self._UNIT_A[g.get("unit", "uA")]
            id_w = op["id_w"]  # A/m, always >= 0
            w = (i_a / id_w) * 1e6 if math.isfinite(id_w) and id_w > 1e-30 else float("inf")
            clamped[g["name"]] = not math.isfinite(w) or w < lo or w > hi
            widths[g["width"]] = hi if not math.isfinite(w) else min(max(w, lo), hi)
        return widths, ops, clamped

    def _gmid_diagnostics(self, parameters: dict[str, float]) -> dict[str, float]:
        if not self._gmid_groups:
            return {}
        _w, ops, clamped = self._gmid_widths(parameters)
        diag: dict[str, float] = {}
        for name, op in ops.items():
            diag[f"oob_{name}"] = float(op["oob"])
            diag[f"ill_cond_{name}"] = float(op["ill_conditioned"])
        for name, c in clamped.items():
            diag[f"w_clamped_{name}"] = float(c)
        return diag

    def _netlist_params(self, parameters: dict[str, float]) -> dict[str, float]:
        p = dict(parameters)
        if self._gmid_groups:
            p.update(self._gmid_widths(p)[0])
        for name, expr in self._derived.items():
            p[name] = safe_eval(expr, p)
        for um in sorted(set(self._finger_um.values())):  # one split per target finger width
            group = {w: t for w, t in self._fingers.items() if self._finger_um[w] == um}
            p = split_fingers(p, group, finger_um=um)  # type: ignore[arg-type]
        for name in self._drop:
            p.pop(name, None)
        p.update(self._fixed)
        return p

    # -- required metrics / floors ---------------------------------------------

    def _required(self) -> list[str]:
        text = " ".join([self.objective, *self.outcome_constraints])
        names = set(_IDENT.findall(text))
        return [n for n in self._measure if n in names]

    def _derive_floors(self) -> dict[str, float]:
        """Explicit `floor:`s, else the infeasible side of the constraints."""
        floors = dict(self._floors)
        for c in self.outcome_constraints:
            m = _CONSTRAINT.match(c)
            if not m or m[1] in floors or m[1] not in self._measure:
                continue
            b = float(m[3])
            margin = abs(b) + 1.0
            floors[m[1]] = b - margin if m[2] in (">=", ">") else b + margin
        missing = [n for n in self._required() if n not in floors]
        if missing:
            raise ValueError(
                f"spec {self.name!r}: no failure floor for {missing}. A failed trial needs a "
                "value for every metric the optimizer sees; give the measurement a `floor:` "
                "(worse than any real design -- an unconstrained objective has no derivable one)."
            )
        return floors

    def setup(self) -> None:
        if self._hook is not None:
            return
        self._floors = self._derive_floors()
        # fail now, not on trial 1: the netlist must declare every name we override
        mid = {p.name: (math.sqrt(p.bounds[0] * p.bounds[1]) if p.scaling == "log"
                        else sum(p.bounds) / 2) for p in self.parameters}
        for t in self._tests:   # every test's netlist must declare every overridden name
            spectre.render_netlist(t.run_path, self._sim_params(mid))

    def teardown(self) -> None:
        if self._pool is not None:
            self._pool.close()
        # the staging dir holds the narrowed netlist (and the raw output unless
        # the user pointed `spectre_work_dir` elsewhere)
        keep = self._keep_raw and self._work_root == self._stage
        if not keep:
            shutil.rmtree(self._stage, ignore_errors=True)

    @cached_property
    def dc_measure(self) -> dict[str, str]:
        """The primary test's measurements fully determined by its DC operating point (only
        VDC/IDC and arithmetic, or other such measurements): what the DC pre-screen can
        evaluate on a DC-only run, with the same expressions the full run uses."""
        primary = self._tests[0].measure
        keep: dict[str, str] = {}
        for name in order_measurements(primary):
            expr = _STRING.sub('""', primary[name])
            calls = set(_CALL.findall(expr))
            idents = set(_FREE_IDENT.findall(_CALL.sub("(", expr)))
            if calls <= _DC_FUNCS and idents <= set(keep) and (calls & {"VDC", "IDC"} or idents):
                keep[name] = primary[name]
        return keep

    def dc_metrics_from_raw(self, raw_dir: Path) -> dict[str, float]:
        """`dc_measure` evaluated (OCEAN) on a DC-only run's raw dir; nil ones are left out."""
        if not self.dc_measure:
            return {}
        vals, nonscalar = self._get_pool().evaluate(raw_dir, self.dc_measure)
        return {k: v for k, v in vals.items() if v is not None and k not in nonscalar}

    def unreliable_metrics(self, outputs: dict[str, float]) -> set[str]:
        return {k for k, f in self._floors.items() if k in outputs and outputs[k] == f}

    def floored_metrics(self, outputs: dict[str, float]) -> set[str]:
        return self.unreliable_metrics(outputs)

    # -- evaluation -------------------------------------------------------------

    def _get_pool(self) -> OceanPool:
        if self._pool is None:
            self._pool = OceanPool(
                size=self._pool_kwargs["size"], cmd=self._pool_kwargs["cmd"],
                log_dir=(self._work_root or _scratch_root()) / "ocean_logs",
                eval_timeout=self._pool_kwargs["eval_timeout"],
            )
        return self._pool

    def _raw_dir(self, result: spectre.SimulationResult, run_dir: Path | None) -> Path | None:
        reported = (result.metadata or {}).get("output_dir")
        for cand in (Path(reported) if reported else None,
                     run_dir / "point.raw" if run_dir else None):
            if cand is not None and cand.is_dir():
                return cand
        return None

    def _finalize(
        self, values: dict[str, float | None], nonscalar: set[str]
    ) -> dict[str, float]:
        """Ocean values -> metrics: nil -> floor; waveforms dropped. A point
        where Spectre ran but nothing measured (a dead oscillator, a pss that
        never locked) is *not* abandoned: it reports its floors, which sit on
        the infeasible side, so the model learns the region is bad instead of
        resampling it (an abandoned trial carries no information)."""
        required = set(self._required())
        bad = sorted(required & nonscalar)
        if bad:
            raise SpecError(
                f"spec {self.name!r}: {bad} evaluate to a waveform, not a number -- wrap them "
                "in a scalar function (value(...), ymax(...), average(...)) to use as a metric")
        # which measurements read nothing at this point (the test point lists them)
        self.last_nil = sorted(k for k, v in values.items() if v is None and k not in nonscalar)
        out: dict[str, float] = {}
        for k, v in values.items():
            if v is not None:
                out[k] = v
                self._ever_measured.add(k)
            elif k in self._floors:
                out[k] = self._floors[k]
        self._n_eval += 1
        if self._n_eval >= _NEVER_MEASURED_AFTER:
            dead = sorted(required - self._ever_measured)
            if dead and self._n_clean == 0:
                bad_tests = [n for n, c in self._test_unclean.items() if c] if self._multi else []
                which = f" (failing: {', '.join(bad_tests)})" if bad_tests else ""
                raise SpecError(
                    f"spec {self.name!r}: Spectre did not complete cleanly in any of the "
                    f"{self._n_eval} trials so far{which}, so {dead} could not be measured "
                    "(see the "
                    "`Spectre run did not complete cleanly` lines above -- e.g. a PSS that never "
                    "locks because the circuit does not start oscillating anywhere in the sampled "
                    "region). Narrow or shift the parameter bounds, or seed a design that works "
                    "(the Maestro nominal: `seed_points`).")
            if dead:
                raise SpecError(
                    f"spec {self.name!r}: {dead} were nil in all {self._n_eval} trials so far "
                    "although Spectre ran cleanly -- almost certainly a mistranslated signal name "
                    "or a missing save, not bad designs. Check with `bopac-run --eval` against "
                    "Maestro's reference values.")
        return out

    def observe_cached(self, outputs: dict[str, float]) -> None:
        """A point served from the simulation cache never goes through `_finalize`; record what it
        measured, so a campaign whose seed (or any earlier run) is cached and whose random points
        are all dead does not abort as "never measured"."""
        with self._lock:
            floored = self.unreliable_metrics(outputs)
            real = {k for k in outputs if k in self._measure and k not in floored}
            self._ever_measured |= real
            self._n_clean += bool(real)
            self._n_eval += 1

    def _evaluate_point(self, result, run_dir, parameters=None):
        """One simulated point of a single-test spec (see `_evaluate_tests`)."""
        return self._evaluate_tests([result], [run_dir], parameters)

    def _evaluate_tests(self, results, run_dirs, parameters=None):
        """One simulated point -> `(metrics | None, timing row)`. `results` / `run_dirs` hold one
        entry per test, in `self._tests` order; each test's measurements are evaluated on its own
        results and merged, then finalized once. A test that left no output only floors its own
        measurements (the others still count); the point is abandoned when *no* test did.
        Thread-safe (the OCEAN round trip overlaps across the pool's workers)."""
        tests = self._tests[: len(results)]
        for r, t in zip(results, tests, strict=True):
            spectre.raise_for_environment_error(r, t.run_path)
        t0 = time.perf_counter()
        metrics = None
        try:
            values: dict[str, float | None] = {}
            nonscalar: set[str] = set()
            seen = False
            for r, t, d in zip(results, tests, run_dirs, strict=True):
                raw = self._raw_dir(r, d)
                if raw is None:
                    values.update(dict.fromkeys(t.measure))   # nothing measured: floors
                    continue
                seen = True
                vals, ns = self._get_pool().evaluate(raw, t.measure)
                values.update(vals)
                nonscalar |= ns
            if seen:
                with self._lock:
                    self._n_clean += all(bool(r.ok) for r in results)
                    for r, t in zip(results, tests, strict=True):
                        if not r.ok:
                            self._test_unclean[t.name] += 1
                    metrics = self._finalize(values, nonscalar)
                    self._ocean_fail_streak = 0
                if metrics is not None and parameters is not None:
                    metrics.update(self._gmid_diagnostics(parameters))
        except OceanError as exc:
            with self._lock:
                self._ocean_fail_streak += 1
                streak = self._ocean_fail_streak
            print(term.bad(f"Point abandoned: OCEAN evaluation failed ({exc})."))
            if streak >= _OCEAN_FAILS_BEFORE_ABORT:
                raise RuntimeError(
                    f"OCEAN failed {streak}x in a row -- licence or install problem, "
                    f"aborting rather than abandoning the whole budget: {exc}") from exc
        except (ValueError, KeyError) as exc:
            print(term.bad(f"Point abandoned: metric evaluation raised ({exc!r})."))
        timing: dict[str, float] = {}
        for r in results:
            for k, v in ((r.metadata or {}).get(spectre.TIMINGS_KEY) or {}).items():
                timing[k] = timing.get(k, 0.0) + v
        timing["extract"] = time.perf_counter() - t0
        for r, t in zip(results, tests, strict=True):
            if not r.ok:
                tag = f"[{t.name}] " if self._multi else ""
                print(term.dim(f"  {tag}Spectre run did not complete cleanly ({r.errors})."))
        if metrics is None:
            print(term.bad("Point abandoned: no Spectre output directory to evaluate."))
            for r, d in zip(results, run_dirs, strict=True):
                self._dump_spectre_log(r, d)
        if not self._keep_raw:
            for d in run_dirs:
                if d is not None:
                    shutil.rmtree(d, ignore_errors=True)
        return metrics, timing

    def _metrics_from_result(self, result, run_dir, parameters=None):  # type: ignore[override]
        if self._hook is not None:
            return super()._metrics_from_result(result, run_dir, parameters)
        metrics, timing = self._evaluate_point(result, run_dir, parameters)
        self.last_batch_timings.append(timing)
        return metrics

    def evaluate(self, parameters):  # type: ignore[override]
        # the base class simulates `self.netlist_path` (the primary test) only
        if self._hook is not None or not self._multi:
            return super().evaluate(parameters)
        return self.evaluate_batch([parameters])[0]

    def evaluate_batch(self, parameters_list):  # type: ignore[override]
        """Simulations run `spectre_workers` wide (as the base class); the
        OCEAN evaluations then overlap across the pool's workers instead of
        running one after another. With several tests each test's netlist is simulated for
        every point in turn (one test at a time, so licences are not multiplied by the number of
        tests) and a point's metrics are the merge of its tests'."""
        if self._hook is not None or (len(parameters_list) <= 1 and not self._multi):
            return super().evaluate_batch(parameters_list)
        self.last_batch_timings = []
        n = len(parameters_list)
        tests_note = f" x {len(self._tests)} tests" if self._multi else ""
        print(f"Simulating {n} point{'s' if n != 1 else ''}{tests_note} with up to "
              f"{self.spectre_workers} concurrent Spectre jobs...")
        params = [self._sim_params(p) for p in parameters_list]
        per_test: list[list[Any]] = []
        dirs: list[list[Path | None]] = []
        for k, t in enumerate(self._tests):
            prefix = "" if k == 0 else f"t_{t.name}/"   # one work directory per test
            work_dir = self.spectre_work_dir if k == 0 else self._run_dir(f"t_{t.name}")
            per_test.append(spectre.simulate_netlists(
                t.run_path, params, env=self._env, max_workers=self.spectre_workers,
                work_dir=work_dir, spectre_args=self.spectre_args,
                psf_format=self.spectre_psf_format, parse_psf=False,
            ))
            dirs.append([self._run_dir(f"{prefix}point_{i:04d}") for i in range(n)])

        def one(i: int):
            return self._evaluate_tests(
                [res[i] for res in per_test], [d[i] for d in dirs], parameters_list[i])

        with ThreadPoolExecutor(max_workers=max(1, self._pool_kwargs["size"])) as ex:
            done = list(ex.map(one, range(n)))
        self.last_batch_timings = [t for _, t in done]
        return [m for m, _ in done]

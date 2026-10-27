"""The editable *draft* of a spec campaign -- the one model behind `bopac-new`
and the board's New tab.

    Maestro import ──> initial_draft ──> Draft ──> to_yaml ──> configs/<name>.yaml
                                           ▲                          │
                                           └──────── from_config ◄────┘   (re-edit)

A `Draft` is a flat, table-friendly view of a `problem: spec` config:
parameter rows (role search / fixed / derived / off, scale, bounds), finger
splits, gm/ID groups, measurement rows, an objective and constraints, and the
handful of run settings that differ from `configs/default.yaml`. Keys the draft
does not model (`viz:`, `seed_points:`, `save:`, `extract:`, ...) are carried in
`extra`/`spec_extra` and written back unchanged, so loading and re-saving a
hand-written config does not drop anything. YAML comments are *not* preserved,
so saving only ever overwrites a file this tool created (first line carries
`HEADER`) and only with `overwrite=True`.

`validate` is cheap and static (runs on every edit); `deep_validate` builds the
real `SpecProblem` and calls `setup()` (stages a netlist, may load LUTs) -- run it
on demand, never per keystroke.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import re
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from bopac.config import deep_merge
from bopac.ocean import Hierarchy, check_expression, check_name, normalize_expr
from bopac.spectre import parameter_names

HEADER = "# bopac-new: generated"
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,40}$")
_IDENT = re.compile(r"^[A-Za-z_]\w*$")
_SI = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "k": 1e3, "M": 1e6, "G": 1e9}
#: variable names that are structural switches / counts rather than sizing knobs
_FIXED_HINT = re.compile(r"^(n[fm]?_|nf|m_|is[A-Z]|wireopt|temp)")
_MIN_OBJ = re.compile(r"^\s*-\s*1(?:\.0)?\s*\*\s*([A-Za-z_]\w*)\s*$")
_MAX_OBJ = re.compile(r"^\s*([A-Za-z_]\w*)\s*$")
_CONSTRAINT = re.compile(r"^\s*([A-Za-z_]\w*)\s*(<=|>=)\s*([-+0-9.eE]+)\s*$")

try:  # the Spectre engine presets Spectre-direct problems accept (spectre_mode)
    from virtuoso_bridge.spectre.runner import SPECTRE_MODE_ARGS

    _SPECTRE_MODES: tuple[str, ...] = tuple(SPECTRE_MODE_ARGS)
except ImportError:  # pragma: no cover - the bridge is a hard dependency of the project
    _SPECTRE_MODES = ("spectre", "aps", "x", "cx", "ax", "mx", "lx", "vx")


@dataclass(frozen=True)
class Setting:
    """One run setting the New tab exposes (a config key, possibly nested: `bo.dropout.fill`)."""

    key: str
    label: str
    kind: str                     # int | float | str | choice | bool | list
    group: str
    default: Any = None           # when neither the config nor configs/default.yaml gives one
    choices: tuple[str, ...] = ()
    help: str = ""


G_BUDGET = "Budget & sampling"
G_BO = "Surrogate & acquisition"
G_DROPOUT = "Dropout BO"
G_SIM = "Simulation & compute"
G_VIZ = "Acquisition recording"
SETTING_GROUPS = (G_BUDGET, G_BO, G_DROPOUT, G_SIM, G_VIZ)

#: every run setting the New tab edits, in layout order (the first one must stay `trials`).
#: Choices / defaults mirror the real classes (`BoConfig`, `DropoutConfig`, `VizConfig`), which
#: `validate` also builds from the result, so the two cannot drift apart silently.
SETTINGS: list[Setting] = [
    Setting("trials", "trials", "int", G_BUDGET, 150, help="BO trials after the survey."),
    Setting("survey", "survey points", "str", G_BUDGET, "2d",
            help="Sobol points simulated in parallel before BO: a count, or `2d` = 2 x the number "
            "of parameters. They count toward `Sobol trials before BO`."),
    Setting("seed_nominal", "seed the Maestro nominal", "bool", G_BUDGET, True,
            help="Simulate Maestro's own design with the survey (saved as `seed_points`): a point "
            "known to work, so a survey in which nothing random oscillates still has an anchor."),
    Setting("survey_target_feasible", "survey until feasible", "str", G_BUDGET,
            help="Adaptive survey: keep drawing Sobol points until this many are feasible "
            "(a count or `auto` = max(2D, 10)). Blank = a fixed survey."),
    Setting("survey_max", "survey cap", "int", G_BUDGET,
            help="Upper limit on Sobol points for an adaptive survey (default 4 x survey)."),
    Setting("survey_step", "survey step", "int", G_BUDGET, 16,
            help="How many points an adaptive survey adds per batch."),
    Setting("batch_size", "batch size", "int", G_BUDGET, 1,
            help="BO candidates per round, simulated concurrently."),
    Setting("prescreen", "DC pre-screen", "choice", G_BUDGET, choices=("abandon", "partial"),
            help="Run a cheap DC-only copy first and skip the full simulation of points whose "
            "operating point already violates a constraint. `partial` needs strategy dropout."),
    Setting("cache", "simulation cache", "bool", G_BUDGET, True,
            help="Re-use results of identical parameter points within a campaign."),
    Setting("geometry_grid_um", "geometry grid (um)", "float", G_BUDGET, 0.001,
            help="Widths / lengths are snapped to this grid (the layout grid) before "
            "simulating."),
    Setting("bo.strategy", "strategy", "choice", G_BO, "mbm", ("mbm", "dropout", "turbo"),
            "mbm = Ax's modular BoTorch, plain BO. dropout = our own node: the only one that "
            "handles partial results (failed / missing metrics, DC pre-screen `partial`, validity "
            "model); with d = all it is plain constrained BO through that code, with a smaller d "
            "it is Dropout BO. turbo = a trust region around the incumbent. Which finds the best "
            "design depends on the circuit (see Which strategy when): compare against a plain-BO "
            "control with the same seeds."),
    Setting("bo.acqf", "acquisition function", "choice", G_BO, "default",
            ("default", "logei", "lognei", "ehvi", "nehvi"),
            "logei: plain, non-noisy (right for a deterministic simulator); lognei: noisy; "
            "ehvi / nehvi: multi-objective. default lets Ax choose (slow)."),
    Setting("bo.model", "surrogate model", "choice", G_BO, "botorch", ("botorch", "saas"),
            "botorch: MAP-fit GP; saas: fully-Bayesian GP (NUTS, slower, needs the saas extra)."),
    Setting("bo.kernel", "kernel", "choice", G_BO, choices=("rbf", "matern52", "old_prior", "mle"),
            help="GP covariance. Blank = BoTorch's default (ARD RBF). The prior can matter a lot "
            "for plain BO: old_prior (the pre-2024 BoTorch prior) was far better than the default "
            "on a 25-dimensional benchmark and on one amplifier, and made little difference on "
            "the other circuits tried; mle (plain ML-II, no priors) failed to fit in some "
            "campaigns. Compare dropout against plain BO with old_prior too. saas has a fixed "
            "Matern-5/2 kernel (rbf, old_prior and mle are rejected with it)."),
    Setting("bo.sobol_trials", "Sobol trials before BO", "int", G_BO, 5,
            help="Random points before the model takes over, survey points included: it only adds "
            "sequential random trials when it is larger than the survey."),
    Setting("bo.num_restarts", "acqf restarts", "int", G_BO, 4,
            help="optimize_acqf restarts per round."),
    Setting("bo.raw_samples", "acqf raw samples", "int", G_BO, 128,
            help="optimize_acqf initialisation samples."),
    Setting("bo.max_acqf_iter", "acqf iterations", "int", G_BO, 200,
            help="L-BFGS-B iteration cap per restart."),
    Setting("bo.sample_around_best", "restarts around best", "float", G_BO, 0.0,
            help="Sigma of Gaussian perturbations of the incumbent that seed part of the "
            "acqf restarts (0 = off; 0.1 in Hvarfner et al. 2024). strategy mbm only."),
    Setting("bo.obs_noise", "observation noise", "float", G_BO, 0.0,
            help="Per-metric relative standard error (0 = exact; ~0.005 = 0.5 %)."),
    Setting("bo.floored", "failed-trial floors", "choice", G_BO, "keep", ("keep", "drop"),
            "keep: placeholder floors go to the model; drop: left out of its training data."),
    Setting("bo.dropout.d", "dimensions kept (d)", "str", G_DROPOUT,
            help="Dimensions optimised per step: a number, `all` (= no dropout: plain constrained "
            "BO, the control arm) or blank = min(10, 0.35 D). Random dropout helped on "
            "high-dimensional circuits (D of 12 and more), not on a low-dimensional one (D = 8), "
            "and a very small d costs something."),
    Setting("bo.dropout.fill", "fill dropped dims from", "choice", G_DROPOUT, "pareto",
            ("pareto", "best", "random"),
            "Where the D - d dropped dimensions come from. best = the incumbent: anchoring there "
            "is what made dropout work in the tests (a random fill was no better than plain BO); "
            "pareto = the paper's choice, which stalled on the LDO."),
    Setting("bo.dropout.fill_noise", "fill noise", "float", G_DROPOUT, 0.01,
            help="Gaussian sigma added to copied dims, in the normalised (log-aware) space."),
    Setting("bo.dropout.select", "dimension selection", "choice", G_DROPOUT, "mi",
            ("mi", "random", "mi_local", "mi_weighted", "mi_feasible", "mi_paper"),
            "random: d dimensions drawn at random. mi: top-d by mutual information (the paper's "
            "choice), mi_local / mi_weighted / mi_feasible: MI variants. No MI variant has beaten "
            "random selection so far."),
    Setting("bo.dropout.spec", "ranked against", "choice", G_DROPOUT, "uniform",
            ("uniform", "objective"),
            "uniform: one spec (objective or a constraint) at random per step; objective: "
            "always the objective."),
    Setting("bo.dropout.mi_neighbors", "MI neighbours (k)", "int", G_DROPOUT, 3,
            help="k of the KSG mutual-information estimator."),
    Setting("bo.dropout.mi_local_k", "MI local trials", "int", G_DROPOUT, 100,
            help="mi_local: use only this many trials nearest the incumbent."),
    Setting("bo.dropout.mi_floor", "MI floor", "float", G_DROPOUT, 0.25,
            help="mi_weighted: every dimension keeps at least this share of the probability."),
    Setting("bo.dropout.when_infeasible", "while nothing is feasible", "choice", G_DROPOUT, "ei",
            ("ei", "pof"),
            help="ei = constrained logEI with a stand-in incumbent (as before); pof = maximise "
            "the probability of feasibility alone until one trial is feasible (BoTorch's "
            "recommendation), then logEI."),
    Setting("bo.dropout.validity", "validity model", "choice", G_DROPOUT, "none",
            ("none", "gp"),
            "gp: also model whether a trial produces a usable result (a GP on a 0/1 label over "
            "every attempted trial) and require valid >= 0.5 -- the only part of the model "
            "that learns from abandoned trials."),
    Setting("threads", "BoTorch threads", "int", G_SIM, 8,
            help="Caps BoTorch's thread pool; lower is faster on a loaded host."),
    Setting("spectre_mode", "Spectre engine", "choice", G_SIM, "spectre", _SPECTRE_MODES,
            "Spectre APS / X presets; mx / ax are the usual fast choices. Not bit-identical "
            "to classic: don't switch mid-campaign."),
    Setting("spectre_workers", "Spectre workers", "int", G_SIM, 4,
            help="Concurrent Spectre jobs (survey and each BO batch)."),
    Setting("spectre_psf_format", "PSF format", "choice", G_SIM, "psfascii",
            ("psfascii", "psfbin"), "psfbin: binary results, much faster to write and read."),
    Setting("spectre_fast_psf_parser", "fast PSF parser", "bool", G_SIM, False,
            help="Parse extra PSF files with the Rust bopac_psf extension."),
    Setting("spectre_model_path", "PDK model path", "str", G_SIM,
            help="Root of the PDK Spectre models ($SPECTRE_MODEL_PATH in the netlist)."),
    Setting("spectre_debug", "print Spectre logs", "bool", G_SIM, False,
            help="Print Spectre's log after every trial (always done for abandoned ones)."),
    Setting("ocean_workers", "OCEAN processes", "int", G_SIM, 2,
            help="Persistent ocean processes evaluating measurements; each holds an ADE licence."),
    Setting("ocean_eval_timeout", "OCEAN timeout (s)", "float", G_SIM, 180.0,
            help="Give up on one evaluation after this long."),
    Setting("viz.enabled", "record the surface", "bool", G_VIZ, True,
            help="Snapshot the GP surface for the Acqf tab. Off = record nothing. With `dropout` "
            "the surface is a whole-space GP fitted at snapshot time (not what a step with "
            "d < D models)."),
    Setting("viz.record_every", "record every N trials", "int", G_VIZ,
            help="Snapshot every N trials, at round boundaries (rounded up to whole batches). "
            "Blank = the default from configs/default.yaml (8, every 2nd round at batch size 4); "
            "to record nothing, switch `record the surface` off."),
    Setting("viz.n_grid", "1-D slice points", "int", G_VIZ, 41,
            help="Grid points per 1-D slice through the incumbent."),
    Setting("viz.params", "slice parameters", "list", G_VIZ,
            help="Comma-separated parameter names to slice (blank = all)."),
    Setting("viz.contour", "contour parameters", "list", G_VIZ,
            help="Comma-separated parameter names: two for one contour, three or more for "
            "every pair."),
    Setting("viz.contour_every", "contour every N trials", "int", G_VIZ,
            help="Record contours less often than slices (blank = as often)."),
    Setting("viz.contour_n_grid", "contour grid", "int", G_VIZ, 25,
            help="Grid points per axis of a contour."),
]
SETTING_BY_KEY = {s.key: s for s in SETTINGS}
assert SETTINGS[0].key == "trials"

#: bounds for the integer settings (a whole number >= this)
_INT_MIN = {"trials": 1, "batch_size": 1, "threads": 1, "spectre_workers": 1, "ocean_workers": 1,
            "survey_max": 1, "survey_step": 1}


def coerce_setting(s: Setting, raw: Any) -> tuple[Any, str | None]:
    """A form value -> the value to store (`None`: unset / inherit) and an error message, if any."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None, None
    try:
        if s.kind == "int":
            f = float(raw)
            if not f.is_integer() or f < _INT_MIN.get(s.key, 0):
                return None, f"{s.label}: needs a whole number >= {_INT_MIN.get(s.key, 0)}"
            return int(f), None
        if s.kind == "float":
            f = float(raw)
            if not (math.isfinite(f) and f >= 0):
                return None, f"{s.label}: needs a number >= 0"
            return f, None
        if s.kind == "choice":
            v = str(raw).strip()
            if v not in s.choices:
                return None, f"{s.label}: {v!r} is not one of {list(s.choices)}"
            return v, None
        if s.kind == "bool":
            if raw in (True, False):
                return bool(raw), None
            v = str(raw).strip().lower()
            return (v == "true", None) if v in ("true", "false") else (
                None, f"{s.label}: true or false")
        if s.kind == "list":
            names = list(raw) if isinstance(raw, (list, tuple)) else [
                x.strip() for x in str(raw).split(",") if x.strip()]
            bad = [n for n in names if not _IDENT.match(str(n))]
            return (names or None, None) if not bad else (None, f"{s.label}: {bad} are not names")
        v = str(raw).strip()  # str
        if s.key == "survey":
            from bopac.config import resolve_survey

            resolve_survey(v, 1)
            return (int(v) if v.isdigit() else v), None
        if s.key == "survey_target_feasible":
            if v.isdigit() and int(v) >= 1:
                return int(v), None
            return (v, None) if v == "auto" else (None, f"{s.label}: a count or `auto`")
        if s.key == "bo.dropout.d":
            if v.isdigit() and int(v) >= 1:
                return int(v), None
            return (v, None) if v == "all" else (None, f"{s.label}: a number or `all`")
        return v, None
    except (TypeError, ValueError) as exc:
        return None, f"{s.label}: {exc}"


def setting_to_widget(s: Setting, value: Any) -> Any:
    """A stored setting value -> what its form widget holds."""
    if value is None:
        return "" if s.kind in ("choice", "bool") else ([] if s.kind == "list" else None)
    if s.kind == "bool":
        return "true" if value else "false"
    if s.kind == "list":  # a multi-select dropdown holds a list of names
        return [str(v) for v in value] if isinstance(value, (list, tuple)) else [str(value)]
    return value if s.kind in ("int", "float") else str(value)


def valid_name(name: str) -> bool:
    return bool(_NAME.match(name or ""))


def fmt_num(x: float | None) -> str | None:
    """A number as the form shows it: plain for everyday magnitudes, engineering notation
    (exponent a multiple of 3: `11e9`, `2.5e-6`) beyond 1e6 / below 1e-3. Built from the shortest
    repr, so `float(fmt_num(x)) == x` exactly -- showing a value never changes it."""
    if x is None:
        return None
    x = float(x)
    if x == 0 or not math.isfinite(x) or 1e-3 <= abs(x) < 1e6:
        return repr(x) if x != int(x) or not math.isfinite(x) else str(int(x))
    d = Decimal(repr(x))
    e = d.adjusted()
    eng = e - e % 3
    mant = format(d.scaleb(-eng).normalize(), "f")
    return f"{mant}e{eng}"


def _num(text: Any) -> float | None:
    if isinstance(text, (int, float)):
        return float(text)
    m = re.fullmatch(r"\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*([fpunmkMG]?)\s*",
                     str(text).strip('"'))
    return float(m[1]) * _SI.get(m[2], 1.0) if m else None


# -- the model ------------------------------------------------------------------


@dataclass
class Param:
    name: str
    role: str = "search"          # search | fixed | derived | off
    scale: str = "linear"         # linear | log
    lo: float | None = None
    hi: float | None = None
    value: float | None = None    # fixed value / Maestro nominal
    expr: str = ""                # derived expression
    note: str = ""
    guessed: bool = False         # bounds / role were guessed on import -> flagged REVIEW


@dataclass
class Finger:
    total: str            # the searched / derived total width (um)
    wf: str               # netlist per-finger width variable
    nf: str               # netlist finger-count variable
    um: float | None = None   # target finger width: count = round(total / um); None = spec default


@dataclass
class GmidGroup:
    name: str
    width: str                    # the (total, um) value this group produces
    current: str                  # expression, in `unit`
    lut: str = ""
    gmid: str = ""                # parameter name or number
    l: str = ""                   # parameter name or number (um)  # noqa: E741
    like: str = ""                # share another group's bias point
    unit: str = "uA"
    vds: float | None = None


@dataclass
class Measurement:
    name: str
    expr: str
    floor: float | None = None
    maestro_expr: str = ""
    problems: list[str] = field(default_factory=list)   # untranslatable on import
    enabled: bool = True
    floor_auto: bool = False      # `floor` is a tool-made sentinel (see `objective_floor_auto`)
    test: str = ""                # the Maestro test it is measured on ("": the primary test)


@dataclass
class Constraint:
    metric: str
    op: str = ">="
    bound: float = 0.0    # in the metric's own units when `fn` is invertible (see TRANSFORMS)
    fn: str = ""          # operator applied to the metric first: log / log10 / db20 / sqrt / abs


@dataclass
class TestNetlist:
    """A further Maestro test of the same testbench: its name and exported netlist."""

    name: str
    netlist: str


@dataclass
class Draft:
    name: str
    source: str = ""
    test: str = ""
    netlist: str = ""
    extra_tests: list[TestNetlist] = field(default_factory=list)   # tests beyond the primary
    params: list[Param] = field(default_factory=list)
    fingers: list[Finger] = field(default_factory=list)
    gmid_groups: list[GmidGroup] = field(default_factory=list)
    gmid_vdd: float | None = None
    gmid_vds_frac: float = 0.33
    gmid_w_bounds: tuple[float, float] = (0.05, 5000.0)
    drop: list[str] = field(default_factory=list)
    measurements: list[Measurement] = field(default_factory=list)
    objective_metric: str = ""
    objective_dir: str = "min"    # min | max
    objective_fn: str = ""        # operator applied to the objective metric (see TRANSFORMS)
    objective_raw: str = ""       # an objective expression the tab cannot model: kept as-is
    constraints: list[Constraint] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)  # explicit overrides only
    setting_errors: list[str] = field(default_factory=list)  # form values that did not parse
    nominal: dict[str, float] = field(default_factory=dict)
    reference: dict[str, float] = field(default_factory=dict)
    maestro_specs: dict[str, str] = field(default_factory=dict)   # hints only
    spec_extra: dict[str, Any] = field(default_factory=dict)      # unmodelled spec: keys
    extra: dict[str, Any] = field(default_factory=dict)           # unmodelled top-level keys
    extends: str | None = "default"   # the config this one is layered over (None: standalone)
    created_by_tool: bool = True


@dataclass
class Issue:
    level: str       # error | warning
    where: str       # e.g. "parameters", "measurement PN", "settings"
    msg: str

    def __str__(self) -> str:
        return f"[{self.level}] {self.where}: {self.msg}"


@dataclass
class ImportedTest:
    """A further Maestro test brought in with the primary one."""

    name: str
    netlist_rel: str
    netlist_text: str
    outputs: list[dict[str, str | None]]


@dataclass
class MaestroImport:
    """What `bopac.new.fetch_maestro` brings back (all files already written)."""

    name: str
    source: str
    test: str
    tests: list[str]
    variables: dict[str, str]
    outputs: list[dict[str, str | None]]
    netlist_rel: str
    netlist_text: str
    reference: dict[str, float] = field(default_factory=dict)
    specs: dict[str, str] = field(default_factory=dict)
    screenshot: Path | None = None
    replaced_leftover: bool = False   # an unsaved earlier import of this name was replaced
    extra: list[ImportedTest] = field(default_factory=list)   # tests beyond the primary


# -- defaults / settings ----------------------------------------------------------


def _get(d: dict, path: str, default: Any = None) -> Any:
    cur: Any = d
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _put(d: dict, path: str, value: Any) -> None:
    *head, last = path.split(".")
    for k in head:
        d = d.setdefault(k, {})
    d[last] = value


_MISSING = object()


def _pop(d: dict, path: str) -> None:
    """Remove a dotted key, dropping parents left empty."""
    *head, last = path.split(".")
    chain = [d]
    for k in head:
        chain.append(chain[-1][k])
    chain[-1].pop(last, None)
    for parent, k in zip(reversed(chain[:-1]), reversed(head), strict=True):
        if not parent[k]:
            parent.pop(k)


def default_settings(root: Path) -> dict[str, Any]:
    """The values `extends: default` gives a config (`configs/default.yaml`)."""
    f = Path(root) / "configs" / "default.yaml"
    base = yaml.safe_load(f.read_text()) if f.is_file() else {}
    return {x.key: _get(base or {}, x.key, x.default) for x in SETTINGS}


def effective_settings(d: Draft, root: Path) -> dict[str, Any]:
    """What the run will actually use: the defaults layer under the draft's own."""
    base = default_settings(root) if d.extends == "default" else dict.fromkeys(
        x.key for x in SETTINGS)
    return {**base, **{k: v for k, v in d.settings.items() if v not in (None, "")}}


# -- import -> initial draft --------------------------------------------------------


def _param_from_variable(k: str, raw: str, names: set[str]) -> Param | None:
    """A first-guess parameter row for a Maestro design variable (None: not numeric / not in
    the netlist): count- or switch-like variables are fixed, the rest searched in
    `value/3 .. value*3` (log when positive). Always flagged for review."""
    v = _num(raw)
    if v is None or k not in names:
        return None
    countlike = float(v).is_integer() and abs(v) < 1000 and not k.endswith(("_um", "_fF", "_pH"))
    if _FIXED_HINT.match(k) or countlike:
        return Param(k, "fixed", value=v, note=f"Maestro value {v:g}", guessed=True)
    lo, hi, scale = (v / 3, v * 3, "log") if v > 0 else (
        (-1.0, 1.0, "linear") if v == 0 else (v * 3, v / 3, "linear"))
    return Param(k, "search", scale, float(f"{lo:.6g}"), float(f"{hi:.6g}"), value=v,
                 note=f"Maestro value {v:g}", guessed=True)


def _measurement_from_output(
    o: dict, test: str = "", netlist: str | Hierarchy | None = None
) -> Measurement | None:
    """A measurement row for a Maestro output (None: unnamed outputs / waveform labels like
    `v /g1; tran (V)`). Untranslatable expressions come in disabled with the reason."""
    n, expr = o.get("name"), o.get("expr") or ""
    if not n or check_name(n):
        return None
    norm = normalize_expr(expr, netlist)
    return Measurement(n, norm.expr, None, " ".join(expr.split()), list(norm.problems),
                       enabled=not norm.problems, test=test)


def _outputs_of_all_tests(imp: MaestroImport, taken: set[str] | None = None) -> list[Measurement]:
    """The measurements of every imported test, each tagged with its test. A name an earlier
    test already uses (Maestro names outputs per test) is prefixed with its test's name, so
    measurement names stay unique across the campaign."""
    taken = set(taken or ())
    out: list[Measurement] = []
    sources = [("", imp.outputs, imp.netlist_text),
               *((t.name, t.outputs, t.netlist_text) for t in imp.extra)]
    for test, outputs, text in sources:
        hier = Hierarchy(text)          # a pin current is named by the test's own netlist
        for o in outputs:
            m = _measurement_from_output(o, test, hier)
            if m is None:
                continue
            if m.name in taken and test:
                m = _measurement_from_output({**o, "name": f"{test}_{m.name}"}, test, hier)
                if m is None or m.name in taken:
                    continue
            taken.add(m.name)
            out.append(m)
    return out


#: what a *new* campaign starts with so that a trial missing a metric (a dead oscillator, an
#: unlocked pss) still teaches the model: our node with every dimension modelled (`d: all`, i.e.
#: plain constrained logEI), a validity GP that steers away from points that fail to measure, and
#: the floored metrics left out of each metric's GP. Written explicitly into the config and
#: changeable in the run settings; existing configs are never touched.
NEW_CAMPAIGN_SETTINGS: dict[str, Any] = {
    "bo.strategy": "dropout", "bo.acqf": "logei", "bo.floored": "drop",
    "bo.dropout.d": "all", "bo.dropout.validity": "gp", "bo.dropout.when_infeasible": "pof",
    "survey_target_feasible": 1,
}


@dataclass(frozen=True)
class Preset:
    """A named bundle of run settings for the New tab's preset dropdown. Only `PRESET_KEYS` are
    touched; everything else (trials, survey, simulator, ...) stays as it is."""

    label: str
    help: str
    #: setting key -> value, or a function of the number of searched parameters D; a key that
    #: is absent / None is cleared (blank = inherit the default)
    settings: dict[str, Any]


#: the settings a preset sets or clears
PRESET_KEYS: tuple[str, ...] = (
    "bo.strategy", "bo.acqf", "bo.floored", "bo.dropout.d", "bo.dropout.fill",
    "bo.dropout.select", "bo.dropout.validity", "bo.dropout.when_infeasible",
)

PRESETS: dict[str, Preset] = {
    "default": Preset(
        "Default",
        "What a new campaign starts with: plain constrained logEI (`d: all`) run through the "
        "dropout node, so that failed or missing measurements still teach the model (validity "
        "GP, floored metrics left out of it). It is the right control arm and the safe choice on "
        "a low-dimensional circuit, where plain BO and TuRBO reached the best optima; on "
        "high-dimensional circuits random dropout (the Fast preset) did better, and the kernel "
        "prior can matter a lot for plain BO (`kernel: old_prior`).",
        {k: v for k, v in NEW_CAMPAIGN_SETTINGS.items() if k in PRESET_KEYS},
    ),
    "fast": Preset(
        "Fast",
        "Random dropout: a third of the dimensions modelled per step (`d` = D / 3), the rest "
        "copied from the incumbent (`fill: best`), the dimensions picked at random (`select: "
        "random`). It beat plain BO on the high-dimensional circuits tried (D of 12 and more, "
        "2-10 seeds): better optima (by less against `kernel: old_prior`) and, on the LDO and "
        "the amplifier, 8-20 times more feasible points. On the 8-parameter OTA it ended 8-12 % "
        "short of plain BO and TuRBO. The GPs are smaller, but a BO step is not always faster "
        "than Ax's own node. Run a plain-BO control with the same seeds.",
        {**{k: v for k, v in NEW_CAMPAIGN_SETTINGS.items() if k in PRESET_KEYS},
         "bo.dropout.d": "third", "bo.dropout.fill": "best", "bo.dropout.select": "random"},
    ),
}


def preset_settings(name: str, n_search: int) -> dict[str, Any]:
    """The preset's values for every `PRESET_KEYS` entry (None = clear to the default), with
    D = `n_search` searched parameters: `d` = max(1, round(D / 3)) for the "third" rule."""
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}: {sorted(PRESETS)}")
    chosen = PRESETS[name].settings
    out: dict[str, Any] = {}
    for key in PRESET_KEYS:
        v = chosen.get(key)
        if v == "third":
            v = max(1, round(n_search / 3))
        out[key] = v
    return out


def apply_preset(d: Draft, name: str) -> dict[str, Any]:
    """Set the preset's settings on `d` (clearing the ones it leaves to the default); returns
    what was applied. D is the number of searched parameters of `d`."""
    n_search = sum(p.role == "search" for p in d.params)
    values = preset_settings(name, n_search)
    for key, v in values.items():
        if v is None:
            d.settings.pop(key, None)
        else:
            d.settings[key] = v
    return values


def apply_min_lengths(d: Draft, netlist_text: str, names: set[str] | None = None,
                      root: Path | None = None) -> list[str]:
    """First-guess lower bounds for length variables: a *searched, still guessed* `l_*_um`
    (the import gives only a value, not a range) starts at the smallest L the PDK allows for
    the device(s) the netlist puts it on, instead of `value / 3`. Needs the technology data
    (`tech/<node>/cdf_limits.json`); without it, or for an unknown device, nothing changes.
    `names` restricts it to those parameters. Returns the parameters changed."""
    lim = cdf_limits(root)
    changed: list[str] = []
    for p in d.params:
        if (p.role != "search" or not p.guessed or not p.name.startswith("l_")
                or not p.name.endswith("_um") or (names is not None and p.name not in names)
                or p.lo is None or p.hi is None):
            continue
        mins = [lim[m]["l"][0] for m in netlist_device_models(netlist_text, p.name) if m in lim]
        lo = float(f"{max(mins) * 1e6:.6g}") if mins else None
        if lo is not None and 0 < lo < p.hi and lo != p.lo:
            p.lo = lo
            p.note = f"{p.note}; lower bound = PDK minimum L".lstrip("; ")
            changed.append(p.name)
    return changed


def initial_draft(imp: MaestroImport, root: Path) -> Draft:
    """Guess a first draft from a Maestro import: which variables are searched
    (everything numeric that the netlist declares, except count / switch-like
    ones, which are fixed), value/3 .. value*3 bounds, and the measurements with
    their expressions translated. Everything guessed is flagged for review."""
    names = parameter_names(imp.netlist_text)
    for t in imp.extra:
        names |= parameter_names(t.netlist_text)
    params = [p for k, raw in imp.variables.items() if (p := _param_from_variable(k, raw, names))]
    meas = _outputs_of_all_tests(imp)
    constraints = []
    for mname, text in imp.specs.items():
        m = re.match(r"\s*(<=|>=|<|>)\s*(\S+)", text)
        bound = _num(m[2]) if m else None
        if m and bound is not None and any(x.name == mname and x.enabled for x in meas):
            constraints.append(Constraint(mname, "<=" if m[1].startswith("<") else ">=", bound))
    d = Draft(
        name=imp.name, source=imp.source, test=imp.test, netlist=imp.netlist_rel, params=params,
        extra_tests=[TestNetlist(t.name, t.netlist_rel) for t in imp.extra],
        measurements=meas, constraints=constraints,
        nominal={p.name: p.value for p in params if p.value is not None},
        reference=dict(imp.reference), maestro_specs=dict(imp.specs),
        settings=dict(NEW_CAMPAIGN_SETTINGS),
    )
    apply_min_lengths(d, imp.netlist_text, root=root)
    # operating points by default: the run adds the `dcOpInfo` line itself if the netlist lacks it
    add_operating_points(d, imp.netlist_text, base_dir=(root / imp.netlist_rel).parent)
    return d


def merge_reload(d: Draft, imp: MaestroImport, old_netlist_text: str, root: Path) -> dict[str, Any]:
    """Fold a fresh Maestro export into an existing draft, keeping every edit: the netlist /
    Maestro reference values / specs are updated; variables, outputs and MOS devices the draft
    does not know yet are *added* (flagged for review, like an import); nothing the user set is
    changed or removed. Returns what happened, for the message:
    `netlist_changed`, `new_vars`, `new_meas`, `new_op`, `gone_vars` (set in the draft, no longer
    declared by the netlist -- validation will flag them)."""
    new_names, old_names = parameter_names(imp.netlist_text), parameter_names(old_netlist_text)
    for t in imp.extra:
        new_names |= parameter_names(t.netlist_text)
    known = ({p.name for p in d.params} | {g.width for g in d.gmid_groups}
             | {x for f in d.fingers for x in (f.total, f.wf, f.nf)} | set(d.drop))
    new_vars = []
    for k, raw in imp.variables.items():
        if k in known:
            continue
        p = _param_from_variable(k, raw, new_names)
        if p is not None:
            d.params.append(p)
            if p.value is not None:
                d.nominal[p.name] = p.value
            new_vars.append(k)
    apply_min_lengths(d, imp.netlist_text, set(new_vars), Path(root))
    have_tests = {t.name for t in d.extra_tests}
    d.extra_tests += [TestNetlist(t.name, t.netlist_rel) for t in imp.extra
                      if t.name not in have_tests]
    have = {m.name for m in d.measurements}
    new_meas = []
    for m in _outputs_of_all_tests(imp):
        if m.name not in have and not any(
            m.name == derived_name(c.fn, c.metric) for c in d.constraints if c.fn
        ):
            d.measurements.append(m)
            have.add(m.name)
            new_meas.append(m.name)
    # a measurement translated by an older importer and not edited since (its expression is still
    # exactly that translation) is re-translated with what the netlist now tells us -- e.g. a
    # sub-circuit pin current that was guessed as `I0.VDD:p` and is really `I0:4`
    hiers = {"": Hierarchy(imp.netlist_text),
             **{t.name: Hierarchy(t.netlist_text) for t in imp.extra}}
    fixed_meas: list[str] = []
    for m in d.measurements:
        if not m.maestro_expr or m.expr != normalize_expr(m.maestro_expr).expr:
            continue
        better = normalize_expr(m.maestro_expr, hiers.get(m.test, hiers[""])).expr
        if better != m.expr:
            m.expr = better
            fixed_meas.append(m.name)
    added_op, _ = add_operating_points(
        d, imp.netlist_text, base_dir=(Path(root) / imp.netlist_rel).parent)
    d.reference, d.maestro_specs = dict(imp.reference), dict(imp.specs)
    d.source, d.test = imp.source, imp.test
    gone = sorted(
        p.name for p in d.params
        if p.role in ("search", "fixed") and p.name in old_names and p.name not in new_names
        and p.name not in {f.wf for f in d.fingers} | {f.nf for f in d.fingers}
    )
    return {
        "netlist_changed": imp.netlist_text != old_netlist_text,
        "new_vars": new_vars, "new_meas": new_meas, "new_op": added_op, "gone_vars": gone,
        "fixed_meas": fixed_meas,
    }


# -- draft <-> config -----------------------------------------------------------------


def objective_string(d: Draft) -> str:
    if d.objective_raw:
        return d.objective_raw
    if not d.objective_metric:
        return ""
    return d.objective_metric if d.objective_dir == "max" else f"-1 * {d.objective_metric}"


#: Operators that can wrap a constraint / objective metric: name -> (OCEAN template of `{x}`,
#: forward, inverse, domain of the metric). A constraint `fosc >= 11e9` with `log` becomes the
#: derived measurement `log_fosc = log(fosc)` and the constraint `log_fosc >= ln(11e9)`: the
#: bound is typed in the metric's own units and converted (`abs` keeps its units: |metric|).
TRANSFORMS: dict[str, tuple[str, Any, Any, str]] = {
    "log": ("log({x})", math.log, math.exp, "positive"),
    "log10": ("log10({x})", math.log10, lambda v: 10.0**v, "positive"),
    "db20": ("20 * log10({x})", lambda v: 20.0 * math.log10(v), lambda v: 10.0 ** (v / 20.0),
             "positive"),
    "sqrt": ("sqrt({x})", math.sqrt, lambda v: v * v, "nonnegative"),
    "abs": ("abs({x})", abs, lambda v: v, "any"),
}
_DOMAIN_OK = {"positive": lambda v: v > 0, "nonnegative": lambda v: v >= 0, "any": lambda _v: True}


def derived_name(fn: str, metric: str) -> str:
    return f"{fn}_{metric}"


def transform_value(fn: str, value: float) -> float | None:
    """`fn(value)`, or `None` when `value` is outside the operator's domain."""
    _tpl, fwd, _inv, domain = TRANSFORMS[fn]
    if not math.isfinite(value) or not _DOMAIN_OK[domain](value):
        return None
    return float(fwd(value))


def floored_mode(d: Draft, root: Path | None = None) -> str:
    """`bo.floored` as the run will see it (`keep` | `drop`)."""
    eff = effective_settings(d, root) if root is not None else d.settings
    return str(eff.get("bo.floored") or "keep")


_SENTINELS = (1e30, -1e30, 1e-30, 0.0)


def objective_floor_auto(d: Draft, root: Path | None = None) -> float | None:
    """The failure floor the tool supplies for an unconstrained objective metric that has none --
    only when `bo.floored: drop`, where a floor is just the marker of "not measured" and its value
    never reaches the model. It is the worst value the objective (after its operator) can take:
    +1e30 to minimise, -1e30 to maximise, or 1e-30 / 0 where an operator such as log, sqrt or abs
    needs a positive / non-negative / non-flipping input. `None`: not applicable."""
    name = d.objective_metric
    if not name or d.objective_raw or floored_mode(d, root) != "drop":
        return None
    m = next((x for x in d.measurements if x.name == name and x.enabled), None)
    if m is None or m.floor is not None or any(c.metric == name for c in d.constraints):
        return None
    fn = d.objective_fn if d.objective_fn in TRANSFORMS else None
    scored = [(c, transform_value(fn, c) if fn else c) for c in _SENTINELS]
    scored = [(c, v) for c, v in scored if v is not None]
    if not scored:
        return None
    pick = max if d.objective_dir != "max" else min
    return pick(scored, key=lambda cv: cv[1])[0]


def _expand_transforms(
    d: Draft, auto_floor: float | None = None,
) -> tuple[list[Measurement], list[str], str, dict[str, dict[str, str]]]:
    """Materialise the operators: the measurement list with a derived measurement per
    transformed metric, the constraint strings and objective string that refer to those
    names, and the `transforms` record that lets a loaded config show them as operators."""
    meas = list(d.measurements)
    if auto_floor is not None:  # a copy: the draft keeps its blank floor
        meas = [dataclasses.replace(m, floor=auto_floor, floor_auto=True)
                if m.name == d.objective_metric else m for m in meas]
    by = {m.name: m for m in meas}
    record: dict[str, dict[str, str]] = {}

    def need(fn: str, metric: str) -> str:
        name = derived_name(fn, metric)
        if name not in record:
            base = by.get(metric)
            floor = transform_value(fn, base.floor) if base and base.floor is not None else None
            if name not in by:  # a clash with a hand-made measurement is reported by validate()
                by[name] = Measurement(name, TRANSFORMS[fn][0].format(x=metric), floor,
                                       test=base.test if base else "")
                meas.append(by[name])
            record[name] = {"fn": fn, "of": metric}
        return name

    cons = []
    for c in d.constraints:
        if c.fn in TRANSFORMS and c.metric:
            bound = transform_value(c.fn, c.bound)
            cons.append(f"{need(c.fn, c.metric)} {c.op} {c.bound if bound is None else bound:.10g}")
        else:
            cons.append(f"{c.metric} {c.op} {float(c.bound)!r}")  # shortest exact: no rounding
    if d.objective_fn in TRANSFORMS and d.objective_metric and not d.objective_raw:
        name = need(d.objective_fn, d.objective_metric)
        obj = name if d.objective_dir == "max" else f"-1 * {name}"
    else:
        obj = objective_string(d)
    return meas, cons, obj, record


def nominal_seed(d: Draft) -> dict[str, float] | None:
    """Maestro's nominal design as a survey seed (`seed_points`): one value per searched parameter
    (a combined total width is the nominal finger width x count). `None` unless every searched
    parameter has a nominal inside its bounds -- a seed must be a complete, in-range design."""
    tot = {f.total: (f.wf, f.nf) for f in d.fingers}
    point: dict[str, float] = {}
    for p in d.params:
        if p.role != "search":
            continue
        v = d.nominal.get(p.name, p.value)
        if v is None and p.name in tot:
            w0, n0 = (d.nominal.get(x) for x in tot[p.name])
            v = w0 * n0 if w0 is not None and n0 is not None else None
        if v is None or p.lo is None or p.hi is None or not p.lo <= v <= p.hi:
            return None
        point[p.name] = float(f"{v:.10g}")
    return point or None


def to_config(d: Draft, root: Path | None = None) -> dict[str, Any]:
    """The campaign YAML as a dict (what `load_config` + `bopac-run` consume)."""
    if d.extends == "default":
        defaults = default_settings(root) if root is not None else {
            x.key: x.default for x in SETTINGS}
    else:  # standalone / another base: nothing is inherited from default.yaml
        defaults = dict.fromkeys(x.key for x in SETTINGS)
    cfg: dict[str, Any] = {"extends": d.extends} if d.extends else {}
    cfg["problem"] = "spec"
    cfg["trials"] = d.settings.get("trials", defaults["trials"] or 150)
    strategy = d.settings.get("bo.strategy") or defaults.get("bo.strategy") or "mbm"
    for x in SETTINGS[1:]:
        v = d.settings.get(x.key)
        if v is None or v == "" or x.key == "seed_nominal":  # (not a config key: see below)
            continue  # explicit overrides only (even if == default)
        if x.key.startswith("bo.dropout.") and strategy != "dropout":
            continue  # BoConfig rejects a dropout block under another strategy
        _put(cfg, x.key, v)
    all_meas, cons, obj, transforms = _expand_transforms(d, objective_floor_auto(d, root))
    if obj:
        cfg["objective"] = obj
    if cons:
        cfg["outcome_constraints"] = cons
    cfg = deep_merge(cfg, d.extra)  # unmodelled keys, merged *into* shared blocks (viz:, bo:)

    spec: dict[str, Any] = {"name": d.name, "netlist": d.netlist}
    if d.extra_tests:   # further Maestro tests of the same testbench
        spec["tests"] = [{"name": t.name, "netlist": t.netlist} for t in d.extra_tests]
    if d.source:  # where it came from, so the New tab can reload it from Maestro later
        spec["maestro"] = {"source": d.source, **({"test": d.test} if d.test else {})}
    spec["parameters"] = [
        {"name": p.name, "bounds": [p.lo, p.hi], **({"scale": "log"} if p.scale == "log" else {})}
        for p in d.params if p.role == "search"
    ]
    derived = {p.name: p.expr for p in d.params if p.role == "derived" and p.expr}
    if derived:
        spec["derived"] = derived
    if d.fingers:
        spec["fingers"] = {
            f.total: [f.wf, f.nf, *([f.um] if f.um is not None else [])] for f in d.fingers
        }
    if d.gmid_groups:
        groups = []
        for g in d.gmid_groups:
            row: dict[str, Any] = {"name": g.name}
            if g.like:
                row["like"] = g.like
            else:
                row |= {"lut": g.lut, "gmid": _scalar(g.gmid), "l": _scalar(g.l)}
                if g.vds is not None:
                    row["vds"] = g.vds
            row |= {"current": _scalar(g.current), "width": g.width}
            if g.unit != "uA":
                row["unit"] = g.unit
            groups.append(row)
        gm: dict[str, Any] = {"vds_frac": d.gmid_vds_frac,
                              "w_bounds_um": list(d.gmid_w_bounds), "groups": groups}
        if d.gmid_vdd is not None:
            gm = {"vdd": d.gmid_vdd, **gm}
        spec["gmid"] = gm
    drop = list(d.drop)
    nl = Path(root) / d.netlist if root is not None and d.netlist else None
    if nl is not None and nl.is_file():
        drop += sorted(auto_drop(d, nl.read_text()) - set(drop))
    if drop:
        spec["drop"] = drop
    fixed = {p.name: p.value for p in d.params if p.role == "fixed" and p.value is not None}
    if fixed:
        spec["fixed"] = fixed
    notes = {p.name: p.note for p in d.params if p.note}
    if notes:
        spec["notes"] = notes
    if d.nominal:
        spec["nominal"] = dict(d.nominal)
    if d.reference:
        spec["reference"] = dict(d.reference)
    spec["measurements"] = [
        {"name": m.name, "expr": m.expr, **({"floor": m.floor} if m.floor is not None else {}),
         **({"floor_auto": True} if m.floor_auto else {}),
         **({"test": m.test} if m.test and m.test != primary_test(d) else {})}
        for m in all_meas if m.enabled
    ]
    if transforms:
        spec["transforms"] = transforms
    spec.update(d.spec_extra)
    if d.settings.get("seed_nominal") is False:
        spec["seed_nominal"] = False  # switched off: remembered, and no seed is written
    elif "seed_points" not in cfg and (seed := nominal_seed(d)):
        # Maestro's own design is known to work: simulate it with the survey so a random survey
        # that finds nothing alive (a VCO whose oscillation never starts) still has a valid anchor
        cfg["seed_points"] = [seed]
        spec["seed_nominal"] = True
    cfg["spec"] = spec
    return cfg


def _scalar(v: str) -> float | str:
    """A group field that is a number stays a number in the YAML."""
    f = _num(v) if isinstance(v, str) and re.fullmatch(r"[-+0-9.eE]+", v.strip()) else None
    return f if f is not None else v


def from_config(cfg: dict[str, Any], *, name: str | None = None) -> Draft:
    """A `Draft` from a (merged or raw) `problem: spec` config dict. Unmodelled
    keys are kept in `extra` / `spec_extra`."""
    cfg = copy.deepcopy(cfg)
    if cfg.get("problem") != "spec":
        raise ValueError("not a `problem: spec` config")
    spec = dict(cfg.pop("spec"))
    d = Draft(name=name or spec.get("name", ""), netlist=spec.pop("netlist", ""),
              created_by_tool=False)
    spec.pop("name", None)
    for p in spec.pop("parameters", []):
        lo, hi = p["bounds"]
        d.params.append(Param(p["name"], "search", p.get("scale", "linear"), lo, hi))
    for k, expr in (spec.pop("derived", None) or {}).items():
        d.params.append(Param(k, "derived", expr=str(expr)))
    for k, v in (spec.pop("fixed", None) or {}).items():
        d.params.append(Param(k, "fixed", value=float(v)))
    notes = spec.pop("notes", None) or {}
    for p in d.params:
        p.note = str(notes.get(p.name, ""))
    for tot, row in (spec.pop("fingers", None) or {}).items():
        d.fingers.append(Finger(tot, row[0], row[1], float(row[2]) if len(row) > 2 else None))
    gm = spec.pop("gmid", None) or {}
    d.gmid_vdd = gm.get("vdd")
    d.gmid_vds_frac = float(gm.get("vds_frac", 0.33))
    d.gmid_w_bounds = tuple(gm.get("w_bounds_um", (0.05, 5000.0)))  # type: ignore[assignment]
    for g in gm.get("groups", []):
        d.gmid_groups.append(GmidGroup(
            name=g["name"], width=g["width"], current=str(g["current"]), lut=g.get("lut", ""),
            gmid=str(g.get("gmid", "")), l=str(g.get("l", "")), like=g.get("like", ""),
            unit=g.get("unit", "uA"), vds=g.get("vds")))
    maestro = spec.pop("maestro", None) or {}
    d.source, d.test = str(maestro.get("source", "")), str(maestro.get("test", ""))
    d.drop = list(spec.pop("drop", None) or [])
    seed_flag = spec.pop("seed_nominal", None)  # None: never written; else `seed_points` is ours
    seed_made = seed_flag is not None
    if seed_flag is False:
        d.settings["seed_nominal"] = False
    d.nominal = {k: float(v) for k, v in (spec.pop("nominal", None) or {}).items()}
    d.reference = {k: float(v) for k, v in (spec.pop("reference", None) or {}).items()}
    for t in spec.pop("tests", None) or []:
        d.extra_tests.append(TestNetlist(str(t["name"]), str(t["netlist"])))
    for m in spec.pop("measurements", None) or []:
        auto = bool(m.get("floor_auto"))  # a tool-made sentinel: shown blank, re-derived on save
        on = str(m.get("test") or "")
        d.measurements.append(Measurement(
            m["name"], str(m["expr"]), None if auto else m.get("floor"),
            test="" if on == primary_test(d) else on))
    d.spec_extra = spec

    obj = str(cfg.pop("objective", "") or "")
    if (m := _MIN_OBJ.match(obj)):
        d.objective_metric, d.objective_dir = m[1], "min"
    elif (m := _MAX_OBJ.match(obj)):
        d.objective_metric, d.objective_dir = m[1], "max"
    else:
        d.objective_raw = obj  # multi-objective / expression: kept verbatim
    for c in cfg.pop("outcome_constraints", None) or []:
        m = _CONSTRAINT.match(str(c))
        if m:
            d.constraints.append(Constraint(m[1], m[2], float(m[3])))
        else:
            d.extra.setdefault("_unparsed_constraints", []).append(str(c))
    _restore_transforms(d)
    d.extends = cfg.pop("extends", None)
    cfg.pop("problem", None)
    for x in SETTINGS:
        found = _get(cfg, x.key, _MISSING)
        if found is _MISSING:
            continue
        if x.kind == "list" and not (
            isinstance(found, (list, tuple)) and all(isinstance(i, str) for i in found)
        ):
            continue  # e.g. viz.contour as explicit [x, y] pairs: kept verbatim in `extra`
        d.settings[x.key] = found
        _pop(cfg, x.key)
    if seed_made:
        cfg.pop("seed_points", None)
    unparsed = d.extra.pop("_unparsed_constraints", None)
    d.extra = dict(cfg)
    if unparsed:
        d.extra["outcome_constraints_extra"] = unparsed  # not representable: validate flags it
    return d


def load_draft(path: Path) -> Draft:
    """A draft from a config file, read *raw* (not merged with its `extends:`
    layer, so inherited defaults are not copied into the file on re-save)."""
    path = Path(path)
    d = from_config(yaml.safe_load(path.read_text()) or {}, name=path.stem)
    d.created_by_tool = path.read_text().startswith(HEADER)
    return d


def _restore_transforms(d: Draft) -> None:
    """Undo `_expand_transforms` for a loaded config: a derived measurement recorded in
    `spec.transforms` (and still carrying the generated expression) folds back into an
    operator on the constraint / objective that uses it."""
    record = d.spec_extra.pop("transforms", None) or {}
    by = {m.name: m for m in d.measurements}
    folded: dict[str, tuple[str, str]] = {}
    for name, info in record.items():
        fn, of = info.get("fn"), info.get("of")
        m = by.get(name)
        if fn in TRANSFORMS and of and m is not None and (
            " ".join(m.expr.split()) == TRANSFORMS[fn][0].format(x=of)
        ):
            folded[name] = (fn, of)
    d.measurements = [m for m in d.measurements if m.name not in folded]
    for c in d.constraints:
        if c.metric in folded:
            fn, of = folded[c.metric]
            c.metric, c.fn = of, fn
            c.bound = float(TRANSFORMS[fn][2](c.bound))
    if d.objective_metric in folded:
        d.objective_fn, d.objective_metric = folded[d.objective_metric]
    kept = {k: v for k, v in record.items() if k not in folded}
    if kept:
        d.spec_extra["transforms"] = kept


# -- serialisation --------------------------------------------------------------------


_PLAIN = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_YAML_WORDS = {"true", "false", "null", "yes", "no", "on", "off", "y", "n", "~"}


def _flow(o: Any) -> str:
    """Compact YAML flow notation: plain keys / words, quoted only when needed,
    floats in their shortest exact form. Parses back to exactly `o`."""
    if isinstance(o, dict):
        return "{" + ", ".join(f"{_flow(k)}: {_flow(v)}" for k, v in o.items()) + "}"
    if isinstance(o, (list, tuple)):
        return "[" + ", ".join(_flow(x) for x in o) + "]"
    if isinstance(o, str):
        return o if _PLAIN.match(o) and o.lower() not in _YAML_WORDS else json.dumps(o)
    if isinstance(o, bool):
        return "true" if o else "false"
    if isinstance(o, float):
        if not math.isfinite(o):
            raise ValueError(f"cannot write {o!r} to YAML")
        r = repr(o)
        # PyYAML (YAML 1.1) reads `1e-09` as a *string*: it wants `1.0e-09`
        return r.replace("e", ".0e") if "e" in r and "." not in r.split("e")[0] else r
    return json.dumps(o)


def to_yaml(d: Draft, root: Path | None = None) -> str:
    """The config as YAML text. Hand-laid-out (flow rows, `# REVIEW` flags on what
    was guessed on import) but always `yaml.safe_load`-equal to `to_config`."""
    cfg = to_config(d, root)
    spec = cfg.pop("spec")
    L = [HEADER if d.created_by_tool else "# edited with the board's New tab",
         f"# source: Maestro {d.source}, test {d.test!r}" if d.source else "# source: (YAML)"]
    if "extends" in cfg:
        L.append(f"extends: {_flow(cfg.pop('extends'))}")
    cfg.pop("problem")
    L.append("problem: spec")
    first = [x.key for x in SETTINGS if "." not in x.key]
    L += [f"{k}: {_flow(cfg.pop(k))}" for k in first if k in cfg]
    if "bo" in cfg:
        L.append(f"bo: {_flow(cfg.pop('bo'))}")
    if "viz" in cfg:
        L.append(f"viz: {_flow(cfg.pop('viz'))}")
    if "objective" in cfg:
        L.append(f"objective: {_flow(cfg.pop('objective'))}")
    elif d.created_by_tool:
        L.append('# REVIEW: objective not set -- e.g. objective: "-1 * <metric>" (-1 * = minimise)')
    if "outcome_constraints" in cfg:
        L.append("outcome_constraints:")
        L += [f"  - {_flow(c)}" for c in cfg.pop("outcome_constraints")]
    for h, txt in d.maestro_specs.items():
        L.append(f"#   Maestro spec on {h}: {txt}")
    L += [f"{k}: {_flow(v)}" for k, v in cfg.items()]  # unmodelled keys, kept verbatim
    L += ["", "spec:", f"  name: {spec['name']}", f"  netlist: {_flow(spec['netlist'])}",
          "  parameters:"]
    flag = {p.name: p for p in d.params}
    for row in spec["parameters"]:
        p = flag.get(row["name"])
        tail = "   # REVIEW bounds (guessed)" if p and p.guessed else ""
        L.append(f"    - {_flow(row)}{tail}")
    for key in ("derived", "fingers", "drop", "fixed"):
        if key in spec:
            L.append(f"  {key}: {_flow(spec[key])}")
    if "gmid" in spec:
        gm = spec["gmid"]
        L.append("  gmid:")
        for k in ("vdd", "vds_frac", "w_bounds_um"):
            if k in gm:
                L.append(f"    {k}: {_flow(gm[k])}")
        L.append("    groups:")
        L += [f"      - {_flow(g)}" for g in gm["groups"]]
    if "notes" in spec:
        L.append("  notes:   # your comments on parameters")
        L += [f"    {_flow(k)}: {_flow(v)}" for k, v in spec["notes"].items()]
    for key in ("nominal", "reference"):
        if key in spec:
            L.append(f"  {key}:")
            L += [f"    {k}: {_flow(float(v))}" for k, v in spec[key].items()]
    L.append("  measurements:")
    mby = {m.name: m for m in d.measurements}
    for row in spec["measurements"]:
        m = mby.get(row["name"])
        tail = ""
        if m and m.maestro_expr and " ".join(m.maestro_expr.split()) != row["expr"]:
            tail = f"   # maestro: {m.maestro_expr[:100]}"
        L.append(f"    - {_flow(row)}{tail}")
    for m in d.measurements:
        if m.problems:
            L.append(f"    # UNTRANSLATED {m.name}: {m.maestro_expr}   ({'; '.join(m.problems)})")
    for k, v in spec.items():
        if k not in {"name", "netlist", "parameters", "derived", "fingers", "drop", "fixed", "gmid",
                     "nominal", "reference", "measurements", "notes"}:
            L.append(f"  {k}: {_flow(v)}")
    return "\n".join(L) + "\n"


# -- (de)serialisation to plain dicts (the board keeps a draft in a dcc.Store) ------------------


def primary_test(d: Draft) -> str:
    """The primary Maestro test's name as the config records it (`maestro.test`; a spec without
    one calls it `main`)."""
    return d.test or "main"


def test_names(d: Draft) -> list[str]:
    return [primary_test(d), *(t.name for t in d.extra_tests)]


def _validate_tests(d: Draft, root: Path | None, final_names: set[str]) -> list[Issue]:
    """Checks for a campaign with more than one Maestro test: names, netlists, which test each
    measurement is on, and that no measurement reads another test's metric."""
    out: list[Issue] = []
    if not d.extra_tests:
        return out
    names = test_names(d)
    seen: set[str] = set()
    for t in d.extra_tests:
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", t.name):
            out.append(Issue("error", f"test {t.name}", "use letters, digits, _ . - only"))
        if t.name in seen or t.name == primary_test(d):
            out.append(Issue("error", f"test {t.name}", "defined twice"))
        seen.add(t.name)
        if root is not None:
            path = Path(root) / t.netlist
            if not path.is_file():
                out.append(Issue("error", f"test {t.name}", f"netlist {t.netlist} not found"))
            else:
                missing = sorted(final_names - parameter_names(path.read_text()))
                out.extend(Issue(
                    "error", f"test {t.name}", f"{n!r} is handed to the netlist but this "
                    "test's `parameters` statement does not declare it") for n in missing)
    on = {m.name: (m.test or primary_test(d)) for m in d.measurements if m.enabled}
    out.extend(Issue("error", f"measurement {m.name}", f"test {m.test!r} is not one of {names}")
               for m in d.measurements if m.enabled and (m.test or primary_test(d)) not in names)
    out.extend(Issue("error", f"test {tn}", "has no enabled measurement (drop the test or "
                     "measure something on it)") for tn in names if tn not in set(on.values()))
    expr_of = {m.name: m.expr for m in d.measurements if m.enabled}
    for mname, expr in expr_of.items():
        refs = sorted((set(re.findall(r"[A-Za-z_]\w*", expr)) & set(on)) - {mname})
        out.extend(Issue(
            "error", f"measurement {mname}",
            f"reads {ref!r}, which is measured on test {on[ref]!r} (a measurement is "
            f"evaluated on its own test's results: {on[mname]!r})")
            for ref in refs if on[ref] != on[mname])
    return out


def draft_to_dict(d: Draft) -> dict[str, Any]:
    return asdict(d)


def draft_from_dict(x: dict[str, Any]) -> Draft:
    """Inverse of `draft_to_dict` (JSON round trip safe: lists become tuples where needed)."""
    x = dict(x)
    x["params"] = [Param(**p) for p in x.get("params", [])]
    x["fingers"] = [Finger(**f) for f in x.get("fingers", [])]
    x["gmid_groups"] = [GmidGroup(**g) for g in x.get("gmid_groups", [])]
    x["measurements"] = [Measurement(**m) for m in x.get("measurements", [])]
    x["extra_tests"] = [TestNetlist(**t) for t in x.get("extra_tests", [])]
    x["constraints"] = [Constraint(**c) for c in x.get("constraints", [])]
    x["gmid_w_bounds"] = tuple(x.get("gmid_w_bounds", (0.05, 5000.0)))
    return Draft(**x)


# -- gm/ID helpers ---------------------------------------------------------------------


def list_luts(root: Path) -> list[str]:
    """gm/ID lookup tables under `<root>/lut/` (built by `bopac-gmid`)."""
    from bopac.tech import lut_dir

    d = Path(root) / "lut"
    if not d.is_dir():   # the technology's tables (BOPAC_TECH / BOPAC_TECH_DIR)
        d = lut_dir(Path(root)) or d
    return sorted(f"lut/{p.name}" for p in d.glob("*.h5")) if d.is_dir() else []


def _split_names(wf: str) -> tuple[str, str, str]:
    """`wf_n_um` -> (stem `n_um`, base `n`, unit `_um`)."""
    stem = wf.removeprefix("wf_")
    base = re.sub(r"_(um|nm)$", "", stem)
    return stem, base, stem[len(base):]


def suggest_finger_count(params: list[Param], wf: str) -> str | None:
    """The finger-count variable that belongs to `wf` by naming (`wf_n_um` -> `nf_n_um` /
    `nf_n`), if the draft has one."""
    names = {p.name for p in params}
    stem, base, _unit = _split_names(wf)
    return next((n for n in (f"nf_{stem}", f"nf_{base}") if n in names), None)


def _geomean(lo: float, hi: float) -> float:
    return math.sqrt(lo * hi) if lo > 0 and hi > 0 else (lo + hi) / 2


def combine_fingers(
    d: Draft, wf: str, nf: str | None = None, *, finger_um: float | None = None
) -> str:
    """Combine a per-finger width variable and a finger-count variable into ONE searched
    total width. `wf` / `nf` stop being parameters; a new `w_<x>` parameter (total width,
    um, log scale) takes their place and each trial splits it back into
    `n = max(1, round(W / finger_um))` fingers of `W / n` (`bopac.sizing.split_fingers`) --
    the search space stays continuous and the finger count never has to be a BO variable.

    Bounds: the product of the two variables' Maestro values W0 gives `[W0/3, W0*3]`
    (flagged for review); if `wf` was edited by hand (not a guess) its bounds times the
    finger count are kept. `finger_um` defaults to `wf`'s own nominal value, so Maestro's
    nominal point is reproduced exactly (`W0 / wf0` fingers of width `wf0`). Returns a short
    description; raises `ValueError` for an unknown / unmatched variable."""
    by = {p.name: p for p in d.params}
    if wf not in by:
        raise ValueError(f"{wf!r} is not a parameter")
    nf = nf or suggest_finger_count(d.params, wf)
    if nf is None:
        raise ValueError(f"no `nf_{_split_names(wf)[1]}` finger-count variable next to {wf!r}: "
                         "choose it explicitly")
    if nf not in by or nf == wf:
        raise ValueError(f"{nf!r} is not a (different) parameter")
    _stem, base, unit = _split_names(wf)
    total = f"w_{base}{unit}" if wf.startswith("wf_") else f"w_{wf}"
    if total in by or any(f.total == total or {f.wf, f.nf} & {wf, nf} for f in d.fingers):
        raise ValueError(f"{wf!r} / {nf!r} are already split (or {total!r} exists)")
    wfp, nfp = by[wf], by[nf]

    def nominal(p: Param) -> float | None:
        if p.value is not None:
            return p.value
        if p.name in d.nominal:  # a loaded config keeps Maestro's values here
            return d.nominal[p.name]
        if p.lo is not None and p.hi is not None:
            return _geomean(p.lo, p.hi)
        return None

    wf0, nf0 = nominal(wfp), nominal(nfp)
    if wf0 is not None and nf0 is not None:
        w0 = wf0 * nf0
        if wfp.role == "search" and not wfp.guessed and wfp.lo is not None and wfp.hi is not None:
            lo, hi = wfp.lo * nf0, wfp.hi * nf0
        else:
            lo, hi = w0 / 3, w0 * 3
        lo, hi = float(f"{lo:.6g}"), float(f"{hi:.6g}")
        known = wfp.value is not None or wf in d.nominal
        note = f"total width = {wf} x {nf}" + (f" (Maestro {w0:.6g})" if known else "")
    else:
        w0, lo, hi, note = None, 1.0, 100.0, f"total width = {wf} x {nf} -- bounds are a guess"
    um = finger_um if finger_um is not None else (float(f"{wf0:.6g}") if wf0 else None)
    d.params = [p for p in d.params if p.name not in (wf, nf)]
    d.params.append(Param(total, "search", "log", lo, hi, value=w0, note=note, guessed=True))
    d.fingers.append(Finger(total, wf, nf, um))
    if w0 is not None:
        d.nominal[total] = w0
    for gone in (wf, nf):
        d.nominal.pop(gone, None)
    return (f"{wf} x {nf} -> total width {total} in [{lo:g}, {hi:g}] um "
            f"(finger target {um if um is not None else 'default'} um)")


def split_back(d: Draft, f: Finger) -> str | None:
    """Undo `combine_fingers` for a finger-split row that was deleted (`f` is no longer in
    `d.fingers`): the searched total width `f.total` goes and the per-finger width `f.wf`
    (searched, bounds = the total's divided by the finger count) and the count `f.nf` (fixed)
    come back, flagged for review. None when there is nothing to undo (the total is not a
    plain parameter any more, or `wf` / `nf` exist again)."""
    by = {p.name: p for p in d.params}
    tot = by.get(f.total)
    if tot is None or tot.role != "search" or f.wf in by or f.nf in by or not f.wf or not f.nf:
        return None
    w0 = tot.value if tot.value is not None else d.nominal.get(f.total)
    if w0 is None and tot.lo is not None and tot.hi is not None:
        w0 = _geomean(tot.lo, tot.hi)
    um = f.um or None
    if w0 is not None and um is None:
        um = w0
    n = max(1, round(w0 / um)) if w0 is not None and um else 1
    wf0 = w0 / n if w0 is not None else None
    lo = float(f"{tot.lo / n:.6g}") if tot.lo is not None else 0.1
    hi = float(f"{tot.hi / n:.6g}") if tot.hi is not None else 10.0
    d.params = [p for p in d.params if p.name != f.total]
    d.params.append(Param(f.wf, "search", "log", lo, hi, value=wf0,
                          note=f"per-finger width (split of {f.total} undone)", guessed=True))
    d.params.append(Param(f.nf, "fixed", value=float(n), note="finger count", guessed=True))
    d.nominal.pop(f.total, None)
    if wf0 is not None:
        d.nominal[f.wf] = wf0
    d.nominal[f.nf] = float(n)
    return f"{f.total} -> {f.wf} in [{lo:g}, {hi:g}] um and {f.nf} = {n}"


def convert_targets(d: Draft) -> list[str]:
    """What "Convert to gm/ID" can take: the *total width* of a finger split (searched, not yet
    sized by gm/ID) -- the preferred route, combine first -- and a plain per-finger width
    `wf_<x>` that is not part of a split yet."""
    sized = {g.width for g in d.gmid_groups}
    by = {p.name: p for p in d.params}
    totals = [f.total for f in d.fingers if f.total in by and by[f.total].role == "search"
              and f.total not in sized]
    in_split = {x for f in d.fingers for x in (f.wf, f.nf)}
    plain = [p.name for p in d.params if p.role in ("search", "fixed")
             and p.name.startswith("wf") and p.name not in in_split]
    return [*totals, *plain]


def _add_gmid_group(d: Draft, base: str, unit: str, stem: str, total: str, lut: str) -> str:
    """The new gm/ID parameters (gm/ID, current, and a length if the device has none) and the
    group that produces `total`. Returns the length parameter's name."""
    by = {p.name: p for p in d.params}
    l_name = next((n for n in (f"l_{base}{unit}", f"l_{base}", f"l_{stem}") if n in by), None)
    d.params.append(Param(f"gmid_{base}", "search", "linear", 5.0, 25.0,
                          note="gm/ID (1/V)", guessed=True))
    d.params.append(Param(f"i_{base}", "search", "log", 1.0, 100.0,
                          note="branch current (uA) -- guessed", guessed=True))
    if l_name is None:
        l_name = f"l_{base}"
        d.params.append(Param(l_name, "search", "log", 0.02, 2.0, note="length (um)", guessed=True))
    d.gmid_groups.append(GmidGroup(name=base, width=total, current=f"i_{base}", lut=lut,
                                   gmid=f"gmid_{base}", l=l_name))
    return l_name


def convert_to_gmid(d: Draft, target: str, lut: str) -> str:
    """One-step "size this device by gm/ID". `target` is either

    * the **total width of a finger split** (`w_<x>`, made by `combine_fingers` -- the
      preferred route): the searched total stops being a parameter and is *derived* from a new
      gm/ID group; the finger split that turns it into per-finger width + count is kept; or
    * a per-finger width `wf_<x>` not yet split: it is combined with its `nf_<x>` first.

    The group has its own `gmid_<x>`, the device's existing length parameter (or a new
    `l_<x>`) and a new branch-current `i_<x>`. New parameters are guessed (flagged for review);
    BO-only helpers are dropped from the netlist automatically. Returns a short description;
    raises `ValueError` if the target cannot be converted."""
    by = {p.name: p for p in d.params}
    if target in {f.total for f in d.fingers}:  # the finger split already exists
        p = by.get(target)
        if p is None or p.role != "search":
            raise ValueError(f"{target!r} is not a searched total width")
        if any(g.width == target for g in d.gmid_groups):
            raise ValueError(f"{target!r} is already sized by gm/ID")
        stem = target.removeprefix("w_")
        base = re.sub(r"_(um|nm)$", "", stem)
        if any(g.name == base for g in d.gmid_groups):
            raise ValueError(f"a gm/ID group named {base!r} already exists")
        unit = stem[len(base):]
        d.params = [x for x in d.params if x.name != target]  # now derived, not searched
        d.nominal.pop(target, None)
        l_name = _add_gmid_group(d, base, unit, stem, target, lut)
        return (f"{target} (finger split kept) -> gm/ID group {base!r} "
                f"(L = {l_name}, current = i_{base} uA)")

    if target not in by:
        raise ValueError(f"{target!r} is not a parameter")
    stem, base, unit = _split_names(target)
    if any(g.name == base for g in d.gmid_groups):
        raise ValueError(f"{base!r} is already sized by gm/ID")
    nf = suggest_finger_count(d.params, target)
    if nf is None:
        raise ValueError(f"no `nf_{base}` finger-count variable next to {target!r}")
    total = f"w_{base}{unit}"
    if total in by:
        raise ValueError(f"{total!r} already exists")
    combine_fingers(d, target, nf)
    d.params = [x for x in d.params if x.name != total]  # the total is now derived from gm/ID
    d.nominal.pop(total, None)
    l_name = _add_gmid_group(d, base, unit, stem, total, lut)
    return f"{target}/{nf} -> gm/ID group {base!r} (L = {l_name}, current = i_{base} uA)"


def netlist_device_models(netlist_text: str, var: str) -> set[str]:
    """Model / master names of the netlist instances whose line mentions `var`
    (e.g. the per-finger width variable) -- `N3 (d g s b) <model> w=(wf_n_um*...)`."""
    models: set[str] = set()
    for line in netlist_text.replace("\\\n", " ").splitlines():
        m = re.match(r"^\s*\S+\s*\([^)]*\)\s+(\S+)\s+(.*)$", line)
        if m and re.search(rf"(?<![\w.]){re.escape(var)}(?![\w])", m[2]):
            models.add(m[1])
    return models


# -- operating points -----------------------------------------------------------------------

#: per-device operating-point measurements: name prefix -> (label, OCEAN expression of the
#: instance path `{i}`). The first three use the names the board's Diagnostics tab plots
#: (`region_<inst>`, `satmargin_<inst>`, `gmid_<inst>`).
OP_FIELDS: dict[str, tuple[str, str]] = {
    "region": ("BSIM region (2 = saturation)", 'OP("{i}" "region")'),
    "satmargin": ("|Vds| - |Vdssat| (<0: not in saturation)",
                  'abs(OP("{i}" "vds")) - abs(OP("{i}" "vdssat"))'),
    "gmid": ("gm/ID (1/V)", 'abs(OP("{i}" "gm") / OP("{i}" "id"))'),
    "id": ("drain current (A)", 'OP("{i}" "id")'),
    "gm": ("gm (S)", 'OP("{i}" "gm")'),
    "gds": ("gds (S)", 'OP("{i}" "gds")'),
    "vgs": ("Vgs (V)", 'OP("{i}" "vgs")'),
    "vth": ("Vth (V)", 'OP("{i}" "vth")'),
}
DEFAULT_OP_FIELDS = ("region", "satmargin", "gmid")
_MOS_MASTER = re.compile(r"nfet|pfet|nmos|pmos|nch|pch|mosfet|bsim", re.IGNORECASE)
_STATEMENT = re.compile(r"^\s*([^\s(]+)\s*\(([^)]*)\)\s+(\S+)")
_NOT_INSTANCE = {"save", "ic", "nodeset", "global", "include", "simulator", "parameters"}


def expand_local_includes(netlist_text: str, base_dir: Path | None) -> str:
    """Inline the netlist's *local* includes (`include "$BOPAC_NETLIST_DIR/x.scs"` or a
    path that exists next to the netlist) so the sub-circuits they define are visible to
    `mos_instances`; PDK / library includes are left alone."""
    if base_dir is None:
        return netlist_text

    def sub(m: re.Match[str]) -> str:
        ref = m[1].replace("$BOPAC_NETLIST_DIR", str(base_dir))
        if "$" in ref:
            return m[0]
        f = next((c for c in (Path(ref), Path(base_dir) / ref) if c.is_file()), None)
        if f is None or f.stat().st_size > 2_000_000:
            return m[0]
        return f.read_text()

    return re.sub(r'^\s*include\s+"([^"]+)"[^\n]*$', sub, netlist_text, flags=re.MULTILINE)


def mos_instances(netlist_text: str) -> list[str]:
    """Hierarchical names (`I0.N0`, or `N3` at the top level) of the MOS devices in a
    Spectre netlist, expanding sub-circuits defined in the same text. A device is an
    instance whose master is a declared MOS `model` or looks like one (`*nfet*`, `*pmos*`,
    `*nch*`, ...); a sub-circuit master that is not defined here is not looked into."""
    text = netlist_text.replace("\\\n", " ")
    models = set(
        re.findall(r"^\s*model\s+(\S+)\s+\S*(?:mos|bsim)\S*", text, re.MULTILINE | re.IGNORECASE)
    )
    subckts: dict[str, list[tuple[str, str]]] = {}
    top: list[tuple[str, str]] = []
    current: list[tuple[str, str]] = top
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("//", "*")):
            continue
        m = re.match(r"^(?:inline\s+)?subckt\s+(\S+)", stripped)
        if m:
            current = subckts.setdefault(m[1], [])
            continue
        if re.match(r"^ends\b", stripped):
            current = top
            continue
        m = _STATEMENT.match(line)
        if m and m[1] not in _NOT_INSTANCE:
            current.append((m[1], m[3]))
    out: list[str] = []

    def walk(items: list[tuple[str, str]], prefix: str, depth: int) -> None:
        for inst, master in items:
            if master in subckts and depth < 8:
                walk(subckts[master], f"{prefix}{inst}.", depth + 1)
            elif master in models or _MOS_MASTER.search(master):
                out.append(f"{prefix}{inst}")

    walk(top, "", 0)
    return out


def op_measurements(instances: list[str], fields: tuple[str, ...] | list[str]) -> list[Measurement]:
    """Measurement rows (`<field>_<inst with . -> _>`) for each device and field."""
    rows = []
    for inst in instances:
        tag = inst.replace(".", "_")
        for f in fields:
            expr = OP_FIELDS[f][1].format(i=inst)
            rows.append(Measurement(f"{f}_{tag}", expr, None, maestro_expr=""))
    return rows


def add_operating_points(
    d: Draft,
    netlist_text: str,
    fields: tuple[str, ...] | list[str] = DEFAULT_OP_FIELDS,
    base_dir: Path | None = None,
) -> tuple[int, list[str]]:
    """Add per-device operating-point measurements for every MOS device in the netlist
    (skipping names already present). They are recorded for every trial but never
    modelled unless you use one in the objective / a constraint. Returns `(added,
    warnings)`; the warnings say when the netlist will not produce any."""
    unknown = [f for f in fields if f not in OP_FIELDS]
    if unknown:
        raise ValueError(
            f"unknown operating-point field(s) {unknown}; choose from {sorted(OP_FIELDS)}")
    netlist_text = expand_local_includes(netlist_text, base_dir)
    insts = mos_instances(netlist_text)
    have = {m.name for m in d.measurements}
    new = [m for m in op_measurements(insts, fields) if m.name not in have]
    d.measurements.extend(new)
    warnings = []
    if not insts:
        warnings.append("no MOS devices found in the netlist")
    return len(new), warnings


# -- validation ------------------------------------------------------------------------


def _before_drop(d: Draft) -> set[str]:
    """Names the problem builds for the netlist before `drop`: searched +
    derived + fixed + gmid widths + finger outputs, minus finger totals."""
    names = {p.name for p in d.params if p.role in ("search", "derived", "fixed")}
    names |= {g.width for g in d.gmid_groups}
    for f in d.fingers:
        names.discard(f.total)
        names |= {f.wf, f.nf}
    return names


def referenced_names(d: Draft) -> set[str]:
    """Names read by derived expressions and gm/ID groups (a BO-only helper
    such as `pmos_ratio` or `gmid_n` appears here and nowhere in the netlist)."""
    text = " ".join([p.expr for p in d.params if p.role == "derived"]
                    + [x for g in d.gmid_groups for x in (g.gmid, g.l, g.current)])
    return set(re.findall(r"[A-Za-z_]\w*", text))


def sync_gmid_params(d: Draft) -> list[str]:
    """Make the gm/ID groups' gm/ID, L and current cells point at parameters that exist: every
    plain name they mention (`gmid_n`, `l_n`, `i_tail`...) that is not yet a parameter, a
    finger-split / group name or a math function gets a guessed searched parameter.
    Returns the names added (bounds are guesses -- the user reviews them)."""
    known = {p.name for p in d.params} | {g.width for g in d.gmid_groups}
    known |= {g.name for g in d.gmid_groups}
    known |= {x for f in d.fingers for x in (f.total, f.wf, f.nf)}
    known |= {"log", "log10", "exp", "sqrt", "abs", "min", "max", "pow", "e", "pi"}
    added: list[str] = []
    for g in d.gmid_groups:
        for text, kind in ((g.gmid, "gmid"), (g.l, "l"), (g.current, "i")):
            text = re.sub(r"(?<![\w.])\d+\.?\d*(?:[eE][-+]?\d+)?", " ", text or "")
            for name in re.findall(r"[A-Za-z_]\w*", text):
                if name in known:
                    continue
                known.add(name)
                if kind == "gmid":
                    d.params.append(Param(name, "search", "linear", 5.0, 25.0,
                                          note="gm/ID (1/V)", guessed=True))
                elif kind == "l":
                    d.params.append(Param(name, "search", "log", 0.02, 2.0,
                                          note="length (um)", guessed=True))
                else:
                    d.params.append(Param(name, "search", "log", 1.0, 100.0,
                                          note=f"current ({g.unit}) -- guessed", guessed=True))
                added.append(name)
    return added


def auto_drop(d: Draft, netlist_text: str) -> set[str]:
    """BO-only names to withhold from the netlist: referenced by an expression /
    gm/ID group but not declared by the netlist. Deliberately *only* those: a
    searched name nothing references and the netlist lacks is a typo, and must
    still error ("swept but nothing moves") rather than be dropped silently."""
    have = parameter_names(netlist_text)
    return {n for n in _before_drop(d) & referenced_names(d) if n not in have}


def _final_names(d: Draft, netlist_text: str | None = None) -> set[str]:
    drop = set(d.drop)
    if netlist_text is not None:
        drop |= auto_drop(d, netlist_text)
    return _before_drop(d) - drop


def tech_dir(root: Path | None = None) -> Path:
    """Where vendor / technology data lives: `tech/<node>/` under the project root (or
    `$BOPAC_TECH_DIR`). It is git-ignored -- the repository must not carry PDK information."""
    from bopac.tech import tech_dir as _tech_dir

    return _tech_dir(root)


def cdf_limits(root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Layout limits the PDK's CDF callbacks enforce, per device, merged over every
    `tech/<node>/cdf_limits.json` (written by you or by a probe of your PDK):
    `{"devices": {model: {"l": [min, max], "wf": [min, max], "nf_min": n}}}`, in
    metres. Empty when no technology data is present."""
    out: dict[str, dict[str, Any]] = {}
    for f in sorted(tech_dir(root).glob("*/cdf_limits.json")):
        try:
            out.update(json.loads(f.read_text()).get("devices", {}))
        except (OSError, ValueError):
            continue
    return out


def layout_warnings(
    d: Draft, netlist_text: str, root: Path | None = None
) -> list[tuple[str, str]]:
    """(where, message) for searched / fixed length and per-finger-width parameters (named
    `*_um`, so in micrometres) whose range reaches below what the device's CDF allows: such a
    point could not be drawn in layout. Devices the limit table does not know are skipped."""
    lim = cdf_limits(root)
    out: list[tuple[str, str]] = []
    wf_vars = {f.wf for f in d.fingers}
    for p in d.params:
        if p.role not in ("search", "fixed") or not p.name.endswith("_um"):
            continue
        key = "wf" if (p.name in wf_vars or p.name.startswith("wf_")) else (
            "l" if p.name.startswith("l_") else None)
        low = p.lo if p.role == "search" else p.value
        if key is None or low is None:
            continue
        for model in sorted(netlist_device_models(netlist_text, p.name)):
            entry = lim.get(model)
            if entry and low * 1e-6 < entry[key][0] * (1 - 1e-9):
                what = "finger width" if key == "wf" else "length"
                msg = (f"lower bound {low:g} um is below the minimum "
                       f"{entry[key][0] * 1e6:g} um the PDK allows for {model} ({what})")
                out.append((f"parameter {p.name}", msg))
    return out


def validate(d: Draft, root: Path | None = None, *, netlist_text: str | None = None) -> list[Issue]:
    """Cheap static checks (safe to run on every edit)."""
    out: list[Issue] = []
    err = lambda w, m: out.append(Issue("error", w, m))  # noqa: E731
    warn = lambda w, m: out.append(Issue("warning", w, m))  # noqa: E731
    if not valid_name(d.name):
        err("name", f"{d.name!r}: use letters, digits and _ (start with a letter, <= 41 chars)")
    seen: set[str] = set()
    for p in d.params:
        if p.name in seen:
            err(f"parameter {p.name}", "defined twice")
        seen.add(p.name)
        if not _IDENT.match(p.name):
            err(f"parameter {p.name}", "not a valid name")
        if p.role == "search":
            if p.lo is None or p.hi is None or not (math.isfinite(p.lo) and math.isfinite(p.hi)):
                err(f"parameter {p.name}", "needs numeric bounds")
            elif not p.lo < p.hi:
                err(f"parameter {p.name}", f"lower bound {p.lo:g} must be below upper {p.hi:g}")
            elif p.scale == "log" and p.lo <= 0:
                err(f"parameter {p.name}", "log scale needs a positive lower bound")
        elif p.role == "fixed" and (p.value is None or not math.isfinite(p.value)):
            err(f"parameter {p.name}", "fixed needs a value")
        elif p.role == "derived" and not p.expr.strip():
            err(f"parameter {p.name}", "derived needs an expression")
    if netlist_text:
        for where, msg in layout_warnings(d, netlist_text, root):
            warn(where, msg)
    if not any(p.role == "search" for p in d.params):
        err("parameters", "no searched parameter -- set at least one row to role `search`")

    mnames = [m.name for m in d.measurements if m.enabled]
    for m in d.measurements:
        if not m.enabled:
            continue
        if (bad := check_name(m.name)):
            err(f"measurement {m.name}", bad)
        if (bad := check_expression(" ".join(m.expr.split()))):
            err(f"measurement {m.name}", bad)
        if m.floor is not None and not math.isfinite(m.floor):
            err(f"measurement {m.name}", "floor must be a finite number")
    for n in {n for n in mnames if mnames.count(n) > 1}:
        err(f"measurement {n}", "defined twice")
    if not mnames:
        err("measurements", "no enabled measurement")
    if d.objective_fn and d.objective_fn not in TRANSFORMS:
        err("objective", f"unknown operator {d.objective_fn!r}; use one of {sorted(TRANSFORMS)}")
    if not d.objective_metric and not d.objective_raw:
        err("objective", "choose the metric to optimise")
    elif d.objective_metric and d.objective_metric not in mnames:
        err("objective", f"{d.objective_metric!r} is not an enabled measurement")
    constrained = set()
    for c in d.constraints:
        constrained.add(c.metric)
        if c.fn and c.fn not in TRANSFORMS:
            err(f"constraint {c.metric}",
                f"unknown operator {c.fn!r}; use one of {sorted(TRANSFORMS)}")
        elif c.fn and math.isfinite(c.bound) and transform_value(c.fn, c.bound) is None:
            err(f"constraint {c.metric}",
                f"the bound {c.bound:g} is outside the domain of {c.fn}() "
                f"({TRANSFORMS[c.fn][3]} values only)")
        if c.metric not in mnames:
            err(f"constraint {c.metric}", "not an enabled measurement")
        if not math.isfinite(c.bound):
            err(f"constraint {c.metric}", "bound must be a finite number")
    floors = {m.name: m.floor for m in d.measurements if m.enabled}
    if (d.objective_metric in floors and floors[d.objective_metric] is None
            and d.objective_metric not in constrained
            and objective_floor_auto(d, root) is None):
        err("objective", f"{d.objective_metric!r} needs a failure floor (a value worse than any "
            "real design) -- it has no constraint to derive one from. (With `failed-trial "
            "floors: drop` the tool supplies it.)")
    _, _, _, record = _expand_transforms(d)
    mine = {m.name: m for m in d.measurements}
    for name, info in record.items():
        have = mine.get(name)
        if have is not None and " ".join(have.expr.split()) != TRANSFORMS[info["fn"]][0].format(
            x=info["of"]
        ):
            err(f"operator {info['fn']}({info['of']})",
                f"would create the measurement {name!r}, but one with that name already exists")
    obase = floors.get(d.objective_metric)
    if d.objective_fn in TRANSFORMS and obase is not None and (
        transform_value(d.objective_fn, obase) is None
    ):
        err("objective", f"the failure floor {obase:g} of {d.objective_metric!r} is outside the "
            f"domain of {d.objective_fn}() ({TRANSFORMS[d.objective_fn][3]} values only)")
    for g in d.gmid_groups:
        if not g.like and not (g.lut and g.gmid and g.l):
            err(f"gm/ID group {g.name}", "needs lut, gm/ID and L (or `like` another group)")
        if g.like and g.like not in {x.name for x in d.gmid_groups if not x.like}:
            err(f"gm/ID group {g.name}", f"`like {g.like}` is not a group with its own LUT")
        if root is not None and g.lut and not (Path(root) / g.lut).is_file():
            err(f"gm/ID group {g.name}", f"LUT file {g.lut} not found "
                "(build it with bopac-gmid, see docs/gmid.md)")
    if d.gmid_groups and d.gmid_vdd is None:
        err("gm/ID", "set the supply voltage `vdd` (the VDS the LUT is inverted at is "
            "vds_frac x vdd)")
    if netlist_text is not None:
        have = parameter_names(netlist_text)
        for n in sorted(_final_names(d, netlist_text) - have):
            err("netlist", f"{n!r} is handed to the netlist but its `parameters` statement "
                "does not declare it (rename it, or add it to drop)")
        for n in sorted(have - _final_names(d, netlist_text)):
            warn("netlist", f"netlist parameter {n!r} is never set (keeps its netlist default)")
    if d.extra.get("outcome_constraints_extra"):
        warn("constraints", "some constraints are not `metric >= number` and were kept verbatim")
    out += _validate_tests(d, root, _final_names(d, netlist_text))
    out += _validate_settings(d, root)
    return out


def _effective_section(d: Draft, root: Path | None, prefix: str) -> dict[str, Any]:
    """The nested `bo:` / `viz:` mapping the run will see: `configs/default.yaml`'s values under
    the draft's explicit ones (unset / None dropped)."""
    base = default_settings(root) if root is not None and d.extends == "default" else {}
    flat = {**{k: v for k, v in base.items() if v is not None},
            **{k: v for k, v in d.settings.items() if v not in (None, "")}}
    out: dict[str, Any] = {}
    for k, v in flat.items():
        if k.startswith(prefix + "."):
            _put(out, k[len(prefix) + 1:], v)
    return out


def _validate_settings(d: Draft, root: Path | None) -> list[Issue]:
    """Run settings: unparsable form values, then the *real* `BoConfig` / `VizConfig` on the
    effective result (so e.g. `kernel: rbf` with `model: saas` is caught here, not at launch)."""
    out = [Issue("error", "settings", m) for m in d.setting_errors]
    from bopac.optim.strategy import BoConfig
    from bopac.optim.viz import VizConfig

    bo = _effective_section(d, root, "bo")
    strategy = bo.get("strategy", "mbm")
    explicit_dropout = [
        k for k, v in d.settings.items() if k.startswith("bo.dropout.") and v not in (None, "")
    ]
    if strategy != "dropout":
        bo.pop("dropout", None)  # not written to the config either
        if explicit_dropout:
            out.append(Issue("warning", "settings", "dropout settings are ignored unless the "
                             "strategy is `dropout`"))
    try:
        BoConfig.from_dict(bo)
    except (ValueError, TypeError) as exc:
        out.append(Issue("error", "settings", str(exc)))
    viz = _effective_section(d, root, "viz")
    if "contour" in viz:
        viz["contour"] = tuple(viz["contour"])
    if "params" in viz:
        viz["params"] = tuple(viz["params"])
    try:
        VizConfig.from_dict(viz or None)
    except (ValueError, TypeError) as exc:
        out.append(Issue("error", "settings", f"viz: {exc}"))
    eff = {**(default_settings(root) if root is not None and d.extends == "default" else {}),
           **{k: v for k, v in d.settings.items() if v not in (None, "")}}
    if eff.get("prescreen") == "partial" and strategy != "dropout":
        out.append(Issue("error", "settings", "DC pre-screen `partial` hands the model trials "
                         "with only their DC metrics: it needs the `dropout` strategy"))
    if eff.get("bo.acqf") in ("ehvi", "nehvi") and not d.objective_raw:
        out.append(Issue("error", "settings", f"acquisition {eff['bo.acqf']} is multi-objective "
                         "but the objective is a single metric"))
    names = {p.name for p in d.params if p.role == "search"}
    for key in ("viz.params", "viz.contour"):
        missing = [n for n in eff.get(key) or [] if n not in names]
        if missing:
            out.append(Issue("warning", "settings", f"{key}: {missing} are not searched "
                             "parameters"))
    return out


def deep_validate(d: Draft, root: Path) -> list[Issue]:
    """Build the real `SpecProblem` from this draft and run its `setup()`. Stages a
    narrowed netlist under the scratch dir and may load LUTs: call on demand."""
    from bopac.problems.spec import SpecProblem

    cfg = to_config(d, root)
    spec = cfg["spec"]
    nl = Path(root) / spec["netlist"]
    if not nl.is_file():
        return [Issue("error", "netlist", f"{nl} not found")]
    problem = None
    try:
        spec = {**spec, "netlist": str(nl),
                **({"tests": [{**t, "netlist": str(Path(root) / t["netlist"])}
                              for t in spec["tests"]]} if spec.get("tests") else {})}
        problem = SpecProblem(spec=spec)
        problem.objective = cfg.get("objective", "")
        problem.outcome_constraints = list(cfg.get("outcome_constraints", ()))
        problem.setup()
    except (ValueError, KeyError, FileNotFoundError, OSError) as exc:
        return [Issue("error", "spec", str(exc))]
    finally:
        if problem is not None:
            problem.teardown()
    return _lut_device_warnings(d, Path(root), nl.read_text())


def _lut_device_warnings(d: Draft, root: Path, netlist_text: str) -> list[Issue]:
    """A LUT built for one device model silently gives wrong widths for another:
    show each group's LUT model next to the netlist model(s) of the device it sizes."""
    from bopac.gmid import GmidLut

    out: list[Issue] = []
    wf_of = {f.total: f.wf for f in d.fingers}
    for g in d.gmid_groups:
        if g.like or not g.lut:
            continue
        try:
            lut_model = GmidLut.load(root / g.lut).model
        except (OSError, ValueError, KeyError) as exc:
            out.append(Issue("error", f"gm/ID group {g.name}", f"cannot read {g.lut}: {exc}"))
            continue
        models = netlist_device_models(netlist_text, wf_of.get(g.width, g.width))
        if models and lut_model not in models:
            out.append(Issue("warning", f"gm/ID group {g.name}",
                             f"LUT {g.lut} was built for model {lut_model!r}; the netlist device "
                             f"is {sorted(models)} -- make sure they are the same device"))
    return out


# -- saving ----------------------------------------------------------------------------


class SaveError(ValueError):
    pass


def config_path(root: Path, name: str) -> Path:
    if not valid_name(name):
        raise SaveError(f"invalid name {name!r}")
    return Path(root) / "configs" / f"{name}.yaml"


def save(d: Draft, root: Path, *, overwrite: bool = False) -> Path:
    """Write `configs/<name>.yaml`. An existing file is only replaced with
    `overwrite=True`, and only if this tool wrote it (first line is `HEADER`):
    YAML comments don't survive a round trip, so a hand-curated config is never
    overwritten -- save under a new name instead."""
    path = config_path(root, d.name)
    if path.exists():
        first = path.read_text().splitlines()[0] if path.stat().st_size else ""
        if not first.startswith(HEADER):
            raise SaveError(f"{path.name} was not created by this tool (hand-written configs "
                            "keep their comments only if untouched) -- choose another name")
        if not overwrite:
            raise SaveError(f"{path.name} already exists -- tick overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    d.created_by_tool = True
    path.write_text(to_yaml(d, root))
    return path

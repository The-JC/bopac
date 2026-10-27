"""Automatic text and settings for `bopac.export_tex`: readable axis labels with siunitx units,
cleaned legend entries, a title, caption and `\\label`, and the figure's own size / log / band /
survey state -- so an export needs no typing, and every value can still be overridden.

`METRIC_LABELS`, `ARM_NAMES` and `KERNEL_NAMES` are the tables to extend.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import plotly.graph_objects as go

from bopac import analysis
from bopac.export_tex import TexOptions, _floats, _tex


@dataclass(frozen=True)
class Metric:
    phrase: str                  # plain words, lower case: "settling time"
    unit: str | None = None      # siunitx base unit macro that takes an SI prefix: r"\second"
    unit_rest: str = ""          # appended after the prefixed unit: r"\per\second"
    data_scale: float = 1.0      # logged value * data_scale = value in `unit` (iq_ua: 1e-6)
    prefix: bool = True          # may be shown with an SI prefix (False: dB, degree, %)


_HZ, _W, _A, _S, _V = (Metric("", u) for u in (r"\hertz", r"\watt", r"\ampere", r"\second",
                                               r"\volt"))


def _m(phrase: str, base: Metric | None = None, **kw: Any) -> Metric:
    b = base or Metric("")
    return Metric(phrase, kw.get("unit", b.unit), kw.get("unit_rest", ""),
                  kw.get("data_scale", 1.0), kw.get("prefix", True))


#: metric name (as logged) -> how to write it. Extend freely; `_db`/`_ua`/... suffixes of
#: unknown names are recognised by `_SUFFIX_UNITS`.
METRIC_LABELS: dict[str, Metric] = {
    "gbw": _m("gain-bandwidth product", _HZ), "ugbw": _m("unity-gain bandwidth", _HZ),
    "ugf": _m("unity-gain frequency", _HZ), "bw": _m("bandwidth", _HZ),
    "power": _m("power", _W), "power_cl": _m("power", _W), "pwr": _m("power", _W),
    "iq": _m("quiescent current", _A), "iq_ua": _m("quiescent current", _A, data_scale=1e-6),
    "idd": _m("supply current", _A),
    "gain": _m("DC gain", unit=r"\decibel", prefix=False),
    "gain_db": _m("DC gain", unit=r"\decibel", prefix=False),
    "dc_gain": _m("DC gain", unit=r"\decibel", prefix=False),
    "pm": _m("phase margin", unit=r"\degree", prefix=False),
    "phase_margin": _m("phase margin", unit=r"\degree", prefix=False),
    "settleTime": _m("settling time", _S), "settle_time": _m("settling time", _S),
    "settling_time": _m("settling time", _S),
    "settleRise": _m("rising settling time", _S), "settleFall": _m("falling settling time", _S),
    "sr_rise": _m("rising slew rate", _V, unit_rest=r"\per\second"),
    "sr_fall": _m("falling slew rate", _V, unit_rest=r"\per\second"),
    "cmrr_db": _m("CMRR", unit=r"\decibel", prefix=False),
    "psrr_db": _m("PSRR", unit=r"\decibel", prefix=False),
    "noise_cl_v_hz": _m("output noise", _V, unit_rest=r"\per\sqrt{\hertz}"),
    "dropout": _m("dropout voltage", _V), "vdrop": _m("dropout voltage", _V),
    "tune_pct": _m("tuning range", unit=r"\percent", prefix=False),
    "fom": _m("figure of merit", unit=None),
}

_SUFFIX_UNITS: dict[str, tuple[str, float, bool]] = {
    "_db": (r"\decibel", 1.0, False), "_ua": (r"\ampere", 1e-6, True),
    "_ma": (r"\ampere", 1e-3, True), "_uw": (r"\watt", 1e-6, True),
    "_ns": (r"\second", 1e-9, True), "_us": (r"\second", 1e-6, True),
    "_ps": (r"\second", 1e-12, True), "_mhz": (r"\hertz", 1e6, True),
    "_ghz": (r"\hertz", 1e9, True), "_khz": (r"\hertz", 1e3, True),
    "_mv": (r"\volt", 1e-3, True),
}

#: arm / strategy tokens of batch ids -> display name
ARM_NAMES = {
    "plain": "Plain BO", "random": "Random dropout", "paper": "MI dropout", "mi": "MI dropout",
    "turbo": "TuRBO", "random_search": "Random search", "sobol": "Sobol",
}
KERNEL_NAMES = {"rbf": "default kernel", "old_prior": "old prior", "oldprior": "old prior",
                "old-prior": "old prior"}
#: leading tokens of a batch id that only name the campaign / problem
_CAMPAIGN = re.compile(r"(dcmp\d+|syn|synthetic)")
KNOWN_PROBLEMS = frozenset({
    "miller", "miller_go", "miller_analytic", "miller_gmid", "ldo", "ldo_nobg", "tsa", "tsa_iq",
    "ota5t", "lc_vco", "lc_vco_alt", "capless_ldo", "ackley", "booth", "branin", "hartmann",
})
_TIMESTAMP = re.compile(r"_\d{8}-\d{6}$")
_PREFIXES = {-12: r"\pico", -9: r"\nano", -6: r"\micro", -3: r"\milli", 0: "", 3: r"\kilo",
             6: r"\mega", 9: r"\giga"}


def metric_info(name: str) -> tuple[Metric, bool] | None:
    """`(Metric, is_log)` for a logged metric name (`log_*` columns are the logarithm of it)."""
    is_log = name.startswith("log_")
    base = name[4:] if is_log else name
    if base in METRIC_LABELS:
        return METRIC_LABELS[base], is_log
    for suf, (unit, scale, pref) in _SUFFIX_UNITS.items():
        if base.lower().endswith(suf) and len(base) > len(suf):
            return Metric(base[: -len(suf)].replace("_", " "), unit, "", scale, pref), is_log
    return None


def _prefix_for(values: np.ndarray, info: Metric) -> tuple[str, float]:
    """`(prefix macro, factor from logged data to the prefixed unit)`: the SI prefix that puts
    the typical magnitude in 1..1000."""
    v = np.abs(values[np.isfinite(values)]) * info.data_scale
    v = v[v > 0]
    if not info.prefix or v.size == 0:
        return "", info.data_scale
    e = int(max(-12, min(9, 3 * math.floor(math.log10(float(np.median(v))) / 3))))
    return _PREFIXES[e], info.data_scale / 10.0 ** e


def metric_phrase(name: str) -> str:
    """Plain words for titles: `settleTime` -> `settling time`; unknown names stay as they are."""
    got = metric_info(name)
    if not got:
        return name.replace("_", " ")
    info, is_log = got
    return ("log " if is_log else "") + info.phrase


def axis_label(raw: str | None, values: np.ndarray | None = None, *,
               si: bool = True) -> tuple[str, float | None]:
    """`(LaTeX label, y scale)` for a Plotly axis title like `best feasible settleTime`.
    The scale is the factor the data must be multiplied with for the label's unit prefix."""
    if not raw:
        return "", None
    qual = ""
    name = raw.strip()
    for q in ("best feasible ",):
        if name.startswith(q) and len(name) > len(q):
            qual, name = q.strip(), name[len(q):]
    if name == "trial":
        return "Trial", None
    got = metric_info(name)
    if got is None:
        return _tex(raw), None
    info, is_log = got
    phrase = " ".join(x for x in (qual, ("log " if is_log else "") + info.phrase) if x)
    label = _tex(phrase[:1].upper() + phrase[1:])
    if not si or info.unit is None or is_log:
        return label, None
    pre, scale = _prefix_for(values if values is not None else np.array([]), info)
    unit = f"{pre}{info.unit}{info.unit_rest}"
    return f"{label} (\\si{{{unit}}})", (None if abs(scale - 1.0) < 1e-12 else scale)


# ------------------------------------------------------------------ legend text

def clean_label(name: str, problems: Sequence[str] = ()) -> str:
    """`dcmp10-ldo-oldprior-paper` -> `MI dropout (old prior)`; unknown tokens are kept."""
    base = _TIMESTAMP.sub("", name.strip())
    tokens = [t for t in base.split("-") if t]
    drop = set(KNOWN_PROBLEMS) | {p.lower() for p in problems}
    while tokens and (_CAMPAIGN.fullmatch(tokens[0]) or tokens[0].lower() in drop):
        tokens.pop(0)
    if not tokens:
        return base
    arms = [ARM_NAMES[t.lower()] for t in tokens if t.lower() in ARM_NAMES]
    rest = [KERNEL_NAMES.get(t.lower(), t) for t in tokens if t.lower() not in ARM_NAMES]
    rest = list(dict.fromkeys(rest))
    if arms:
        return arms[0] + (f" ({', '.join(rest)})" if rest else "")
    return ", ".join(rest)


def clean_labels(names: Sequence[str], problems: Sequence[str] = ()) -> dict[str, str]:
    """`{raw name: display}`; names whose cleaned form collides keep their raw text."""
    out = {n: clean_label(n, problems) for n in names}
    seen: dict[str, int] = {}
    for v in out.values():
        seen[v] = seen.get(v, 0) + 1
    return {n: (v if seen[v] == 1 else _TIMESTAMP.sub("", n)) for n, v in out.items()}


# ------------------------------------------------------------------ context + fields

@dataclass
class Context:
    fn: str
    metric: str | None = None
    problem: str = ""
    runs: list[str] = field(default_factory=list)
    batches: dict[str, int] = field(default_factory=dict)     # batch (or run) -> number of runs
    survey_n: int | None = None
    trials: int | None = None


def context_from_runs(runs: Sequence[Any], fn: str, metric: str | None = None) -> Context:
    first = runs[0]
    problem = str(first.manifest.get("problem") or first.status.get("problem")
                  or first.name.split("_")[0])
    batches: dict[str, int] = {}
    for r in runs:
        key = r.batch_id or r.name
        batches[key] = batches.get(key, 0) + 1
    obj = metric or (first.obj_metric if fn.startswith("convergence") else None)
    return Context(fn, obj, problem, [r.name for r in runs], batches, first.survey_n or None,
                   max((len(r.trials) for r in runs), default=None))


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _title(ctx: Context) -> str | None:
    ph = metric_phrase(ctx.metric) if ctx.metric else ""
    what = {
        "convergence": f"best feasible {ph}", "convergence_by_batch": f"best feasible {ph}",
        "metric_over_trials_compare": f"{ph} over trials",
        "feasibility": "cumulative feasible fraction",
        "model_uncertainty": "model uncertainty", "model_uncertainty_compare": "model uncertainty",
    }.get(ctx.fn)
    if what is None:
        return None
    return f"{ctx.problem}: {what}" if ctx.problem else what


def _caption(ctx: Context, labels: Mapping[str, str]) -> str | None:
    title = _title(ctx)
    if title is None:
        return None
    ph = metric_phrase(ctx.metric) if ctx.metric else ""
    what = {"convergence": f"Best feasible {ph} versus trial",
            "convergence_by_batch": f"Best feasible {ph} versus trial",
            "metric_over_trials_compare": f"{ph[:1].upper()}{ph[1:]} over the trials",
            "feasibility": "Cumulative fraction of feasible trials",
            }.get(ctx.fn, title[:1].upper() + title[1:])
    names = ", ".join(_tex(labels.get(b, b)) for b in ctx.batches)
    seeds = sorted(set(ctx.batches.values()))
    s = f"{what} for {_tex(ctx.problem)}" if ctx.problem else what
    s += f": {names}." if names else "."
    if ctx.fn == "convergence_by_batch" and max(seeds, default=1) > 1:
        s += (f" Lines show the median over {max(seeds)} seeds per batch, shaded areas the "
              "minimum to maximum.")
    if ctx.survey_n:
        s += f" The dotted line ends the {ctx.survey_n} initial survey trials."
    return s


def _panels(fig: go.Figure) -> list[tuple[str, str]]:
    keys: list[tuple[str, str]] = []
    for t in fig.data:
        k = (t.xaxis or "x", t.yaxis or "y")
        if k not in keys:
            keys.append(k)
    return keys


def auto_fields(fig: go.Figure, ctx: Context, *, si: bool = True) -> dict[str, Any]:
    """The automatically derived values of `TexOptions` fields for `fig` (only keys that have a
    sensible value): title, xlabel, ylabel, yscale, labels, caption, fig_label, width, height,
    xlog, ylog, bands, survey."""
    panels = _panels(fig)
    out: dict[str, Any] = {
        "width": "0.9\\linewidth", "height": "3.6cm" if len(panels) > 1 else "6.5cm",
        "bands": any(getattr(t, "fill", None) == "toself" for t in fig.data),
        "survey": any(s.line.color == analysis.SURVEY_LINE for s in fig.layout.shapes),
    }
    title = _title(ctx)
    if title:
        out["title"] = _tex(title)
    problems = [ctx.problem]
    keys: dict[str, str] = {}
    for t in fig.data:
        if t.name and t.showlegend is not False:
            raw = re.sub(r"\s+\(n = \d+\)$", "", str(t.name))
            keys[t.legendgroup or raw] = raw
    labels = clean_labels(list(keys), problems)
    out["labels"] = {k: _tex(v) for k, v in labels.items() if v != keys[k]}
    if len(panels) == 1:
        ax, ay = fig.layout.xaxis, fig.layout.yaxis
        out["xlog"], out["ylog"] = ax.type == "log", ay.type == "log"
        ys = np.concatenate([_floats(t.y, "y") for t in fig.data
                            if t.type.startswith("scatter") and t.fill != "toself"]
                            or [np.array([])])
        label, scale = axis_label(ay.title.text, ys, si=si)
        if label:
            out["ylabel"] = label
        if scale:
            out["yscale"] = scale
        xl, _ = axis_label(ax.title.text, si=si)
        if xl:
            out["xlabel"] = xl
    cap = _caption(ctx, {**{b: clean_label(b, problems) for b in ctx.batches}, **labels})
    if cap:
        out["caption"] = cap
    out["fig_label"] = "fig:" + slug(f"{ctx.problem}-{ctx.fn.replace('_', '-')}"
                                     + (f"-{ctx.metric}" if ctx.fn.startswith("metric") else ""))
    return out


#: option fields that `auto_fields` can fill
AUTO_KEYS = ("title", "xlabel", "ylabel", "yscale", "caption", "fig_label", "width", "height",
             "xlog", "ylog", "bands", "survey")


def merge_options(fig: go.Figure, ctx: Context, user: Mapping[str, Any] | None = None, *,
                  si: bool = True, auto: bool = True, figure_env: bool = False,
                  **fixed: Any) -> tuple[TexOptions, dict]:
    """`(TexOptions, user_given)`: auto values wherever `user` has none (None = not given), the
    user's value otherwise; `user_given` is what actually differs from auto. `labels` merge per
    entry. The figure environment is used when a caption or label is given (auto ones are only
    written then)."""
    user = {k: v for k, v in (user or {}).items() if v is not None}
    a = auto_fields(fig, ctx, si=si) if auto else {}
    values: dict[str, Any] = {}
    auto_keys: set[str] = set()
    given: dict[str, Any] = {}
    env = figure_env or bool(user.get("caption") or user.get("fig_label"))
    for k in AUTO_KEYS:
        if k in user and user[k] != a.get(k):
            values[k] = user[k]
            given[k] = user[k]
        elif k in a and (k not in ("caption", "fig_label") or env):
            values[k] = a[k]
            auto_keys.add(k)
    user_labels = dict(user.get("labels") or {})
    auto_labels = a.get("labels", {})
    values["labels"] = {**auto_labels, **user_labels}
    given_labels = {k: v for k, v in user_labels.items() if auto_labels.get(k) != v}
    if given_labels:
        given["labels"] = given_labels
    prov = dict(fixed.pop("provenance", {}) or {})
    auto_lab = [k for k in values["labels"] if k not in given_labels]
    if auto_lab:
        prov["auto labels"] = ", ".join(auto_lab)
    if values.get("yscale"):
        prov["y data scale"] = f"x {values['yscale']:g} (unit prefix of the axis label)"
    values.update(fixed)
    opts = TexOptions(**values, auto=frozenset(auto_keys), provenance=prov)
    return opts, given

"""Post-campaign analysis.

`load_run("results/<dir>")` -> a `Run` (the manifest, the trial table, the
best point, and the lifecycle `status.json`). The trial table comes from
`trials.parquet` (Ax's `client.summarize()` -- modeled metric values) when the
run has finalized, else live from `trials.jsonl` (raw `evaluate()`
measurements); a still-running run is therefore a fully valid `Run`. Every
plot is a standalone function taking one or more `Run`s and returning a plotly
figure -- add an analysis by adding a function here; `notebooks/analyze.py`
(a marimo app) is a thin reactive UI over exactly these.
"""

from __future__ import annotations

import contextlib
import functools
import json
import math
import os
import re
import socket
import time
import warnings
from collections.abc import Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import yaml

from bopac.optim.convergence import CONV_COLS
from bopac.optim.dropout import PROVENANCE_COLS
from bopac.optim.viz import (
    Constraint,
    constraint_list,
    objective_metric,
    objective_metrics,
    parse_constraints,
)

DEFAULT_RESULTS = Path("results")

#: libyaml's C parser when PyYAML was built with it (same SafeConstructor / resolver, so the
#: same objects as `yaml.safe_load`): a cold `run_index` reads every run's `best.yaml`, and
#: the pure-Python parser was ~90% of that (~5 s for 570 runs).
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def _load_yaml(text: str) -> Any:
    return yaml.load(text, Loader=_YAML_LOADER)


# ============================== plotly theme ==============================
#
# One dark "telemetry dashboard" theme for every bopac figure --
# `notebooks/analyze.py` and the Dash board both apply it per-figure
# (`apply_theme`), never via `pio.templates.default`, so the look is
# deterministic wherever a figure is rendered. The categorical `colorway` is a
# data-viz-skill-validated 8-hue dark palette (cyan-forward): validated against
# the `#1b1e27` paper ground -- worst adjacent CVD dE 9.1 (protan),
# normal-vision dE 26.1, every hue >= 4.4:1 contrast. (Past the first slot the
# full 8 do not clear the all-pairs floors -- the scatter figures use the
# semantic roles below or a continuous scale, not the categorical sweep.) The
# semantic constants are the roles the figures actually reach for.

FONT_FAMILY = (
    "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
)
_SURFACE = "#20242e"   # chart surface / plot area (a touch above the paper)
_PAPER = "#1b1e27"     # dark slate paper / shell ground
_INK = "#c5cad6"       # primary ink (light slate)
_GRID = "#2b303c"      # hairline gridline
_AXIS = "#3a4150"      # baseline / axis / zeroline

#: validated categorical palette (data-viz skill, dark mode; surface #1b1e27)
COLORWAY = (
    "#1c9aad", "#e0607f", "#3f8fe0", "#c98500",
    "#9a7be6", "#6fa828", "#cf5cc4", "#1aa87d",
)

#: semantic roles -- feasible trial points (a green that pops on the slate) vs
#: the deliberately recessive mid-slate infeasible ones; the incumbent (a warm
#: orange-red, clearly off the feasible green -- it also carries a star /
#: vertical-line mark); the cross-filter pick (magenta); the Sobol-survey
#: handoff rule (mid slate); and the forbidden-region wash.
FEASIBLE = "#2fc276"
INFEASIBLE = "#5c6370"
INCUMBENT = "#ff7a3d"
SURVEY_LINE = "#8a91a3"
CONSTRAINT_SHADE = "rgba(255,255,255,0.05)"

#: a constraint-violating point where "recessive grey" would hide the signal
#: (the constraint-trace panels) -- a rose that reads as a warning on the slate
VIOLATION = "#e0607f"
#: neutral distribution fill (the "all completed" histogram behind the feasible one)
NEUTRAL = "#7f8797"
#: threshold / zero reference lines drawn on top of data
REFERENCE_LINE = _AXIS

GP_MEAN = COLORWAY[0]                 # GP posterior mean in the acqf slices
ACQF_LINE = COLORWAY[6]               # the constrained-EI proxy curve
_GP_BAND = "rgba(28,154,173,0.18)"   # +-2 sigma wash, keyed to the cyan accent


def _bopac_template() -> go.layout.Template:
    axis = {
        "gridcolor": _GRID, "zerolinecolor": _AXIS, "linecolor": _AXIS,
        "ticks": "outside", "tickcolor": _GRID, "automargin": True,
    }
    return go.layout.Template(layout=go.Layout(
        font={"family": FONT_FAMILY, "size": 12, "color": _INK},
        # left-aligned: centred titles ran under the board's graph toolbar,
        # which sits top-right
        title={"font": {"size": 14, "color": _INK}, "x": 0.01, "xref": "container",
               "xanchor": "left"},
        paper_bgcolor=_PAPER,
        plot_bgcolor=_SURFACE,
        colorway=list(COLORWAY),
        # "closest" is safe for every figure; the trial-indexed line figures
        # opt into "x unified" themselves where it reads better.
        hovermode="closest",
        # a constant dark tooltip -- without this Plotly tints the label
        # background with the hovered trace's colour, so it flickers between
        # panels on the multi-parameter figures.
        hoverlabel={
            "bgcolor": _PAPER, "bordercolor": _AXIS, "align": "left",
            "font": {"family": FONT_FAMILY, "size": 11, "color": _INK},
            "namelength": -1,
        },
        # under the plot, pinned to the figure's bottom edge: a legend of
        # several long run names wraps into rows, and above the plot those
        # grew up into the title. A container-anchored legend pushes the
        # bottom margin by however many rows it needs instead.
        legend={
            "orientation": "h", "yref": "container", "yanchor": "bottom", "y": 0,
            "xanchor": "left", "x": 0, "title": {"text": ""},
            "font": {"size": 11},
        },
        margin={"l": 60, "r": 30, "t": 60, "b": 50},
        xaxis=axis,
        yaxis=axis,
        colorscale={"sequential": "Blues"},
    ))


pio.templates["bopac"] = _bopac_template()  # registered, NOT set as the default


def apply_theme(fig: go.Figure) -> go.Figure:
    """Attach the shared `bopac` template and the engineering (`~s`) tick
    format to `fig`, in place. Applied per-figure (via `_engfmt`) rather than
    through `pio.templates.default` so every consumer -- the marimo notebook,
    the Dash app -- gets the same look without a global import side effect."""
    fig.layout.template = "bopac"
    # an axis a figure formatted itself (a share in %, an MI score) keeps it
    fig.for_each_xaxis(lambda a: a.update(tickformat="~s") if a.tickformat is None else None)
    fig.for_each_yaxis(lambda a: a.update(tickformat="~s") if a.tickformat is None else None)
    return fig

# Non-parameter, non-metric trial columns: the Ax bookkeeping columns plus the
# per-trial timing columns the journal writes into `trials.jsonl`. Neither may
# leak into the param/metric fallbacks used for a manifest-less (running) run.
#: Optional per-stage timing columns (see `runner.run_campaign` /
#: `spectre.TIMINGS_KEY`) -> legend label. The sim-side stages are each
#: point's *own* wall time (points in a batch run concurrently), unlike
#: `sim_s`/`bo_s`/`ask_s`, which are the round's time divided by the batch.
_STAGE_TIMING_COLS = {
    "spectre_s": "Spectre (per point)",
    "vb_parse_s": "virtuoso_bridge parse (per point)",
    "psf_parse_s": "bopac_psf parse (per point)",
    "extract_s": "metric extraction (per point)",
    "render_s": "netlist render (per point)",
    "jax_clear_s": "jax.clear_caches (per trial share)",
    "viz_s": "acqf snapshot, blocking part",
    "conv_s": "convergence logging (MBM path)",
}

#: `strategy: dropout` provenance. Journal-only: Ax's `trials.parquet` drops
#: them, so `load_run` merges them back. (`bopac.optim.dropout` imports torch
#: lazily, so reading its column list keeps the board torch-free.)
_DROPOUT_COLS = PROVENANCE_COLS

#: Per-trial surrogate-uncertainty columns (`bopac.optim.convergence`),
#: journaled for every BO trial (absent on a survey one) by both the MBM
#: path (`runner.run_campaign`) and the dropout node (its own `meta`/
#: `trial_provenance`). Journal-only, same reason as `_DROPOUT_COLS`.
_CONV_COLS = CONV_COLS

_META_COLS = {
    "trial_index", "arm_name", "trial_status", "generation_node",
    "sim_s", "bo_s", "ask_s", "tell_s", "unreliable_metrics",
    *_STAGE_TIMING_COLS,
    *_DROPOUT_COLS,
    *_CONV_COLS,
    "seed_point",  # an expert seed design in the survey (run_campaign seed_points)
}

#: `trials.jsonl` key (see `RunJournal.trial`) listing the metrics a trial
#: only floored to a placeholder (`Problem.unreliable_metrics`) -- e.g.
#: an oscillator's figure of merit, `0.0` whenever nothing oscillated.
_UNRELIABLE_COL = "unreliable_metrics"


def _is_meta_col(c: str) -> bool:
    return c in _META_COLS

# Diagnostic column families that already get a purpose-built visualization
# (`device_diagnostics()`/`diagnostics_over_trials()`'s per-device panels for
# `region_*`/`satmargin_*`/`gmid_*`; `pz_plot()`/`pz_over_trials()` for
# `pole_*`/`zero_*`) -- excluded from `Run.extra_metric_names` so the generic
# tradeoff/Pareto/parcoords pickers don't get flooded with e.g. 8 devices x 3
# columns or 19 individual pole/zero components on top of their own tab.
_STRUCTURED_DIAG_PREFIXES = ("region_", "satmargin_", "gmid_", "pole_", "zero_")

# Spectre `region` operating-point code -> label (2 == saturation).
_REGION_LABEL = {0: "cutoff", 1: "triode", 2: "sat", 3: "subthr", 4: "breakdown"}


def discover_runs(results_dir: str | Path = DEFAULT_RESULTS) -> list[Path]:
    """Campaign run directories (those with a `trials.parquet` or a live
    `trials.jsonl`), newest first. The `.trash/` soft-delete area is skipped."""
    root = Path(results_dir)
    dirs = {
        p.parent
        for pat in ("*/trials.parquet", "*/trials.jsonl")
        for p in root.glob(pat)
        if ".trash" not in p.parent.parts
    }
    return sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True)


@dataclass
class Run:
    """One loaded campaign run directory: `manifest.json` / `best.yaml` /
    `status.json` plus the trial table (see `load_run`). Every figure
    function in this module takes one or more `Run`s; the properties and
    methods below resolve the objective, feasibility, and searched
    parameters with graceful fallbacks for a run that predates the manifest
    or is still in progress, so a figure never has to special-case those."""

    dir: Path
    manifest: dict
    trials: pd.DataFrame
    best: dict | None
    status: dict = field(default_factory=dict)
    #: `trial_index -> {metric}` floored placeholders, already NaN-masked out
    #: of `trials` (and `diagnostics_frame()`) -- see `mask_unreliable`.
    unreliable: dict[int, set[str]] = field(default_factory=dict)
    #: derived frames memoised per loaded run (the board reloads a run whenever
    #: it appends, so this never goes stale) -- see `dropout_frame`
    _memo: dict = field(default_factory=dict, repr=False, compare=False)

    # -- metadata ---------------------------------------------------------

    @property
    def name(self) -> str:
        return self.dir.name

    @property
    def state(self) -> str:
        """Lifecycle state from `status.json` (`running` / `finished` /
        `interrupted`). Falls back to `finished` when a manifest is present but
        no `status.json` is, else `unknown`."""
        return self.status.get("state", "finished" if self.manifest else "unknown")

    @property
    def objective(self) -> str:
        return self.manifest.get("objective", "")

    @property
    def obj_metric(self) -> str:
        """The objective's metric name, or "" if a pre-manifest run gives no
        way to know it (pass `load_run(..., objective=...)`). Callers should
        treat "" as 'unknown' and fall back gracefully."""
        if self.manifest.get("objective_metric"):
            return self.manifest["objective_metric"]
        if self.objective:
            return objective_metric(self.objective)[0]
        # pre-manifest run: infer from the `<problem>_<metric>_<timestamp>` name
        parts = self.name.split("_")
        if len(parts) >= 3 and parts[-1].split("-")[0].isdigit() and parts[-2] in self.trials:
            return parts[-2]
        return ""

    @property
    def obj_metrics(self) -> list[str]:
        """Every objective's metric name (one for a normal run, 2+ for a
        multi-objective / Pareto run)."""
        if self.manifest.get("objectives"):
            return [o["metric"] for o in self.manifest["objectives"]]
        return [m for m, _ in objective_metrics(self.objective)] if self.objective else \
            ([self.obj_metric] if self.obj_metric else [])

    @property
    def is_moo(self) -> bool:
        """Whether this is a multi-objective (Pareto) run. Three ways to tell,
        checked in order of how much has been written so far: the manifest
        flag (finalized run), a comma-separated objective with 2+ metrics
        (works pre-manifest too), or a `pareto` key already in `best.yaml`."""
        return bool(self.manifest.get("multi_objective")) or len(self.obj_metrics) > 1 \
            or "pareto" in (self.best or {})

    @property
    def objective_known(self) -> bool:
        return bool(self.obj_metric)

    @property
    def maximize(self) -> bool:
        """Whether the objective is maximized. From the manifest once
        finalized; otherwise inferred from the objective string itself
        (Ax/bopac's `-1 * metric` convention for "minimize")."""
        if "maximize" in self.manifest:
            return bool(self.manifest["maximize"])
        return not self.objective.strip().startswith("-")

    @property
    def constraints(self) -> dict[str, list[Constraint]]:
        """Outcome constraints grouped by metric (a two-sided band is two)."""
        return parse_constraints(self.manifest.get("outcome_constraints", []))

    @property
    def constraint_list(self) -> list[Constraint]:
        """Every outcome constraint, flat, in spec order."""
        return constraint_list(self.manifest.get("outcome_constraints", []))

    @property
    def batch_id(self) -> str | None:
        """`--repeat N`'s shared launch id (`cli.py`'s `_run_repeated`), or
        `None` for a standalone run. From the manifest once finalized, else
        `status.json` for a still-running run -- the same fallback
        `run_index`'s own row builder uses."""
        return self.manifest.get("batch_id") or self.status.get("batch_id")

    @property
    def survey_n(self) -> int:
        """How many trials were the pre-BO Sobol survey (0 if none). From the
        manifest, else the count of leading trials with no generation node
        (the survey is attached, not model-generated)."""
        n = self.manifest.get("survey_n")
        if n is not None:
            return int(n)
        gn = self.trials.get("generation_node")
        if gn is None:
            return 0
        lead = gn.isna().to_numpy()
        return len(lead) if lead.all() else int(lead.argmin())

    @property
    def param_names(self) -> list[str]:
        """Searched parameters, in order: from the manifest, else best.yaml's
        `parameters` keys, else 'trial columns that aren't metrics/metadata'."""
        if names := [p["name"] for p in self.manifest.get("parameters", [])]:
            return [n for n in names if n in self.trials]
        if self.best and isinstance(self.best.get("parameters"), dict):
            return [n for n in self.best["parameters"] if n in self.trials]
        return [
            c for c in self.trials.columns
            if not _is_meta_col(c) and c not in self.metric_names
        ]

    @property
    def metric_names(self) -> list[str]:
        """Measured outcomes: manifest objective+constraints, else best.yaml's
        `metrics` keys, else float columns that aren't declared parameters."""
        declared = {self.obj_metric, *self.constraints} - {""}
        if declared:
            return [c for c in self.trials.columns if c in declared]
        if self.best and isinstance(self.best.get("metrics"), dict):
            return [n for n in self.best["metrics"] if n in self.trials]
        params = {p["name"] for p in self.manifest.get("parameters", [])}
        return [c for c in self.trials.columns
                if not _is_meta_col(c) and c not in params
                and self.trials[c].dtype.kind == "f"]

    # -- derived ---------------------------------------------------------

    def feasible_mask(self) -> pd.Series:
        """Per-trial feasibility: objective present (falls back to a plain
        COMPLETED check when the objective metric is unknown) AND every
        outcome constraint satisfied. A trial missing a constraint's metric
        column doesn't fail that constraint -- only the ones actually present
        in `self.trials` are checked. NaN comparisons (abandoned trials)
        resolve to False, not propagate as NaN."""
        if self.obj_metric and self.obj_metric in self.trials:
            ok = self.trials[self.obj_metric].notna()
        else:
            ok = pd.Series(
                self.trials["trial_status"].eq("COMPLETED").to_numpy(), index=self.trials.index
            )
        for c in self.constraint_list:
            if c.metric in self.trials:
                v = self.trials[c.metric]
                ok = ok & ((v <= c.bound) if c.op == "<=" else (v >= c.bound))
        return ok.fillna(False)

    def running_best(self) -> pd.Series:
        """Best feasible objective value up to and including each trial, as a
        continuous step series -- `cummax`/`cummin` leave a NaN at every
        infeasible / abandoned trial, so forward-fill to carry the incumbent
        across the gaps (leading NaN, before the first feasible point, stays)."""
        if not self.obj_metric or self.obj_metric not in self.trials:
            return pd.Series(float("nan"), index=self.trials.index)
        vals = self.trials[self.obj_metric].where(self.feasible_mask())
        best = vals.cummax() if self.maximize else vals.cummin()
        return best.ffill()

    @property
    def best_trial_index(self) -> int | None:
        """`trial_index` of the incumbent -- the feasible trial with the best
        objective value. None when the objective is unknown or no trial is
        feasible."""
        if not self.obj_metric or self.obj_metric not in self.trials:
            return None
        vals = self.trials[self.obj_metric].where(self.feasible_mask())
        if not vals.notna().any():
            return None
        row = vals.idxmax() if self.maximize else vals.idxmin()
        return int(self.trials.loc[row, "trial_index"])

    def timing_frame(self) -> pd.DataFrame:
        """`(trial_index, sim_s, bo_s, ask_s, tell_s)` per trial. The timings
        live only in `trials.jsonl` -- Ax's `client.summarize()` parquet drops
        them -- so this reads the journal directly whenever it exists, not
        `self.trials` (which is the parquet once a run has finalized). Empty
        frame when there is no journal / no timing columns. Also carries the
        optional per-stage columns (`_STAGE_TIMING_COLS`) when the run
        journaled them."""
        core = ["trial_index", "sim_s", "bo_s", "ask_s", "tell_s"]
        want = core + list(_STAGE_TIMING_COLS)
        src = self.trials
        jl = self.dir / "trials.jsonl"
        if jl.is_file() and not all(c in src.columns for c in core[1:]):
            try:
                src = _read_trials_jsonl(jl)
            except (OSError, ValueError):
                pass
        have = [c for c in want if c in src.columns]
        if "trial_index" not in have or len(have) == 1:
            return pd.DataFrame(columns=core)
        return src[have].reset_index(drop=True)

    def incumbent_diagnostics(self) -> dict[str, float]:
        """Every diagnostic metric at the incumbent trial that Ax never
        modelled -- the per-device operating point (`region_<inst>`,
        `satmargin_<inst>`, `gmid_<inst>`) plus `n_saturated`, `min_sat_margin`,
        `gain_margin`, and (for `miller`) `pole_*`/`zero_*`.
        Empty when there's no feasible incumbent or this run logged no
        diagnostics at all. Built on `diagnostics_frame()`, so it's live for a
        still-running run the same way that is (see its docstring)."""
        ti = self.best_trial_index
        if ti is None:
            return {}
        df = self.diagnostics_frame()
        if df.empty or "trial_index" not in df.columns:
            return {}
        try:
            row = df[df["trial_index"] == ti]
            if row.empty:
                return {}
            r = row.iloc[0]
            return {k: float(v) for k, v in r.items() if k != "trial_index" and pd.notna(v)}
        except Exception:  # noqa: BLE001 -- analysis must never hard-fail
            return {}

    def device_diagnostics(self) -> pd.DataFrame:
        """The incumbent's per-device operating point as tidy rows -- `device`,
        `region` (BSIM code -> label), `sat_margin` (|Vds|-|Vdssat|, <0 = not
        pinched off), `gm/ID`. Empty when there's no feasible incumbent or the
        run logged no device diagnostics."""
        diag = self.incumbent_diagnostics()
        cols = ["device", "region", "sat_margin", "gm/ID"]
        prefixes = ("region_", "satmargin_", "gmid_")
        devs = sorted({k[len(p):] for k in diag for p in prefixes if k.startswith(p)})
        rows = []
        for d in devs:
            reg = diag.get(f"region_{d}")
            rows.append({
                "device": d.replace("_", "."),
                "region": _REGION_LABEL.get(int(reg), reg) if reg is not None else None,
                "sat_margin": diag.get(f"satmargin_{d}"),
                "gm/ID": diag.get(f"gmid_{d}"),
            })
        return pd.DataFrame(rows, columns=cols)

    def diagnostics_frame(self) -> pd.DataFrame:
        """Every trial's diagnostic metrics as a wide frame -- a `trial_index`
        column plus one column per non-objective / non-constraint / non-
        parameter metric (`region_*`, `satmargin_*`, `gmid_*`, `n_saturated`,
        `min_sat_margin`, `gain_margin`, and for `miller`
        `pole_*`/`zero_*`/`pz_gap_*`). From `diagnostics.parquet` once the
        run has finalized; before that, `trials.jsonl` already carries the
        very same per-trial `evaluate()` output live (`runner.py` writes
        `diagnostics.parquet` from the identical dict `trials.jsonl` gets,
        just batched up at finalize instead of streamed) -- same live-view
        pattern as `timing_frame`, so a still-running run's diagnostics show
        up trial-by-trial rather than only once the campaign finishes. A
        frame with just `trial_index` when neither file has anything usable.
        Never raises."""
        skip = {self.obj_metric, *self.constraints, *self.param_names} - {""}
        # `_META_COLS` (not a hand-rolled subset): before finalize this reads
        # trials.jsonl, which carries the per-trial timing columns
        # (`sim_s`/`bo_s`/`ask_s`/`tell_s`) too -- those already get their
        # own `timing()` figure and would otherwise show up here as bogus
        # "diagnostics" (visible now that `extra_metric_names` iterates
        # every remaining column generically).
        meta = _META_COLS
        empty = pd.DataFrame({"trial_index": pd.Series(dtype="int64")})

        pq = self.dir / "diagnostics.parquet"
        try:
            if pq.is_file():
                df = pd.read_parquet(pq)
            else:
                jl = self.dir / "trials.jsonl"
                if not jl.is_file():
                    return empty
                df = _read_trials_jsonl(jl)
            if "trial_index" not in df.columns:
                return empty
            keep = [c for c in df.columns if c == "trial_index" or c not in skip | meta]
            return mask_unreliable(df[keep].reset_index(drop=True), self.unreliable)
        except Exception:  # noqa: BLE001 -- analysis must never hard-fail
            return empty

    @property
    def extra_metric_names(self) -> list[str]:
        """Scalar diagnostic metrics `evaluate()` returns beyond the
        objective/constraints Ax was actually given -- e.g. `cmrr_db`,
        `sr_rise`/`sr_fall`, `pz_gap_pct`, `gain_margin`, `n_saturated` --
        from `diagnostics_frame()`, minus the structured per-device /
        per-pole-zero column families (`_STRUCTURED_DIAG_PREFIXES`), which
        already have their own dedicated view. These never appear in
        `metric_names` (declared objective+constraints only) and, once a run
        has finalized, aren't in `self.trials` either -- Ax's own
        `client.summarize()` only ever tracks what it was actually given --
        so a figure that wants to plot one of these needs
        `trials_with_diagnostics()`, not `self.trials` directly."""
        df = self.diagnostics_frame()
        return [
            c for c in df.columns
            if c != "trial_index" and not c.startswith(_STRUCTURED_DIAG_PREFIXES)
        ]

    def trials_with_diagnostics(self) -> pd.DataFrame:
        """`self.trials` left-joined with `extra_metric_names` (via
        `diagnostics_frame()`) on `trial_index` -- lets a figure plot
        `cmrr_db` / `sr_rise` / ... the same way it plots the objective or a
        constraint, whether or not the run has finalized yet (pre-finalize,
        `self.trials` already has them from `trials.jsonl` and this is a
        no-op join; post-finalize, `trials.parquet` dropped everything Ax
        didn't model, and this is what puts them back). Never raises --
        `self.trials` unchanged if there's nothing to add or the join can't
        be keyed."""
        extra = self.extra_metric_names
        if not extra or "trial_index" not in self.trials.columns:
            return self.trials
        diag = self.diagnostics_frame()
        if "trial_index" not in diag.columns:
            return self.trials
        add = ["trial_index", *[c for c in extra if c not in self.trials.columns]]
        if len(add) == 1:
            return self.trials
        return self.trials.merge(diag[add], on="trial_index", how="left")

    @property
    def has_diagnostics(self) -> bool:
        """True when this run wrote a `diagnostics.parquet` (per-device
        operating point). Independent of the manifest `schema` marker (which the
        UI uses only to word "predates the feature" correctly)."""
        return (self.dir / "diagnostics.parquet").is_file()

    def pareto_table(self) -> pd.DataFrame:
        """One row per Pareto point (multi-objective runs): `point` index +
        each objective's measured value (falling back to the GP mean).
        Empty for a single-objective run."""
        front = (self.best or {}).get("pareto") or []
        objs = self.obj_metrics
        rows = []
        for i, pt in enumerate(front):
            meas = pt.get("measured") or {}
            pred = {k: (v[0] if isinstance(v, list) else v)
                    for k, v in (pt.get("metrics") or {}).items()}
            row: dict[str, object] = {"point": i}
            for m in objs:
                row[m] = meas.get(m, pred.get(m))
            rows.append(row)
        return pd.DataFrame(rows, columns=["point", *objs])

    def best_table(self, *, include_diagnostics: bool = False) -> pd.DataFrame:
        """The incumbent's values as tidy rows (`kind` / `name` / `value`):
        `param` (BO search vars), `netlist` (finger-split geometry as
        rendered), `metric` / `obj` (GP-predicted), `measured` (the incumbent
        trial's raw sim). Empty for a MOO run (use `pareto_table`) or when the
        run produced no feasible best.

        `measured` only ever carries the declared objective + constraints by
        default -- `best.yaml`'s own `measured` dict actually has everything
        the incumbent trial read (diagnostics, per-device/pole-zero detail,
        ...), deliberately narrowed here so a single-run view isn't flooded.
        `include_diagnostics=True` widens that to also keep
        `self.extra_metric_names` (cmrr_db, sr_rise, settleRise, ... -- the
        same scalar-diagnostic set `extra_metric_names` already defines,
        still excluding the structured per-device/pole-zero families) --
        for a side-by-side compare, those are exactly what's worth seeing
        next to the objective, not just it."""
        b = self.best or {}
        if "pareto" in b:
            return pd.DataFrame(columns=["kind", "name", "value"])
        params = b.get("parameters") or {}
        netlist = b.get("netlist_parameters") or {}
        metrics = {k: (v[0] if isinstance(v, list) else v)
                   for k, v in (b.get("metrics") or {}).items()}
        measured = b.get("measured") or {}
        keep = {self.obj_metric, *self.constraints}
        if include_diagnostics:
            keep |= set(self.extra_metric_names)
        rows = [{"kind": "param", "name": n, "value": v} for n, v in params.items()]
        rows += [{"kind": "netlist", "name": n, "value": v} for n, v in netlist.items()]
        rows += [{"kind": "obj" if n == self.obj_metric else "metric",
                  "name": n, "value": v} for n, v in metrics.items()]
        rows += [{"kind": "measured", "name": n, "value": v}
                 for n, v in measured.items() if n in keep]
        return pd.DataFrame(rows, columns=["kind", "name", "value"])

    def _acqf_frames(self, sub: str, cols: list[str]) -> pd.DataFrame:
        """Concat every `acqf/<sub>/NNNN.parquet`, prepending a `snapshot` int
        column (NNNN = the trial_index the snapshot was taken at). Empty frame
        with `cols` when the run recorded none."""
        files = sorted((self.dir / "acqf" / sub).glob("*.parquet"))
        frames = []
        for f in files:
            try:  # a live run may be mid-write on the newest file
                d = pd.read_parquet(f)
            except Exception:  # noqa: BLE001 -- analysis must never hard-fail
                continue
            d.insert(0, "snapshot", int(f.stem))
            frames.append(d)
        if not frames:
            return pd.DataFrame(columns=cols)
        return pd.concat(frames, ignore_index=True)

    def acqf_slices(self) -> pd.DataFrame:
        """Every recorded GP-slice snapshot concatenated: `snapshot` +
        `param, metric, grid_i, x, mean, sigma, acqf, true` (see
        `bopac.optim.viz.record_slices_from` -- `true`, the problem's true
        objective at that grid point, is all-NaN unless the problem opted
        into `cheap_truth`). Empty when the run recorded none."""
        return self._acqf_frames(
            "slices",
            ["snapshot", "param", "metric", "grid_i", "x", "mean", "sigma", "acqf", "true"],
        )

    def acqf_contour_frames(self) -> pd.DataFrame:
        """Every recorded contour snapshot concatenated: `snapshot, xp, yp` +
        `cell, x, y, mean, feas_prob` (`xp`/`yp` name the parameter pair;
        `cell` is the meshgrid ravel ordinal). Empty when the run recorded
        none."""
        cols = ["snapshot", "xp", "yp", "cell", "x", "y", "mean", "feas_prob"]
        root = self.dir / "acqf" / "contour"
        frames = []
        for pair_dir in sorted(p for p in root.glob("*__*") if p.is_dir()):
            xp, _, yp = pair_dir.name.partition("__")
            for f in sorted(pair_dir.glob("*.parquet")):
                try:  # a live run may be mid-write on the newest file
                    d = pd.read_parquet(f)
                except Exception:  # noqa: BLE001 -- analysis must never hard-fail
                    continue
                d.insert(0, "yp", yp)
                d.insert(0, "xp", xp)
                d.insert(0, "snapshot", int(f.stem))
                frames.append(d)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)

    def acqf_contour_pairs(self) -> list[tuple[str, str]]:
        """The `(x, y)` parameter pairs that have a recorded contour, in the
        order `acqf/meta.json` lists them (falling back to the directory names)."""
        meta_pairs = [tuple(p) for p in (self.acqf_meta.get("contours") or []) if len(p) == 2]
        root = self.dir / "acqf" / "contour"
        on_disk = {tuple(d.name.split("__", 1)) for d in root.glob("*__*") if d.is_dir()}
        ordered = [p for p in meta_pairs if p in on_disk]
        ordered += sorted(p for p in on_disk if p not in ordered)
        return ordered  # type: ignore[return-value]

    @property
    def acqf_meta(self) -> dict:
        """`acqf/meta.json` (grid spec / metrics / constraints / objective), or
        `{}` when the run recorded no acqf snapshots."""
        f = self.dir / "acqf" / "meta.json"
        return json.loads(f.read_text()) if f.is_file() else {}

    def summary(self) -> dict:
        """One flat dict of headline numbers for this run -- trial counts,
        feasible count, and the incumbent's parameters/metrics -- the shape
        printed by the CLI / shown at the top of the dashboard's run page."""
        t = self.trials
        feas = self.feasible_mask()
        best_metrics = (self.best or {}).get("metrics", {})
        best_metric_vals = {
            k: (v[0] if isinstance(v, list) else v) for k, v in best_metrics.items()
        }
        return {
            "run": self.name,
            "objective": self.objective,
            "trials": len(t),
            "completed": int(t["trial_status"].eq("COMPLETED").sum()),
            "abandoned": int(t["trial_status"].eq("ABANDONED").sum()),
            "feasible": int(feas.sum()),
            "survey_n": self.manifest.get("survey_n"),
            "generation_strategy": self.manifest.get("generation_strategy"),
            "best_parameters": (self.best or {}).get("parameters"),
            "best_metrics": best_metric_vals,
            "wall_seconds": self.manifest.get("timing_seconds", {}).get("loop"),
        }


_EMPTY_TRIALS_COLS = ["trial_index", "trial_status", "generation_node"]


def _read_trials_jsonl(path: Path) -> pd.DataFrame:
    """Parse `trials.jsonl` (one JSON object per line). A still-running run is
    appending to this file, so any line can be caught mid-write: unparseable
    lines are skipped (not raised on), and a metric column that comes back
    non-numeric because of a partial row is coerced. Never raises on a live
    file; the next poll picks up the dropped row.

    A run that has only just started (past `open_run`, still in the Sobol
    survey) has no `trials.jsonl` yet -- return an empty frame with the meta
    columns so the loaders / figures treat it as a zero-trial run."""
    try:
        lines = path.read_text().splitlines() if path.is_file() else []
    except OSError:
        lines = []
    records = []
    for raw in lines:
        text = raw.strip()
        if not text:
            continue
        try:
            records.append(json.loads(text))
        except json.JSONDecodeError:
            continue  # a torn line -- appears complete on the next read
    df = pd.DataFrame.from_records(records)
    if df.empty:
        return pd.DataFrame(columns=_EMPTY_TRIALS_COLS)
    if "trial_index" in df.columns:
        df = df[pd.to_numeric(df["trial_index"], errors="coerce").notna()]
        df["trial_index"] = df["trial_index"].astype(int)
    # keep metric/param columns numeric even if one torn row briefly landed a
    # string there -- the plotters do `series <= bound` / `np.asarray(.., float)`
    meta = _META_COLS | {_UNRELIABLE_COL}
    for c in df.columns:
        if c not in meta and df[c].dtype == object:
            coerced = pd.to_numeric(df[c], errors="coerce")
            if coerced.notna().any():
                df[c] = coerced
    return df.reset_index(drop=True)


def load_run(
    path: str | Path,
    *,
    objective: str | None = None,
    outcome_constraints: list[str] | None = None,
) -> Run:
    """Load a `results/<dir>/` campaign directory. `objective` /
    `outcome_constraints` override (or supply, for a pre-manifest run) what
    the manifest records.

    The trial table is `trials.parquet` (Ax's `client.summarize()`, with
    modeled metric values) when present, else `trials.jsonl` (raw `evaluate()`
    measurements) so a running run still loads.
    """
    p = Path(path)
    manifest: dict = {}
    if (p / "manifest.json").is_file():
        manifest = json.loads((p / "manifest.json").read_text())
    status: dict = {}
    if (p / "status.json").is_file():
        status = json.loads((p / "status.json").read_text())
    # A still-running run has no manifest.json yet (it is finalize-only) --
    # backfill what status.json records so the live view can resolve the
    # objective metric, the feasibility split, the searched parameters, and the
    # survey handoff.
    for key in ("objective", "outcome_constraints", "parameters", "survey_n"):
        if key not in manifest and key in status:
            manifest[key] = status[key]
    if objective is not None:
        manifest["objective"] = objective
        manifest.pop("objective_metric", None)
    if outcome_constraints is not None:
        manifest["outcome_constraints"] = outcome_constraints
    best = None
    if (p / "best.yaml").is_file():
        best = _load_yaml((p / "best.yaml").read_text())
    if (p / "trials.parquet").is_file():
        trials = pd.read_parquet(p / "trials.parquet")
        journal = _read_trials_jsonl(p / "trials.jsonl")
    else:
        trials = journal = _read_trials_jsonl(p / "trials.jsonl")
    trials = _merge_journal_cols(trials, journal, _DROPOUT_COLS + _CONV_COLS)
    unreliable = _unreliable_by_trial(journal, manifest.get("problem") or status.get("problem"))
    trials = mask_unreliable(trials, unreliable)
    trials, manifest, best, unreliable = unlog_run(trials, manifest, best, unreliable)
    return Run(dir=p, manifest=manifest, trials=trials,
               best=best, status=status, unreliable=unreliable)


_LOG_CONSTRAINT_RE = re.compile(
    r"^\s*(?P<m>log_\w+)\s*(?P<op>[<>]=?)\s*(?P<b>[-+0-9.eE]+)\s*$")


def _unlog_name(name: str) -> str:
    return name[4:] if name.startswith("log_") and len(name) > 4 else name


def _unlog_constraint(c: str) -> str:
    m = _LOG_CONSTRAINT_RE.match(c)
    if not m:
        return c
    return f"{_unlog_name(m['m'])} {m['op']} {math.exp(float(m['b'])):.6g}"


def unlog_run(trials: pd.DataFrame, manifest: dict, best: dict | None,
              unreliable: dict[int, set[str]]):
    """Show natural-log metrics (`log_X`) on their raw scale `X`, so the
    dashboard reads in physical units. Only the loaded view changes: a
    `log_X` column becomes `exp(log_X)` named `X` (dropped when `X` is already
    there), `log_X op b` constraints become `X op exp(b)`, and `-1 * log_X`
    objectives become `-1 * X`. Files on disk stay untouched."""
    logs = [c for c in trials.columns if c.startswith("log_") and len(c) > 4
            and pd.api.types.is_numeric_dtype(trials[c])]
    names = set(logs)
    if str(manifest.get("objective_metric", "")).startswith("log_"):
        names.add(manifest["objective_metric"])
    if not names:
        return trials, manifest, best, unreliable
    import numpy as np
    trials = trials.copy()
    for c in logs:
        raw = _unlog_name(c)
        if raw in trials.columns:
            trials = trials.drop(columns=[c])
        else:
            trials = trials.rename(columns={c: raw})
            trials[raw] = np.exp(trials[raw].astype(float))
    manifest = dict(manifest)
    for key in ("objective", "objective_metric"):
        if isinstance(manifest.get(key), str):
            manifest[key] = re.sub(r"\blog_(\w+)", r"\1", manifest[key])
    if manifest.get("objectives"):
        manifest["objectives"] = [
            {**o, "metric": _unlog_name(o["metric"])}
            if isinstance(o, Mapping) and "metric" in o else o
            for o in manifest["objectives"]]
    if manifest.get("outcome_constraints"):
        manifest["outcome_constraints"] = [
            _unlog_constraint(c) if isinstance(c, str) else c
            for c in manifest["outcome_constraints"]]
    unreliable = {t: {_unlog_name(m) for m in ms} for t, ms in unreliable.items()}
    if best and isinstance(best.get("metrics"), Mapping):
        best = {**best, "metrics": {
            _unlog_name(k) if k in names else k:
            (math.exp(v) if k in names and isinstance(v, (int, float)) else v)
            for k, v in best["metrics"].items()}}
    return trials, manifest, best, unreliable


def _merge_journal_cols(trials: pd.DataFrame, journal: pd.DataFrame,
                        cols: Iterable[str]) -> pd.DataFrame:
    """`trials` left-joined with those of `cols` only the journal has, on
    `trial_index` -- unchanged when there is nothing to add."""
    add = [c for c in cols if c in journal.columns and c not in trials.columns]
    if not add or "trial_index" not in trials.columns or "trial_index" not in journal.columns:
        return trials
    extra = journal[["trial_index", *add]].drop_duplicates("trial_index", keep="last")
    return trials.merge(extra, on="trial_index", how="left")


def _unreliable_by_trial(journal: pd.DataFrame, problem: str | None) -> dict[int, set[str]]:
    """`trial_index -> {floored metric names}`. From the journal's own
    `unreliable_metrics` column when the run recorded one; otherwise (a run
    from before the journal did) re-derived by asking the registered
    problem class's `unreliable_metrics` about each journalled row."""
    if journal.empty or "trial_index" not in journal:
        return {}
    if _UNRELIABLE_COL in journal:
        return {
            int(ti): set(v)
            for ti, v in zip(journal["trial_index"], journal[_UNRELIABLE_COL], strict=True)
            if isinstance(v, (list, tuple)) and v
        }
    if not problem:
        return {}
    try:  # heavy (Ax) import -- only paid for a pre-`unreliable_metrics` run
        from bopac.problems import PROBLEMS
        from bopac.problems.base import Problem
    except Exception:  # noqa: BLE001 -- the board must still load the run
        return {}
    cls = PROBLEMS.get(problem)
    if cls is None or cls.unreliable_metrics is Problem.unreliable_metrics:
        return {}
    inst = cls.__new__(cls)  # `unreliable_metrics` only reads `outputs`; skip __init__
    out: dict[int, set[str]] = {}
    for rec in journal.to_dict("records"):
        outputs = {
            str(k): float(v) for k, v in rec.items()
            if not _is_meta_col(str(k)) and isinstance(v, (int, float)) and v == v
        }
        try:
            flagged = inst.unreliable_metrics(outputs)
        except Exception:  # noqa: BLE001
            continue
        if flagged:
            out[int(rec["trial_index"])] = set(flagged)
    return out


def mask_unreliable(trials: pd.DataFrame, flagged: Mapping[int, set[str]]) -> pd.DataFrame:
    """`trials` with every floored placeholder value in `flagged` (see
    `_unreliable_by_trial`) replaced by NaN, so plots, running-best and the
    feasibility split treat it as "not measured" rather than a real point
    (e.g. an oscillator's pile of `fom == 0.0` non-oscillating
    trials). Returns `trials` unchanged when nothing is flagged."""
    if not flagged or "trial_index" not in trials:
        return trials
    trials = trials.copy()
    ti = trials["trial_index"].astype(int)
    for metric in set().union(*flagged.values()):
        if metric not in trials:
            continue
        hit = ti.map(lambda t, m=metric: m in flagged.get(t, ())).astype(bool)
        if hit.any():
            trials[metric] = trials[metric].astype(float).mask(hit.to_numpy())
    return trials


# ============================== run index =================================
#
# The home-page listing polls this for every run under `results/` on a timer,
# so it stays cheap: `status.json` + `manifest.json` + `best.yaml`, plus a bare
# newline count of `trials.jsonl` for a *running* run (no counts yet) -- never
# `trials.parquet`, never a JSON parse of the trial rows. Rows are cached per
# dir, keyed by those four files' mtimes.

_RUN_INDEX_COLS = [
    "name", "problem", "objective", "goal", "state",
    "started_at", "finished_at", "wall_s",
    "trials_planned", "trials_done", "survey_n", "feasible", "best_value",
    "gen_strategy", "is_moo", "has_diagnostics", "batch_id",
]

# dir -> (signature, row dict); signature = mtimes of the 3 read files.
_RUN_INDEX_CACHE: dict[Path, tuple[tuple[float, ...], dict]] = {}
# (root, frozenset of (dir, signature)) -> the assembled DataFrame, so a poll
# that touched nothing hands back the very same frame.
_RUN_INDEX_DF_CACHE: dict[tuple, pd.DataFrame] = {}


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def _read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text()) if p.is_file() else {}
    except (OSError, ValueError):  # a half-written status.json
        return {}


def _read_yaml(p: Path) -> dict:
    try:
        return _load_yaml(p.read_text()) or {} if p.is_file() else {}
    except (OSError, yaml.YAMLError):
        return {}


# ------------------------------------------------------------ live or stale?
#
# A campaign that is killed hard (SIGKILL, a host that went down, a full disk) never
# rewrites its `status.json`, which says `running` for ever. Nothing is written to
# a run directory to fix that; the reader decides, each time it looks, from signs of
# life: the pid (only checkable on the campaign's own host) and the heartbeat /
# journal mtimes (also across hosts, on a shared home).

#: `state == "running"` but neither the journal nor the heartbeat has been touched this
#: long -> "stale". The campaign's heartbeat thread (`journal.HEARTBEAT_INTERVAL_S`)
#: refreshes `heartbeat` every ~30 s regardless of how long a round takes, so this only
#: needs to outlast a few missed beats.
STALE_AFTER_S = 600.0

#: Runs from before the heartbeat existed only have `trials.jsonl`, which is silent for a
#: whole round -- and a SAAS/NUTS round can take many minutes -- so give them a much
#: longer allowance.
STALE_AFTER_NO_HEARTBEAT_S = 3600.0


def pid_alive(pid: int) -> bool | None:
    """True/False if we can tell, None if we can't (not our process)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None
    return True


def _last_activity(d: Path) -> float | None:
    """Epoch seconds of the newest of `heartbeat` / `trials.jsonl`; None when neither exists."""
    stamps = [t for t in (_mtime(d / "heartbeat"), _mtime(d / "trials.jsonl")) if t]
    return max(stamps) if stamps else None


def last_activity_age(d: Path) -> float | None:
    """Seconds since the last sign of life of run directory `d`, scaled so that a single
    `> STALE_AFTER_S` comparison is right for both run generations: the age of the newest
    of `heartbeat` / `trials.jsonl`, or -- for a run from before the heartbeat existed --
    the age of `trials.jsonl` stretched so that the same threshold means one hour. `None`
    when neither file exists (a just-started run)."""
    last = _last_activity(d)
    if last is None:
        return None
    age = time.time() - last
    if (d / "heartbeat").is_file():
        return age
    return age * (STALE_AFTER_S / STALE_AFTER_NO_HEARTBEAT_S)


def live_state(d: Path, status: dict | None = None) -> str:
    """The lifecycle state of run directory `d`: `status.json`'s `state`, with `running`
    downgraded to `stale` when the campaign process is provably gone (its pid, recorded in
    `status.json`, is dead on this host) or -- for a process we cannot probe directly (another
    host, or no pid recorded) -- nothing was written to the heartbeat / journal for more than
    `STALE_AFTER_S` (an hour for runs from before the heartbeat). A live pid on this host is
    authoritative: a slow round never makes a running campaign stale. Never writes anything.
    Returns `running | finished | interrupted | stale | unknown`."""
    status = _read_json(d / "status.json") if status is None else status
    state = status.get("state", "unknown" if not (d / "manifest.json").is_file() else "finished")
    if state != "running":
        return state
    pid, host = status.get("pid"), status.get("host")
    if isinstance(pid, int) and host == socket.gethostname():
        alive = pid_alive(pid)
        if alive is False:
            return "stale"
        if alive is True:
            return "running"
    age = last_activity_age(d)
    if age is not None and age > STALE_AFTER_S:
        return "stale"
    return "running"


def _run_index_row(d: Path) -> dict:
    """One `run_index` row for directory `d`, built only from the cheap files
    (`status.json` / `manifest.json` / `best.yaml`, plus a line count of
    `trials.jsonl` for a still-running run) -- never `trials.parquet` and
    never a `load_run` unless the run is live and needs its running-best
    value. `manifest` wins over `status` once a run has finalized."""
    status = _read_json(d / "status.json")
    manifest = _read_json(d / "manifest.json")
    best = _read_yaml(d / "best.yaml")
    src = manifest or status  # manifest wins once finalized

    objective = src.get("objective", "") or ""
    obj_specs = objective_metrics(objective) if objective else []
    is_moo = (
        bool(manifest.get("multi_objective"))
        or len(obj_specs) > 1
        or "pareto" in (best or {})
    )
    if obj_specs:
        goal = "max" if obj_specs[0][1] else "min"
    elif "maximize" in manifest:
        goal = "max" if manifest["maximize"] else "min"
    else:
        goal = ""

    timing = manifest.get("timing_seconds") or status.get("timing_seconds") or {}
    counts = status.get("counts") or manifest.get("counts") or {}
    if counts:
        trials_done = int(counts.get("completed", 0)) + int(counts.get("abandoned", 0))
    else:
        # a running run has no `counts` until finalize -- cheap line count of the
        # live journal (one file, only for the handful of running runs)
        jl = d / "trials.jsonl"
        trials_done = (
            sum(1 for ln in jl.read_bytes().splitlines() if ln.strip())
            if jl.is_file() else pd.NA
        )

    # feasible: a non-empty best.yaml means at least the incumbent is feasible
    # (or a Pareto set exists); otherwise we can't tell cheaply.
    has_best = bool(best) and bool(
        best.get("parameters") or best.get("pareto") or best.get("metrics")
    )
    feasible = True if has_best else pd.NA

    best_value = pd.NA
    if best and "pareto" not in best and not is_moo:
        obj_m = manifest.get("objective_metric") or (
            obj_specs[0][0] if obj_specs else None
        )
        # `measured` (the incumbent trial's raw sim reading) over `metrics`
        # (Ax's model-predicted mean/sem at that trial -- can read noticeably
        # different from anything actually measured; see `_point()` in
        # runner.py). Only `metrics` exists for a pre-diagnostics run.
        mv = None
        if obj_m:
            measured = best.get("measured") or {}
            mv = measured.get(obj_m)
            if mv is None:
                mv = (best.get("metrics") or {}).get(obj_m)
        if mv is not None:
            best_value = float(mv[0] if isinstance(mv, list) else mv)

    state = status.get("state", "unknown")
    started = status.get("started_at") or manifest.get("started_at")
    wall_s = timing.get("loop")

    loaded: list[Run] = []   # `load_run(d)` at most once: a live run needs it twice below

    def _run() -> Run:
        if not loaded:
            loaded.append(load_run(d))
        return loaded[0]

    # a running run has no manifest / best.yaml / timing yet -- surface the same
    # live numbers the CLI shows: elapsed since `started_at`, and the best
    # feasible objective read straight off the journal.
    if state == "running" and not manifest:
        if wall_s is None and started:
            try:
                t0 = pd.Timestamp(started)
                now = pd.Timestamp.now(tz=t0.tz) if t0.tz is not None else pd.Timestamp.now()
                wall_s = max(0.0, (now - t0).total_seconds())
            except (TypeError, ValueError):
                pass
        if best_value is pd.NA and not is_moo:
            try:
                rb = _run().running_best().dropna()
                if len(rb):
                    best_value = float(rb.iloc[-1])
                    feasible = True
            except Exception:  # noqa: BLE001 -- a live journal can be mid-append; skip
                pass

    survey_n = int(status.get("survey_n") or manifest.get("survey_n") or 0)
    bo_planned = status.get("trials_planned", manifest.get("trials"))
    # `trials_done` counts the Sobol survey too, so `trials_planned` is the whole
    # campaign (survey + BO loop) -- otherwise the progress bar runs past 100%.
    trials_planned = None if bo_planned is None else int(bo_planned) + survey_n

    has_diagnostics = (d / "diagnostics.parquet").is_file()
    if not has_diagnostics and (d / "trials.jsonl").is_file():
        try:
            has_diagnostics = len(_run().diagnostics_frame().columns) > 1
        except Exception:  # noqa: BLE001 -- a live journal can be mid-append; skip
            pass

    return {
        "name": d.name,
        "problem": src.get("problem", "") or "",
        "objective": objective,
        "goal": goal,
        "state": state,
        "started_at": started,
        "finished_at": status.get("finished_at") or manifest.get("finished_at"),
        "wall_s": wall_s,
        "trials_planned": trials_planned,
        "trials_done": trials_done,
        "survey_n": survey_n,
        "feasible": feasible,
        "best_value": best_value,
        "gen_strategy": manifest.get("generation_strategy"),
        "is_moo": is_moo,
        # Unlike `Run.has_diagnostics` (which means specifically "wrote a
        # `diagnostics.parquet`"), this also covers a still-running run whose
        # `trials.jsonl` already carries the same diagnostics live (see
        # `diagnostics_frame`'s docstring) -- the board's Diagnostics tab
        # reads this key to decide whether to render at all, and gating that
        # on the finalize-only file would hide a live run's device / pz data
        # for the run's entire duration instead of just until the next poll.
        # Costs a full `trials.jsonl` parse (shared with `best_value` above) --
        # only paid for the handful of running/no-parquet rows.
        "has_diagnostics": has_diagnostics,
        # `--repeat N`'s shared launch id (cli.py's `_run_repeated`), or
        # `None` for a standalone run / one from before this field existed --
        # `bopac.board.pages.home` groups rows sharing a non-null value.
        "batch_id": src.get("batch_id"),
    }


def run_index(results_dir: str | Path = DEFAULT_RESULTS) -> pd.DataFrame:
    """One row per run directory under `results/` (`_RUN_INDEX_COLS`), newest
    first. Reads `status.json` + `manifest.json` + `best.yaml` (+ a newline
    count of a running run's `trials.jsonl`) -- cheap enough to poll for a home
    page. `results/.trash/` is skipped; a dir counts as a run once it has any of
    `status.json` / `manifest.json` / `trials.jsonl`. Rows are memoised per dir
    on those files' mtimes. A run whose `status.json` still says `running` but whose
    process is gone or whose heartbeat / journal has gone quiet is reported as `stale`
    (`live_state`); nothing is written to its directory."""
    root = Path(results_dir)
    return _with_live_state(_run_index_frame(root), root)


def _with_live_state(df: pd.DataFrame, root: Path) -> pd.DataFrame:
    """`df` (a fresh copy) with every `running` row re-checked by `live_state`: a run whose
    process is gone or whose heartbeat / journal has been silent shows as `stale`, with the
    time it actually ran as `wall_s`. Not part of the mtime-keyed row cache: a dead run's
    files stop changing, which is exactly when the answer changes."""
    for i in df.index[df["state"] == "running"]:
        d = root / df.loc[i, "name"]
        if live_state(d) == "running":
            continue
        df.loc[i, "state"] = "stale"
        last = _last_activity(d)
        t0 = pd.to_datetime(df.loc[i, "started_at"], utc=True, errors="coerce")
        if last is not None and not pd.isna(t0):
            df.loc[i, "wall_s"] = max(0.0, last - t0.timestamp())
    return df


def _run_index_frame(root: Path) -> pd.DataFrame:
    """`run_index` before the live / stale check (rows memoised per dir)."""
    entries: list[tuple[Path, tuple[float, ...]]] = []
    for d in sorted(p for p in root.glob("*") if p.is_dir()):
        if d.name == ".trash":
            continue
        sig = (
            _mtime(d / "status.json"),
            _mtime(d / "manifest.json"),
            _mtime(d / "best.yaml"),
            _mtime(d / "trials.jsonl"),  # so a running run's trials_done refreshes
        )
        if not any(
            (d / f).is_file() for f in ("status.json", "manifest.json", "trials.jsonl")
        ):
            continue
        entries.append((d, sig))

    df_key = (str(root), frozenset(entries))
    if df_key in _RUN_INDEX_DF_CACHE:
        return _RUN_INDEX_DF_CACHE[df_key].copy()  # callers sort / add columns in place

    rows: list[dict] = []
    for d, sig in entries:
        cached = _RUN_INDEX_CACHE.get(d)
        if cached is not None and cached[0] == sig:
            rows.append(cached[1])
            continue
        row = _run_index_row(d)
        _RUN_INDEX_CACHE[d] = (sig, row)
        rows.append(row)

    df = pd.DataFrame(rows, columns=_RUN_INDEX_COLS)
    if not df.empty:
        df["feasible"] = df["feasible"].astype("boolean")  # True / <NA>, never bool-collapsed
        mtimes = {d.name: _mtime(d) for d, _ in entries}
        started = pd.to_datetime(df["started_at"], errors="coerce", utc=True)
        fallback = df["name"].map(
            lambda n: pd.Timestamp(mtimes.get(n, 0.0), unit="s", tz="UTC")
        )
        order = started.fillna(fallback)
        df = (
            df.assign(_o=order)
            .sort_values("_o", ascending=False, kind="stable")
            .drop(columns="_o")
            .reset_index(drop=True)
        )

    _RUN_INDEX_DF_CACHE.clear()  # only the latest poll's frame is worth keeping
    _RUN_INDEX_DF_CACHE[df_key] = df
    return df.copy()


# ============================== figures ====================================


def _as_runs(runs: Run | list[Run]) -> list[Run]:
    return [runs] if isinstance(runs, Run) else list(runs)


#: cycled per distinct batch in `_batch_dash` -- solid first so a lone/
#: unbatched run (the common case) draws exactly as it always has.
_DASH_STYLES = ("solid", "dash", "dot", "dashdot", "longdash", "longdashdot")


def _batch_dash(runs: list[Run]) -> dict[str, str]:
    """`run.name -> line dash style`, one style per distinct `batch_id`
    among `runs` (first-seen order) -- so comparing runs across a `--repeat
    N` batch (or several) draws batch 1 solid, batch 2 dashed, etc. instead
    of relying on the legend/color alone to tell them apart. All solid when
    there's nothing to distinguish (every run shares one batch, or none has
    a `batch_id` at all) -- dash is a comparison aid, not decoration a
    single-batch compare should carry for free."""
    groups: list[str | None] = []
    for run in runs:
        if run.batch_id not in groups:
            groups.append(run.batch_id)
    if len(groups) <= 1:
        return {run.name: "solid" for run in runs}
    return {
        run.name: _DASH_STYLES[groups.index(run.batch_id) % len(_DASH_STYLES)]
        for run in runs
    }


#: Plotly's own default qualitative cycle -- matched explicitly (not left to
#: per-trace auto-assignment) so a run's raw-marker trace and its incumbent
#: line share one color; auto-assignment would just alternate colors trace
#: by trace instead of pairing them per run.
_RUN_PALETTE = (
    "#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
    "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52",
)


def _incumbent_metric_of(run: Run, metric: str) -> pd.Series | None:
    """`metric`'s own value at the running-best-feasible-objective trial,
    forward-filled over trial index -- the "what did the incumbent read on
    this metric" sibling of `incumbent_path` (which tracks *parameters* at
    the incumbent the same way). `None` when `metric` isn't present in
    `run.trials_with_diagnostics()` at all."""
    t = run.trials_with_diagnostics()
    if metric not in t.columns:
        return None
    feas = run.feasible_mask()
    m, better = run.obj_metric, run.maximize
    best_val = -1e300 if better else 1e300
    best_idx = None
    out = []
    for i in run.trials.index:
        if feas[i] and pd.notna(run.trials.loc[i, m]):
            v = run.trials.loc[i, m]
            if (v > best_val) if better else (v < best_val):
                best_val, best_idx = v, i
        out.append(t.loc[best_idx, metric] if best_idx is not None else None)
    return pd.Series(out, index=t.index)


def _note(title: str, msg: str) -> go.Figure:
    return go.Figure().update_layout(
        title=title,
        annotations=[{"text": msg, "showarrow": False, "xref": "paper", "yref": "paper",
                      "x": 0.5, "y": 0.5}],
    )


def clip_outliers(fig: go.Figure, *, whisker: float = 1.5, pad: float = 0.06) -> go.Figure:
    """Tighten every cartesian axis to Tukey whiskers of the data drawn on it
    -- ``[Q1 - k·IQR, Q3 + k·IQR]`` clamped to the real min/max -- so a handful
    of extreme trials don't flatten everything else. Log axes are clipped in
    log space; box / parcoords / histogram traces are left alone. Mutates and
    returns `fig` -- the dashboard calls it when the "ignore outliers" switch
    is on.
    """
    import numpy as np

    scatters = [tr for tr in fig.data if tr.type in ("scatter", "scattergl")]
    # prefer the marker traces (trial points) -- a carried-forward "running
    # best" line would otherwise drag the stats to the outlier it reached
    pts = [tr for tr in scatters if "markers" in (tr.mode or "lines")] or scatters

    by_axis: dict[str, list[float]] = {}
    for tr in pts:
        for letter, ax, vals in (("x", tr.xaxis or "x", tr.x),
                                  ("y", tr.yaxis or "y", tr.y)):
            if vals is None:
                continue
            try:
                arr = np.asarray(list(vals), dtype=float).ravel()
            except (TypeError, ValueError):
                continue  # categorical axis (e.g. constraint_activity's x)
            by_axis.setdefault(f"{letter}axis{ax[1:]}", []).extend(
                arr[np.isfinite(arr)].tolist()
            )

    for key, raw in by_axis.items():
        if len(raw) < 5:
            continue
        is_log = getattr(fig.layout[key], "type", None) == "log"
        arr = np.asarray(raw)
        work = np.log10(arr[arr > 0]) if is_log else arr
        if work.size < 5 or float(np.ptp(work)) == 0.0:
            continue
        q1, q3 = (float(x) for x in np.percentile(work, [25, 75]))
        iqr = q3 - q1
        lo = max(float(work.min()), q1 - whisker * iqr)
        hi = min(float(work.max()), q3 + whisker * iqr)
        if hi <= lo:
            continue
        m = pad * (hi - lo)
        fig.update_layout({key: {"range": [lo - m, hi + m], "autorange": False}})
    return fig


def _survey_marker(fig: go.Figure, runs: Run | list[Run]) -> None:
    """Dotted vertical line at the Sobol-survey -> BO-loop handoff, on a
    trial-indexed x-axis. No-op when no run had a survey. Spans every
    subplot when the figure has them. Comparing runs: one line per distinct
    survey size, labelled with how many of the runs it applies to when they
    differ."""
    sizes: dict[int, int] = {}
    for run in _as_runs(runs):
        if run.survey_n:
            sizes[run.survey_n] = sizes.get(run.survey_n, 0) + 1
    for n, count in sorted(sizes.items()):
        label = f"survey ({n})" if len(sizes) == 1 else f"survey ({n}, {count} run" + (
            "s)" if count > 1 else ")")
        fig.add_vline(
            x=n - 0.5,
            line_dash="dot", line_color=SURVEY_LINE, line_width=1,
            annotation_text=label, annotation_position="top left",
            annotation_font_size=10,
        )


#: cross-filter "selected trial" mark -- INCUMBENT-adjacent but clearly
#: distinct (magenta vs the incumbent's red), dashed.
SELECTED_TRIAL = "#c026a8"


def _trial_row(run: Run, trial_index: int | None):
    """The `run.trials` row for `trial_index`, or None when absent / unknown."""
    if trial_index is None:
        return None
    t = run.trials
    if "trial_index" not in t:
        return None
    try:
        hit = t[t["trial_index"] == int(trial_index)]
    except (TypeError, ValueError):
        return None
    return None if hit.empty else hit.iloc[0]


def _mark_trial(fig: go.Figure, run: Run, trial_index: int | None) -> None:
    """Dashed vertical rule at `trial_index` on a trial-indexed x-axis (spans
    every subplot, like `_survey_marker`), a colour distinct from the
    incumbent's own mark. No-op when `trial_index` is None or not a trial of
    this run -- the cross-filter store may hold a stale pick."""
    if trial_index is None or _trial_row(run, trial_index) is None:
        return
    fig.add_vline(
        x=trial_index, line_dash="dash", line_width=1.5,
        line_color=SELECTED_TRIAL,
        annotation_text=f"trial {trial_index}",
        annotation_position="top right", annotation_font_size=10,
    )


def _ring_trial(fig: go.Figure, run: Run, trial_index: int | None,
                xcol: str, ycol: str, **rowcol) -> None:
    """Open-circle ring around `trial_index`'s `(xcol, ycol)` point -- for a
    metric-space scatter (`tradeoffs`, `parameter_effects`). `rowcol` forwards
    `row=` / `col=` for a subplot figure. No-op when the trial / columns are
    absent or non-finite."""
    if trial_index is None:
        return
    r = _trial_row(run, trial_index)
    if r is None:
        return
    try:
        xv, yv = float(r[xcol]), float(r[ycol])
    except (KeyError, TypeError, ValueError):
        return
    if not (math.isfinite(xv) and math.isfinite(yv)):
        return
    fig.add_scatter(
        x=[xv], y=[yv], mode="markers", name=f"trial {trial_index}",
        showlegend=False, hoverinfo="skip",
        marker={"symbol": "circle-open", "size": 16, "color": SELECTED_TRIAL,
                "line": {"width": 2}},
        **rowcol,
    )


def _eng(x: float) -> str:
    """SI-suffixed number ('10µ', '2.5M', '450n'); mirrors
    ``notebooks/analyze.py::_eng``."""
    if x == 0 or not math.isfinite(x):
        return f"{x:g}"
    e = max(-15, min(12, 3 * (math.floor(math.log10(abs(x))) // 3)))
    suffix = {-15: "f", -12: "p", -9: "n", -6: "µ", -3: "m",
              0: "", 3: "k", 6: "M", 9: "G", 12: "T"}[e]
    return f"{x / 10 ** e:g}{suffix}"


#: The run-name annotation + rewritten (left-aligned) title/subtitle are PNG
#: chrome, redundant under the board's sticky run header. Suppressed per call
#: via the `no_stamp()` context manager -- a `ContextVar`, so importing
#: `bopac.board` never mutates the figure library process-wide. The marimo
#: notebook and other direct callers keep the default (stamped).
_STAMP: ContextVar[bool] = ContextVar("bopac_stamp_runs", default=True)


@contextlib.contextmanager
def no_stamp():
    """Within this `with` block, `@_engfmt` figures skip the PNG run-name /
    objective stamp (the board's own run header already identifies each
    figure). Scoped + task-local; leaves `notebooks/analyze.py` stamped."""
    token = _STAMP.set(False)
    try:
        yield
    finally:
        _STAMP.reset(token)


def stamp_enabled() -> bool:
    """Whether `@_engfmt` is currently stamping figures (see `no_stamp`)."""
    return _STAMP.get()


def _stamp_run(fig: go.Figure, runs: Run | list[Run]) -> None:
    """Make a downloaded PNG self-identifying: the run name right-aligned in the
    title bar, and the objective + constraints as a subtitle under the (now
    left-aligned) plot title. A no-op inside `no_stamp()` (in-app)."""
    if not _STAMP.get():
        return
    try:
        rs = _as_runs(runs)
    except (AttributeError, TypeError):
        return
    if not rs:
        return
    name = rs[0].name if len(rs) == 1 else f"{len(rs)} runs"
    fig.add_annotation(
        text=name, xref="paper", yref="paper", x=1.0, y=1.0,
        xanchor="right", yanchor="bottom", showarrow=False,
        font={"size": 11, "color": _INK},
    )

    r = rs[0]
    title = {"text": fig.layout.title.text or "", "x": 0, "xanchor": "left"}
    if len(rs) == 1 and r.obj_metric:
        cons = ", ".join(
            f"{c.metric} {'≤' if c.op == '<=' else '≥'} {_eng(c.bound)}"
            for c in r.constraint_list
        )
        goal = " · ".join(
            f"{'max' if mx else 'min'} {m}" for m, mx in objective_metrics(r.objective)
        ) if r.objective else f"{'max' if r.maximize else 'min'} {r.obj_metric}"
        title["subtitle"] = {
            "text": goal + (f"  s.t.  {cons}" if cons else ""),
            "font": {"size": 11, "color": SURVEY_LINE},
        }
    fig.update_layout(title=title)


def _engfmt(fn):
    """Post-process the returned figure: engineering / SI tick labels
    (``1G``, ``2.5M``, ``100µ``) on every cartesian axis, instead of plotly's
    ``1e9`` or ``1B``, plus a right-aligned run/objective/constraint stamp so a
    downloaded PNG is self-identifying."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        fig = fn(*args, **kwargs)
        if isinstance(fig, go.Figure):
            apply_theme(fig)
            if args:
                _stamp_run(fig, args[0])
        return fig

    return wrapper


def _needs_objective(fn):
    """Objective-dependent figures return a note (not a traceback) when the
    run predates the manifest and no `objective=` override was given."""

    @functools.wraps(fn)
    def wrapper(runs, *args, **kwargs):
        first = runs[0] if isinstance(runs, list) else runs
        if not first.objective_known:
            return go.Figure().update_layout(
                title=f"{fn.__name__}: objective unknown for {first.name} — "
                "reload with load_run(..., objective='<metric>')",
                annotations=[{"text": "no manifest.json and can't infer from the run name",
                              "showarrow": False, "xref": "paper", "yref": "paper",
                              "x": 0.5, "y": 0.5}],
            )
        return fn(runs, *args, **kwargs)

    return wrapper


@_engfmt
@_needs_objective
def convergence(runs: Run | list[Run]) -> go.Figure:
    """Best feasible objective vs trial index. For a single single-objective
    run, every trial is also plotted (feasible / infeasible) behind the
    running-best line -- so this one panel shows both the raw
    feasible/infeasible points *and* how the best-so-far converged, without
    having to cross-reference the separate "over trials" panel. Comparing
    runs, or a single multi-objective run, stays lines-only (one per run, or
    one per objective) -- a point cloud per series would just be noise there.

    x is trial_index, not a completed-evaluation count: an abandoned trial
    (e.g. `sr_abandon_on_bad_read`) leaves a gap at its own slot instead of
    silently compressing every later trial leftward. Runs differ a lot in how
    often they abandon, so a completed-eval-count axis would put the same x
    at different points in the search budget across runs -- exactly what
    breaks multi-run comparison (the `else` branch below)."""
    fig = go.Figure()
    rs = _as_runs(runs)
    dirn = dict(objective_metrics(rs[0].objective)) if rs else {}

    if len(rs) == 1 and rs[0].is_moo:
        run = rs[0]
        x = run.trials["trial_index"]
        for m in (m for m in run.obj_metrics if m in run.trials):
            fig.add_scatter(x=x, y=_running_best_of(run, m, dirn.get(m, run.maximize)),
                            mode="lines", name=m, line_shape="hv")
        fig.update_layout(yaxis_title="best feasible", legend_title="objective")
    elif len(rs) == 1:
        run, m = rs[0], rs[0].obj_metric
        x = run.trials["trial_index"]
        feas = run.feasible_mask()
        fig.add_scatter(x=x[feas], y=run.trials[m][feas], mode="markers",
                        name="feasible", marker_color=FEASIBLE, marker_size=5)
        infeasible = ~feas & run.trials[m].notna()
        fig.add_scatter(x=x[infeasible], y=run.trials[m][infeasible], mode="markers",
                        name="infeasible", marker_color=INFEASIBLE, marker_size=5)
        fig.add_scatter(x=x, y=run.running_best(), mode="lines", name="best feasible",
                        line_color=INCUMBENT, line_shape="hv")
        fig.update_layout(yaxis_title=f"{m}", legend_title="")
        if _metric_is_log(m, run.trials[m].dropna()):
            fig.update_yaxes(type="log")
    else:
        dash = _batch_dash(rs)
        for run in rs:
            fig.add_scatter(x=run.trials["trial_index"], y=run.running_best(), mode="lines",
                            name=run.name, line_shape="hv", line_dash=dash[run.name])
        fig.update_layout(yaxis_title=f"best feasible {rs[0].obj_metric}", legend_title="run")
        log_series = (pd.concat([r.running_best().dropna() for r in rs])
                      if rs else pd.Series(dtype=float))
        if _metric_is_log(rs[0].obj_metric, log_series):
            fig.update_yaxes(type="log")

    _survey_marker(fig, rs)
    fig.update_layout(title="Convergence", xaxis_title="trial",
                      hovermode="x unified")
    return fig


def _running_best_of(run: Run, metric: str, maximize: bool) -> pd.Series:
    """Best feasible value of `metric` up to and including each trial (step
    series, forward-filled across infeasible gaps)."""
    t = run.trials
    if metric not in t:
        return pd.Series(float("nan"), index=t.index)
    vals = t[metric].where(run.feasible_mask())
    return (vals.cummax() if maximize else vals.cummin()).ffill()


@_engfmt
@_needs_objective
def objective_over_time(run: Run, highlight: int | None = None) -> go.Figure:
    """Every trial's objective value + the running best, feasible/infeasible
    split. A multi-objective run gets one stacked panel per objective (each
    with its own running best in that objective's own direction)."""
    from plotly.subplots import make_subplots

    t, feas = run.trials, run.feasible_mask()
    dirn = dict(objective_metrics(run.objective))  # metric -> maximize?
    objs = [m for m in run.obj_metrics if m and m in t] or (
        [run.obj_metric] if run.obj_metric in t else []
    )
    if not objs:
        return _note("objective over trials", "no objective metric present")
    n = len(objs)

    fig = make_subplots(rows=n, cols=1, shared_xaxes=True,
                        subplot_titles=[
                            f"{m}  ({'max' if dirn.get(m, run.maximize) else 'min'})"
                            if n > 1 else m
                            for m in objs
                        ])
    for i, m in enumerate(objs, start=1):
        show = i == 1
        fig.add_scatter(x=t["trial_index"][feas], y=t[m][feas], mode="markers",
                        name="feasible", legendgroup="f", showlegend=show,
                        marker_color=FEASIBLE, row=i, col=1)
        inf = ~feas & t[m].notna()
        fig.add_scatter(x=t["trial_index"][inf], y=t[m][inf], mode="markers",
                        name="infeasible", legendgroup="i", showlegend=show,
                        marker_color=INFEASIBLE, row=i, col=1)
        fig.add_scatter(x=t["trial_index"],
                        y=_running_best_of(run, m, dirn.get(m, run.maximize)),
                        mode="lines", line_shape="hv", line_color=INCUMBENT,
                        name="best feasible", legendgroup="b", showlegend=show, row=i, col=1)
        if _metric_is_log(m, t[m].dropna()):
            fig.update_yaxes(type="log", row=i, col=1)
    _survey_marker(fig, run)
    _mark_trial(fig, run, highlight)
    title = "objectives over trials" if n > 1 else f"{objs[0]} over trials"
    fig.update_layout(title=title, hovermode="x unified",
                      height=(300 if n == 1 else 210 * n))
    fig.update_xaxes(title_text="trial", row=n, col=1)
    return fig


@_engfmt
def feasibility(runs: Run | list[Run]) -> go.Figure:
    """Cumulative feasible fraction over trial order -- one line per run."""
    rs = _as_runs(runs)
    fig = go.Figure()
    dash = _batch_dash(rs)
    for run in rs:
        feas = run.feasible_mask().to_numpy()
        frac = feas.cumsum() / (pd.Series(range(1, len(feas) + 1)))
        fig.add_scatter(x=run.trials["trial_index"], y=frac, mode="lines",
                        name=run.name, showlegend=len(rs) > 1, line_dash=dash[run.name])
    _survey_marker(fig, rs)
    fig.update_layout(title="Cumulative feasible fraction", xaxis_title="trial",
                      yaxis_title="feasible / total", yaxis_range=[0, 1],
                      hovermode="x unified" if len(rs) > 1 else "closest")
    return fig


@_engfmt
def metric_over_trials_compare(runs: Run | list[Run], metric: str) -> go.Figure:
    """`metric`'s raw per-trial value against `trial_index`, one line per
    run -- the constraint/diagnostic sibling of `convergence` (which only
    ever plots the *objective's* running best). `metric` can be a
    constraint or an `extra_metric_names` diagnostic (`cmrr_db`, `sr_rise`,
    `settleRise`, ...) -- `trials_with_diagnostics()` (not `run.trials`
    directly) is what makes the latter available post-finalize too, same
    as `tradeoffs`. A run missing `metric` entirely (different problem,
    never measured it) is skipped, not an empty/broken trace -- comparing
    a Miller run against a circuit without a noise analysis, say, means only some runs
    have `noise_cl_v_hz`.

    Each run also gets its incumbent path overlaid: `metric`'s own value at
    whichever trial was the running-best-feasible-objective so far (see
    `_incumbent_metric_of`) -- the constraint/diagnostic-metric sibling of
    `convergence`'s raw-points-plus-running-best-line split, just per-run
    colored instead of feasible/infeasible-colored. Raw reads are faint
    markers, the incumbent path a bold line in the same run color (paired
    via `legendgroup`, so toggling a run's legend entry hides both); the
    incumbent line still carries the per-batch dash from `_batch_dash`.

    No feasible/infeasible split on the raw markers (unlike
    `objective_over_time`'s single-run scatter): overlaying N runs' own
    feasible masks as marker style on top of N runs' own colours would get
    noisy fast -- the legend (click to toggle a run) is the tool for
    picking one apart.
    """
    rs = _as_runs(runs)
    fig = go.Figure()
    dash = _batch_dash(rs)
    seen_values: list[pd.Series] = []
    for i, run in enumerate(rs):
        t = run.trials_with_diagnostics()
        if metric not in t.columns:
            continue
        color = _RUN_PALETTE[i % len(_RUN_PALETTE)]
        fig.add_scatter(x=t["trial_index"], y=t[metric], mode="markers", name=run.name,
                        marker={"color": color, "size": 5, "opacity": 0.45},
                        legendgroup=run.name)
        seen_values.append(t[metric].dropna())
        inc = _incumbent_metric_of(run, metric)
        if inc is not None and inc.notna().any():
            fig.add_scatter(x=t["trial_index"], y=inc, mode="lines",
                            name=f"{run.name} (incumbent)", legendgroup=run.name,
                            showlegend=False, line_shape="hv",
                            line={"color": color, "dash": dash[run.name], "width": 2})
    if not fig.data:
        return _note(f"{metric} over trials", "no run being compared measured this metric")
    _survey_marker(fig, rs)
    if _metric_is_log(metric, pd.concat(seen_values)):
        fig.update_yaxes(type="log")
    fig.update_layout(title=f"{metric} over trials", xaxis_title="trial", yaxis_title=metric,
                      hovermode="x unified")
    return fig


@_engfmt
def tradeoffs(run: Run, x: str, y: str, color: str | None = None,
              highlight: int | None = None) -> go.Figure:
    """Scatter of metric `x` vs `y` (optional colour = metric `color`);
    infeasible points hollow, the best point starred. `x`/`y`/`color` can be
    the objective, a constraint, or an `extra_metric_names` diagnostic
    (`cmrr_db`, `sr_rise`, ...) -- `trials_with_diagnostics()` (not
    `run.trials` directly) is what makes the latter available post-finalize
    too."""
    t, feas = run.trials_with_diagnostics(), run.feasible_mask()
    fig = go.Figure()

    marker: dict = {"size": 7}
    if color and color in t:
        marker |= {"color": t[color][feas], "colorscale": "Viridis", "showscale": True,
                   "colorbar": {"title": color}}
    fig.add_scatter(x=t[x][feas], y=t[y][feas], mode="markers", name="feasible", marker=marker)
    if (~feas).any():
        fig.add_scatter(x=t[x][~feas], y=t[y][~feas], mode="markers", name="infeasible",
                        marker={"symbol": "circle-open", "color": INFEASIBLE, "size": 7})

    bm = {k: (v[0] if isinstance(v, list) else v)
          for k, v in (run.best or {}).get("metrics", {}).items()}
    if x in bm and y in bm:
        fig.add_scatter(x=[bm[x]], y=[bm[y]], mode="markers", name="best",
                        marker={"symbol": "star", "size": 16, "color": INCUMBENT})
    _ring_trial(fig, run, highlight, x, y)
    fig.update_layout(title=f"{y} vs {x}", xaxis_title=x, yaxis_title=y)
    return fig


#: per-parameter panel height in the stacked parameter grids
_PARAM_ROW_H = 118


def _param_panels(run: Run, series_by_name: Mapping[str, Iterable[object]], *, mode: str,
                title: str, highlight: int | None) -> go.Figure:
    """One trial-indexed panel per searched parameter, stacked -- each on its
    **own real y-axis** (log where the parameter is log-scaled) so values stay
    readable. `parameter_traces` and `incumbent_path` share this.

    Every panel is a y-axis that stacks by `domain` on the ONE shared x-axis
    (not `make_subplots` -- that gives each panel its own x-axis and so a
    separate hover label). Plotly's hover is subplot-scoped, so **every panel's
    trace carries the whole parameter list** in its hovertemplate: hovering any
    panel shows the same "every parameter at trial X" box, positioned on that
    panel (via ``hovermode="x unified"``). The ``across`` spike ties the panels
    together and the cross-figure hover sync reproduces it.
    """
    import numpy as np

    names = list(series_by_name)
    bounds = {p["name"]: (p.get("bounds"), p.get("scaling"))
              for p in run.manifest.get("parameters", [])}
    x = run.trials["trial_index"]
    n = max(len(names), 1)

    raw_by_name = {name: np.asarray(list(series_by_name[name]), dtype=float) for name in names}
    colors = [COLORWAY[k % len(COLORWAY)] for k in range(n)]
    # customdata column 0 is the trial index (so a click resolves the trial via
    # _point_to_trial); the parameters follow from column 1. Shared by every panel.
    customdata = (np.column_stack([np.asarray(x, float), *(raw_by_name[nm] for nm in names)])
                  if names else np.empty((len(x), 1)))
    # a colour chip per row, keyed to that parameter's own line colour, so the
    # combined label reads like the per-trace `x unified` box on the other figures
    rows = "<br>".join(
        f'<span style="color:{colors[k]}">■</span> {nm} = %{{customdata[{k + 1}]:.4~g}}'
        for k, nm in enumerate(names)
    )
    tmpl = f"{rows}<extra></extra>"

    gap = min(0.05, 0.4 / n)
    slot = (1.0 - gap * (n - 1)) / n
    fig = go.Figure()
    axes: dict[str, dict] = {}
    for i, name in enumerate(names):
        raw = raw_by_name[name]
        b, scaling = bounds.get(name, (None, None))
        pos = raw[np.isfinite(raw) & (raw > 0)]
        logy = scaling == "log" and pos.size > 0
        yid = "y" if i == 0 else f"y{i + 1}"
        ykey = "yaxis" if i == 0 else f"yaxis{i + 1}"
        top = 1.0 - i * (slot + gap)                 # panels run top-to-bottom
        ax: dict = {"domain": [round(max(0.0, top - slot), 4), round(top, 4)],
                    "anchor": "x", "title": {"text": name, "font": {"size": 11}},
                    "nticks": 4}
        if logy:
            ax["type"] = "log"
        if b and b[0] != b[1]:
            lo, hi = float(b[0]), float(b[1])
            ax["range"] = [math.log10(lo), math.log10(hi)] if logy and lo > 0 else [lo, hi]
        axes[ykey] = ax
        fig.add_scatter(
            x=x, y=raw, mode="lines", name=name, showlegend=False, yaxis=yid,
            line={"shape": "hv" if mode == "lines" else "linear", "width": 1.5,
                  "color": colors[i]},
            customdata=customdata, hovertemplate=tmpl,
        )

    # `hovermode="x"` (not "x unified"): no auto trace-swatch line beside the
    # label, and the box anchors on whichever panel the cursor is over rather
    # than clipping off the top. The `across` spike still ties the panels.
    fig.update_layout(
        title=title, showlegend=False, hovermode="x", spikedistance=-1,
        height=_PARAM_ROW_H * n + 70, margin={"l": 64, "r": 24, "t": 56, "b": 44},
        xaxis={"domain": [0.0, 1.0], "anchor": "y" if n == 1 else f"y{n}",
               "title": {"text": "trial"}, "showspikes": True, "spikesnap": "cursor",
               "spikemode": "across", "spikedash": "solid", "spikethickness": 1,
               "spikecolor": SELECTED_TRIAL},
        **axes,
    )

    # `add_vline` on this hand-rolled multi-y-axis figure only spans the first
    # panel, so draw the survey / selected-trial rules as full-height paper
    # shapes instead.
    def _vrule(xv: float, dash: str, colour: str, width: float, label: str, side: str) -> None:
        fig.add_shape(type="line", x0=xv, x1=xv, xref="x", y0=0, y1=1, yref="paper",
                      line={"dash": dash, "color": colour, "width": width})
        fig.add_annotation(x=xv, y=1, xref="x", yref="paper", text=label, showarrow=False,
                           xanchor="right" if side == "left" else "left", yanchor="bottom",
                           font={"size": 10, "color": colour})

    if run.survey_n:
        _vrule(run.survey_n - 0.5, "dot", SURVEY_LINE, 1, f"survey ({run.survey_n})", "left")
    if highlight is not None and _trial_row(run, highlight) is not None:
        _vrule(highlight, "dash", SELECTED_TRIAL, 1.5, f"trial {highlight}", "right")
    return fig


@_engfmt
def parameter_traces(run: Run, highlight: int | None = None) -> go.Figure:
    """Small-multiples: each searched parameter's value vs trial_index."""
    names = run.param_names
    if not names:
        return _note("Parameter values over trials", "no searched parameters known for this run")
    return _param_panels(
        run, {n: run.trials[n] for n in names}, mode="markers+lines",
        title="Parameter values over trials", highlight=highlight,
    )


@_engfmt
@_needs_objective
def parameter_effects(run: Run, highlight: int | None = None) -> go.Figure:
    """Each searched parameter vs the objective, feasible/infeasible coloured."""
    names = run.param_names
    if not names:
        return _note(f"Parameter vs {run.obj_metric}", "no searched parameters known for this run")
    feas = run.feasible_mask()
    from plotly.subplots import make_subplots

    ncol = 3
    nrow = -(-len(names) // ncol)
    fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=names)
    ti = run.trials.get("trial_index")
    for i, n in enumerate(names):
        r, c = i // ncol + 1, i % ncol + 1
        fig.add_scatter(x=run.trials[n][feas], y=run.trials[run.obj_metric][feas],
                        mode="markers", row=r, col=c, showlegend=False,
                        customdata=None if ti is None else ti[feas],
                        marker={"color": FEASIBLE, "size": 5})
        fig.add_scatter(x=run.trials[n][~feas], y=run.trials[run.obj_metric][~feas],
                        mode="markers", row=r, col=c, showlegend=False,
                        customdata=None if ti is None else ti[~feas],
                        marker={"color": INFEASIBLE, "size": 5})
        _ring_trial(fig, run, highlight, n, run.obj_metric, row=r, col=c)
    fig.update_layout(title=f"Parameter vs {run.obj_metric}", height=260 * nrow)
    return fig


@_engfmt
@_needs_objective
def sensitivity(run: Run) -> go.Figure:
    """|Spearman correlation| of each parameter with the objective (feasible
    trials only) -- a quick 'which knobs move it' ranking."""
    sub = run.trials[run.feasible_mask()]
    y = sub[run.obj_metric]
    corr = {}
    for n in run.param_names:
        col = sub.get(n)
        if col is not None and col.nunique(dropna=True) > 1 and y.nunique(dropna=True) > 1:
            corr[n] = abs(col.corr(y, method="spearman"))
        else:
            corr[n] = float("nan")
    corr = dict(sorted(corr.items(), key=lambda kv: (kv[1] if pd.notna(kv[1]) else -1)))
    fig = go.Figure(go.Bar(x=list(corr.values()), y=list(corr), orientation="h"))
    fig.update_layout(title=f"|rank correlation| with {run.obj_metric}  (feasible trials)",
                      xaxis_title="|Spearman rho|", xaxis_range=[0, 1])
    return fig


@_engfmt
@_needs_objective
def sensitivity_compare(runs: Run | list[Run]) -> go.Figure:
    """`sensitivity`'s multi-run sibling: |Spearman correlation| of each
    parameter with *its own run's* objective, grouped bars side by side per
    run -- which knobs matter, and whether that agrees across runs. Params
    only some of the runs searched still get a bar (NaN/zero for the rest)."""
    rs = _as_runs(runs)
    names: list[str] = []
    for run in rs:
        names += [n for n in run.param_names if n not in names]
    if not names:
        return _note("sensitivity", "no searched parameters known for these runs")

    fig = go.Figure()
    for run in rs:
        sub = run.trials[run.feasible_mask()]
        y = sub.get(run.obj_metric)
        vals = []
        for n in names:
            col = sub.get(n)
            if (y is not None and col is not None
                    and col.nunique(dropna=True) > 1 and y.nunique(dropna=True) > 1):
                vals.append(abs(col.corr(y, method="spearman")))
            else:
                vals.append(float("nan"))
        fig.add_bar(x=names, y=vals, name=run.name)
    fig.update_layout(title="|rank correlation| with objective, by run  (feasible trials)",
                      barmode="group", yaxis_title="|Spearman rho|", yaxis_range=[0, 1],
                      legend_title="run")
    return fig


@_engfmt
def timing(run: Run, highlight: int | None = None) -> go.Figure:
    """Per-trial sim / BO / ask wall-clock, from the `trials.jsonl` timing
    columns (`sim_s`, `bo_s`, `ask_s`), plus -- dashed -- whichever
    per-stage columns (`_STAGE_TIMING_COLS`) the run journaled. sim/BO/ask
    are the round's time split evenly across its `batch_size` trials, so a
    round really takes batch_size x that."""
    tf = run.timing_frame()
    fig = go.Figure()
    for col, name in (
        ("sim_s", "sim (round ÷ batch)"),
        ("bo_s", "BO (round ÷ batch)"),
        ("ask_s", "ask (round ÷ batch)"),
    ):
        if col in tf.columns and tf[col].notna().any():
            fig.add_scatter(x=tf["trial_index"], y=tf[col], mode="lines", name=name)
    for col, name in _STAGE_TIMING_COLS.items():
        if col in tf.columns and tf[col].notna().any():
            fig.add_scatter(
                x=tf["trial_index"], y=tf[col], mode="lines", name=name,
                line={"dash": "dot"}, connectgaps=False,
            )
    _survey_marker(fig, run)
    _mark_trial(fig, run, highlight)
    fig.update_layout(title="Per-trial wall clock", xaxis_title="trial",
                      yaxis_title="seconds", hovermode="x unified")
    return fig


# ------------------------------------------------------- model uncertainty
#
# `bopac.optim.convergence`'s per-trial surrogate-uncertainty columns: how
# the objective GP's own confidence (and, for a `cheap_truth` problem, its
# accuracy against ground truth) moves over a campaign.

_CONV_HAS_TRUTH = ("conv_rmse_true", "conv_cover95")


def _conv_frame(run: Run) -> pd.DataFrame:
    """`run.trials`' `trial_index` + whichever `conv_*` columns it has,
    rows with no BO-trial data dropped. Empty (just `trial_index`) for a
    run that predates these columns, or one with none logged yet."""
    t = run.trials
    have = [c for c in (
        "conv_acq", "conv_sd_cand", "conv_sd_mean", "conv_space",
        "conv_rmse_true", "conv_cover95", "conv_rmse_true_near", "conv_cover95_near",
    ) if c in t.columns]
    if "trial_index" not in t.columns or not have:
        return pd.DataFrame({"trial_index": pd.Series(dtype="int64")})
    mask = t[have].notna().any(axis=1)
    return t.loc[mask, ["trial_index", *have]].reset_index(drop=True)


_PRED_MIN_HISTORY = 5   # observations of a metric before its running sd is trusted
_PRED_WINDOW = 20       # trials in the rolling RMSE / coverage


def _pred_observed(t: pd.DataFrame, metric: str) -> pd.Series | None:
    """What was measured for `metric`, in the units the model predicted it in: the
    column itself, or -- for a ``log_X`` metric the dashboard shows as ``X`` -- its log."""
    import numpy as np

    if metric in t.columns:
        return pd.to_numeric(t[metric], errors="coerce")
    if metric.startswith("log_") and metric[4:] in t.columns:
        raw = pd.to_numeric(t[metric[4:]], errors="coerce")
        return pd.Series(np.log(raw.where(raw > 0)), index=t.index)
    return None


def prediction_error_frame(run: Run) -> pd.DataFrame:
    """One-step-ahead prediction error of the surrogate, from the ``conv_pred`` column
    (the model's ``{metric: [mean, sd]}`` at each proposed point, logged before the
    point was simulated) against what was then measured. Columns: ``trial_index`` and,
    per metric, ``<m>|nerr`` (error / running sd of that metric over earlier trials --
    1.0 is no better than predicting the mean) and ``<m>|z`` (error / predictive sd).
    Empty for a run without ``conv_pred``, or where nothing was measured."""
    import json

    import numpy as np

    t = run.trials
    if "conv_pred" not in t.columns or "trial_index" not in t.columns:
        return pd.DataFrame({"trial_index": pd.Series(dtype="int64")})
    order = t.sort_values("trial_index")
    preds: dict[int, dict[str, list[float]]] = {}
    for ti, raw in zip(order["trial_index"], order["conv_pred"], strict=False):
        if isinstance(raw, str) and raw:
            try:
                preds[int(ti)] = json.loads(raw)
            except ValueError:
                continue
    if not preds:
        return pd.DataFrame({"trial_index": pd.Series(dtype="int64")})
    metrics = list(dict.fromkeys(m for p in preds.values() for m in p))
    out = pd.DataFrame({"trial_index": order["trial_index"].to_numpy(int)})
    for m in metrics:
        obs = _pred_observed(order.reset_index(drop=True), m)
        if obs is None:
            continue
        y = obs.to_numpy(float)
        pair = np.array([
            preds.get(int(ti), {}).get(m, [np.nan, np.nan]) for ti in out["trial_index"]
        ], dtype=float)
        mu, sd = pair[:, 0], pair[:, 1]
        run_sd = np.full(len(y), np.nan)
        for i in range(len(y)):
            seen = y[:i][np.isfinite(y[:i])]
            if len(seen) >= _PRED_MIN_HISTORY and seen.std() > 0:
                run_sd[i] = seen.std()
        err = y - mu
        out[f"{m}|nerr"] = err / run_sd
        out[f"{m}|z"] = err / np.where(sd > 0, sd, np.nan)
    keep = [c for c in out.columns if "|" in c]
    return out.loc[out[keep].notna().any(axis=1)].reset_index(drop=True) if keep else out.iloc[:0]


@_engfmt
def model_uncertainty(run: Run) -> go.Figure:
    """Panels of `bopac.optim.convergence`'s per-trial columns, over trial
    index: `conv_acq` (the classic stopping signal -- linear y, it goes
    strongly negative for a log-acqf as the run converges); `conv_sd_cand` /
    `conv_sd_mean` together (log y); and, when the problem logged ground
    truth (`cheap_truth`), two more panels -- RMSE vs. the true objective,
    and 95%-coverage with a dashed 0.95 reference line (near it is well
    calibrated, well below it is overconfident). A note instead of an empty
    plot for a run that predates these columns. The title flags a run whose
    model only ever covered a subspace (the dropout node with ``d < D``)."""
    from plotly.subplots import make_subplots

    cf = _conv_frame(run)
    if cf.empty:
        return _note("Model uncertainty", "no conv_* columns on this run (predates them)")
    has_truth = any(c in cf.columns for c in _CONV_HAS_TRUTH)
    pf = prediction_error_frame(run)
    pred_metrics = sorted({c.split("|")[0] for c in pf.columns if c.endswith("|nerr")})
    rows = 4 if has_truth else 2
    titles = ["acquisition value (conv_acq)", "posterior sd (standardized units)"]
    if has_truth:
        titles += ["RMSE vs. true objective", "coverage (fraction within mean ± 1.96 sd)"]
    pred_row = rows + 1 if pred_metrics else 0
    if pred_metrics:
        rows += 2
        titles += [
            f"one-step prediction RMSE (rolling {_PRED_WINDOW}; error / running sd, 1 = mean-only)",
            f"one-step coverage (rolling {_PRED_WINDOW}; within ± 1.96 predicted sd)",
        ]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=titles)
    x = cf["trial_index"]
    if "conv_acq" in cf.columns:
        fig.add_scatter(x=x, y=cf["conv_acq"], mode="markers+lines", name="conv_acq",
                        marker={"size": 5, "color": COLORWAY[0]}, row=1, col=1)
    if "conv_sd_cand" in cf.columns:
        fig.add_scatter(x=x, y=cf["conv_sd_cand"], mode="markers+lines",
                        name="sd at candidate", marker={"size": 5, "color": COLORWAY[1]},
                        row=2, col=1)
    if "conv_sd_mean" in cf.columns:
        fig.add_scatter(x=x, y=cf["conv_sd_mean"], mode="markers+lines",
                        name="mean sd (total uncertainty)",
                        marker={"size": 5, "color": COLORWAY[2]}, row=2, col=1)
    fig.update_yaxes(type="log", row=2, col=1)
    if has_truth:
        if "conv_rmse_true" in cf.columns:
            fig.add_scatter(x=x, y=cf["conv_rmse_true"], mode="markers+lines",
                            name="RMSE vs. truth", marker={"size": 5, "color": COLORWAY[3]},
                            row=3, col=1)
        if "conv_rmse_true_near" in cf.columns:
            fig.add_scatter(x=x, y=cf["conv_rmse_true_near"], mode="markers+lines",
                            name="RMSE vs. truth (near-optimal 10%)",
                            marker={"size": 5, "color": COLORWAY[3]},
                            line={"dash": "dot"}, row=3, col=1)
        if "conv_cover95" in cf.columns:
            fig.add_scatter(x=x, y=cf["conv_cover95"], mode="markers+lines",
                            name="95% coverage", marker={"size": 5, "color": COLORWAY[4]},
                            row=4, col=1)
        if "conv_cover95_near" in cf.columns:
            fig.add_scatter(x=x, y=cf["conv_cover95_near"], mode="markers+lines",
                            name="95% coverage (near-optimal 10%)",
                            marker={"size": 5, "color": COLORWAY[4]},
                            line={"dash": "dot"}, row=4, col=1)
        fig.add_hline(y=0.95, line_dash="dot", line_color=REFERENCE_LINE, row=4, col=1)
        fig.update_yaxes(range=[0, 1], row=4, col=1)
    if pred_metrics:
        obj = str(run.manifest.get("objective_metric") or "")
        pred_metrics.sort(key=lambda m: (m not in (obj, f"log_{obj}"), m))
        for k, m in enumerate(pred_metrics[:8]):
            sub_f = pf[["trial_index", f"{m}|nerr", f"{m}|z"]].dropna(how="all")
            rmse = (sub_f[f"{m}|nerr"] ** 2).rolling(_PRED_WINDOW, min_periods=5).mean() ** 0.5
            cover = (sub_f[f"{m}|z"].abs() <= 1.96).where(sub_f[f"{m}|z"].notna()).rolling(
                _PRED_WINDOW, min_periods=5).mean()
            color = COLORWAY[k % len(COLORWAY)]
            fig.add_scatter(x=sub_f["trial_index"], y=rmse, mode="lines", name=m,
                            legendgroup=m, line={"color": color}, row=pred_row, col=1)
            fig.add_scatter(x=sub_f["trial_index"], y=cover, mode="lines", name=m,
                            legendgroup=m, showlegend=False, line={"color": color},
                            row=pred_row + 1, col=1)
        fig.add_hline(y=1.0, line_dash="dot", line_color=REFERENCE_LINE, row=pred_row, col=1)
        fig.add_hline(y=0.95, line_dash="dot", line_color=REFERENCE_LINE, row=pred_row + 1, col=1)
        fig.update_yaxes(range=[0, 1], row=pred_row + 1, col=1)
    _survey_marker(fig, run)
    subspace_note = ""
    if "conv_space" in cf.columns and (cf["conv_space"] == "subspace").any():
        subspace_note = "  (subspace -- dropout node, d < D)"
    fig.update_layout(title=f"Model uncertainty{subspace_note}", height=220 * rows,
                      hovermode="x unified")
    fig.update_xaxes(title_text="trial", row=rows, col=1)
    return fig


def _batch_conv_matrix(rs: list[Run], col: str) -> tuple[list[int], Any]:
    """`(x, mat)` -- `mat` is `len(rs) x n` of `col`'s value per trial index
    (NaN where that trial has none), for `convergence_by_batch`-style
    per-batch aggregation."""
    import numpy as np

    n = max((int(r.trials["trial_index"].max()) + 1 for r in rs if len(r.trials)), default=0)
    mat = np.full((len(rs), n), np.nan)
    for k, r in enumerate(rs):
        if col not in r.trials.columns:
            continue
        idx = r.trials["trial_index"].to_numpy(int)
        mat[k, idx] = pd.to_numeric(r.trials[col], errors="coerce").to_numpy(float)
    return list(range(n)), mat


@_engfmt
def model_uncertainty_compare(runs: Run | list[Run]) -> go.Figure:
    """`model_uncertainty`'s per-batch sibling, for the compare page: one
    line per batch (median over its runs, min-max band when it has more
    than one) of `conv_sd_mean` and `conv_acq` against trial index -- the
    same batch grouping/aggregation as `convergence_by_batch` -- plus a
    third panel of median `conv_rmse_true` when any compared run logged
    ground truth (`cheap_truth`). A note when nothing in the comparison
    logged these columns."""
    import numpy as np
    from plotly.subplots import make_subplots

    rs = _as_runs(runs)
    groups = _batch_groups(rs)
    cols = ["conv_sd_mean", "conv_acq"]
    titles = ["mean sd (total uncertainty)", "acquisition value"]
    if any("conv_rmse_true" in r.trials.columns for r in rs):
        cols.append("conv_rmse_true")
        titles.append("RMSE vs. true objective")
    if not any(c in r.trials.columns for r in rs for c in cols):
        return _note("Model uncertainty by batch", "no conv_* columns on these runs")
    rows = len(cols)
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=titles)
    for i, (batch, grp) in enumerate(groups.items()):
        colour = _RUN_PALETTE[i % len(_RUN_PALETTE)]
        for row, col in enumerate(cols, start=1):
            x, mat = _batch_conv_matrix(grp, col)
            if not x or np.isnan(mat).all():
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(mat, axis=0)
                lo, hi = np.nanmin(mat, axis=0), np.nanmax(mat, axis=0)
            if len(grp) > 1:
                fig.add_scatter(x=x + x[::-1], y=list(hi) + list(lo[::-1]), fill="toself",
                                fillcolor=colour, opacity=0.15, line={"width": 0},
                                hoverinfo="skip", showlegend=False, legendgroup=batch,
                                row=row, col=1)
            fig.add_scatter(x=x, y=med, mode="lines", name=f"{batch} (n={len(grp)})",
                            legendgroup=batch, showlegend=row == 1,
                            line={"color": colour, "shape": "hv", "width": 2}, row=row, col=1)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_layout(title="Model uncertainty by batch  (median over runs, min-max band)",
                      height=240 * rows, hovermode="x unified", legend_title="batch")
    fig.update_xaxes(title_text="trial", row=rows, col=1)
    return fig


# ------------------------------------------------------------- lengthscales


def _lengthscales_long(run: Run) -> pd.DataFrame:
    """One row per (trial_index, param) with that step's relevance
    (`1/lengthscale**2`, normalized to sum 1 over the params *that step
    reported*), from `conv_lengthscales`'s JSON. Empty when the column is
    absent or no row parses."""
    t = run.trials
    if "conv_lengthscales" not in t.columns or "trial_index" not in t.columns:
        return pd.DataFrame(columns=["trial_index", "param", "relevance"])
    rows = []
    for ti, raw in zip(t["trial_index"], t["conv_lengthscales"], strict=False):
        if not isinstance(raw, str) or not raw:
            continue
        try:
            ls = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue
        rel = {p: (1.0 / v**2 if v > 0 else float("nan")) for p, v in ls.items()}
        total = sum(v for v in rel.values() if v == v) or 1.0
        for p, v in rel.items():
            rows.append({"trial_index": int(ti), "param": p, "relevance": v / total})
    return pd.DataFrame(rows, columns=["trial_index", "param", "relevance"])


@_engfmt
def lengthscales(run: Run) -> go.Figure:
    """Heatmap of the objective GP's per-dimension relevance
    (`1/lengthscale**2`, normalized to sum 1 each step -- so a cell reads
    as "share of what the model currently thinks matters"), trial index x
    parameter (manifest order), plus `conv_eff_dim` as a line below it. A
    note instead of an empty plot for a run that predates `conv_lengthscales`."""
    from plotly.subplots import make_subplots

    long = _lengthscales_long(run)
    if long.empty:
        return _note("Lengthscales", "no conv_lengthscales on this run (predates it)")
    params = [p for p in run.param_names if p in set(long["param"])] or sorted(
        long["param"].unique()
    )
    wide = long.pivot_table(index="param", columns="trial_index", values="relevance")
    wide = wide.reindex(params)
    x = list(wide.columns)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        row_heights=[0.7, 0.3],
                        subplot_titles=["relevance (1/lengthscale², share of total)",
                                        "effective dimension"])
    fig.add_heatmap(x=x, y=params, z=wide.to_numpy(), colorscale="Viridis", zmin=0, zmax=1,
                    colorbar={"title": "share", "len": 0.6, "y": 0.82},
                    hovertemplate="trial %{x}<br>%{y}: %{z:.2f}<extra></extra>", row=1, col=1)
    t = run.trials
    if "conv_eff_dim" in t.columns:
        ed = t[["trial_index", "conv_eff_dim"]].dropna()
        fig.add_scatter(x=ed["trial_index"], y=ed["conv_eff_dim"], mode="markers+lines",
                        name="eff. dim", marker={"size": 5, "color": COLORWAY[0]},
                        row=2, col=1)
        fig.add_hline(y=len(run.param_names), line_dash="dot", line_color=REFERENCE_LINE,
                      annotation_text="D", row=2, col=1)
    _survey_marker(fig, run)
    fig.update_layout(title="Lengthscales", height=560, hovermode="closest")
    fig.update_xaxes(title_text="trial", row=2, col=1)
    fig.update_yaxes(title_text="effective dim", row=2, col=1)
    return fig


def _metric_direction(run: Run, metric: str) -> str:
    """'max' or 'min' -- higher/lower is better for this metric."""
    if metric == run.obj_metric:
        return "max" if run.maximize else "min"
    ops = {c.op for c in run.constraints.get(metric, [])}
    if ops == {"<="}:
        return "min"
    return "max"   # ">=", a two-sided band (no better side), or unconstrained


# Metrics that are already a log / ratio measure -- keep them linear.
_LINEAR_METRICS = {"gain", "pm", "gain_margin", "phase_margin", "n_saturated"}


def _metric_is_log(name: str, values) -> bool:
    """True when a metric axis reads better on a log scale: its positive
    values span >~1.5 decades (power, GBW, currents). dB / degree / ratio
    metrics (`gain`, `pm`, ...) stay linear regardless."""
    import numpy as np

    if name in _LINEAR_METRICS or name.endswith(("_db", "_deg", "_margin")):
        return False
    v = np.asarray(list(values), dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    return v.size > 1 and float(v.max() / v.min()) > 30.0


@_engfmt
@_needs_objective
def objective_distribution(run: Run) -> go.Figure:
    """Histogram of the objective over all completed trials vs the feasible
    subset, with the best feasible value marked."""
    t, m, feas = run.trials, run.obj_metric, run.feasible_mask()
    fig = go.Figure()
    fig.add_histogram(x=t[m].dropna(), name="all completed", opacity=0.55, marker_color=NEUTRAL)
    fig.add_histogram(x=t[m][feas], name="feasible", opacity=0.7, marker_color=FEASIBLE)
    rb = run.running_best().dropna()
    if len(rb):
        fig.add_vline(x=rb.iloc[-1], line_color=INCUMBENT, line_dash="dash",
                      annotation_text="best feasible")
    fig.update_layout(title=f"{m} distribution", barmode="overlay", xaxis_title=m,
                      yaxis_title="trials")
    return fig


@_engfmt
@_needs_objective
def objective_distribution_compare(runs: Run | list[Run]) -> go.Figure:
    """`objective_distribution`'s multi-run sibling: one box (feasible trials
    only) per run, so the spread and median are comparable at a glance --
    overlaid histograms stop being readable past two runs, a box per run
    doesn't. Comparing runs on *different* objectives still plots (there's no
    guarantee every compared run shares one), but the box names spell out
    which metric each run is on rather than implying a common axis."""
    rs = _as_runs(runs)
    same_metric = len({r.obj_metric for r in rs}) <= 1
    fig = go.Figure()
    series = []
    for run in rs:
        m = run.obj_metric
        if not m or m not in run.trials:
            continue
        vals = run.trials[m][run.feasible_mask()]
        series.append(vals)
        label = run.name if same_metric else f"{run.name} ({m})"
        fig.add_box(y=vals, name=label, boxpoints="all", jitter=0.4, pointpos=0)
    if not fig.data:
        return _note("feasible objective distribution",
                     "no objective values recorded for these runs")
    fig.update_layout(title="feasible objective distribution, by run",
                      yaxis_title="objective value" if same_metric else "objective value (mixed)",
                      showlegend=False)
    if same_metric and _metric_is_log(rs[0].obj_metric, pd.concat(series, ignore_index=True)):
        fig.update_yaxes(type="log")
    return fig


@_engfmt
@_needs_objective
def generation_comparison(run: Run) -> go.Figure:
    """Feasible-objective distribution grouped by which Ax generation node
    produced each trial -- the "is BO actually working?" check.

    Nodes you'll see: `survey/attached` (the pre-loop Sobol survey, attached
    with no node tag), `Sobol`/`CenterOfSearchSpace` (Ax's own quasi-random
    init), and **`MBM`** = *Modular BoTorch Model* -- the Bayesian-optimisation
    node: it fits a GP surrogate to every trial so far and maximises an
    acquisition function to pick the next point. If the MBM box sits clearly
    better than the Sobol/survey boxes, the model is beating random; if they
    overlap, it isn't (yet)."""
    t, m = run.trials, run.obj_metric
    node = t["generation_node"].fillna("survey/attached").astype(str)
    fig = go.Figure()
    for name in node.unique():
        sel = (node == name) & run.feasible_mask()
        fig.add_box(y=t[m][sel], name=name, boxpoints="all", jitter=0.4, pointpos=0)
    fig.update_layout(title=f"feasible {m} by generation node  (MBM = BO surrogate)",
                      yaxis_title=m, showlegend=False)
    return fig


@_engfmt
@_needs_objective
def pareto(run: Run, x: str, y: str) -> go.Figure:
    """Feasible trials in (x, y) metric space with the non-dominated front
    connected. Better direction per axis is inferred from the objective /
    constraints (higher for the objective and `>=` constraints, lower for
    `<=`); other metrics default to higher-is-better. `x`/`y` can be an
    `extra_metric_names` diagnostic -- see `tradeoffs`'s docstring on why
    this reads `trials_with_diagnostics()`, not `run.trials` directly."""
    import numpy as np

    t = run.trials_with_diagnostics()
    t = t[run.feasible_mask() & t[x].notna() & t[y].notna()]
    if t.empty:
        return go.Figure().update_layout(title=f"pareto {y} vs {x} — no feasible points")

    dx, dy = _metric_direction(run, x), _metric_direction(run, y)
    cost = np.column_stack([
        -t[x].to_numpy() if dx == "max" else t[x].to_numpy(),
        -t[y].to_numpy() if dy == "max" else t[y].to_numpy(),
    ])
    nd = np.ones(len(cost), bool)
    for i in range(len(cost)):
        nd[i] = not np.any(
            np.all(cost <= cost[i], axis=1) & np.any(cost < cost[i], axis=1)
        )
    front = t[nd].sort_values(x)

    fig = go.Figure()
    fig.add_scatter(x=t[x], y=t[y], mode="markers", name="feasible",
                    marker={"color": INFEASIBLE, "size": 6})
    fig.add_scatter(x=front[x], y=front[y], mode="lines+markers", name="Pareto front",
                    marker={"color": INCUMBENT, "size": 8})
    fig.update_layout(title=f"Pareto: {y} vs {x}  ({x}↑ if better={dx=='max'}, "
                      f"{y}↑ if better={dy=='max'})",
                      xaxis_title=x, yaxis_title=y)
    return fig


@_engfmt
def constraint_activity(run: Run) -> go.Figure:
    """Per constraint: the signed slack `bound - metric` (`<=`) or
    `metric - bound` (`>=`) over feasible trials, and the incumbent's slack.
    Near-zero slack => the constraint is binding at the optimum."""
    from plotly.subplots import make_subplots

    cons = run.constraint_list
    if not cons:
        return go.Figure().update_layout(title="no outcome constraints")
    feas = run.feasible_mask()
    bm = {k: (v[0] if isinstance(v, list) else v)
          for k, v in (run.best or {}).get("metrics", {}).items()}

    fig = make_subplots(rows=1, cols=len(cons),
                        subplot_titles=[f"{c.metric} {c.op} {_eng(c.bound)}" for c in cons])
    for i, c in enumerate(cons, start=1):
        if c.metric not in run.trials:
            continue
        vals = run.trials[c.metric][feas]
        slack = (c.bound - vals) if c.op == "<=" else (vals - c.bound)
        fig.add_box(y=slack, name=c.metric, row=1, col=i, showlegend=False,
                    boxpoints="all", jitter=0.4)
        if c.metric in bm:
            b = (c.bound - bm[c.metric]) if c.op == "<=" else (bm[c.metric] - c.bound)
            fig.add_scatter(x=[c.metric], y=[b], mode="markers", row=1, col=i,
                            showlegend=False, marker={"symbol": "star", "size": 14,
                                                      "color": INCUMBENT})
        fig.add_hline(y=0, line_dash="dot", line_color=REFERENCE_LINE, row=1, col=i)
    fig.update_layout(title="Constraint slack over feasible trials (★ = incumbent)")
    return fig


@_engfmt
def constraint_traces(run: Run, highlight: int | None = None) -> go.Figure:
    """Each constraint metric over trial order, with the forbidden region
    (beyond the bound) shaded. Points are green when the trial meets *every*
    constraint, red otherwise; the incumbent is starred. Shows how the
    campaign approached (and stayed inside) each limit."""
    import numpy as np
    from plotly.subplots import make_subplots

    groups = {m: cs for m, cs in run.constraints.items() if m in run.trials}
    if not groups:
        return _note("constraint traces", "no outcome constraints on a present metric")

    t = run.trials
    x = t["trial_index"]
    feas = run.feasible_mask().to_numpy()
    bm = {k: (v[0] if isinstance(v, list) else v)
          for k, v in (run.best or {}).get("metrics", {}).items()}

    # one panel per metric; a two-sided band shades both forbidden sides
    titles = [
        f"{m}  " + ", ".join(f"{c.op} {_eng(c.bound)}" for c in cs) for m, cs in groups.items()
    ]
    fig = make_subplots(rows=len(groups), cols=1, shared_xaxes=True, subplot_titles=titles)
    for i, (metric, cs) in enumerate(groups.items(), start=1):
        v = t[metric].to_numpy(dtype=float)
        finite = v[np.isfinite(v)]
        bounds = [float(c.bound) for c in cs]
        log = _metric_is_log(metric, [*finite[finite > 0], *bounds]) and min(bounds) > 0

        # work in the axis's own coordinate (log10 for a log axis) to size the
        # margins -- the forbidden side of each bound gets the bigger one so
        # the shaded band is always visible even when no trial crossed it.
        if log:
            pos = finite[finite > 0]
            d = np.log10(pos) if pos.size else np.log10(bounds)
            bs = [math.log10(b) for b in bounds]
            near, far = 0.15, 0.6                         # decades
        else:
            d = finite if finite.size else np.array(bounds)
            bs = bounds
            span = float(np.ptp([*d, *bs])) or max(abs(b) for b in bs) or 1.0
            near, far = 0.08 * span, 0.4 * span
        lo, hi = float(np.min([*d, *bs])), float(np.max([*d, *bs]))
        upper = [b for c, b in zip(cs, bs, strict=True) if c.op == "<="]
        lower = [b for c, b in zip(cs, bs, strict=True) if c.op != "<="]
        lo_ax = lo - (far if lower else near)
        hi_ax = hi + (far if upper else near)

        # traces first -- add_hrect/add_hline with row/col silently no-op on
        # an empty subplot (they resolve the axis from an existing trace).
        for label, mask, colour in (("meets all", feas, FEASIBLE),
                                    ("infeasible", ~feas, VIOLATION)):
            fig.add_scatter(x=x[mask], y=t[metric][mask], mode="markers",
                            marker={"color": colour, "size": 5}, name=label,
                            legendgroup=label, showlegend=(i == 1), row=i, col=1)
        if metric in bm:
            fig.add_scatter(x=[x.iloc[-1]], y=[bm[metric]], mode="markers",
                            marker={"symbol": "star", "size": 13, "color": INCUMBENT,
                                    "line": {"width": 1, "color": _SURFACE}},
                            name="incumbent", showlegend=(i == 1), row=i, col=1)

        # Unlike `update_yaxes(range=...)`, shapes take REAL data values even
        # on a log axis -- undo the log10 used above to size them.
        def real(y: float, log: bool = log) -> float:
            return 10.0**y if log else y

        for b in upper:     # forbidden above
            fig.add_hrect(y0=real(b), y1=real(hi_ax), fillcolor=CONSTRAINT_SHADE,
                          line_width=0, layer="below", row=i, col=1)
        for b in lower:     # forbidden below
            fig.add_hrect(y0=real(lo_ax), y1=real(b), fillcolor=CONSTRAINT_SHADE,
                          line_width=0, layer="below", row=i, col=1)
        for b in bs:
            fig.add_hline(y=real(b), line_dash="dash", line_color=REFERENCE_LINE,
                          line_width=1, row=i, col=1)
        fig.update_yaxes(type="log" if log else "linear",
                         range=[lo_ax, hi_ax], row=i, col=1)
    _survey_marker(fig, run)
    _mark_trial(fig, run, highlight)
    fig.update_layout(title="Constraint metrics over trials (shaded = forbidden)",
                      height=230 * len(groups))
    fig.update_xaxes(title_text="trial", row=len(groups), col=1)
    return fig


@_engfmt
@_needs_objective
def parallel_coordinates(run: Run) -> go.Figure:
    """Every feasible trial as a polyline across the searched parameters, the
    objective, any constraint metrics, and any other scalar diagnostic
    (`extra_metric_names` -- `cmrr_db`, `sr_rise`, ...), coloured by
    objective value.

    Drag along any axis to brush a range: lines outside it fade to light
    grey (`unselected`), and you can drag the axis *labels* to reorder.
    """
    t = run.trials_with_diagnostics()
    t = t[run.feasible_mask()]
    if t.empty:
        return _note("parallel coordinates", "no feasible points")

    metrics = {run.obj_metric, *run.constraints, *run.extra_metric_names} - {""}
    dims = []
    for n in [*run.param_names, *sorted(m for m in metrics if m in t)]:
        if n not in t or any(d["label"] == n for d in dims):
            continue
        dim: dict = {"label": n, "values": t[n]}
        if n in metrics:
            dim["tickformat"] = "~s"  # 1G, not 1e9
        dims.append(dim)

    fig = go.Figure(go.Parcoords(
        line={"color": t[run.obj_metric], "colorscale": "Viridis", "showscale": True,
              "colorbar": {"title": run.obj_metric}},
        dimensions=dims,
        unselected={"line": {"color": NEUTRAL, "opacity": 0.15}},
        labelangle=-20,
    ))
    fig.update_layout(
        title=f"Feasible trials in parameter space (colour = {run.obj_metric}; "
              "drag an axis to brush)",
        margin={"l": 80, "r": 40, "t": 80, "b": 30},
    )
    return fig


@_engfmt
@_needs_objective
def incumbent_path(run: Run, highlight: int | None = None) -> go.Figure:
    """The running-best point's parameter values over trials -- how the
    incumbent moved through the search space as BO progressed."""
    names = run.param_names
    if not names:
        return _note("Incumbent parameter values over trials",
                     "no searched parameters known for this run")
    feas = run.feasible_mask()
    m, better = run.obj_metric, run.maximize
    best_row: dict[str, list] = {n: [] for n in names}
    best_val, best_idx = (-1e300 if better else 1e300), None
    for i in run.trials.index:
        if feas[i] and pd.notna(run.trials.loc[i, m]):
            v = run.trials.loc[i, m]
            if (v > best_val) if better else (v < best_val):
                best_val, best_idx = v, i
        for n in names:
            best_row[n].append(run.trials.loc[best_idx, n] if best_idx is not None else None)

    return _param_panels(
        run, best_row, mode="lines",
        title="Incumbent parameter values over trials", highlight=highlight,
    )


@_engfmt
def diagnostics_over_trials(run: Run, highlight: int | None = None) -> go.Figure:
    """Small-multiples of the per-device operating point over the campaign,
    from `run.diagnostics_frame()`: gm/ID per device, saturation margin per
    device (below the dashed zero line = not pinched off), the whole-circuit
    `n_saturated` count, and one more panel per other scalar diagnostic the
    problem logs (`run.extra_metric_names`, minus `n_saturated` -- e.g.
    `cmrr_db`, `sr_rise`/`sr_fall`, `pz_gap_pct`, `gain_margin` for
    `miller`) -- so a new metric a `Problem` starts returning
    from `evaluate()` shows up here without a board code change. The panels
    share one x-axis with an ``across`` spike, and each panel's own
    `x unified` hover lists every device in it (they're all plotted as
    separate traces on the same panel) -- hover the gm/ID panel to read every
    device's gm/ID at that trial at once."""
    from plotly.subplots import make_subplots

    df = run.diagnostics_frame()
    diag_cols = [c for c in df.columns if c != "trial_index"]
    if not diag_cols:
        return _note("Device diagnostics over trials", "no diagnostics logged for this run")

    gmid_cols = sorted(c for c in diag_cols if c.startswith("gmid_"))
    sat_cols = sorted(c for c in diag_cols if c.startswith("satmargin_"))
    has_nsat = "n_saturated" in diag_cols
    extra_cols = sorted(c for c in run.extra_metric_names if c in diag_cols and c != "n_saturated")

    titles = ["gm/ID per device", "saturation margin per device"]
    if has_nsat:
        titles.append("n_saturated")
    titles += extra_cols
    n_subplots = len(titles)
    fig = make_subplots(rows=n_subplots, cols=1, shared_xaxes=True, subplot_titles=titles)

    x = df["trial_index"]
    for col in gmid_cols:
        dev = col[len("gmid_"):].replace("_", ".")
        fig.add_scatter(x=x, y=df[col], mode="markers+lines", name=dev,
                        legendgroup=dev, row=1, col=1, marker_size=4)
    for col in sat_cols:
        dev = col[len("satmargin_"):].replace("_", ".")
        fig.add_scatter(x=x, y=df[col], mode="markers+lines", name=dev, legendgroup=dev,
                        showlegend=not gmid_cols, row=2, col=1, marker_size=4)
    fig.add_hline(y=0, line_dash="dash", line_color=REFERENCE_LINE, row=2, col=1)

    row = 3
    if has_nsat:
        fig.add_scatter(x=x, y=df["n_saturated"], mode="markers+lines", name="n_saturated",
                        showlegend=False, row=row, col=1, marker_size=4)
        row += 1
    for col in extra_cols:
        fig.add_scatter(x=x, y=df[col], mode="markers+lines", name=col,
                        showlegend=False, row=row, col=1, marker_size=4)
        row += 1

    _survey_marker(fig, run)
    _mark_trial(fig, run, highlight)
    fig.update_layout(title="Device diagnostics over trials", height=200 * n_subplots,
                      hovermode="x unified")
    fig.update_xaxes(showspikes=True, spikesnap="cursor", spikemode="across",
                     spikedash="solid", spikethickness=1, spikecolor=SELECTED_TRIAL)
    fig.update_xaxes(title_text="trial", row=n_subplots, col=1)
    return fig


def _pz_points(diag: dict, kind: str) -> list[tuple[int, float, float]]:
    """`(index, re_hz, im_hz)` triples from `<kind>_<i>_re_hz`/`_im_hz` in a
    diagnostics dict, `kind` = `"pole"` or `"zero"` -- `pz_metrics` always
    writes contiguous indices from 1, so stopping at the first gap is safe."""
    out: list[tuple[int, float, float]] = []
    i = 1
    while f"{kind}_{i}_re_hz" in diag:
        out.append((i, diag[f"{kind}_{i}_re_hz"], diag[f"{kind}_{i}_im_hz"]))
        i += 1
    return out


def _pz_gap_pct(poles: list[tuple[int, float, float]], zeros: list[tuple[int, float, float]]
                 ) -> float | None:
    """`pz_gap_pct` recomputed straight from a `_pz_points` list (not read
    back from a stored metric) -- so it can never disagree with what a
    figure actually plots."""
    p2 = next(((re, im) for i, re, im in poles if i == 2), None)
    z_rz = next(((re, im) for i, re, im in zeros if i == 1), None)
    if p2 is None or z_rz is None:
        return None
    p2_mag = math.hypot(*p2)
    if p2_mag <= 0:
        return None
    return 100.0 * abs(math.hypot(*z_rz) - p2_mag) / p2_mag


def pz_color(index: int) -> str:
    """Stable color for pole/zero index `i` (1-based), cycling `COLORWAY` --
    the same index always gets the same color in `pz_plot`, `pz_over_trials`,
    and the board's pole/zero checkbox swatches, so a checkbox and its trace
    are identifiable at a glance without cross-referencing a legend."""
    return COLORWAY[(index - 1) % len(COLORWAY)]


#: Below this magnitude (Hz), `pz_plot`'s s-plane axes are linear (through
#: true s=0); above it, log. A Miller OTA's poles/zeros here span ~1e4 to
#: ~1e12 Hz -- 8 decades -- so a plain linear axis crushes everything below
#: the top 2-3 poles into a single pixel at the origin: confirmed on a real
#: run, where every low/mid-frequency pole visually collapsed into one
#: indistinguishable blob even though each already had its own `pz_color`.
_SYMLOG_LINTHRESH = 1e3


def _symlog(v: float) -> float:
    """Signed-log s-plane coordinate: preserves sign (LHP vs RHP -- the
    whole point of watching the Rz-Cc zero move across it), linear near s=0,
    log above `_SYMLOG_LINTHRESH`. Continuous at the seam (both branches give
    +-1.0 at `|v| == _SYMLOG_LINTHRESH`). Positions only -- ticks/hover show
    the real Hz value via `_symlog_ticks` / a `customdata` hovertemplate."""
    mag = abs(v)
    if mag <= _SYMLOG_LINTHRESH:
        return v / _SYMLOG_LINTHRESH
    return math.copysign(1.0 + math.log10(mag / _SYMLOG_LINTHRESH), v)


def _symlog_ticks(values: list[float]) -> tuple[list[float], list[str]]:
    """`(tickvals, ticktext)` for a `_symlog`-transformed axis, spanning the
    decades present in `values` and symmetric about 0."""
    finite = [abs(v) for v in values if v and math.isfinite(v)]
    n_decades = math.ceil(math.log10(max(finite) / _SYMLOG_LINTHRESH)) if finite else 0
    mags = [_SYMLOG_LINTHRESH * 10.0**d for d in range(max(n_decades, 0) + 1)]
    ticks = [(0.0, "0")]
    for m in mags:
        lbl = _eng(m)
        ticks += [(_symlog(m), lbl), (_symlog(-m), f"-{lbl}")]
    ticks.sort()
    return [t for t, _ in ticks], [lbl for _, lbl in ticks]


@_engfmt
def pz_plot(
    run: Run, *, poles: list[int] | None = None, zeros: list[int] | None = None,
) -> go.Figure:
    """Pole-zero (s-plane) map for the incumbent, from `miller.py`'s
    aux `pz` analysis (`bopac.problems._ota_common.pz_metrics`).

    `poles`/`zeros` (index lists, 1-based, matching `pz_metrics`'s
    magnitude-ascending numbering) pick which ones to draw -- default (both
    `None`) is every pole/zero pz_metrics found, since the "second pole" /
    "Rz-Cc zero" selection is a heuristic (smallest-magnitude zero, second-
    smallest-magnitude pole; see `pz_metrics`'s docstring for why) and
    seeing the whole map is how a bad selection elsewhere in the search
    space would actually show up. The board narrows this to just the
    compensating pair by default for readability, with checkboxes to add
    more -- each pole/zero gets its own stable color (`pz_color`), matching
    its checkbox swatch, so which trace is which never needs the legend. The
    compensating pair, when drawn, is additionally distinguished by a
    larger, thicker-bordered marker (not a different color -- its color is
    still whatever `pz_color` gives its index, for exactly that checkbox-to-
    trace consistency). `pz_gap_pct` (recomputed here, so it can never
    disagree with what's drawn) is in the title regardless of whether the
    compensating pair itself is in view.

    Axes are `_symlog`-transformed (real Hz values in ticks/hover, not the
    transformed coordinate) -- see `_symlog`'s docstring for why a plain
    linear axis doesn't work for this circuit's pole/zero spread.

    Empty (a note figure) for any run whose problem has no pz aux deck --
    only `miller` writes `pole_*`/`zero_*` diagnostics."""
    diag = run.incumbent_diagnostics()
    all_poles = _pz_points(diag, "pole")
    all_zeros = _pz_points(diag, "zero")
    if not all_poles and not all_zeros:
        return _note("Pole-zero map", "no pz diagnostics logged for this run")

    shown_poles = all_poles if poles is None else [p for p in all_poles if p[0] in poles]
    shown_zeros = all_zeros if zeros is None else [z for z in all_zeros if z[0] in zeros]

    fig = go.Figure()
    for i, re_part, im in shown_poles:
        sel = i == 2
        color = pz_color(i)
        fig.add_scatter(
            x=[_symlog(re_part)], y=[_symlog(im)], customdata=[[re_part, im]], mode="markers",
            # `x-thin` is a stroke-only symbol -- no fill area, so what's
            # visible is `marker.line.color`, not the (here, still set for
            # consistency/legend-swatch color) `marker.color` fill. Left
            # unset, Plotly's default line color is a neutral gray -- every
            # pole rendered as the same gray X regardless of `pz_color`,
            # confirmed on the actual running dashboard.
            marker={"symbol": "x-thin", "size": 17 if sel else 11, "color": color,
                    "line": {"width": 4 if sel else 2, "color": color}},
            name=f"pole {i}" + (" (compensating)" if sel else ""),
            hovertemplate=f"pole {i}" + (" (compensating)" if sel else "")
            + "<br>Re=%{customdata[0]:.4g} Hz<br>Im=%{customdata[1]:.4g} Hz<extra></extra>",
        )
    for i, re_part, im in shown_zeros:
        sel = i == 1
        color = pz_color(i)
        fig.add_scatter(
            x=[_symlog(re_part)], y=[_symlog(im)], customdata=[[re_part, im]], mode="markers",
            # `circle-open` is unfilled too -- explicit `line.color` for the
            # same reason as the pole markers above, not left to Plotly's
            # per-symbol default.
            marker={"symbol": "circle-open", "size": 18 if sel else 12, "color": color,
                    "line": {"width": 4 if sel else 2, "color": color}},
            name=f"zero {i}" + (" (compensating)" if sel else ""),
            hovertemplate=f"zero {i}" + (" (compensating)" if sel else "")
            + "<br>Re=%{customdata[0]:.4g} Hz<br>Im=%{customdata[1]:.4g} Hz<extra></extra>",
        )

    fig.add_vline(x=0, line_color=REFERENCE_LINE, line_width=1)
    fig.add_hline(y=0, line_color=REFERENCE_LINE, line_width=1)
    title = "Pole-zero map (incumbent)"
    gap_pct = _pz_gap_pct(all_poles, all_zeros)  # always the true pair, shown or not
    if gap_pct is not None:
        title += f" — pz_gap_pct = {gap_pct:.1f}%"
    xt, xl = _symlog_ticks([re for _, re, _ in all_poles] + [re for _, re, _ in all_zeros])
    yt, yl = _symlog_ticks([im for _, _, im in all_poles] + [im for _, _, im in all_zeros])
    fig.update_layout(
        title=title, xaxis_title="Re(s) (Hz, signed-log)",
        yaxis_title="Im(s) (Hz, signed-log)", height=480,
    )
    fig.update_xaxes(tickmode="array", tickvals=xt, ticktext=xl)
    fig.update_yaxes(tickmode="array", tickvals=yt, ticktext=yl)
    return fig


@_engfmt
def pz_over_trials(
    run: Run, *, poles: list[int] | None = None, zeros: list[int] | None = None,
    highlight: int | None = None,
) -> go.Figure:
    """Selected pole(s)/zero(s)' magnitude across the campaign, from
    `run.diagnostics_frame()` -- one line per index, log-scaled (pole/zero
    magnitudes here span 1e6..1e12 Hz), each colored via `pz_color` (same
    mapping as `pz_plot` and the board's checkboxes -- a line and its
    checkbox always match). Defaults to just the compensating pair
    `pz_metrics` selects (pole 2, zero 1) to stay readable across a
    150-trial campaign with 10+ poles each; pass explicit index lists for
    more -- whenever the compensating pair is among them (checked alongside
    others, not just by default), its line gets the same "(compensating)"
    marking and extra width `pz_plot` gives it, same reasoning: it's the
    pair `pz_gap_pct` actually constrains, everything else is context.
    Companion to `pz_plot` (the s-plane snapshot of one trial) -- this is
    the same data's trend over the whole run."""
    df = run.diagnostics_frame()
    # Note only when the run itself never logged any pz data -- checked
    # *before* filtering by poles/zeros so unchecking every box (both empty
    # lists) still shows an (empty) figure rather than falsely claiming the
    # run has no pz diagnostics at all.
    has_pz_cols = any(
        c.startswith(("pole_", "zero_")) and c.endswith("_re_hz") for c in df.columns
    )
    if not has_pz_cols:
        return _note("Poles/zeros over trials", "no pz diagnostics logged for this run")

    pole_idx = [2] if poles is None else poles
    zero_idx = [1] if zeros is None else zeros

    fig = go.Figure()
    if "trial_index" in df.columns and not df.empty:
        x = df["trial_index"]
        for i in pole_idx:
            re_c, im_c = f"pole_{i}_re_hz", f"pole_{i}_im_hz"
            if re_c not in df.columns:
                continue
            sel = i == 2
            mag = (df[re_c] ** 2 + df[im_c] ** 2) ** 0.5
            fig.add_scatter(
                x=x, y=mag, mode="markers+lines", marker_size=6 if sel else 4,
                name=f"pole {i}" + (" (compensating)" if sel else ""),
                line={"color": pz_color(i), "width": 3 if sel else 2},
            )
        for i in zero_idx:
            re_c, im_c = f"zero_{i}_re_hz", f"zero_{i}_im_hz"
            if re_c not in df.columns:
                continue
            sel = i == 1
            mag = (df[re_c] ** 2 + df[im_c] ** 2) ** 0.5
            fig.add_scatter(
                x=x, y=mag, mode="markers+lines", marker_size=6 if sel else 4,
                name=f"zero {i}" + (" (compensating)" if sel else ""),
                line={"color": pz_color(i), "dash": "dot", "width": 3 if sel else 2},
            )

    _survey_marker(fig, run)
    _mark_trial(fig, run, highlight)
    fig.update_layout(
        title="Pole/zero magnitude over trials", xaxis_title="trial",
        yaxis_title="|s| (Hz)", yaxis_type="log", hovermode="x unified",
    )
    return fig


def _pz_bode_freqs(
    points: list[tuple[int, float, float]], *, points_per_decade: int = 40,
) -> list[float]:
    """Log-spaced Hz sweep for `pz_bode_reconstructed`: 2 decades below the
    smallest pole/zero magnitude present to 1 decade above the largest --
    wide enough to show the full rolloff on either side without wasting
    resolution far from where anything actually happens."""
    mags = [math.hypot(re, im) for _, re, im in points if (re, im) != (0.0, 0.0)]
    if not mags:
        return []
    lo = max(min(mags) / 100.0, 1.0)
    hi = max(mags) * 10.0
    n = max(40, round(math.log10(hi / lo) * points_per_decade))
    return [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]


def _pz_synthesize_bode(
    poles: list[tuple[int, float, float]], zeros: list[tuple[int, float, float]],
    dc_gain_db: float, freqs_hz: list[float],
) -> tuple[list[float], list[float]] | None:
    """`(mag_db, phase_deg)` at each of `freqs_hz` for
    `H(s) = k * prod(s - z_i) / prod(s - p_i)`, `k` scaled so `|H(0)|`
    matches `dc_gain_db` -- both pole and zero lists already carry every
    conjugate-pair member individually (from `_pz_points`), so the product
    needs no separate real/complex-pair handling. `None` when there are no
    poles, or the DC product is exactly zero (an exact pole-zero cancellation
    at s=0 -- nothing to scale against)."""
    if not poles:
        return None

    def h_unscaled(s: complex) -> complex:
        num = complex(1.0)
        for _, re_part, im in zeros:
            num *= s - complex(re_part, im)
        den = complex(1.0)
        for _, re_part, im in poles:
            den *= s - complex(re_part, im)
        return num / den

    h0 = h_unscaled(complex(0.0))
    if h0 == 0:
        return None
    k = (10.0 ** (dc_gain_db / 20.0)) / abs(h0)

    # No 2*pi here: `pz_metrics`' `_re_hz`/`_im_hz` are already Hz-domain
    # pole/zero locations (Spectre's own `pz` convention, matching `pz_plot`'s
    # "Re(s) (Hz)" axis) -- s = f, not s = 2*pi*f, or every corner frequency
    # in the reconstruction lands a factor of 2*pi off from where `pz_plot`
    # draws that same pole/zero.
    mag_db: list[float] = []
    phase_deg: list[float] = []
    for f in freqs_hz:
        h = k * h_unscaled(complex(0.0, f))
        mag_db.append(20.0 * math.log10(abs(h)) if abs(h) > 0 else float("-inf"))
        phase_deg.append(math.degrees(math.atan2(h.imag, h.real)))
    return mag_db, phase_deg


@_engfmt
def pz_bode_reconstructed(run: Run) -> go.Figure:
    """Open-loop Bode magnitude/phase for the incumbent, *reconstructed* from
    its full pole/zero set (every one `pz_metrics` found, not just the
    compensating pair -- that pair alone would draw a misleadingly simple
    2-pole/1-zero curve, not the actual response shape) rather than
    simulated directly: `H(s) = k * prod(s - z_i) / prod(s - p_i)`, `k` set
    so `|H(0)|` matches the incumbent's own `gain` metric (dB, from the
    closed-loop `stb` analysis -- unity feedback makes the loop gain equal
    the open-loop gain).

    This trades fidelity for cost: it needs no extra Spectre run and no
    extra storage (`diagnostics.parquet` / `trials.jsonl` already have every
    pole/zero), but it's a fit, not a measurement -- a pole or zero Spectre's
    own `pz` search missed (e.g. above its `fmax=1e12`) is invisible here
    the same way it's invisible in `pz_plot`, and the reconstruction is only
    as good as `pz_metrics`' magnitude-sorted pairing actually being right.

    Empty (a note figure) without a feasible incumbent or pz diagnostics --
    distinguished, since "no incumbent yet" and "incumbent has no pz data"
    call for different next steps."""
    ti = run.best_trial_index
    if ti is None:
        return _note("Reconstructed open-loop Bode", "no feasible incumbent yet")

    diag = run.incumbent_diagnostics()
    poles = _pz_points(diag, "pole")
    zeros = _pz_points(diag, "zero")
    if not poles:
        return _note("Reconstructed open-loop Bode", "no pz diagnostics logged for this run")

    row = run.trials[run.trials["trial_index"] == ti]
    if row.empty or "gain" not in row or pd.isna(row["gain"].iloc[0]):
        return _note("Reconstructed open-loop Bode",
                     "no incumbent `gain` to anchor the reconstruction against")
    dc_gain_db = float(row["gain"].iloc[0])

    freqs = _pz_bode_freqs(poles + zeros)
    synth = _pz_synthesize_bode(poles, zeros, dc_gain_db, freqs)
    if synth is None:
        return _note("Reconstructed open-loop Bode",
                     "pole/zero product vanishes at DC -- can't scale the fit")
    mag_db, phase_deg = synth

    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=["magnitude", "phase"])
    fig.add_scatter(x=freqs, y=mag_db, mode="lines", line_color=COLORWAY[0],
                    name="|H(jw)|", row=1, col=1)
    fig.add_scatter(x=freqs, y=phase_deg, mode="lines", line_color=COLORWAY[1],
                    name="angle H(jw)", row=2, col=1)
    fig.update_xaxes(type="log", row=1, col=1)
    fig.update_xaxes(type="log", title_text="frequency (Hz)", row=2, col=1)
    fig.update_yaxes(title_text="dB", row=1, col=1)
    fig.update_yaxes(title_text="deg", row=2, col=1)
    fig.update_layout(
        title="Reconstructed open-loop response (fit to the pole/zero list, not simulated)",
        height=440, showlegend=False,
    )
    return fig


# ========================== acquisition function ==========================
#
# Slice A recorded the *data* (`Run.acqf_slices()` / `.acqf_contour_frames()` /
# `.acqf_meta`); these two render it. `snapshot=None` animates over every
# recorded snapshot (a `go.Frame` per BO step, slider + play), defaulting the
# static view to the last one. Observed points / selected candidate /
# incumbent are reconstructed from `run.trials` at plot time.


def _axref(row: int) -> tuple[str, str]:
    """`(xaxis, yaxis)` anchor names for stacked-subplot row `row` (1-based)."""
    s = "" if row == 1 else str(row)
    return f"x{s}", f"y{s}"


def _constraint_bounds(meta: dict, metric: str) -> list[float]:
    """Every bound on `metric` (two for a two-sided band)."""
    return [float(c["bound"]) for c in meta.get("constraints", []) if c.get("metric") == metric]


def _clip_range(anchors: list[float]) -> tuple[list[float] | None, bool]:
    """Port of the matplotlib `slice_figures` y-clip: hold the axis to the
    observed data range (+ the constraint line) - the GP band explodes far
    from data - and switch to log when it spans > ~1.5 decades. Returns
    `(range, is_log)`; a log range is already in log10 (plotly convention)."""
    vals = [float(a) for a in anchors if a is not None and math.isfinite(a)]
    if not vals:
        return None, False
    a_lo, a_hi = min(vals), max(vals)
    if a_lo > 0 and a_hi / a_lo > 30:
        return [math.log10(a_lo / 3), math.log10(a_hi * 3)], True
    pad = 0.15 * ((a_hi - a_lo) or abs(a_hi) or 1.0)
    return [a_lo - pad, a_hi + pad], False


def _range_layout(ranges: dict[int, tuple[list[float] | None, bool]]) -> dict:
    """`{yaxis, yaxis2, ...}` updates for the per-row y clip -- shared by the
    static figure and every animation frame."""
    out: dict[str, dict] = {}
    for row, (rng, is_log) in ranges.items():
        key = "yaxis" if row == 1 else f"yaxis{row}"
        upd: dict = {"type": "log" if is_log else "linear"}
        if rng:
            upd["range"] = list(rng)
            upd["autorange"] = False
        out[key] = upd
    return out


def _acqf_selected_x(run: Run, param: str, snap: int) -> float | None:
    """`param` value of the trial the acqf picked at `snap` (trial_index == snap)."""
    t = run.trials
    if param not in t or "trial_index" not in t:
        return None
    row = t[t["trial_index"] == snap]
    return None if row.empty else float(row.iloc[0][param])


def _acqf_incumbent_x(run: Run, param: str, snap: int) -> float | None:
    """`param` value of the running incumbent at `snap` (best feasible
    objective among trials with trial_index <= snap)."""
    t, m = run.trials, run.obj_metric
    if param not in t or not m or m not in t or "trial_index" not in t:
        return None
    sub = t[t["trial_index"] <= snap]
    if sub.empty:
        return None
    vals = sub[m].where(run.feasible_mask().loc[sub.index])
    if not vals.notna().any():
        return None
    idx = vals.idxmax() if run.maximize else vals.idxmin()
    return float(sub.loc[idx, param])


def _acqf_observed(run: Run, param: str, metric: str, snap: int):
    """`(feas_x, feas_y, infeas_x, infeas_y)` observed points for `metric` vs
    `param` up to and including `snap`, or `None` if a column is missing."""
    t = run.trials
    if param not in t or metric not in t or "trial_index" not in t:
        return None
    sub = t[t["trial_index"] <= snap]
    ok = sub[metric].notna()
    feas = run.feasible_mask().loc[sub.index]
    f, i = sub[ok & feas], sub[ok & ~feas]
    return f[param], f[metric], i[param], i[metric]


def _acqf_slice_snap_traces(
    run: Run, param: str, sub: pd.DataFrame, metrics: list[str], meta: dict, snap: int,
) -> tuple[list[go.Scatter], dict]:
    """Every trace for one snapshot (fixed count / order, so frames line up)
    plus the per-row y-range dict."""
    import numpy as np

    sel_x = _acqf_selected_x(run, param, snap)
    inc_x = _acqf_incumbent_x(run, param, snap)
    out: list[go.Scatter] = []
    ranges: dict[int, tuple[list[float] | None, bool]] = {}

    def _empty(xa, ya, mode="lines", n=1):
        """`n` invisible placeholder traces for `(xa, ya)`. Every snapshot
        must emit the exact same trace count/order (plotly frames match
        traces by position), so a metric/observation missing at this
        snapshot still has to contribute its slot."""
        return [
            go.Scatter(x=[], y=[], xaxis=xa, yaxis=ya, mode=mode, showlegend=False,
                       hoverinfo="skip")
            for _ in range(n)
        ]

    def _vlines(xa, ya, rng, is_log, show):
        """The 'selected candidate' / 'incumbent' vertical rules for one row,
        spanning the row's clipped y-range (converted back out of log10 first
        if the row is a log axis). Emits an `_empty` placeholder instead of a
        real line wherever the x value or the range is unavailable, to keep
        the per-snapshot trace count fixed."""
        lo_hi = None
        if rng:
            lo, hi = rng
            lo_hi = (10 ** lo, 10 ** hi) if is_log else (lo, hi)
        res = []
        for xv, colour, dash, nm in (
            (sel_x, _INK, "dot", "selected"), (inc_x, INCUMBENT, "dash", "incumbent"),
        ):
            if xv is None or lo_hi is None:
                res += _empty(xa, ya)
                continue
            res.append(go.Scatter(
                x=[xv, xv], y=list(lo_hi), xaxis=xa, yaxis=ya, mode="lines",
                line={"color": colour, "dash": dash, "width": 1.5},
                name=nm, legendgroup=nm, showlegend=show, hoverinfo="skip",
            ))
        return res

    for row, metric in enumerate(metrics, start=1):
        xa, ya = _axref(row)
        show = row == 1
        g = sub[(sub["metric"] == metric) & (sub["snapshot"] == snap)].sort_values("grid_i")
        if g.empty:
            out += _empty(xa, ya, n=3)
        else:
            x = g["x"].to_numpy(float)
            mu = g["mean"].to_numpy(float)
            sg = g["sigma"].to_numpy(float)
            out.append(go.Scatter(
                x=x, y=mu + 2 * sg, xaxis=xa, yaxis=ya, mode="lines",
                line={"width": 0}, showlegend=False, hoverinfo="skip", name="+2sigma"))
            out.append(go.Scatter(
                x=x, y=mu - 2 * sg, xaxis=xa, yaxis=ya, mode="lines",
                line={"width": 0}, fill="tonexty", fillcolor=_GP_BAND,
                showlegend=False, hoverinfo="skip", name="-2sigma"))
            out.append(go.Scatter(
                x=x, y=mu, xaxis=xa, yaxis=ya, mode="lines",
                line={"color": GP_MEAN, "width": 2}, name="GP mean",
                legendgroup="gp", showlegend=show))

        # true objective (cheap_truth problems only, objective row only --
        # `record_slices_from` leaves it NaN everywhere else) -- one trace
        # slot either way, so every snapshot/row keeps the same trace count.
        true_y = g["true"].to_numpy(float) if not g.empty and "true" in g else np.array([])
        if g.empty or metric != meta.get("obj_metric") or not np.isfinite(true_y).any():
            out += _empty(xa, ya)
        else:
            out.append(go.Scatter(
                x=g["x"].to_numpy(float), y=true_y, xaxis=xa, yaxis=ya, mode="lines",
                line={"color": INCUMBENT, "width": 2, "dash": "dot"}, name="true objective",
                legendgroup="true", showlegend=show))

        obs = _acqf_observed(run, param, metric, snap)
        if obs is None:
            out += _empty(xa, ya, mode="markers", n=2)
        else:
            fx, fy, ix, iy = obs
            out.append(go.Scatter(
                x=fx, y=fy, xaxis=xa, yaxis=ya, mode="markers", name="feasible",
                legendgroup="feasible", showlegend=show,
                marker={"color": FEASIBLE, "size": 8,
                        "line": {"width": 1, "color": _SURFACE}}))
            out.append(go.Scatter(
                x=ix, y=iy, xaxis=xa, yaxis=ya, mode="markers", name="infeasible",
                legendgroup="infeasible", showlegend=show,
                marker={"color": INFEASIBLE, "size": 7, "symbol": "circle-open"}))

        anchors: list[float] = []
        if obs is not None:
            anchors += [float(v) for v in (*obs[1], *obs[3])]
        anchors += _constraint_bounds(meta, metric)
        anchors += [float(v) for v in true_y[np.isfinite(true_y)]]
        rng, is_log = _clip_range(anchors)
        ranges[row] = (rng, is_log)
        out += _vlines(xa, ya, rng, is_log, show)

    # constrained-EI proxy row (acqf is repeated across metrics -> take one)
    row = len(metrics) + 1
    xa, ya = _axref(row)
    g0 = sub[(sub["metric"] == metrics[0]) & (sub["snapshot"] == snap)].sort_values("grid_i")
    if g0.empty:
        out += _empty(xa, ya)
        prng = None
    else:
        ax_ = g0["acqf"].to_numpy(float)
        out.append(go.Scatter(
            x=g0["x"].to_numpy(float), y=ax_, xaxis=xa, yaxis=ya, mode="lines",
            line={"color": ACQF_LINE, "width": 2}, name="constrained EI", showlegend=False))
        fin = ax_[np.isfinite(ax_)]
        prng = [float(fin.min()), float(fin.max())] if fin.size else None
    ranges[row] = (prng, False)
    out += _vlines(xa, ya, prng, False, False)
    return out, ranges


@_engfmt
def acqf_slice(run: Run, param: str, snapshot: int | None = None) -> go.Figure:
    """Stacked GP-slice subplots for one searched `param`: one row per metric
    in `run.acqf_slices()` + a final constrained-EI (proxy) row. Each metric
    row carries the GP mean, a +-2 sigma band, the constraint threshold, the
    observed points (feasible / infeasible, `trial_index <= snapshot`), and
    vertical rules at the selected candidate (`trial_index == snapshot`) and
    the running incumbent. The y-axis is clipped to the observed range (log
    when it spans decades) -- the band explodes away from data.

    `snapshot=None` animates over every recorded snapshot (slider + play),
    the static view / initial frame being the last one.
    """
    from plotly.subplots import make_subplots

    df = run.acqf_slices()
    if df.empty or param not in set(df["param"]):
        return _note(f"acqf slice: {param}", "no recorded GP-slice snapshot for this param")

    sub = df[df["param"] == param]
    snaps = sorted(int(s) for s in sub["snapshot"].unique())
    metrics = list(dict.fromkeys(sub["metric"]))
    if not metrics or not snaps:
        return _note(f"acqf slice: {param}", "no recorded GP-slice snapshot for this param")
    meta = run.acqf_meta

    animated = snapshot is None
    # animated view plays from the first snapshot; an explicit snapshot shows
    # that frame (clamped to the last recorded one).
    base_snap = snaps[0] if animated else (int(snapshot) if snapshot in snaps else snaps[-1])

    rows = len(metrics) + 1
    titles = [*(f"{m}  *obj" if m == meta.get("obj_metric") else m for m in metrics),
              "constrained EI (proxy)"]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, subplot_titles=titles,
                        vertical_spacing=min(0.08, 0.6 / rows))

    base_traces, base_ranges = _acqf_slice_snap_traces(run, param, sub, metrics, meta, base_snap)
    for tr in base_traces:
        fig.add_trace(tr)
    fig.update_layout(**_range_layout(base_ranges))

    # constraint threshold lines -- snapshot-independent, so real layout shapes
    for row, metric in enumerate(metrics, start=1):
        for cb in _constraint_bounds(meta, metric):
            fig.add_hline(y=cb, line_dash="dash", line_width=1,
                          line_color=REFERENCE_LINE, row=row, col=1)

    log_x = meta.get("grid", {}).get(param, {}).get("log")
    if log_x:
        fig.update_xaxes(type="log")

    fig.update_layout(title=f"acqf slice: {param}", height=200 * rows)
    fig.update_xaxes(title_text=param, row=rows, col=1)

    if animated and len(snaps) > 1:
        frames = []
        for s in snaps:
            tr, rg = _acqf_slice_snap_traces(run, param, sub, metrics, meta, s)
            frames.append(go.Frame(name=str(s), data=tr,
                                   layout=go.Layout(**_range_layout(rg))))
        fig.frames = frames
        _add_acqf_player(fig, snaps)
    return fig


def _add_acqf_player(fig: go.Figure, snaps: list[int]) -> None:
    """A play/pause button + a snapshot slider, wired to `fig.frames`
    (`frame.name == str(snapshot)`). Initial position = the first frame, so
    ▶ plays the campaign forward from the start."""
    fig.update_layout(
        updatemenus=[{
            "type": "buttons", "direction": "left", "showactive": False,
            "x": 0, "xanchor": "right", "y": -0.05, "yanchor": "top",
            "pad": {"r": 8, "t": 4},
            "buttons": [
                {"label": "▶", "method": "animate",
                 "args": [None, {"frame": {"duration": 700, "redraw": True},
                                 "fromcurrent": True}]},
                {"label": "⏸", "method": "animate",
                 "args": [[None], {"frame": {"duration": 0, "redraw": False},
                                   "mode": "immediate"}]},
            ],
        }],
        sliders=[{
            "active": 0,
            "x": 0, "len": 1.0, "xanchor": "left", "y": -0.05, "yanchor": "top",
            "pad": {"t": 4, "b": 10},
            "currentvalue": {"prefix": "trial "},
            "steps": [
                {"label": str(s), "method": "animate",
                 "args": [[str(s)], {"frame": {"duration": 0, "redraw": True},
                                     "mode": "immediate"}]}
                for s in snaps
            ],
        }],
    )


def _acqf_contour_grid(g: pd.DataFrame, nx: int, ny: int):
    """`(xs, ys, mean_grid, feas_grid)` from a flat single-snapshot frame
    (`meshgrid(gx, gy).ravel()` order: x fastest). Raises `ValueError` if the
    frame length doesn't match `nx*ny` -- the caller turns that into a note."""
    if nx * ny != len(g):
        raise ValueError(f"contour frame has {len(g)} rows, expected {nx}x{ny}")
    g = g.sort_values("cell") if "cell" in g.columns else g
    x = g["x"].to_numpy(float)
    y = g["y"].to_numpy(float)
    mean = g["mean"].to_numpy(float).reshape(ny, nx)
    feas = g["feas_prob"].to_numpy(float).reshape(ny, nx)
    return x[:nx], y[::nx], mean, feas


def _acqf_contour_snap_traces(
    run: Run, g: pd.DataFrame, xp: str, yp: str, obj_metric: str, nx: int, ny: int, snap: int,
) -> list[go.Scatter | go.Contour]:
    """The fixed trace set for one contour snapshot: the GP-mean heatmap, a
    translucent wash over the model-infeasible region, the trials observed by
    `snap`, and the running incumbent -- same trace count/order every call so
    `acqf_contour`'s animation frames line up."""
    import numpy as np

    xs, ys, mean, feas = _acqf_contour_grid(g, nx, ny)
    out: list = [go.Contour(
        x=xs, y=ys, z=mean, colorscale="Viridis", name="GP mean",
        colorbar={"title": {"text": f"predicted {obj_metric}"}},
        contours={"coloring": "heatmap"}, line={"width": 0},
    )]
    wash = np.where(feas < 0.5, 1.0, np.nan)
    out.append(go.Heatmap(
        x=xs, y=ys, z=wash, showscale=False, hoverinfo="skip",
        colorscale=[[0, CONSTRAINT_SHADE], [1, CONSTRAINT_SHADE]],
        zmin=0, zmax=1, name="model-infeasible",
    ))

    t = run.trials
    obs_x = obs_y = []
    if xp in t and yp in t and "trial_index" in t:
        pts = t[t["trial_index"] <= snap]
        obs_x, obs_y = pts[xp], pts[yp]
    out.append(go.Scatter(
        x=list(obs_x), y=list(obs_y), mode="markers", name="trials",
        marker={"color": _INK, "size": 7, "line": {"width": 1, "color": _SURFACE}},
    ))

    ix = _acqf_incumbent_x(run, xp, snap)
    iy = _acqf_incumbent_x(run, yp, snap)
    out.append(go.Scatter(
        x=[ix] if ix is not None else [], y=[iy] if iy is not None else [],
        mode="markers", name="incumbent",
        marker={"symbol": "star", "size": 16, "color": INCUMBENT,
                "line": {"width": 1, "color": _INK}},
    ))
    return out


@_engfmt
def acqf_contour(
    run: Run, snapshot: int | None = None, *, pair: tuple[str, str] | None = None,
) -> go.Figure:
    """`go.Contour` of the objective GP posterior mean over a recorded
    `(x, y)` parameter pair, a translucent wash where P(feasible) < 0.5, the
    observed trials (`trial_index <= snapshot`) and the incumbent (star)
    overlaid. `snapshot=None` animates over every recorded snapshot.

    `pair` picks which recorded pair to draw (`run.acqf_contour_pairs()`);
    defaults to the first."""
    frames_df = run.acqf_contour_frames()
    if frames_df.empty:
        return _note("acqf contour", "no recorded contour snapshot for this run")

    pairs = run.acqf_contour_pairs()
    want = tuple(pair) if pair else (pairs[0] if pairs else None)
    if want is None or tuple(want) not in {tuple(p) for p in pairs}:
        return _note("acqf contour", f"no recorded contour for pair {pair}")
    xp, yp = want
    frames_df = frames_df[(frames_df["xp"] == xp) & (frames_df["yp"] == yp)]
    if frames_df.empty:
        return _note("acqf contour", f"no recorded contour for {yp} vs {xp}")

    meta = run.acqf_meta
    obj_metric = meta.get("obj_metric") or run.obj_metric or "objective"

    snaps = sorted(int(s) for s in frames_df["snapshot"].unique())
    animated = snapshot is None
    # animated view plays from the first snapshot forward; an explicit snapshot
    # shows that frame (clamped to the last recorded one).
    base_snap = snaps[0] if animated else (int(snapshot) if snapshot in snaps else snaps[-1])

    def _snap_fig_traces(s: int):
        g = frames_df[frames_df["snapshot"] == s]
        nx, ny = g["x"].nunique(), g["y"].nunique()   # grid dims from the data itself
        if nx * ny != len(g):
            nx = ny = round(math.sqrt(len(g)))
        return _acqf_contour_snap_traces(run, g, xp, yp, obj_metric, nx, ny, s)

    try:
        base_data = _snap_fig_traces(base_snap)
    except (ValueError, KeyError) as exc:  # torn / malformed contour parquet
        return _note("acqf contour", f"contour snapshot unreadable ({exc})")
    fig = go.Figure(data=base_data)
    fig.update_layout(title=f"acqf contour: {yp} vs {xp}",
                      xaxis_title=xp, yaxis_title=yp)
    if meta.get("grid", {}).get(xp, {}).get("log"):
        fig.update_xaxes(type="log")
    if meta.get("grid", {}).get(yp, {}).get("log"):
        fig.update_yaxes(type="log")

    if animated and len(snaps) > 1:
        try:
            fig.frames = [go.Frame(name=str(s), data=_snap_fig_traces(s)) for s in snaps]
            _add_acqf_player(fig, snaps)
        except (ValueError, KeyError):  # a torn later snapshot -- keep the static base
            pass
    return fig


# ------------------------------------------------------ dropout BO (cBO) view
#
# `strategy: dropout` trials carry which spec the step ranked against, which d
# of the D parameters it optimized (`dropout_dims`), the KSG mutual-information
# scores behind that pick (`dropout_mi`, empty for `select: random` and for the
# d = D control), and the trial its other D - d parameters were copied from
# (`dropout_fill_src`). These figures show what the node did with that, and
# whether the parameters it chose are the ones that improved the incumbent.

#: a trial "improves the incumbent" when the best feasible objective moves by
#: more than this fraction -- float-level ties and tiny re-finds don't count
IMPROVE_REL = 1e-3
#: a parameter counts as "moved" when its [0, 1] (log-aware) value differs
#: from the fill source's by more than this: 3 sigma of the default
#: `dropout.fill_noise` (0.01), which nudges every copied parameter
MOVED_TOL = 0.03

#: arm kinds, derived from the rows themselves: the config's `select` key
#: says `mi` for a d = D control arm too, which ranks nothing.
ARM_CONTROL, ARM_RANDOM, ARM_MI = "control (d = D)", "random", "mi"


def unit_params(run: Run) -> pd.DataFrame:
    """`run.param_names` mapped to [0, 1] -- in log space for log-scaled
    parameters, from the manifest's bounds (the same normalization the
    dropout node and its MI ranking use). A parameter without recorded bounds
    falls back to its observed range. Indexed like `run.trials`."""
    import numpy as np

    spec = {p["name"]: p for p in run.manifest.get("parameters", []) if "name" in p}
    out = {}
    for n in run.param_names:
        x = pd.to_numeric(run.trials[n], errors="coerce").astype(float)
        p = spec.get(n, {})
        lo, hi = (p.get("bounds") or [x.min(), x.max()])[:2]
        log = p.get("scaling") == "log" and lo > 0
        if log:
            x, lo, hi = np.log(x.clip(lower=1e-300)), math.log(lo), math.log(hi)
        span = (hi - lo) if hi > lo else 1.0
        out[n] = ((x - lo) / span).clip(0.0, 1.0)
    return pd.DataFrame(out, index=run.trials.index)


def improving_trials(run: Run, rel: float = IMPROVE_REL) -> set[int]:
    """`trial_index`es where the best feasible objective (`running_best`, so
    it agrees with the Convergence panel) improved by more than `rel`. The
    first feasible point is not an improvement -- there was nothing to beat."""
    rb = run.running_best()
    prev = rb.shift(1)
    hit = prev.notna() & rb.notna() & ((rb - prev).abs() > rel * prev.abs())
    return {int(i) for i in run.trials.loc[hit, "trial_index"]}


def _parse_mi(text) -> dict[str, float]:
    out = {}
    for part in str(text or "").split(","):
        name, _, val = part.partition("=")
        try:
            out[name.strip()] = float(val)
        except ValueError:
            continue
    return out


def dropout_frame(run: Run) -> pd.DataFrame:
    """One row per dropout-node trial: `trial_index`, `spec`, `d`, `dims`
    (tuple of the optimized parameters), `mi` (`{param: score}`, empty unless
    MI-ranked), `fill`, `fill_src` (trial copied from, or None), `arm`
    (`ARM_CONTROL` / `ARM_RANDOM` / `ARM_MI`, or the run's own MI variant --
    `mi_local` / `mi_weighted` / `mi_feasible`), `improved`, and `moved` (the
    parameters whose value differs from the fill source's -- a selected one
    can come back unchanged, and fill noise moves unselected ones). Empty
    (with those columns) for a run with no dropout trials."""
    hit = run._memo.get("dropout_frame")
    if hit is not None:
        return hit
    df = _dropout_frame(run)
    run._memo["dropout_frame"] = df
    return df


def _dropout_frame(run: Run) -> pd.DataFrame:
    cols = ["trial_index", "spec", "d", "dims", "mi", "fill", "fill_src", "arm",
            "improved", "moved"]
    t = run.trials
    if "dropout_dims" not in t.columns:
        return pd.DataFrame(columns=cols)
    rows = t[t["dropout_dims"].notna() & t["dropout_dims"].astype(str).ne("")]
    if rows.empty:
        return pd.DataFrame(columns=cols)
    n_dims = len(run.param_names)
    improved = improving_trials(run)
    u = unit_params(run)
    by_trial = dict(zip(t["trial_index"].astype(int), t.index, strict=False))
    out = []
    for i, r in rows.iterrows():
        dims = tuple(x for x in str(r["dropout_dims"]).split(",") if x)
        mi = _parse_mi(r.get("dropout_mi"))
        sel = str(r.get("dropout_select") or ARM_MI)
        mi_arm = sel if sel.startswith(ARM_MI) else ARM_MI
        arm = ARM_CONTROL if len(dims) >= n_dims else mi_arm if mi else ARM_RANDOM
        src = r.get("dropout_fill_src")
        src = int(src) if pd.notna(src) and int(src) >= 0 else None
        moved: tuple[str, ...] = ()
        if src is not None and src in by_trial:
            delta = (u.loc[i] - u.loc[by_trial[src]]).abs()
            moved = tuple(n for n in run.param_names if delta[n] > MOVED_TOL)
        ti = int(r["trial_index"])
        out.append({
            "trial_index": ti, "spec": r.get("dropout_spec"), "d": len(dims), "dims": dims,
            "mi": mi, "fill": r.get("dropout_fill"), "fill_src": src, "arm": arm,
            "improved": ti in improved, "moved": moved,
        })
    return pd.DataFrame(out, columns=cols)


def dropout_arm(run: Run) -> str | None:
    """The run's dropout arm (the most common per-trial `arm`), or None when
    it has no dropout trials."""
    df = dropout_frame(run)
    return None if df.empty else str(df["arm"].mode().iloc[0])


def dropout_summary(run: Run) -> dict:
    """Headline numbers for the board: arm, d / D, fill, dropout trials,
    improving ones, and how many distinct parameter subsets were optimized."""
    df = dropout_frame(run)
    if df.empty:
        return {}
    return {
        "arm": dropout_arm(run),
        "d": int(df["d"].median()), "D": len(run.param_names),
        "fill": str(df["fill"].mode().iloc[0]),
        "trials": len(df), "improving": int(df["improved"].sum()),
        "distinct_subsets": df["dims"].map(frozenset).nunique(),
    }


def _shares(df: pd.DataFrame, params: list[str], col: str = "dims") -> dict[str, float]:
    """% of `df`'s rows whose `col` tuple contains each parameter."""
    n = len(df)
    return {p: (100.0 * df[col].map(lambda s, p=p: p in s).sum() / n) if n else float("nan")
            for p in params}


def _pct_axis(fig: go.Figure, axis: str = "x", **kw) -> None:
    upd = fig.update_xaxes if axis == "x" else fig.update_yaxes
    upd(tickformat=".0f", ticksuffix="%", **kw)


def _dropout_note(run: Run, title: str) -> go.Figure | None:
    """A note figure when there is nothing dropout-shaped to plot, else None."""
    arm = dropout_arm(run)
    if arm is None:
        return _note(title, "no dropout-node trials in this run (bo.strategy: dropout)")
    if arm == ARM_CONTROL:
        return _note(title, "d = D control arm: every step optimizes every parameter, "
                            "so there is no selection to show")
    return None


@_engfmt
def dropout_selection(run: Run, highlight: int | None = None) -> go.Figure:
    """Which parameters the dropout node optimized over the campaign: % of
    the trials in each window that selected each parameter (d/D is chance),
    under a strip of the spec each step ranked against, with the trials that
    improved the incumbent starred."""
    from plotly.subplots import make_subplots

    if (note := _dropout_note(run, "dropout selection")) is not None:
        return note
    df = dropout_frame(run)
    params = run.param_names
    width = max(5, len(df) // 40)
    pos = pd.Series(range(len(df)), index=df.index) // width
    x, z = [], {p: [] for p in params}
    for _, g in df.groupby(pos):
        x.append(int(g["trial_index"].iloc[len(g) // 2]))
        for p, v in _shares(g, params).items():
            z[p].append(v)
    n_specs = max(1, df["spec"].nunique())
    strip, grid = 18 * n_specs + 10, 22 * len(params)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[strip / (strip + grid), grid / (strip + grid)])
    imp = df[df["improved"]]
    fig.add_scatter(x=df["trial_index"], y=df["spec"], mode="markers", name="spec ranked",
                    marker={"size": 4, "color": SURVEY_LINE}, row=1, col=1,
                    customdata=df["dims"].map(", ".join),
                    hovertemplate="trial %{x}<br>spec %{y}<br>%{customdata}<extra></extra>")
    fig.add_scatter(x=imp["trial_index"], y=imp["spec"], mode="markers",
                    name="improved the incumbent",
                    marker={"size": 11, "symbol": "star", "color": INCUMBENT}, row=1, col=1,
                    customdata=imp["dims"].map(", ".join),
                    hovertemplate="trial %{x} improved<br>spec %{y}<br>%{customdata}"
                                  "<extra></extra>")
    fig.add_heatmap(x=x, y=params, z=[z[p] for p in params], colorscale="Viridis",
                    zmin=0, zmax=100, row=2, col=1,
                    colorbar={"title": "% selected", "ticksuffix": "%", "len": 0.8, "y": 0.42},
                    hovertemplate="trials ~%{x}<br>%{y}: %{z:.0f}% selected<extra></extra>")
    s = dropout_summary(run)
    fig.update_yaxes(autorange="reversed", row=2, col=1)
    fig.update_layout(
        title=f"dropout selection  ({s['arm']}, d = {s['d']} of {s['D']}, "
              f"{width}-trial windows, chance {100 * s['d'] / s['D']:.0f}%)",
        height=max(380, 170 + strip + grid), xaxis2_title="trial",
    )
    _mark_trial(fig, run, highlight)
    return fig


@_engfmt
def dropout_attribution(run: Run) -> go.Figure:
    """Per parameter: how often the node optimized it (all dropout trials),
    how often it was among the optimized ones in the trials that improved the
    incumbent, and how often it actually moved from the fill source there. A
    parameter picked far above chance but no more often in improving trials
    than overall is being optimized for nothing."""
    if (note := _dropout_note(run, "dropout attribution")) is not None:
        return note
    df = dropout_frame(run)
    params = run.param_names
    imp = df[df["improved"]]
    s = dropout_summary(run)
    fig = go.Figure()
    fig.add_bar(y=params, x=list(_shares(df, params).values()), orientation="h",
                name=f"selected, all {len(df)} dropout trials", marker_color=NEUTRAL)
    fig.add_bar(y=params, x=list(_shares(imp, params).values()), orientation="h",
                name=f"selected, {len(imp)} improving trials", marker_color=INCUMBENT)
    if imp["fill_src"].notna().any():
        fig.add_bar(y=params, x=list(_shares(imp, params, "moved").values()), orientation="h",
                    name="moved from fill source, improving trials", marker_color=FEASIBLE)
    fig.add_vline(x=100 * s["d"] / s["D"], line_dash="dot", line_color=SURVEY_LINE,
                  annotation_text="chance d/D", annotation_font_size=10)
    _pct_axis(fig, "x", range=[0, 100])
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=f"selected vs improving  (n = {len(imp)} improving trials)",
                      barmode="group", height=max(360, 120 + 30 * len(params)),
                      xaxis_title="% of trials")
    return fig


@_engfmt
def dropout_steps(run: Run, highlight: int | None = None) -> go.Figure:
    """How far each dropout step moved from the design it copied: the RMS
    change (in [0, 1] log-aware units) over the optimized parameters and over
    the copied ones (fill noise only). The first is the local-search radius;
    improving trials are starred."""
    if (note := _dropout_note(run, "dropout step size")) is not None:
        return note
    import numpy as np

    df = dropout_frame(run)
    df = df[df["fill_src"].notna()]
    if df.empty:
        return _note("dropout step size", "no fill source recorded (fill: random)")
    u = unit_params(run).set_axis(run.trials["trial_index"].astype(int)).to_numpy(float)
    row_of = {ti: k for k, ti in enumerate(run.trials["trial_index"].astype(int))}
    names = run.param_names
    sel, rest = [], []
    for ti, src, dims in zip(df["trial_index"], df["fill_src"], df["dims"], strict=True):
        if ti not in row_of or int(src) not in row_of:
            sel.append(np.nan)
            rest.append(np.nan)
            continue
        sq = (u[row_of[ti]] - u[row_of[int(src)]]) ** 2
        chosen = np.array([n in dims for n in names])
        sel.append(math.sqrt(sq[chosen].mean()) if chosen.any() else np.nan)
        rest.append(math.sqrt(sq[~chosen].mean()) if (~chosen).any() else np.nan)
    df = df.assign(sel=sel, rest=rest)
    fig = go.Figure()
    for col, name, colour in (("sel", "optimized parameters", COLORWAY[0]),
                              ("rest", "copied parameters (fill noise)", NEUTRAL)):
        fig.add_scatter(x=df["trial_index"], y=df[col], mode="markers", name=name,
                        marker={"size": 4, "color": colour, "opacity": 0.6})
        fig.add_scatter(x=df["trial_index"], y=df[col].rolling(25, min_periods=5).median(),
                        mode="lines", name=f"{name}, rolling median", showlegend=False,
                        line={"color": colour, "width": 2})
    imp = df[df["improved"]]
    fig.add_scatter(x=imp["trial_index"], y=imp["sel"], mode="markers",
                    name="improved the incumbent",
                    marker={"size": 11, "symbol": "star", "color": INCUMBENT})
    fig.update_yaxes(type="log", tickformat=".2~g")
    fig.update_layout(title="step size from the fill source  (RMS, [0, 1] units)",
                      xaxis_title="trial", yaxis_title="RMS change")
    _mark_trial(fig, run, highlight)
    return fig


def dropout_specs(run: Run) -> list[str]:
    """The specs this run's dropout steps ranked against, objective first."""
    df = dropout_frame(run)
    seen = [s for s in (run.obj_metric, *run.constraints) if s in set(df["spec"])]
    return seen + sorted(set(df["spec"].dropna()) - set(seen))


def posthoc_mi(run: Run, spec: str, *, every: int = 25, local_k: int | None = None,
               last_only: bool = False) -> pd.DataFrame:
    """KSG mutual information of each parameter with `spec`, recomputed from
    the run's own data at a checkpoint every `every` trials after the survey:
    what an MI ranking *would* have seen at that point, for any arm (random
    and control arms log none). Same estimator and inputs as the dropout node
    (`bopac.optim.dropout.rank_by_mi`: [0, 1] log-aware parameters, the raw
    spec value, k = 3, trials that measured every metric), so on an MI arm it
    mostly reproduces the logged ranking; sklearn's own jitter makes an exact
    match unlikely. `local_k`: rank on only the `local_k` measured trials
    nearest the incumbent at that checkpoint instead of all of them -- the
    "local MI" variant. `last_only`: just the final checkpoint (all the
    run's data). Long format: `checkpoint`, `param`, `mi`, `n`."""
    key = ("posthoc_mi", spec, every, local_k, last_only)
    hit = run._memo.get(key)
    if hit is None:
        hit = run._memo[key] = _posthoc_mi(run, spec, every, local_k, last_only)
    return hit


def _posthoc_mi(run: Run, spec: str, every: int, local_k: int | None,
                last_only: bool) -> pd.DataFrame:
    import numpy as np
    from sklearn.feature_selection import mutual_info_regression

    t = run.trials
    if spec not in t.columns:
        return pd.DataFrame(columns=["checkpoint", "param", "mi", "n"])
    u = unit_params(run)
    measured = [m for m in (run.obj_metric, *run.constraints) if m in t.columns]
    complete = t[measured].notna().all(axis=1) & t[spec].notna()
    best = run.running_best()
    obj = t[run.obj_metric] if run.obj_metric in t.columns else None
    ti = t["trial_index"].astype(int)
    start = max(run.survey_n, 10)
    out = []
    end = int(ti.max()) + 1
    for cp in [end] if last_only else [*range(start, end, every), end]:
        mask = complete & (ti < cp)
        if mask.sum() <= 4:
            continue
        if local_k and obj is not None and mask.sum() > local_k:
            before = ti < cp
            inc_val = best[before].iloc[-1] if before.any() else float("nan")
            hit = t.index[before & run.feasible_mask() & (obj == inc_val)]
            if len(hit):
                dist = ((u[mask] - u.loc[hit[-1]]) ** 2).sum(axis=1)
                mask = mask & t.index.isin(dist.nsmallest(local_k).index)
        x = u[mask].to_numpy(float)
        y = t.loc[mask, spec].to_numpy(float)
        if np.ptp(y) <= 0:
            continue
        mi = np.maximum(mutual_info_regression(x, y, n_neighbors=3, random_state=0), 0.0)
        out += [{"checkpoint": cp, "param": p, "mi": float(v), "n": int(mask.sum())}
                for p, v in zip(u.columns, mi, strict=True)]
    return pd.DataFrame(out, columns=["checkpoint", "param", "mi", "n"])


@_engfmt
def dropout_mi(run: Run, spec: str | None = None, source: str = "logged",
               local_k: int | None = None) -> go.Figure:
    """MI of each parameter with `spec` over the campaign, as a heatmap.
    `source="logged"`: the scores the node actually ranked with, one column
    per MI step that ranked against `spec`, its top-d marked. `"recomputed"`:
    `posthoc_mi` at checkpoints, for any arm (and with `local_k`, the MI
    near the incumbent only). Chance-level KSG noise is ~0.05-0.1, so a flat
    heatmap means the ranking is mostly noise."""
    if dropout_arm(run) is None:
        return _note("dropout MI", "no dropout-node trials in this run")
    spec = spec or run.obj_metric
    params = run.param_names
    if source == "logged":
        df = dropout_frame(run)
        df = df[(df["spec"] == spec) & df["mi"].map(bool)]
        if df.empty:
            return _note("dropout MI", f"no logged MI for {spec} (random / control arm) -- "
                                       "pick 'recomputed'")
        x = df["trial_index"].tolist()
        z = [[r.get(p, float("nan")) for r in df["mi"]] for p in params]
        title = f"logged MI with {spec}  ({len(df)} steps ranked against it; dots = picked)"
        fig = go.Figure(go.Heatmap(x=x, y=params, z=z, colorscale="Viridis",
                                   colorbar={"title": "MI"},
                                   hovertemplate="trial %{x}<br>%{y}: MI %{z:.3f}"
                                                 "<extra></extra>"))
        px = [ti for ti, dims in zip(df["trial_index"], df["dims"], strict=True) for _ in dims]
        py = [p for dims in df["dims"] for p in dims]
        fig.add_scatter(x=px, y=py, mode="markers", name="picked", hoverinfo="skip",
                        marker={"size": 4, "color": "white", "opacity": 0.8})
    else:
        pm = posthoc_mi(run, spec, local_k=local_k)
        if pm.empty:
            return _note("dropout MI", f"too little data to estimate MI with {spec}")
        piv = pm.pivot_table(index="param", columns="checkpoint", values="mi").reindex(params)
        n = pm.groupby("checkpoint")["n"].first()
        where = f"{local_k} trials nearest the incumbent" if local_k else "all measured trials"
        title = f"recomputed MI with {spec}  ({where})"
        fig = go.Figure(go.Heatmap(
            x=list(piv.columns), y=params, z=piv.to_numpy().tolist(), colorscale="Viridis",
            colorbar={"title": "MI"},
            customdata=[[int(n[c]) for c in piv.columns]] * len(params),
            hovertemplate="data before trial %{x} (n = %{customdata})<br>%{y}: MI %{z:.3f}"
                          "<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=title, xaxis_title="trial",
                      height=max(360, 140 + 22 * len(params)), showlegend=False)
    return fig


# -- multi-run

def _dropout_runs(runs: Run | list[Run]) -> list[Run]:
    return [r for r in _as_runs(runs) if dropout_arm(r) not in (None, ARM_CONTROL)]


#: per-batch marker for the dropout compare figures that aren't lines --
#: `_batch_dash`'s sibling (same batch order; batch 1 plain)
_PATTERNS = ("", "/", ".", "x", "\\", "+", "-")
_SYMBOLS = ("circle", "diamond", "square", "triangle-up", "x", "star", "cross")


def _batch_rank(runs: list[Run]) -> dict[str, int]:
    """`run.name -> index of its batch` in first-seen order, all 0 when there
    is at most one batch -- so a single-batch compare stays unstyled, like
    `_batch_dash`."""
    groups: list[str | None] = []
    for run in runs:
        if run.batch_id not in groups:
            groups.append(run.batch_id)
    if len(groups) <= 1:
        return {run.name: 0 for run in runs}
    return {run.name: groups.index(run.batch_id) for run in runs}


def _run_label(run: Run) -> str:
    s = dropout_summary(run)
    return f"{run.name} [{s.get('arm', '-')}]" if s else run.name


@_engfmt
def dropout_selection_compare(runs: Run | list[Run]) -> go.Figure:
    """% of dropout trials that optimized each parameter, one bar group per
    run: MI concentrating on a few parameters shows as tall bars next to the
    flat ~d/D profile of a random arm."""
    rs = _dropout_runs(runs)
    if not rs:
        return _note("dropout selection", "none of these runs has dropout selection")
    names: list[str] = []
    for r in rs:
        names += [n for n in r.param_names if n not in names]
    fig = go.Figure()
    rank = _batch_rank(rs)
    for i, r in enumerate(rs):
        sh = _shares(dropout_frame(r), names)
        fig.add_bar(x=names, y=[sh[n] for n in names], name=_run_label(r),
                    marker_color=_RUN_PALETTE[i % len(_RUN_PALETTE)],
                    marker_pattern_shape=_PATTERNS[rank[r.name] % len(_PATTERNS)])
    chances = {round(100 * s["d"] / s["D"]) for s in map(dropout_summary, rs)}
    if len(chances) == 1:
        fig.add_hline(y=chances.pop(), line_dash="dot", line_color=SURVEY_LINE,
                      annotation_text="chance d/D", annotation_font_size=10)
    _pct_axis(fig, "y")
    fig.update_layout(title="how often each parameter was optimized", barmode="group",
                      yaxis_title="% of dropout trials", legend_title="run")
    return fig


@_engfmt
def dropout_lift_compare(runs: Run | list[Run]) -> go.Figure:
    """One point per (run, parameter): x = % of all dropout trials that
    optimized it, y = % of the incumbent-improving trials that did. Above the
    diagonal, the parameter pays off more often than it is picked; a selector
    that piles onto parameters below the diagonal is spending steps where the
    gains aren't. The improving-trial counts are small -- read the n."""
    rs = _dropout_runs(runs)
    if not rs:
        return _note("selected vs improving", "none of these runs has dropout selection")
    fig = go.Figure()
    rank = _batch_rank(rs)
    for i, r in enumerate(rs):
        df = dropout_frame(r)
        imp = df[df["improved"]]
        a, b = _shares(df, r.param_names), _shares(imp, r.param_names)
        chance = 100 * dropout_summary(r)["d"] / len(r.param_names)
        # name only the points worth reading -- picked well above chance, or
        # far off the diagonal; the rest crowd the chance cluster (hover
        # still names every point)
        labels = [p if (a[p] > 1.5 * chance or abs(b[p] - a[p]) > 30) else ""
                  for p in r.param_names]
        fig.add_scatter(x=[a[p] for p in r.param_names], y=[b[p] for p in r.param_names],
                        mode="markers+text", text=labels, textposition="top center",
                        customdata=r.param_names,
                        textfont={"size": 9}, name=f"{_run_label(r)}  (n = {len(imp)})",
                        marker={"size": 8, "color": _RUN_PALETTE[i % len(_RUN_PALETTE)],
                                "symbol": _SYMBOLS[rank[r.name] % len(_SYMBOLS)]},
                        hovertemplate="%{customdata}<br>selected %{x:.0f}%<br>in improving "
                                      "%{y:.0f}%<extra></extra>")
    fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", showlegend=False, hoverinfo="skip",
                    line={"dash": "dot", "color": SURVEY_LINE, "width": 1})
    _pct_axis(fig, "x", range=[0, 100], title="% of all dropout trials that optimized it")
    _pct_axis(fig, "y", range=[0, 100], title="% of improving trials that optimized it")
    fig.update_layout(title="selected vs improving, per parameter", legend_title="run",
                      height=520)
    return fig


@_engfmt
def dropout_diversity_compare(runs: Run | list[Run]) -> go.Figure:
    """Distinct parameter subsets optimized so far vs dropout step, against
    what uniform random selection gives: with C = (D choose d) possible
    subsets, C * (1 - (1 - 1/C)^n) after n steps (dotted, per distinct d/D;
    ~ the diagonal when C is large, ~315 of 495 after 500 steps for 4 of 12).
    An MI selector that keeps re-picking the same few flattens out far below
    it."""
    rs = _dropout_runs(runs)
    if not rs:
        return _note("subset diversity", "none of these runs has dropout selection")
    fig = go.Figure()
    shapes: dict[tuple[int, int], int] = {}
    dash = _batch_dash(rs)
    for i, r in enumerate(rs):
        seen: set[frozenset] = set()
        ys = []
        for dims in dropout_frame(r)["dims"]:
            seen.add(frozenset(dims))
            ys.append(len(seen))
        s = dropout_summary(r)
        key = (s["d"], s["D"])
        shapes[key] = max(shapes.get(key, 0), len(ys))
        fig.add_scatter(x=list(range(1, len(ys) + 1)), y=ys, mode="lines", name=_run_label(r),
                        line={"color": _RUN_PALETTE[i % len(_RUN_PALETTE)],
                              "dash": dash[r.name]})
    for (d, n_dims), steps in shapes.items():
        c = math.comb(n_dims, d)
        xs = list(range(1, steps + 1))
        fig.add_scatter(x=xs, y=[c * (1 - (1 - 1 / c) ** n) for n in xs], mode="lines",
                        name=f"expected, uniform random {d} of {n_dims}",
                        line={"dash": "dot", "color": SURVEY_LINE, "width": 1.5})
    fig.update_layout(title="distinct parameter subsets tried", xaxis_title="dropout step",
                      yaxis_title="distinct subsets", legend_title="run")
    return fig


@_engfmt
def dropout_mi_compare(runs: Run | list[Run], spec: str | None = None,
                       local_k: int | None = None) -> go.Figure:
    """Recomputed MI of each parameter with `spec` on each run's full data
    (`posthoc_mi`, last checkpoint), grouped per run -- the ranking an MI
    selector would end on, available for random arms too. With `local_k`,
    on the trials nearest each run's incumbent only."""
    rs = [r for r in _as_runs(runs) if dropout_arm(r) is not None]
    if not rs:
        return _note("MI", "none of these runs has dropout trials")
    spec = spec or rs[0].obj_metric
    names: list[str] = []
    for r in rs:
        names += [n for n in r.param_names if n not in names]
    fig = go.Figure()
    rank = _batch_rank(rs)
    for i, r in enumerate(rs):
        pm = posthoc_mi(r, spec, local_k=local_k, last_only=True)
        if pm.empty:
            continue
        last = pm[pm["checkpoint"] == pm["checkpoint"].max()].set_index("param")["mi"]
        fig.add_bar(x=names, y=[last.get(n, float("nan")) for n in names],
                    name=_run_label(r), marker_color=_RUN_PALETTE[i % len(_RUN_PALETTE)],
                    marker_pattern_shape=_PATTERNS[rank[r.name] % len(_PATTERNS)])
    where = f"{local_k} trials nearest the incumbent" if local_k else "all measured trials"
    fig.update_yaxes(tickformat=".2f")
    fig.update_layout(title=f"MI with {spec} at the end of each run  ({where})",
                      barmode="group", yaxis_title="MI (KSG, nats)", legend_title="run")
    return fig


# ------------------------------------------------------------- per-batch view
#
# A `--repeat N` batch is one arm run over N seeds. Comparing arms means
# comparing batches: the median over seeds with the min-max spread, not N
# overlaid lines. Runs with no `batch_id` each form their own group.


def _batch_groups(runs: Run | list[Run]) -> dict[str, list[Run]]:
    groups: dict[str, list[Run]] = {}
    for r in _as_runs(runs):
        groups.setdefault(r.batch_id or r.name, []).append(r)
    return groups


def _bo_part(run: Run) -> pd.DataFrame:
    t = run.trials
    return t[t["trial_index"] >= run.survey_n] if "trial_index" in t.columns else t


def batch_summary(runs: Run | list[Run]) -> pd.DataFrame:
    """One row per batch: its generation strategy (plus the dropout arm when
    there is one), number of runs, the best feasible objective at the end of
    each run -- median / min / max over the runs, from the measured trials
    (`running_best`, not Ax's `best.yaml` pick) -- and the median fraction of
    BO trials (after the survey) that were feasible / abandoned."""
    rows = []
    for batch, rs in _batch_groups(runs).items():
        finals = [r.running_best().iloc[-1] for r in rs if len(r.trials)]
        finals = [v for v in finals if pd.notna(v)]
        feas, aband = [], []
        for r in rs:
            bo = _bo_part(r)
            if len(bo):
                feas.append(float(r.feasible_mask().loc[bo.index].mean()))
                if "trial_status" in bo.columns:
                    aband.append(float(bo["trial_status"].eq("ABANDONED").mean()))
        arms = {dropout_arm(r) for r in rs} - {None}
        strat = rs[0].manifest.get("generation_strategy") or rs[0].status.get(
            "generation_strategy") or ""
        s = pd.Series(finals, dtype=float)
        rows.append({
            "batch": batch, "problem": rs[0].manifest.get("problem") or rs[0].status.get("problem"),
            "strategy": strat, "dropout_arm": ", ".join(sorted(map(str, arms))) or "",
            "runs": len(rs), "bo_trials": int(pd.Series([len(_bo_part(r)) for r in rs]).median()),
            "best_median": s.median() if len(s) else float("nan"),
            "best_min": s.min() if len(s) else float("nan"),
            "best_max": s.max() if len(s) else float("nan"),
            "feasible_frac": float(pd.Series(feas).median()) if feas else float("nan"),
            "abandoned_frac": float(pd.Series(aband).median()) if aband else float("nan"),
            "maximize": rs[0].maximize,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # best batch first (per the first batch's goal; mixed problems keep the order)
    if df["problem"].nunique() == 1:
        df = df.sort_values("best_median", ascending=not bool(df["maximize"].iloc[0]),
                            na_position="last")
    return df.drop(columns="maximize").reset_index(drop=True)


@_engfmt
@_needs_objective
def convergence_by_batch(runs: Run | list[Run]) -> go.Figure:
    """Best feasible objective vs trial, one line per batch: the median over
    its runs, with the min-max band shaded -- the seeds-aggregated sibling of
    `convergence`, for comparing arms rather than individual runs. Line dash
    follows the batch order like everywhere else."""
    import numpy as np

    groups = _batch_groups(runs)
    fig = go.Figure()
    for i, (batch, rs) in enumerate(groups.items()):
        n = max((int(r.trials["trial_index"].max()) + 1 for r in rs if len(r.trials)), default=0)
        if not n:
            continue
        mat = np.full((len(rs), n), np.nan)
        for k, r in enumerate(rs):
            rb = r.running_best()
            mat[k, r.trials["trial_index"].to_numpy(int)] = rb.to_numpy(float)
            mat[k] = pd.Series(mat[k]).ffill().to_numpy()
        x = list(range(n))
        colour = _RUN_PALETTE[i % len(_RUN_PALETTE)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN leading columns
            med = np.nanmedian(mat, axis=0)
            lo, hi = np.nanmin(mat, axis=0), np.nanmax(mat, axis=0)
        label = f"{batch}  (n = {len(rs)})"
        if len(rs) > 1:
            fig.add_scatter(x=x + x[::-1], y=list(hi) + list(lo[::-1]), fill="toself",
                            fillcolor=colour, opacity=0.15, line={"width": 0},
                            hoverinfo="skip", showlegend=False, legendgroup=batch)
        fig.add_scatter(x=x, y=med, mode="lines", name=label, legendgroup=batch,
                        line={"color": colour, "dash": _DASH_STYLES[i % len(_DASH_STYLES)],
                              "shape": "hv", "width": 2})
    rs_all = _as_runs(runs)
    _survey_marker(fig, rs_all)
    m = rs_all[0].obj_metric
    series = pd.concat([r.running_best().dropna() for r in rs_all])
    if _metric_is_log(m, series):
        fig.update_yaxes(type="log")
    fig.update_layout(title="Convergence by batch  (median over runs, min-max band)",
                      xaxis_title="trial", yaxis_title=f"best feasible {m}",
                      legend_title="batch", hovermode="x unified")
    return fig


# ---------------------------------------------------------- copyable designs
#
# A design point as text to paste elsewhere: a `seed_points:` entry / YAML
# file, Maestro design variables, a message. Full float precision -- the
# board's tables round for display, which is useless for re-simulating.


def design(run: Run, trial_index: int | None = None, *, kind: str = "param") -> dict[str, float]:
    """A design's values, in the run's parameter order. ``trial_index``
    None -> the incumbent (``best.yaml``, else the running incumbent), else
    that trial. ``kind="param"``: the BO search parameters; ``"netlist"``: the
    netlist values after the problem's sizer (finger splits -- what Maestro's
    design variables hold), recorded for the incumbent only. Empty when there
    is no such design."""
    if kind not in ("param", "netlist"):
        raise ValueError(f"kind must be 'param' or 'netlist', not {kind!r}")
    b = run.best or {}
    if trial_index is None and b and "pareto" not in b:
        src = b.get("parameters" if kind == "param" else "netlist_parameters") or {}
        if src:
            order = [n for n in run.param_names if n in src] + [n for n in src
                                                                 if n not in run.param_names]
            return {n: float(src[n]) for n in order}
    if kind == "netlist":
        return {}
    ti = run.best_trial_index if trial_index is None else int(trial_index)
    if ti is None or "trial_index" not in run.trials:
        return {}
    hit = run.trials[run.trials["trial_index"] == ti]
    if hit.empty:
        return {}
    row = hit.iloc[0]
    return {n: float(row[n]) for n in run.param_names if n in row and pd.notna(row[n])}


def design_label(run: Run, trial_index: int | None = None) -> str:
    """`<run> trial <i>  <objective>=<value>` for a copied design's comment."""
    ti = run.best_trial_index if trial_index is None else int(trial_index)
    what = "incumbent" if trial_index is None else "trial"
    parts = [run.name, f"{what} {ti}" if ti is not None else what]
    if ti is not None and run.obj_metric in run.trials:
        hit = run.trials[run.trials["trial_index"] == ti]
        if not hit.empty and pd.notna(hit.iloc[0][run.obj_metric]):
            parts.append(f"{run.obj_metric}={float(hit.iloc[0][run.obj_metric]):.6g}")
    return "  ".join(parts)


def design_yaml(values: Mapping[str, float], comment: str | None = None) -> str:
    """``name: value`` lines (full precision, ``repr`` floats), optionally
    under a ``# comment`` -- valid YAML, and pasteable as one `seed_points`
    entry."""
    lines = [f"# {comment}"] if comment else []
    lines += [f"{k}: {float(v)!r}" for k, v in values.items()]
    return "\n".join(lines) + "\n"


#: `design_text` formats -> board label
DESIGN_FORMATS = {
    "yaml": "YAML (seed_points)",
    "table": "table (tab-separated)",
    "fix": "--fix flags (bopac-run)",
    "json": "JSON",
}


def design_text(designs: Sequence[tuple[str, Mapping[str, float]]], fmt: str = "yaml") -> str:
    """One or more ``(label, values)`` designs as text, full precision.

    - ``yaml``: ``name: value`` under a ``# label`` comment, one block per
      design (a single block is one `seed_points` entry).
    - ``table``: tab-separated, pastes into a spreadsheet as columns --
      ``name<TAB>value`` for one design, a ``parameter x design`` matrix
      (header row = labels) for several.
    - ``fix``: ``--fix name=value ...`` for `bopac-run` / `--repeat`, one
      line per design, each under its ``# label``.
    - ``json``: ``{label: {name: value}}`` (just the mapping for one design).
    """
    import json as _json

    if fmt not in DESIGN_FORMATS:
        raise ValueError(f"unknown design format {fmt!r}; expected one of {list(DESIGN_FORMATS)}")
    designs = [(label, dict(values)) for label, values in designs if values]
    if not designs:
        return ""
    if fmt == "yaml":
        return "\n".join(design_yaml(v, label) for label, v in designs)
    if fmt == "fix":
        return "\n".join(
            f"# {label}\n" + " ".join(f"--fix {k}={float(x)!r}" for k, x in v.items())
            for label, v in designs
        ) + "\n"
    if fmt == "json":
        body = designs[0][1] if len(designs) == 1 else dict(designs)
        return _json.dumps(body, indent=2) + "\n"
    # table
    if len(designs) == 1:
        return "".join(f"{k}\t{float(x)!r}\n" for k, x in designs[0][1].items())
    names: list[str] = []
    for _, v in designs:
        names += [k for k in v if k not in names]
    rows = ["parameter\t" + "\t".join(label for label, _ in designs)]
    rows += [k + "\t" + "\t".join(repr(float(v[k])) if k in v else "" for _, v in designs)
             for k in names]
    return "\n".join(rows) + "\n"

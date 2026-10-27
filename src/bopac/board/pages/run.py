"""Run detail page -- Overview / Progress / Analysis / Diagnostics / Acqf tabs,
plus Dropout for a `bo.strategy: dropout` run.

`_render_tab` rebuilds the whole tab (`run-tab-content.children`) on a tab
switch / outlier toggle / live tick, deduped via `_LAST_RENDER`; it threads the
current `selected-trial` (a State) so the highlight survives a rebuild. The
controlled figures (trade-off / Pareto / acqf dropdowns) and the cross-filter
`_apply_highlight` write their `Output("<graph-id>", "figure")` directly, so a
dropdown change or a fresh trial pick updates one graph instead of
re-serialising the tab.
"""

from __future__ import annotations

import json

import dash
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import (
    ALL,
    ClientsideFunction,
    Input,
    Output,
    State,
    callback,
    clientside_callback,
    ctx,
    dash_table,
    dcc,
    html,
)
from dash.exceptions import PreventUpdate

from bopac import analysis
from bopac.board import backannotate as ba_board
from bopac.board import data, design_copy
from bopac.board.components import (
    _fmt_eng,
    confirm_ids,
    confirm_modal,
    dark_table_styles,
    fmt_objective,
    graph,
    stat_strip,
    state_badge,
)

_DEL = "run-del"  # confirm_modal prefix
DEFAULT_TAB = "overview"
TAB_ORDER = ["overview", "progress", "analysis", "diagnostics", "acqf", "dropout"]
#: shown only for a run with dropout-node trials (see `_visible_tabs`)
DROPOUT_TAB = "dropout"

#: Progress tab, rebuilt live: single-panel figures go in the compact 2-up
#: grid; the N-subplot stacks (`parameter_traces` / `incumbent_path`) are
#: full-width with their natural height below.
PROGRESS_GRID_FIGS = ["convergence", "feasibility", "timing"]
#: full-width, natural height. `objective_over_time` stacks a panel per
#: objective (MOO); `constraint_traces` is added only when the run is
#: constrained (it self-notes otherwise, but the empty panel is noise).
PROGRESS_WIDE_FIGS = [
    "objective_over_time", "parameter_traces", "incumbent_path",
    "model_uncertainty", "lengthscales",
]

#: Analysis tab: figures with no controls (the controlled ones -- trade-offs /
#: Pareto / parallel-coords -- are built inline with their dropdowns), split
#: the same way Progress is: single-panel figures in the compact 2-up grid;
#: `parameter_effects` (a small-multiple per parameter) and `constraint_traces`
#: (one stacked panel per constraint) read better full-width below it.
ANALYSIS_GRID_FIGS = [
    "sensitivity", "objective_distribution", "generation_comparison", "constraint_activity",
]
ANALYSIS_WIDE_FIGS = ["parameter_effects", "constraint_traces"]

#: Figure fns that take a `highlight=<trial_index>` kwarg -- their `graph(...)`
#: gets a pattern-matching id `{"type": "run-fig", "name": <fn>}` so the
#: cross-filter callback can rebuild just those with the selected trial marked.
HIGHLIGHTABLE = {
    "objective_over_time", "timing", "parameter_traces", "incumbent_path",
    "constraint_traces", "parameter_effects", "diagnostics_over_trials",
    "dropout_selection", "dropout_steps",
}

#: Of those, the ones whose x-axis IS the trial index -- a click on the plot
#: reads `point["x"]` as the trial to select.
TRIAL_INDEXED = {
    "objective_over_time", "timing", "parameter_traces", "incumbent_path",
    "constraint_traces", "diagnostics_over_trials", "dropout_selection", "dropout_steps",
}

#: Figures rendered in the compact 2-up telemetry grid -- capped to a short
#: height so the dashboard reads as a dense panel grid, not one tall vertical
#: stack. The subplot stacks, acqf animations, parallel-coordinates, the
#: trade-off / Pareto cards and the diagnostics trace keep their natural height.
GRID_FIGS = frozenset(PROGRESS_GRID_FIGS) | frozenset(ANALYSIS_GRID_FIGS)
GRID_FIG_HEIGHT = 340


def _fig_id(fn: str):
    """Pattern-matching id for a highlightable figure, else a plain string id."""
    return {"type": "run-fig", "name": fn} if fn in HIGHLIGHTABLE else f"run-fig-{fn}"


def _hl_kw(fn: str, selected) -> dict:
    """`{"highlight": <trial>}` for a highlightable fn with a live selection,
    else `{}` (don't perturb `data.figure`'s memo key with a `None`)."""
    return {"highlight": int(selected)} if fn in HIGHLIGHTABLE and selected is not None else {}


def _results_dir():
    from bopac.board import app as _app

    return _app.results_dir()


# ----------------------------------------------------------- pure helpers

def run_exists(name: str, results_dir) -> bool:
    try:
        return data.run_dir(name, results_dir).is_dir()
    except ValueError:
        return False


def _valid_tab(tab: str | None) -> str:
    """A `?tab=` query value, validated against `TAB_ORDER`; else the default."""
    return tab if tab in TAB_ORDER else DEFAULT_TAB


def _index_row(name: str, results_dir):
    idx = data.get_index(results_dir)
    hit = idx[idx["name"] == name]
    return hit.iloc[0] if not hit.empty else None


#: last `(tab, ignore_outliers, run signature)` rendered per run -- lets the
#: 3 s Progress tick skip the full rebuild (and the graph reset / spinner
#: flash) when the run hasn't appended anything since.
_LAST_RENDER: dict[str, tuple] = {}


def _themed_figure(
    name, results_dir, fn_name, *, ignore_outliers: bool, height: int | None = None, **kw
) -> go.Figure:
    """`data.figure(...)` (memoised), then -- on a fresh copy so the cache is
    never mutated -- piped through `analysis.clip_outliers` when the
    ignore-outliers switch is on, and clamped to `height` (the compact grid
    panels) when given."""
    fig = data.figure(name, results_dir, fn_name, **kw)
    if ignore_outliers:
        fig = analysis.clip_outliers(go.Figure(fig))
    if height is not None:
        fig = go.Figure(fig)
        fig.update_layout(height=height)
    return fig


RUNNING_STATES = {"running", "stale"}


def _header_progress(index_row):
    """A compact `done / planned` bar for the run-detail header -- only shown
    while the run is live. `trials_planned` already folds in the survey."""
    if index_row is None:
        return None
    done, planned = index_row.get("trials_done"), index_row.get("trials_planned")
    try:
        done_i, planned_i = int(done), int(planned)
        frac = max(0.0, min(1.0, done_i / planned_i)) if planned_i else 0.0
    except (TypeError, ValueError):
        return None
    return dbc.Progress(
        value=round(frac * 100), label=f"{done_i} / {planned_i}",
        striped=True, animated=True,
        class_name="run-header-progress flex-grow-1 mb-0",
        style={"minWidth": "160px", "maxWidth": "420px", "height": "1.1rem"},
    )


def header_stats(run: analysis.Run, index_row) -> list[tuple[str, str]]:
    from bopac.board.components import _fmt_hms

    trials = len(run.trials)
    feasible = int(run.feasible_mask().sum())
    best = None if index_row is None else index_row.get("best_value")
    wall = None if index_row is None else index_row.get("wall_s")
    return [
        ("trials", str(trials)),
        ("feasible", str(feasible)),
        ("best value", _fmt_eng(best) if best is not None else "—"),
        ("wall time", _fmt_hms(wall)),
    ]


# ----------------------------------------------------------- tab builders

def _live_incumbent_table(run: analysis.Run) -> pd.DataFrame:
    """The running incumbent as tidy `kind / name / value` rows, read straight
    off the journal -- `best.yaml` only exists once a run finalizes."""
    ti = run.best_trial_index
    if ti is None:
        return pd.DataFrame(columns=["kind", "name", "value"])
    hit = run.trials[run.trials["trial_index"] == ti]
    if hit.empty:
        return pd.DataFrame(columns=["kind", "name", "value"])
    row = hit.iloc[0]
    rows: list[dict] = [{"kind": "trial", "name": "trial_index", "value": int(ti)}]
    rows += [{"kind": "param", "name": n, "value": _fmt_eng(row[n])}
             for n in run.param_names if n in row]
    rows += [{"kind": "obj" if m == run.obj_metric else "metric",
              "name": m, "value": _fmt_eng(row[m])}
             for m in [run.obj_metric, *run.constraints] if m and m in row]
    return pd.DataFrame(rows, columns=["kind", "name", "value"])


def build_overview_tab(name: str, results_dir, ignore_outliers: bool = False):
    run = data.get_run(name, results_dir)

    summary = run.summary()
    summary_card = dbc.Card(
        dbc.CardBody(
            [
                html.H5("Summary"),
                stat_strip(
                    [
                        ("objective", summary.get("objective") or "—"),
                        ("trials", str(summary.get("trials", "—"))),
                        ("completed", str(summary.get("completed", "—"))),
                        ("feasible", str(summary.get("feasible", "—"))),
                        ("survey n", str(summary.get("survey_n") or "—")),
                        ("gen strategy", str(summary.get("generation_strategy") or "—")),
                    ]
                ),
            ]
        ),
        class_name="mb-3",
    )

    pt = run.pareto_table()
    bt = run.best_table()
    if bt.empty and pt.empty:
        bt = _live_incumbent_table(run)   # running run: no best.yaml yet
    best_df = pt if not pt.empty else bt
    best_title = "Pareto set" if not pt.empty else "Incumbent"
    best_block = dbc.Card(
        dbc.CardBody(
            [
                html.Div(
                    [html.H5(best_title, className="mb-0 me-3"),
                     *([design_copy.open_button([name])] if analysis.design(run) else [])],
                    className="d-flex align-items-center mb-2",
                ),
                dash_table.DataTable(
                    data=best_df.to_dict("records"),
                    columns=[{"name": c, "id": c} for c in best_df.columns],
                    page_size=25,
                    **dark_table_styles(),
                )
                if not best_df.empty
                else html.P("no feasible incumbent yet", className="text-muted"),
            ]
        ),
        class_name="mb-3",
    )

    manifest_card = dbc.Card(
        dbc.CardBody(
            [
                html.H5("manifest.json"),
                html.Pre(
                    json.dumps(run.manifest or {}, indent=2, default=str),
                    className="manifest-pre",
                ),
            ]
        ),
        class_name="mb-3",
    )

    blocks = [summary_card, best_block, manifest_card]

    if (data.run_dir(name, results_dir) / "dashboard.html").is_file():
        blocks.append(
            dbc.Card(
                dbc.CardBody(
                    [
                        html.H5("Ax dashboard"),
                        html.Iframe(
                            src=f"/results/{name}/dashboard.html",
                            sandbox="allow-scripts allow-same-origin",
                            style={"width": "100%", "height": "600px", "border": "0"},
                        ),
                    ]
                ),
                class_name="mb-3",
            )
        )

    return html.Div(blocks)


def _fig_panel(name, results_dir, fn, ignore_outliers, selected, *, height=None, **kw):
    """A `graph(...)` error boundary around `_themed_figure`, with the
    highlight kwarg folded in and the right (pattern / string) id."""
    return graph(
        lambda: _themed_figure(
            name, results_dir, fn, ignore_outliers=ignore_outliers, height=height,
            **_hl_kw(fn, selected), **kw,
        ),
        id=_fig_id(fn),
    )


def _panel_grid(panels: list):
    """The dense 2-up telemetry grid: each panel in a half-width column that
    drops to full width below the `md` breakpoint."""
    return dbc.Row(
        [dbc.Col(p, md=6) for p in panels],
        class_name="g-3 tab-grid",
    )


def build_progress_tab(name: str, results_dir, ignore_outliers: bool = False, *, selected=None):
    # `run-tick` lives in `layout()` (always present, so `_render_tab`'s Input
    # resolves on the first page load); `_tick_gate` enables it.
    run = data.get_run(name, results_dir)
    grid = _panel_grid([
        _fig_panel(name, results_dir, fn, ignore_outliers, selected, height=GRID_FIG_HEIGHT)
        for fn in PROGRESS_GRID_FIGS
    ])
    wide_figs = [*PROGRESS_WIDE_FIGS]
    if run.constraints:  # per-constraint-metric traces -- skip for an unconstrained run
        wide_figs.insert(1, "constraint_traces")
    wide = [
        _fig_panel(name, results_dir, fn, ignore_outliers, selected)
        for fn in wide_figs
    ]
    return html.Div([grid, *wide])


# ---- Analysis tab --------------------------------------------------------

_NONE = "(none)"  # colour-dropdown sentinel -> analysis.tradeoffs(color=None)


def _metric_options(run: analysis.Run) -> list[str]:
    """Objective + constraints first, then any other logged scalar
    diagnostic (`cmrr_db`, `sr_rise`, `pz_gap_pct`, ...) -- see
    `Run.extra_metric_names`'s docstring on why those need
    `trials_with_diagnostics()`, not `run.trials`, to actually exist as
    columns once a run has finalized."""
    t = run.trials_with_diagnostics()
    seen: set[str] = set()
    return [
        c
        for c in [*run.metric_names, *run.extra_metric_names]
        if c in t.columns and not (c in seen or seen.add(c))
    ]


def _trials_table_cols(run: analysis.Run) -> list[str]:
    """Columns for the parallel-coordinates trials table: trial index first,
    then the searched parameters, then the metrics (including extras like
    `cmrr_db` -- hence checking against `trials_with_diagnostics()`, not
    `run.trials`, the same way `_metric_options` does)."""
    want = ["trial_index", *run.param_names, *_metric_options(run)]
    have = run.trials_with_diagnostics().columns
    seen: set[str] = set()
    return [c for c in want if c in have and not (c in seen or seen.add(c))]


def _parcoords_constraints(figure: dict | None) -> list[tuple[str, list[list[float]]]]:
    """Active `(column, [[lo, hi], ...])` brushes read off a parcoords figure's
    `data[0].dimensions` (Dash echoes `constraintrange` back on the figure)."""
    dims = (((figure or {}).get("data") or [{}])[0]).get("dimensions") or []
    out: list[tuple[str, list[list[float]]]] = []
    for dim in dims:
        cr = dim.get("constraintrange")
        label = dim.get("label")
        if not cr or not label:
            continue
        ranges = cr if isinstance(cr[0], (list, tuple)) else [cr]
        out.append((label, [[float(lo), float(hi)] for lo, hi in ranges]))
    return out


def _brushed_rows(run: analysis.Run, figure: dict | None, cols: list[str]) -> list[dict]:
    """Feasible trials matching every active parcoords brush (all trials when
    none is active) as DataTable records."""
    all_t = run.trials_with_diagnostics()
    t = all_t[run.feasible_mask()] if run.feasible_mask().any() else all_t
    mask = pd.Series(True, index=t.index)
    for label, ranges in _parcoords_constraints(figure):
        if label not in t.columns:
            continue
        col = pd.to_numeric(t[label], errors="coerce")
        hit = pd.Series(False, index=t.index)
        for lo, hi in ranges:
            hit |= col.between(min(lo, hi), max(lo, hi))
        mask &= hit
    keep = [c for c in cols if c in t.columns]
    return t.loc[mask, keep].to_dict("records")


def _dropdown(id_, label, options, value):
    """A labelled metric picker -- the caption above the control, both in a
    fixed-width field so a row of them lines up on an even pitch."""
    return html.Div(
        [
            html.Label(label, htmlFor=id_, className="picker-label"),
            dcc.Dropdown(
                id=id_,
                options=[{"label": o, "value": o} for o in options],
                value=value,
                clearable=False,
            ),
        ],
        className="picker-field",
    )


def build_analysis_tab(name: str, results_dir, ignore_outliers: bool = False, *, selected=None):
    run = data.get_run(name, results_dir)
    metrics = _metric_options(run)
    x0 = run.obj_metric if run.obj_metric in metrics else (metrics[0] if metrics else None)
    y0 = metrics[-1] if metrics else None

    blocks = [
        _panel_grid([
            _fig_panel(name, results_dir, fn, ignore_outliers, selected, height=GRID_FIG_HEIGHT)
            for fn in ANALYSIS_GRID_FIGS
        ]),
        *[
            _fig_panel(name, results_dir, fn, ignore_outliers, selected)
            for fn in ANALYSIS_WIDE_FIGS
        ],
    ]

    tradeoff_card = dbc.Card(
        dbc.CardBody(
            [
                html.H6("Trade-offs"),
                html.Div(
                    [
                        _dropdown("an-tradeoff-x", "x axis", metrics, x0),
                        _dropdown("an-tradeoff-y", "y axis", metrics, y0),
                        _dropdown("an-tradeoff-color", "colour", [_NONE, *metrics], _NONE),
                    ],
                    className="picker-row mb-2",
                ),
                graph(
                    lambda: _themed_figure(
                        name, results_dir, "tradeoffs", ignore_outliers=ignore_outliers,
                        x=x0, y=y0, color=None, **_hl_kw("tradeoffs", selected),
                    ),
                    id="an-tradeoff-fig",
                )
                if x0 and y0
                else html.P("no metric columns to plot", className="text-muted"),
            ]
        ),
        class_name="mb-3",
    )

    pareto_card = dbc.Card(
        dbc.CardBody(
            [
                html.H6("Pareto"),
                html.Div(
                    [
                        _dropdown("an-pareto-x", "x axis", metrics, x0),
                        _dropdown("an-pareto-y", "y axis", metrics, y0),
                    ],
                    className="picker-row mb-2",
                ),
                graph(
                    lambda: _themed_figure(
                        name, results_dir, "pareto", ignore_outliers=ignore_outliers, x=x0, y=y0,
                    ),
                    id="an-pareto-fig",
                )
                if x0 and y0
                else html.P("no metric columns to plot", className="text-muted"),
            ]
        ),
        class_name="mb-3",
    )

    cols = _trials_table_cols(run)
    parcoords_card = dbc.Card(
        dbc.CardBody(
            [
                html.H6("Parallel coordinates"),
                graph(
                    lambda: _themed_figure(
                        name, results_dir, "parallel_coordinates", ignore_outliers=ignore_outliers,
                    ),
                    id="an-parcoords",
                ),
                html.Small(
                    "drag along any axis to brush a range -- the table below narrows to "
                    "the matching feasible trials.",
                    className="text-muted",
                ),
                html.Div(id="an-brushed-count", className="small text-muted mt-1"),
                dash_table.DataTable(
                    id="an-brushed",
                    data=_brushed_rows(run, None, cols),
                    columns=[{"name": c, "id": c} for c in cols],
                    page_size=10,
                    sort_action="native",
                    filter_action="native",
                    **dark_table_styles(),
                ),
            ]
        ),
        class_name="mb-3",
    )

    return html.Div([*blocks, tradeoff_card, pareto_card, parcoords_card])


# ---- Diagnostics tab ---------------------------------------------------------

def _pz_col_indices(df: pd.DataFrame, kind: str) -> list[int]:
    """Contiguous `<kind>_<i>_re_hz` indices present in `diagnostics_frame()`
    -- `kind` = `"pole"` or `"zero"`. Unlike `analysis._pz_points` (which
    reads one trial's values), this only asks which columns exist, so it
    works even when every trial is infeasible and `inc` is empty."""
    out: list[int] = []
    i = 1
    while f"{kind}_{i}_re_hz" in df.columns:
        out.append(i)
        i += 1
    return out


def _pz_option(kind: str, i: int) -> dict:
    """One `dcc.Checklist` option for pole/zero index `i` -- its label carries
    a small color swatch from `analysis.pz_color(i)`, the same color
    `pz_plot`/`pz_over_trials` draw that index's trace in, so a checkbox and
    its line/marker match without a legend."""
    return {
        "label": html.Span(
            [html.Span(className="pz-swatch",
                       style={"backgroundColor": analysis.pz_color(i)}),
             f"{kind} {i}"],
        ),
        "value": i,
    }


def _pz_checklist(id_: str, label: str, kind: str, indices: list[int], default: list[int]):
    """A labelled, color-swatched checkbox picker (not a dropdown -- there
    can be a dozen+ poles/zeros, and seeing all the checkboxes' colors at
    once is the point) for which pole/zero indices `pz-plot-fig` /
    `pz-trials-fig` draw. `all`/`none` buttons (wired by `_pz_select_all`)
    save clicking through a dozen+ boxes one at a time."""
    return html.Div(
        [
            html.Div(
                [
                    html.Label(label, htmlFor=id_, className="picker-label"),
                    html.Span(
                        [
                            html.Button("all", id=f"{id_}-all", n_clicks=0,
                                        className="pz-select-btn", type="button"),
                            html.Button("none", id=f"{id_}-none", n_clicks=0,
                                        className="pz-select-btn", type="button"),
                        ],
                        className="pz-select-btns",
                    ),
                ],
                className="pz-checklist-header",
            ),
            dcc.Checklist(
                id=id_, options=[_pz_option(kind, i) for i in indices],
                value=default, inline=True, className="pz-checklist",
            ),
        ],
        className="picker-field",
    )


def build_diagnostics_tab(name: str, results_dir, ignore_outliers: bool = False, *, selected=None):
    row = _index_row(name, results_dir)
    if row is None or not bool(row.get("has_diagnostics")):
        return dbc.Alert(
            "no per-device diagnostics yet -- diagnostics.parquet is written at "
            "finalize", color="info",
        )

    run = data.get_run(name, results_dir)
    dev = run.device_diagnostics()
    inc = run.incumbent_diagnostics()
    scalars = [
        (k.replace("_", " "), _fmt_eng(inc[k]))
        for k in ("n_saturated", "min_sat_margin", "gain_margin")
        if k in inc
    ]
    # Discovered from `diagnostics_frame()` (every trial), not `inc` -- `inc`
    # is empty whenever there's no feasible incumbent yet (e.g. everything so
    # far tripped the `pz_gap_pct` constraint itself), which must not hide
    # `pz_over_trials`: it reads the same frame and has data regardless of
    # whether any trial is feasible. `pz_plot` (the incumbent's own s-plane
    # snapshot) self-notes separately if `inc` really is empty.
    diag_df = run.diagnostics_frame()
    pole_idx = _pz_col_indices(diag_df, "pole")
    zero_idx = _pz_col_indices(diag_df, "zero")
    # default the checkboxes to the pair `pz_metrics` itself selects (second
    # pole, smallest-magnitude zero) -- everything else is opt-in via the
    # checklist, so the s-plane map stays readable on a circuit with a
    # dozen+ poles.
    default_poles = [2] if 2 in pole_idx else pole_idx[:1]
    default_zeros = [1] if 1 in zero_idx else zero_idx[:1]
    hl_kw = {} if selected is None else {"highlight": int(selected)}
    pz_blocks = (
        [
            # Fixed, compact -- always exactly the compensating pair (pole 2 /
            # zero 1), regardless of what the checklists below are set to.
            # The checkbox-driven pz-trials-fig (full-size, further down) is
            # for exploring the *other* poles/zeros; this one answers "is the
            # compensation actually working" at a glance without first having
            # to get the checkboxes back to their default.
            html.P("Compensating pair (fixed)", className="pz-fixed-caption"),
            graph(
                lambda: _themed_figure(
                    name, results_dir, "pz_over_trials", ignore_outliers=ignore_outliers,
                    height=GRID_FIG_HEIGHT, **hl_kw,
                ),
                id="pz-comp-fig",
            ),
            html.Div(
                [
                    _pz_checklist("pz-poles", "poles", "pole", pole_idx, default_poles),
                    _pz_checklist("pz-zeros", "zeros", "zero", zero_idx, default_zeros),
                ],
                className="picker-row mb-2",
            ),
            graph(
                lambda: _themed_figure(
                    name, results_dir, "pz_plot", ignore_outliers=ignore_outliers,
                    poles=default_poles, zeros=default_zeros,
                ),
                id="pz-plot-fig",
            ),
            graph(
                lambda: _themed_figure(
                    name, results_dir, "pz_over_trials", ignore_outliers=ignore_outliers,
                    poles=default_poles, zeros=default_zeros, **hl_kw,
                ),
                id="pz-trials-fig",
            ),
            # Fit, not a measurement -- no extra Spectre run, uses the same
            # incumbent pole/zero list pz-plot-fig draws. See
            # analysis.pz_bode_reconstructed's docstring for the caveats.
            graph(
                lambda: _themed_figure(
                    name, results_dir, "pz_bode_reconstructed", ignore_outliers=ignore_outliers,
                ),
                id="pz-bode-fig",
            ),
        ]
        if (pole_idx or zero_idx) else []
    )

    return html.Div(
        [
            _fig_panel(name, results_dir, "diagnostics_over_trials", ignore_outliers, selected),
            *pz_blocks,
            dbc.Card(
                dbc.CardBody(
                    [
                        html.H6("Incumbent device operating point"),
                        dash_table.DataTable(
                            data=dev.to_dict("records"),
                            columns=[{"name": c, "id": c} for c in dev.columns],
                            **dark_table_styles(),
                        )
                        if not dev.empty
                        else html.P("no feasible incumbent yet", className="text-muted"),
                    ]
                ),
                class_name="mb-3",
            ),
            dbc.Card(
                dbc.CardBody(
                    [html.H6("Incumbent global diagnostics"), stat_strip(scalars)]
                    if scalars
                    else [html.H6("Incumbent global diagnostics"),
                          html.P("none logged", className="text-muted")]
                ),
                class_name="mb-3",
            ),
        ]
    )


@callback(
    Output("pz-plot-fig", "figure"),
    Output("pz-trials-fig", "figure"),
    Input("pz-poles", "value"),
    Input("pz-zeros", "value"),
    State("run-name", "data"),
    State("ro-switch", "value"),
    State("selected-trial", "data"),
    prevent_initial_call=True,
)
def _pz_render(poles, zeros, name, ro, selected):
    """The pole/zero checklists aren't part of `{"type": "run-fig"}` -- a
    cross-filter trial pick elsewhere in the tab rebuilds every one of those
    from scratch (`highlight_figures`), which knows nothing about a checked
    subset and would silently reset it back to the pz-metrics default pair.
    So `pz-plot-fig`/`pz-trials-fig` stay on their own fixed ids, driven only
    by this callback (mirrors the acqf tab's dropdown-driven figures)."""
    if not name:
        raise PreventUpdate
    poles = poles or []
    zeros = zeros or []
    hl = {} if selected is None else {"highlight": int(selected)}
    return (
        _safe_figure("pz_plot", name, ro, poles=poles, zeros=zeros),
        _safe_figure("pz_over_trials", name, ro, poles=poles, zeros=zeros, **hl),
    )


def _pz_select_all_or_none(trigger, all_id: str, options: list[dict]) -> list:
    """`all`/`none` button logic for a pz checklist -- `trigger` is
    `ctx.triggered_id`, `all_id` the checklist's own `-all` button id (its
    `-none` sibling, or anything else, clears it). Split out from the
    callbacks below so it's testable without a Dash callback context."""
    return [o["value"] for o in options] if trigger == all_id else []


@callback(
    Output("pz-poles", "value", allow_duplicate=True),
    Input("pz-poles-all", "n_clicks"),
    Input("pz-poles-none", "n_clicks"),
    State("pz-poles", "options"),
    prevent_initial_call=True,
)
def _pz_poles_select(_all_clicks, _none_clicks, options):
    """`all`/`none` buttons for the poles checklist -- checking a dozen+
    boxes one at a time to compare every pole isn't a reasonable ask."""
    return _pz_select_all_or_none(ctx.triggered_id, "pz-poles-all", options)


@callback(
    Output("pz-zeros", "value", allow_duplicate=True),
    Input("pz-zeros-all", "n_clicks"),
    Input("pz-zeros-none", "n_clicks"),
    State("pz-zeros", "options"),
    prevent_initial_call=True,
)
def _pz_zeros_select(_all_clicks, _none_clicks, options):
    return _pz_select_all_or_none(ctx.triggered_id, "pz-zeros-all", options)


# ---- Acqf tab --------------------------------------------------------------

def build_acqf_tab(name: str, results_dir, ignore_outliers: bool = False):
    run = data.get_run(name, results_dir)
    slices = run.acqf_slices()
    if slices.empty:
        return dbc.Alert("no acqf snapshots -- run with viz: enabled", color="info")

    params = list(dict.fromkeys(slices["param"]))
    snaps = sorted(int(s) for s in slices["snapshot"].unique())
    last = len(snaps) - 1
    marks = {i: str(snaps[i]) for i in range(0, len(snaps), max(1, len(snaps) // 8))}

    children = [
        dcc.Store(id="acqf-snaps", data=snaps),
        html.Div(
            _dropdown("acqf-param", "parameter", params, params[0]),
            className="picker-row mb-2",
        ),
        graph(
            lambda: _themed_figure(name, results_dir, "acqf_slice",
                                   ignore_outliers=ignore_outliers,
                                   param=params[0], snapshot=snaps[last]),
            id="acqf-slice-fig",
        ),
    ]
    contour_pairs = run.acqf_contour_pairs()
    if contour_pairs:
        labels = [f"{y} vs {x}" for x, y in contour_pairs]
        cx, cy = contour_pairs[0]
        hint = (None if len(labels) > 1 else
                html.Small("add more names to `viz.contour` for an x/y picker",
                           className="text-muted ms-2"))
        block = [
            html.Div(
                [_dropdown("acqf-contour-pair", "contour pair", labels, labels[0]), hint],
                className="picker-row mb-2 align-items-end",
            ),
            graph(
                lambda: _themed_figure(name, results_dir, "acqf_contour",
                                       ignore_outliers=ignore_outliers,
                                       pair=(cx, cy), snapshot=snaps[last]),
                id="acqf-contour-fig",
            ),
        ]
        children.append(html.Div(block))

    # the frame slider + play control -- a real Dash bar pinned to the bottom of
    # the viewport (`position: sticky` in board.css), not the in-figure Plotly
    # slider that scrolled off a tall multi-panel figure.
    bar = html.Div(
        [
            dbc.Button("▶", id="acqf-play", color="primary", size="sm",
                       class_name="me-3 flex-shrink-0"),
            dcc.Slider(id="acqf-frame", min=0, max=last, step=1, value=last,
                       marks=marks, tooltip={"placement": "top"},
                       className="flex-grow-1"),
            dcc.Interval(id="acqf-play-tick", interval=900, disabled=True),
        ],
        className="acqf-bar d-flex align-items-center",
    )
    return html.Div([html.Div(children), bar])


# ---- Dropout tab ---------------------------------------------------------

#: MI panel choices: where the scores come from, and which trials they use
_MI_SOURCES = ["logged", "recomputed"]
_MI_SCOPES = {"all trials": None, "nearest 50 to incumbent": 50,
              "nearest 100 to incumbent": 100}


def _visible_tabs(run: analysis.Run) -> list[str]:
    """`TAB_ORDER`, without Dropout for a run the dropout node never drove."""
    has = analysis.dropout_arm(run) is not None
    return [t for t in TAB_ORDER if t != DROPOUT_TAB or has]


def build_dropout_tab(name: str, results_dir, ignore_outliers: bool = False, *, selected=None):
    run = data.get_run(name, results_dir)
    s = analysis.dropout_summary(run)
    if not s:
        return dbc.Alert("no dropout-node trials in this run (bo.strategy: dropout)",
                         color="info")
    strip = stat_strip([
        ("arm", s["arm"]), ("d / D", f"{s['d']} / {s['D']}"), ("fill", s["fill"]),
        ("dropout trials", str(s["trials"])), ("improving", str(s["improving"])),
        ("distinct subsets", str(s["distinct_subsets"])),
    ])
    if s["arm"] == analysis.ARM_CONTROL:
        return html.Div([strip, dbc.Alert(
            "d = D control arm: every step optimizes every parameter, so there is no "
            "selection to show.", color="info", class_name="mt-3")])
    specs = analysis.dropout_specs(run)
    spec0 = run.obj_metric if run.obj_metric in specs else specs[0]
    src0 = "logged" if str(s["arm"]).startswith(analysis.ARM_MI) else "recomputed"
    mi_block = html.Div([
        html.Div(
            [_dropdown("do-mi-spec", "spec", specs, spec0),
             _dropdown("do-mi-source", "MI source", _MI_SOURCES, src0),
             _dropdown("do-mi-scope", "recomputed on", list(_MI_SCOPES), "all trials")],
            className="picker-row mb-2",
        ),
        graph(lambda: _themed_figure(name, results_dir, "dropout_mi",
                                     ignore_outliers=False, spec=spec0, source=src0),
              id="do-mi-fig"),
    ], className="mt-3")
    return html.Div([
        strip,
        _fig_panel(name, results_dir, "dropout_selection", False, selected),
        _panel_grid([
            _fig_panel(name, results_dir, "dropout_attribution", False, selected),
            _fig_panel(name, results_dir, "dropout_steps", ignore_outliers, selected),
        ]),
        mi_block,
    ])


def build_tab(tab: str, name: str, results_dir, ignore_outliers: bool, *, selected=None):
    if tab != "overview" and data.get_run(name, results_dir).trials.empty:
        # a campaign that has only just started (still in the Sobol survey) has
        # no trials yet -- every figure would be empty / error
        return dbc.Alert(
            "This campaign has just started -- no completed trials yet. "
            "Figures appear once the first trials land.",
            color="info",
        )
    if tab == "progress":
        return build_progress_tab(name, results_dir, ignore_outliers, selected=selected)
    if tab == "analysis":
        return build_analysis_tab(name, results_dir, ignore_outliers, selected=selected)
    if tab == "diagnostics":
        return build_diagnostics_tab(name, results_dir, ignore_outliers, selected=selected)
    if tab == "acqf":
        return build_acqf_tab(name, results_dir, ignore_outliers)
    if tab == DROPOUT_TAB:
        return build_dropout_tab(name, results_dir, ignore_outliers, selected=selected)
    return build_overview_tab(name, results_dir, ignore_outliers)


# ------------------------------------------------------------- not found

def _not_found(name: str):
    return dbc.Alert(
        [
            html.H4("Run not found"),
            html.P([html.Code(name), " is not under results/ (deleted or never existed)."]),
            dcc.Link("Back to runs", href="/"),
        ],
        color="warning",
    )


# ------------------------------------------------------------------ layout

def layout(name: str | None = None, tab: str | None = None, **_kwargs):
    results_dir = _results_dir()
    if not name or not run_exists(name, results_dir):
        return _not_found(name or "")
    run = data.get_run(name, results_dir)
    visible = _visible_tabs(run)
    initial_tab = _valid_tab(tab) if _valid_tab(tab) in visible else DEFAULT_TAB
    state = data.run_state(name, results_dir)
    row = _index_row(name, results_dir)
    objective = run.manifest.get("objective") or run.objective
    constraints = run.manifest.get("outcome_constraints") or []

    header = html.Div(
        [
            html.Div(
                [
                    html.H3(name, className="mb-0 me-2 d-inline"),
                    state_badge(state),
                    *([_header_progress(row)] if state in RUNNING_STATES else []),
                ],
                className="d-flex align-items-center gap-2 flex-wrap mb-1",
            ),
            html.Div(fmt_objective(objective, constraints), className="text-muted mb-2"),
            stat_strip(header_stats(run, row)),
            html.Div(
                [
                    dbc.Button("← Runs", href="/", color="primary", outline=True, size="sm"),
                    dbc.Button(
                        "Delete",
                        id="run-delete",
                        color="danger",
                        outline=True,
                        size="sm",
                        disabled=(state == "running"),
                    ),
                    dbc.Button(
                        "Mark finished",
                        id="run-mark-finished",
                        color="warning",
                        outline=True,
                        size="sm",
                        # only a stale (hard-killed) run needs the manual nudge
                        style=None if state == "stale" else {"display": "none"},
                    ),
                    dbc.Switch(id="ro-switch", label="ignore outliers", value=False,
                               class_name="ms-2 mb-0"),
                    # copies the trial picked in any chart (the cross-filter
                    # selection), else the incumbent -- see `_copy_trial`
                    dbc.Button("copy incumbent…", id="design-open-selected", color="info",
                               outline=True, size="sm", class_name="ms-2",
                               title="copy the trial selected in any chart, "
                                     "else the incumbent"),
                    # writes the same design back into its Maestro testbench (asks first)
                    ba_board.button(enabled_design=bool(analysis.design(run))),
                ],
                className="d-flex gap-2 align-items-center mt-2",
            ),
        ],
        className="run-sticky-header",
    )

    tabs = dbc.Tabs(
        [dbc.Tab(label=t.capitalize(), tab_id=t) for t in visible],
        id="run-tabs",
        active_tab=initial_tab,
        class_name="mt-3",
    )

    return html.Div(
        [
            # callback-nav so `_do_delete` / `_mark_finished`'s `href="/"` still
            # navigates (a real page transition, intentionally). Nothing else
            # writes to this Location any more -- see `tab-url-sync` below for
            # why the tab picker doesn't either.
            dcc.Location(id="run-url", refresh="callback-nav"),
            dcc.Store(id="run-name", data=name),
            # cross-filter: a click on any trial-plotting figure writes its
            # trial_index here; the highlight callback marks that trial across
            # every `{"type": "run-fig"}` graph. State (not Input) of
            # `_render_tab`, so a tab switch / tick keeps the selection.
            dcc.Store(id="selected-trial"),
            dcc.Store(id="hover-sync"),  # clientside cross-figure hover echo
            # clientside-only landing pad for `pushTabToUrl` (assets/tab_url.js)
            # -- never read, just needs an Output to hang the callback off.
            dcc.Store(id="tab-url-sync"),
            # always in the layout so `_render_tab`'s Input resolves on the very
            # first page load; `_tick_gate` enables it only on the Progress tab
            # of a running run.
            dcc.Interval(id="run-tick", interval=3000, disabled=True),
            confirm_modal(_DEL, target=name),
            design_copy.design_modal(),
            ba_board.modal(),
            header,
            tabs,
            # dcc.Loading overlays a spinner without unmounting the content
            # (dash >= 2.17), so a slow first render of a tab -- or a fast
            # switch between tabs -- shows a spinner instead of the previous
            # tab or a blank pane. `delay_show` keeps it from flashing on the
            # common fast (memoised) render. Graph heights are pinned in
            # `components.graph`, so nothing mounts squished.
            dcc.Loading(
                html.Div(id="run-tab-content", className="mt-3"),
                delay_show=250, overlay_style={"visibility": "visible"},
            ),
        ]
    )


# ---------------------------------------------------------------- callbacks

# The active tab is seeded from `?tab=` in `layout()` (a query param) and
# mirrored back to the URL by a *clientside* callback (assets/tab_url.js,
# `history.replaceState`) so it stays bookmarkable / shareable. Deliberately
# not a Python callback writing `dcc.Location.search`: that makes Dash's Pages
# router treat it as a navigation and re-invoke `layout()`, tearing down and
# remounting the whole tab subtree on every switch -- so every click raced its
# own resulting remount (fine the first time, from-then-on the tab looked
# stuck once a click landed on a component mid-replacement). There is also
# deliberately NO url->tab callback: a two-way sync raced the tab-switch
# callback and left the content pane blank or one tab behind.
clientside_callback(
    ClientsideFunction(namespace="bopac", function_name="pushTabToUrl"),
    Output("tab-url-sync", "data"),
    Input("run-tabs", "active_tab"),
    prevent_initial_call=True,
)


@callback(
    Output("run-tab-content", "children"),
    Input("run-tabs", "active_tab"),
    Input("ro-switch", "value"),
    Input("run-tick", "n_intervals"),
    State("run-name", "data"),
    State("selected-trial", "data"),
)
def _render_tab(tab, ignore_outliers, _n, name, selected):
    """Rebuild the active tab's whole content. Fires on a tab switch, the
    outliers toggle, and the live tick -- but a tick that hasn't changed the
    run's on-disk signature since `_LAST_RENDER` is a no-op (`PreventUpdate`),
    so a running run's Progress tab doesn't reset scroll / flash a spinner
    every 3s for nothing. A build failure on a tick keeps the last good tab
    on screen instead of replacing it with an error."""
    rd = _results_dir()
    tab = tab or DEFAULT_TAB
    ro = bool(ignore_outliers)
    tick_only = ctx.triggered_id == "run-tick"
    # The Acqf tab's figures are animations -- they re-serialise fully on every
    # rebuild, and they are not live-critical. Never let the 3 s tick touch it
    # (a running run appending still rebuilds it on a tab (re)entry; acceptable).
    if tick_only and tab == "acqf":
        raise PreventUpdate
    try:
        sig = data._signature(data.run_dir(name, rd))
    except (OSError, ValueError):
        sig = ()
    fingerprint = (tab, ro, sig)
    if tick_only and _LAST_RENDER.get(name) == fingerprint:
        raise PreventUpdate  # nothing appended since the last render -- keep the graphs
    # `selected` is a State: a tab switch / tick re-applies the highlight so it
    # survives the rebuild; a fresh selection is handled by `_apply_highlight`.
    try:
        content = build_tab(tab, name, rd, ro, selected=selected)
    except Exception as exc:  # noqa: BLE001 -- a live run can be mid-append; retry next tick
        if tick_only:
            raise PreventUpdate from None  # keep the last good tab on screen
        return dbc.Alert(f"couldn't build the {tab} tab: {exc}", color="warning")
    _LAST_RENDER[name] = fingerprint  # only cache a *successful* render
    return content


@callback(
    Output("run-tick", "disabled"),
    Input("run-tabs", "active_tab"),
    Input("run-name", "data"),
    Input("run-tick", "n_intervals"),
)
def _tick_gate(tab, name, _n):
    """Poll only while the Progress tab of a *running* run is showing."""
    if (tab or DEFAULT_TAB) != "progress":
        return True
    try:
        return data.run_state(name, _results_dir()) != "running"
    except (OSError, ValueError):
        return True


@callback(
    Output(confirm_ids(_DEL)["modal"], "is_open"),
    Output(confirm_ids(_DEL)["msg"], "children"),
    Output("run-url", "href"),
    Input("run-delete", "n_clicks"),
    Input(confirm_ids(_DEL)["cancel"], "n_clicks"),
    Input(confirm_ids(_DEL)["confirm"], "n_clicks"),
    State("run-name", "data"),
    prevent_initial_call=True,
)
def _delete_modal(_open, _cancel, _confirm, name):
    """Open on the header button, close on Cancel, and on Delete either
    soft-delete + redirect home or -- if the run is still running -- keep the
    modal open with an inline error."""
    trig = ctx.triggered_id
    if trig == "run-delete":
        return True, "", dash.no_update
    if trig == confirm_ids(_DEL)["cancel"]:
        return False, "", dash.no_update
    try:
        data.trash_run(name, _results_dir())
    except data.RunBusyError:
        return True, "run is still running -- stop it first", dash.no_update
    except (OSError, ValueError) as exc:
        return True, f"delete failed: {exc}", dash.no_update
    return False, "", "/"


@callback(
    Output("run-url", "href", allow_duplicate=True),
    Input("run-mark-finished", "n_clicks"),
    State("run-name", "data"),
    prevent_initial_call=True,
)
def _mark_finished(_n, name):
    """Header "Mark finished" (shown only for a stale run): flip its
    `status.json` to `interrupted` and bounce home, where it now lists under
    Finished instead of Running."""
    if not _n:
        raise PreventUpdate
    try:
        data.mark_finished(name, _results_dir())
    except (data.RunBusyError, OSError, ValueError):
        return dash.no_update
    return "/"


# --------------------------------------------- controlled-figure callbacks
#
# These write `Output("<graph-id>", "figure")` directly -- they bypass
# `_render_tab` so a dropdown change / cross-filter click re-serialises only
# the affected graph, not the whole tab. The graph ids are all present in the
# tab layout `_render_tab` builds; `suppress_callback_exceptions` covers the
# tabs that aren't currently mounted.

def _safe_figure(fn_name, name, ro, **kw) -> go.Figure:
    try:
        return _themed_figure(name, _results_dir(), fn_name, ignore_outliers=bool(ro), **kw)
    except Exception as exc:  # noqa: BLE001 -- a callback Output can't be an Alert
        return go.Figure().update_layout(
            title=f"couldn't render {fn_name}",
            annotations=[{"text": str(exc), "showarrow": False, "xref": "paper",
                          "yref": "paper", "x": 0.5, "y": 0.5}],
        )


@callback(
    Output("an-tradeoff-fig", "figure"),
    Input("an-tradeoff-x", "value"),
    Input("an-tradeoff-y", "value"),
    Input("an-tradeoff-color", "value"),
    State("run-name", "data"),
    State("ro-switch", "value"),
    State("selected-trial", "data"),
    prevent_initial_call=True,
)
def _an_tradeoff(x, y, color, name, ro, selected):
    if not (x and y and name):
        raise PreventUpdate
    return _safe_figure(
        "tradeoffs", name, ro, x=x, y=y,
        color=None if color in (None, _NONE) else color,
        **_hl_kw("tradeoffs", selected),
    )


@callback(
    Output("do-mi-fig", "figure"),
    Input("do-mi-spec", "value"),
    Input("do-mi-source", "value"),
    Input("do-mi-scope", "value"),
    State("run-name", "data"),
    prevent_initial_call=True,
)
def _do_mi(spec, source, scope, name):
    if not (spec and source and name):
        raise PreventUpdate
    kw = {"spec": spec, "source": source}
    if source == "recomputed" and _MI_SCOPES.get(scope):
        kw["local_k"] = _MI_SCOPES[scope]
    return _safe_figure("dropout_mi", name, False, **kw)


@callback(
    Output(design_copy.MODAL, "is_open", allow_duplicate=True),
    Output(design_copy.CTX, "data", allow_duplicate=True),
    Input("design-open-selected", "n_clicks"),
    State("selected-trial", "data"),
    State("run-name", "data"),
    prevent_initial_call=True,
)
def _open_selected_design(n, selected, name):
    """The header's copy button: the trial picked in any chart (the
    cross-filter selection), else the incumbent."""
    if not n or not name:
        raise PreventUpdate
    return True, {"runs": [name], "trial": None if selected is None else int(selected)}


@callback(
    Output(ba_board.BUTTON, "children"),
    Input("selected-trial", "data"),
)
def _selected_ba_label(selected):
    if selected is None:
        return "back-annotate…"
    return f"back-annotate trial {int(selected)}…"


@callback(
    Output("design-open-selected", "children"),
    Input("selected-trial", "data"),
)
def _selected_design_label(selected):
    if selected is None:
        return "copy incumbent…"
    return f"copy trial {int(selected)}…"


@callback(
    Output("an-pareto-fig", "figure"),
    Input("an-pareto-x", "value"),
    Input("an-pareto-y", "value"),
    State("run-name", "data"),
    State("ro-switch", "value"),
    prevent_initial_call=True,
)
def _an_pareto(x, y, name, ro):
    if not (x and y and name):
        raise PreventUpdate
    return _safe_figure("pareto", name, ro, x=x, y=y)


@callback(
    Output("an-brushed", "data"),
    Output("an-brushed-count", "children"),
    Input("an-parcoords", "restyleData"),
    State("an-parcoords", "figure"),
    State("run-name", "data"),
    prevent_initial_call=True,
)
def _an_parcoords_brush(_restyle, figure, name):
    """A brush on any parcoords axis narrows the trials table to the matching
    feasible trials."""
    if not name:
        raise PreventUpdate
    try:
        run = data.get_run(name, _results_dir())
    except (OSError, ValueError, KeyError):
        raise PreventUpdate from None
    cols = _trials_table_cols(run)
    rows = _brushed_rows(run, figure, cols)
    active = _parcoords_constraints(figure)
    note = (f"{len(rows)} trial(s) match {len(active)} brush(es)"
            if active else f"{len(rows)} feasible trial(s) — brush an axis to narrow")
    return rows, note


def _acqf_snapshot(frame, snaps):
    try:
        return int(snaps[int(frame)])
    except (TypeError, ValueError, IndexError):
        return None


@callback(
    Output("acqf-slice-fig", "figure"),
    Input("acqf-param", "value"),
    Input("acqf-frame", "value"),
    State("acqf-snaps", "data"),
    State("run-name", "data"),
    State("ro-switch", "value"),
    prevent_initial_call=True,
)
def _acqf_slice_render(param, frame, snaps, name, ro):
    snap = _acqf_snapshot(frame, snaps)
    if not (param and name) or snap is None:
        raise PreventUpdate
    return _safe_figure("acqf_slice", name, ro, param=param, snapshot=snap)


def _pair_from_label(label: str | None) -> tuple[str, str] | None:
    """`"y vs x"` -> `(x, y)` for `analysis.acqf_contour(pair=...)`."""
    if not label or " vs " not in label:
        return None
    y, _, x = label.partition(" vs ")
    return (x.strip(), y.strip())


@callback(
    Output("acqf-contour-fig", "figure"),
    Input("acqf-frame", "value"),
    Input("acqf-contour-pair", "value"),
    State("acqf-snaps", "data"),
    State("run-name", "data"),
    State("ro-switch", "value"),
    prevent_initial_call=True,
)
def _acqf_contour_render(frame, pair_label, snaps, name, ro):
    snap = _acqf_snapshot(frame, snaps)
    pair = _pair_from_label(pair_label)
    if not name or snap is None or pair is None:
        raise PreventUpdate
    return _safe_figure("acqf_contour", name, ro, pair=pair, snapshot=snap)


@callback(
    Output("acqf-play-tick", "disabled"),
    Output("acqf-play", "children"),
    Input("acqf-play", "n_clicks"),
    State("acqf-play-tick", "disabled"),
    prevent_initial_call=True,
)
def _acqf_play_toggle(_n, paused):
    return (False, "⏸") if paused else (True, "▶")


@callback(
    Output("acqf-frame", "value"),
    Input("acqf-play-tick", "n_intervals"),
    State("acqf-frame", "value"),
    State("acqf-frame", "max"),
    prevent_initial_call=True,
)
def _acqf_advance(_n, frame, frame_max):
    return 0 if frame is None or frame_max is None or frame >= frame_max else frame + 1


# ------------------------------------------------------- cross-filter store

def _point_to_trial(point: dict, fn_name: str | None) -> int | None:
    """The `trial_index` a Plotly `clickData` point refers to: its `customdata`
    (scalar or 1-list) when the trace carries it, else its `x` for a
    trial-indexed figure. `None` when neither applies (e.g. a metric-space
    scatter with no `customdata`)."""
    ti = point.get("customdata")
    if isinstance(ti, list):
        ti = ti[0] if ti else None
    if ti is None and fn_name in TRIAL_INDEXED:
        ti = point.get("x")
    if ti is None:
        return None
    try:
        return round(float(ti))
    except (TypeError, ValueError):
        return None


@callback(
    Output("selected-trial", "data"),
    Input({"type": "run-fig", "name": ALL}, "clickData"),
    prevent_initial_call=True,
)
def _select_trial(_click_all):
    """A click on a `{"type": "run-fig"}` figure -> that trial_index into the
    store; `_apply_highlight` then marks it across the tab."""
    trig = ctx.triggered_id
    if not isinstance(trig, dict):
        raise PreventUpdate
    click = next((e["value"] for e in ctx.triggered
                  if e["prop_id"].endswith(".clickData") and e["value"]), None)
    if not click or not click.get("points"):
        raise PreventUpdate
    ti = _point_to_trial(click["points"][0], trig.get("name"))
    if ti is None:
        raise PreventUpdate
    return ti


def highlight_figures(name, results_dir, ro: bool, selected, fn_names) -> list:
    """Rebuild `fn_names` with the selected trial marked -- the body of
    `_apply_highlight`, split out so it's unit-testable without a Dash ctx.
    A figure that fails to build stays as `dash.no_update` (the rest still get
    the mark)."""
    kw = {} if selected is None else {"highlight": int(selected)}
    out = []
    for fn in fn_names:
        h = GRID_FIG_HEIGHT if fn in GRID_FIGS else None
        try:
            out.append(_themed_figure(name, results_dir, fn, ignore_outliers=ro, height=h, **kw))
        except Exception:  # noqa: BLE001 -- one bad figure must not freeze cross-filter
            out.append(dash.no_update)
    return out


@callback(
    Output({"type": "run-fig", "name": ALL}, "figure", allow_duplicate=True),
    Input("selected-trial", "data"),
    State("run-name", "data"),
    State("ro-switch", "value"),
    prevent_initial_call=True,
)
def _apply_highlight(selected, name, ro):
    if not name:
        raise PreventUpdate
    fn_names = [o["id"]["name"] for o in ctx.outputs_list]
    if not fn_names:
        raise PreventUpdate
    return highlight_figures(name, _results_dir(), bool(ro), selected, fn_names)


# Cross-figure hover sync (clientside, assets/hover_sync.js): hovering a trial
# on one trial-indexed graph echoes a spike + label onto every other one.
clientside_callback(
    ClientsideFunction(namespace="bopac", function_name="hoverSync"),
    Output("hover-sync", "data"),
    Input({"type": "run-fig", "name": ALL}, "hoverData"),
    State({"type": "run-fig", "name": ALL}, "id"),
    prevent_initial_call=True,
)


dash.register_page(__name__, path_template="/run/<name>", name="Run", layout=layout)

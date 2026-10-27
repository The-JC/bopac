"""Compare page: `/compare?runs=a,b,c` -- a side-by-side of two or more
finished runs (a summary table, a per-run best-values table, a per-run
sizing table, and the multi-run figures)."""

from __future__ import annotations

import dash
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import Input, Output, State, callback, dash_table, dcc, html
from dash.exceptions import PreventUpdate

from bopac import analysis
from bopac.board import data, design_copy, tex_export
from bopac.board.components import dark_table_styles, graph

#: analysis fns that take a `list[Run]` and overlay one series per run.
COMPARE_FIGS = [
    "convergence", "feasibility", "objective_distribution_compare", "sensitivity_compare",
]

#: multi-run dropout-node figures, shown when any compared run has a dropout
#: selection (`_dropout_section`), as `(fn, kwargs)`
DROPOUT_COMPARE_FIGS = [
    ("dropout_selection_compare", {}),
    ("dropout_diversity_compare", {}),
    ("dropout_lift_compare", {}),
    ("dropout_mi_compare", {}),
    ("dropout_mi_compare", {"local_k": 100}),
]

#: the sizing table's clickable "copy…" column
_COPY_COL = "_copy"

#: run_index columns shown in the compare summary table, in order.
_SUMMARY_COLS = [
    "name", "problem", "objective", "goal", "gen_strategy", "state",
    "trials_done", "feasible", "best_value", "wall_s", "finished_at",
]


def _results_dir():
    from bopac.board import app as _app

    return _app.results_dir()


def parse_runs(runs: str | None) -> list[str]:
    """`"a,b,c"` -> `["a", "b", "c"]`, blanks dropped, order + dupes preserved
    once."""
    seen: list[str] = []
    for part in (runs or "").split(","):
        p = part.strip()
        if p and p not in seen:
            seen.append(p)
    return seen


def valid_runs(names: list[str], results_dir) -> list[str]:
    """The subset of `names` that exist under `results/`."""
    return [n for n in names if _exists(n, results_dir)]


def _exists(name: str, results_dir) -> bool:
    try:
        return data.run_dir(name, results_dir).is_dir()
    except (ValueError, OSError):
        return False


def summary_records(names: list[str], results_dir) -> list[dict]:
    from bopac.board.components import format_index_value

    idx = data.get_index(results_dir)
    idx = idx[idx["name"].isin(names)]
    order = {n: i for i, n in enumerate(names)}
    idx = idx.sort_values("name", key=lambda s: s.map(order))
    return [
        {c: format_index_value(c, row.get(c)) for c in _SUMMARY_COLS}
        for _, row in idx.iterrows()
    ]


#: per-batch table columns (`batch_records`), in order
_BATCH_COLS = ["batch", "problem", "strategy", "dropout_arm", "runs", "bo_trials",
               "best (median [min..max])", "feasible", "abandoned"]


def batch_records(names: list[str], results_dir) -> list[dict]:
    """`analysis.batch_summary` as table rows, best batch first, or `[]`
    when there is nothing to aggregate (every run its own group)."""
    from bopac.board.components import _fmt_eng

    runs = [data.get_run(n, results_dir) for n in names]
    df = analysis.batch_summary(runs)
    if df.empty or int(df["runs"].max()) < 2 or len(df) < 2:
        return []
    return [
        {
            "batch": r.batch, "problem": r.problem, "strategy": r.strategy,
            "dropout_arm": r.dropout_arm, "runs": int(r.runs), "bo_trials": int(r.bo_trials),
            "best (median [min..max])":
                f"{_fmt_eng(r.best_median)} [{_fmt_eng(r.best_min)}..{_fmt_eng(r.best_max)}]",
            "feasible": f"{r.feasible_frac:.2f}", "abandoned": f"{r.abandoned_frac:.2f}",
        }
        for r in df.itertuples()
    ]


def _batch_section(names: list[str], results_dir) -> list:
    """Per-batch results (seeds aggregated), when the compared runs form at
    least two groups and one has several runs -- e.g. two `--repeat 3` arms
    picked with the Runs page's "select all for compare"."""
    recs = batch_records(names, results_dir)
    if not recs:
        return []
    return [
        html.H5("By batch (median over runs)", className="mt-4 mb-2"),
        html.Div("best feasible objective at the end of each run, from the measured trials; "
                 "feasible / abandoned = median fraction of BO trials after the survey",
                 className="text-muted small mb-2"),
        dash_table.DataTable(
            id="compare-batches",
            columns=[{"name": c, "id": c} for c in _BATCH_COLS],
            data=recs, sort_action="native", **dark_table_styles(),
        ),
        graph(lambda: data.compare_figure(names, results_dir, "convergence_by_batch"),
              id="compare-convergence-by-batch"),
        graph(lambda: data.compare_figure(names, results_dir, "model_uncertainty_compare"),
              id="compare-model-uncertainty"),
    ]


def _metric_best(run, metric: str):
    """The incumbent's value for `metric` -- the finished trial's measured
    reading, falling back to the GP mean (`best_table`'s "measured" rows win
    over "obj"/"metric" when both exist), then (MOO runs, which have no
    single incumbent) the best value `metric` reaches across the Pareto
    front. `None` when `metric` never appears anywhere for this run.
    `include_diagnostics=True` so a diagnostic-only metric (cmrr_db,
    sr_rise, settleRise, ...) resolves here too, not just the objective/
    constraints -- diagnostics never appear in `pareto_table` though, so
    they still come back `None` for a MOO run."""
    bt = run.best_table(include_diagnostics=True)
    kind_rank = {"measured": 0, "obj": 1, "metric": 1}
    if not bt.empty:
        rows = bt[bt["name"].eq(metric) & bt["kind"].isin(kind_rank)]
        if not rows.empty:
            best_row = min(rows.itertuples(), key=lambda r: kind_rank[r.kind])
            return best_row.value
    pt = run.pareto_table()
    if metric in pt.columns:
        col = pt[metric].dropna()
        if len(col):
            maximize = dict(analysis.objective_metrics(run.objective)).get(metric, True)
            return col.max() if maximize else col.min()
    return None


def compare_metrics(runs) -> list[str]:
    """Every objective/constraint/diagnostic metric that appears on *any* of
    `runs`, deduplicated, declared metrics first (objective + constraints,
    most likely comparable across runs since they're what each run was
    actually optimizing/gated on), then every scalar diagnostic
    (`extra_metric_names` -- cmrr_db, sr_rise, settleRise, ..., same set
    `run.py`'s own metric picker uses) any of the runs logged. Shared by
    the best-values table and the "metrics over trials" plots below, so
    both cover the same metric set."""
    metrics: list[str] = []
    for run in runs:
        for m in (*run.obj_metrics, *run.constraints, *run.extra_metric_names):
            if m not in metrics:
                metrics.append(m)
    return metrics


def best_values_records(names: list[str], results_dir) -> tuple[list[dict], list[str]]:
    """One row per run: its incumbent's value for every metric
    `compare_metrics` collects (blank where a run never measured that
    metric). Returns `(records, metric_columns)`."""
    from bopac.board.components import format_index_value

    runs = [data.get_run(n, results_dir) for n in names]
    metrics = compare_metrics(runs)
    records = [
        {
            "run": run.name,
            **{m: format_index_value(m, _metric_best(run, m)) for m in metrics},
        }
        for run in runs
    ]
    return records, metrics


_SIZING_KINDS = {"netlist", "param"}
_SIZING_KIND_RANK = {"netlist": 0, "param": 1}


def _param_best(run, param: str):
    """The incumbent's sizing for `param` -- the netlist value (finger-split
    geometry, as actually rendered into the netlist) when the problem has a
    sizer, else the raw BO search value. `None` for a MOO run (no single
    incumbent) or when `param` was never one of this run's searched
    parameters."""
    bt = run.best_table()
    if bt.empty:
        return None
    rows = bt[bt["name"].eq(param) & bt["kind"].isin(_SIZING_KINDS)]
    if rows.empty:
        return None
    best_row = min(rows.itertuples(), key=lambda r: _SIZING_KIND_RANK[r.kind])
    return best_row.value


def sizing_records(names: list[str], results_dir) -> tuple[list[dict], list[str]]:
    """One row per run: its incumbent's sizing for every parameter *any* of
    the compared runs searched (blank where a run never searched that
    parameter, or has no single incumbent -- a MOO run). Returns `(records,
    param_columns)`."""
    from bopac.board.components import format_index_value

    runs = [data.get_run(n, results_dir) for n in names]
    params: list[str] = []
    for run in runs:
        bt = run.best_table()
        for n in bt.loc[bt["kind"].isin(_SIZING_KINDS), "name"]:
            if n not in params:
                params.append(n)
    records = [
        {
            "run": run.name,
            **{p: format_index_value(p, _param_best(run, p)) for p in params},
        }
        for run in runs
    ]
    return records, params


def _themed_compare_figure(
    names: list[str], results_dir, fn_name: str, *, ignore_outliers: bool, **kw
) -> go.Figure:
    """`data.compare_figure(...)`, then -- on a fresh copy, since a mutated
    return would otherwise be handed straight back out -- piped through
    `analysis.clip_outliers` when the ignore-outliers switch is on. Mirrors
    `run.py`'s own `_themed_figure`."""
    fig = data.compare_figure(names, results_dir, fn_name, **kw)
    if ignore_outliers:
        fig = analysis.clip_outliers(go.Figure(fig))
    return fig


def _figs_section(
    names: list[str], results_dir, best_metrics: list[str], *, ignore_outliers: bool = False
) -> list:
    """The COMPARE_FIGS grid + one plot per constraint/diagnostic -- everything
    below the tables. Split out of `build_body` so the ignore-outliers switch
    can rebuild just this part (`_rerender_figs` below) without touching the
    tables."""
    figs = [
        dbc.Col(
            graph(
                (lambda fn=fn: _themed_compare_figure(
                    names, results_dir, fn, ignore_outliers=ignore_outliers,
                )),
                id=f"compare-{fn}",
            ),
            md=6,
        )
        for fn in COMPARE_FIGS
    ]
    # Every constraint/diagnostic against trial index, one plot each -- the
    # 4 COMPARE_FIGS above are all objective-shaped (convergence/
    # feasibility/distribution track *the* objective only), so this is the
    # only place a constraint (power, gain, gbw, ...) or a diagnostic
    # (cmrr_db, sr_rise, settleRise, ...) shows up as a trend over the
    # campaign rather than just one incumbent number in the table above.
    # The objective itself is skipped here -- it already has its own
    # dedicated figures above.
    first_obj = data.get_run(names[0], results_dir).obj_metric if names else None
    metric_figs = [
        graph(
            (lambda m=m: _themed_compare_figure(
                names, results_dir, "metric_over_trials_compare",
                ignore_outliers=ignore_outliers, metric=m,
            )),
            id=f"compare-metric-{m}",
        )
        for m in best_metrics
        if m != first_obj
    ]
    return [
        dbc.Row(figs, class_name="g-3 mt-1"),
        *_dropout_section(names, results_dir),
        *([html.H5("Metrics over trials", className="mt-4 mb-2"), *metric_figs]
          if metric_figs else []),
    ]


def _dropout_section(names: list[str], results_dir) -> list:
    """Dropout-node selection / MI figures, when at least one of the runs had
    a dropout selection (random or MI; a d = D control arm has none). MI is
    recomputed from each run's data, so random arms get it too."""
    runs = [data.get_run(n, results_dir) for n in names]
    arms = [analysis.dropout_arm(r) for r in runs]
    if not any(a not in (None, analysis.ARM_CONTROL) for a in arms):
        return []
    cols = [
        dbc.Col(
            graph(
                (lambda fn=fn, kw=kw: data.compare_figure(names, results_dir, fn, **kw)),
                id=f"compare-{fn}-{kw.get('local_k', 'all')}",
            ),
            md=6,
        )
        for fn, kw in DROPOUT_COMPARE_FIGS
    ]
    return [
        html.H5("Dropout selection", className="mt-4 mb-2"),
        html.Div("arm per run: " + ", ".join(
            f"{r.name} = {a or 'no dropout'}" for r, a in zip(runs, arms, strict=True)),
            className="text-muted small mb-2"),
        dbc.Row(cols, class_name="g-3"),
    ]


def build_body(names: list[str], results_dir) -> html.Div:
    table = dash_table.DataTable(
        id="compare-summary",
        columns=[{"name": c, "id": c} for c in _SUMMARY_COLS],
        data=summary_records(names, results_dir),
        sort_action="native",
        **dark_table_styles(),
    )
    best_records, best_metrics = best_values_records(names, results_dir)
    best_table = dash_table.DataTable(
        id="compare-best-values",
        columns=[{"name": "run", "id": "run"}, *[{"name": m, "id": m} for m in best_metrics]],
        data=best_records,
        sort_action="native",
        **dark_table_styles(),
    )
    sizing_recs, sizing_params = sizing_records(names, results_dir)
    # a "copy" cell per row: clicking it opens the copy-design popup for that
    # run (`_copy_from_sizing_table`)
    for rec in sizing_recs:
        rec[_COPY_COL] = "copy…"
    styles = dark_table_styles()
    styles["style_data_conditional"] = [
        *styles.get("style_data_conditional", []),
        {"if": {"column_id": _COPY_COL}, "color": "#1c9aad", "cursor": "pointer"},
    ]
    sizing_table = dash_table.DataTable(
        id="compare-sizing",
        columns=[{"name": "", "id": _COPY_COL}, {"name": "run", "id": "run"},
                 *[{"name": p, "id": p} for p in sizing_params]],
        data=sizing_recs,
        sort_action="native",
        **styles,
    )
    return html.Div([
        dcc.Store(id="compare-run-names", data=names),
        dcc.Store(id="compare-best-metrics", data=best_metrics),
        html.Div(
            [tex_export.open_button(),
             dbc.Switch(id="compare-ro-switch", label="ignore outliers", value=False,
                        class_name="mb-0")],
            className="d-flex justify-content-end align-items-center gap-3 mb-2",
        ),
        tex_export.modal(tex_export.figure_options(
            best_metrics, data.get_run(names[0], results_dir).obj_metric)),
        table,
        *_batch_section(names, results_dir),
        html.H5("Best values", className="mt-4 mb-2"),
        best_table,
        html.H5("Sizing (best point)", className="mt-4 mb-2"),
        sizing_table,
        html.Div(
            [html.Small("click a row's copy… to copy that run's design, or",
                        className="text-muted me-1"),
             design_copy.open_button(names, "copy all runs…")],
            className="mt-2 d-flex flex-wrap align-items-center gap-2",
        ),
        design_copy.design_modal(),
        # filled in by `_rerender_figs` -- fires on the initial `compare-
        # ro-switch` Input too (both it and this container are already part
        # of this same synchronous return, so that first fire can't hit a
        # not-yet-existing-component issue), so this is the only render.
        # spinner while the figures (re)build -- first load, and every
        # ignore-outliers toggle
        dcc.Loading(html.Div(id="compare-figs-container", style={"minHeight": "200px"}),
                    delay_show=250, overlay_style={"visibility": "visible", "opacity": 0.35}),
    ])


def layout(runs: str | None = None, **_kwargs) -> html.Div:
    results_dir = _results_dir()
    names = valid_runs(parse_runs(runs), results_dir)

    head = html.Div(
        [
            html.H3("Compare runs", className="d-inline me-3"),
            dcc.Link("Back to runs", href="/", className="small"),
        ],
        className="run-sticky-header mb-3",
    )
    if len(names) < 2:
        return html.Div([
            head,
            dbc.Alert(
                "Pick two or more finished runs on the Runs page (tick the rows, "
                "then “Compare selected”).",
                color="info",
            ),
        ])
    return html.Div([head, html.Div(", ".join(names), className="text-muted small mb-2"),
                     build_body(names, results_dir)])


@callback(
    Output("compare-figs-container", "children"),
    Input("compare-ro-switch", "value"),
    State("compare-run-names", "data"),
    State("compare-best-metrics", "data"),
)
def _rerender_figs(ignore_outliers, names, best_metrics):
    if not names:
        return []
    return _figs_section(
        names, _results_dir(), best_metrics or [], ignore_outliers=bool(ignore_outliers),
    )


@callback(
    Output(design_copy.MODAL, "is_open", allow_duplicate=True),
    Output(design_copy.CTX, "data", allow_duplicate=True),
    Output("compare-sizing", "active_cell"),
    Input("compare-sizing", "active_cell"),
    State("compare-sizing", "derived_viewport_data"),
    prevent_initial_call=True,
)
def _copy_from_sizing_table(cell, rows):
    """A click on a row's "copy…" cell opens the popup for that run's
    incumbent (the cell is then deselected so the next click fires again).
    `derived_viewport_data`, not `data`: the row index follows the sorting."""
    if not cell or cell.get("column_id") != _COPY_COL or not rows:
        raise PreventUpdate
    run = rows[cell["row"]]["run"]
    return True, {"runs": [run], "trial": None}, None


dash.register_page(__name__, path="/compare", name="Compare", layout=layout)

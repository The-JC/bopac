"""Post-campaign analysis UI (marimo).

    uv run marimo edit --headless notebooks/analyze.py    # develop / add plots
    uv run marimo run  --headless notebooks/analyze.py    # read-only app (tunnel the port)
    uv run marimo export html notebooks/analyze.py -o report.html

`--headless` = don't try to open a browser (this runs on a remote host).

Every plot is one `bopac.analysis` function -> add an analysis by adding a
cell that calls it. The heavy lifting is in `src/bopac/analysis.py`; this
file is just the reactive wiring (run picker, metric dropdowns).
"""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import math

    import marimo as mo
    import pandas as pd

    from bopac import analysis as A

    def show(fig, *, clip=False):
        """`mo.ui.plotly`, first clipping every metric axis to Tukey whiskers
        when `clip` is set (the "ignore outliers" switch)."""
        return mo.ui.plotly(A.clip_outliers(fig) if clip else fig)

    return A, math, mo, pd, show


@app.cell
def _(A, mo):
    run_dirs = A.discover_runs()

    def _has_manifest(p):
        return (p / "manifest.json").is_file()

    _default = next((p.name for p in run_dirs if _has_manifest(p)),
                    run_dirs[0].name if run_dirs else None)
    picker = mo.ui.multiselect(
        options=[p.name for p in run_dirs],
        value=[_default] if _default else [],
        label="runs",
    )
    header = mo.md("# bopac — run analysis") if run_dirs else mo.md(
        "**No runs found under `results/`.** Run a campaign first."
    )
    mo.vstack([header, picker])
    return picker, run_dirs


@app.cell
def _(A, mo, picker):
    # Load once with no objective to learn the metric columns / any manifest.
    _r0 = A.load_run(f"results/{picker.value[0]}") if picker.value else None
    mo.stop(_r0 is None, mo.md("_pick at least one run above._"))

    metric_cols = _r0.metric_names
    _man_obj = _r0.manifest.get("objective_metric") or _r0.obj_metric or ""
    _guess = _man_obj if _man_obj in metric_cols else (
        "gain" if "gain" in metric_cols else (metric_cols[0] if metric_cols else None)
    )
    obj = mo.ui.dropdown(metric_cols, value=_guess, label="objective")
    direction = mo.ui.radio(["maximize", "minimize"], value="maximize", inline=True)
    cons = mo.ui.text(
        label="constraints",
        value=", ".join(_r0.manifest.get("outcome_constraints", [])),
        placeholder="power <= 1e-3, gain >= 40",
        full_width=True,
    )
    _note = "" if _r0.manifest else "  _(no manifest.json — set these by hand)_"
    mo.vstack([mo.md("**objective / constraints**" + _note),
               mo.hstack([obj, direction], justify="start"), cons])
    return cons, direction, obj


@app.cell
def _(A, cons, direction, obj, picker):
    _obj = obj.value if direction.value == "maximize" else f"-1 * {obj.value}"
    _cons = [c.strip() for c in cons.value.split(",") if c.strip()] or None
    runs, load_errors = [], []
    for _name in picker.value:
        try:
            runs.append(A.load_run(f"results/{_name}", objective=_obj, outcome_constraints=_cons))
        except Exception as _e:  # noqa: BLE001
            load_errors.append(f"**{_name}** — {_e}")
    run = runs[0] if runs else None
    return load_errors, run, runs


@app.cell
def _(clip, diag, math, mo, runs):
    # persistent sidebar -- run name, objective + constraints, the outlier
    # and diagnostics switches. Stays visible while scrolling (a plain sticky
    # div only sticks within its own cell in marimo).
    mo.stop(not runs)

    def _eng(x: float) -> str:
        if x == 0 or not math.isfinite(x):
            return f"{x:g}"
        e = max(-15, min(12, 3 * (math.floor(math.log10(abs(x))) // 3)))
        return f"{x / 10 ** e:g}{ {-15:'f', -12:'p', -9:'n', -6:'µ', -3:'m', 0:'', 3:'k', 6:'M', 9:'G', 12:'T'}[e] }"  # noqa: E501

    def _card(_r):
        _obj = f"**{'max' if _r.maximize else 'min'}** `{_r.obj_metric}`"
        _cons = "".join(
            f"\n- `{_c.metric} {'≤' if _c.op == '<=' else '≥'} {_eng(_c.bound)}`"
            for _cs in _r.constraints.values()
            for _c in _cs  # a metric can carry two (a two-sided band)
        )
        _bm = {_k: (_v[0] if isinstance(_v, list) else _v)
               for _k, _v in (_r.best or {}).get("metrics", {}).items()}
        _best = f"\n\nbest `{_r.obj_metric}` = **{_eng(_bm[_r.obj_metric])}**" \
            if _r.obj_metric in _bm else ""
        _feas = int(_r.feasible_mask().sum())
        return mo.md(
            f"**{_r.name}**\n\n{_obj}{'  ·  s.t.' if _cons else ''}{_cons}"
            f"\n\n{len(_r.trials)} trials · {_feas} feasible{_best}"
        )

    mo.sidebar(mo.vstack([mo.md("### run"), *(_card(_r) for _r in runs),
                          mo.md("---"), clip, diag]))


@app.cell
def _(load_errors, mo, pd, runs):
    mo.stop(not runs and not load_errors, mo.md("_pick at least one run above._"))
    _parts = []
    if load_errors:
        _parts.append(mo.callout(mo.md("### couldn't load\n\n" + "\n\n".join(load_errors)),
                                 kind="danger"))
    if runs:
        _drop = ["best_parameters", "best_metrics"]  # shown as the best-point table below
        _sm = pd.DataFrame(r.summary() for r in runs).drop(columns=_drop, errors="ignore")
        _parts.append(mo.ui.table(_sm, selection=None, label="summary"))
        for r in runs:
            _bt = r.best_table()
            if len(_bt):
                _parts.append(mo.md(f"**best point — {r.name}**"))
                _parts.append(mo.ui.table(_bt, selection=None))
    mo.vstack(_parts)


@app.cell
def _(mo):
    # both live in the sidebar. clip -> pipe every graph through
    # A.clip_outliers; diag -> render the "Device diagnostics" section below.
    clip = mo.ui.switch(label="ignore outliers")
    diag = mo.ui.switch(label="device diagnostics")
    return clip, diag


@app.cell
def _(mo):
    mo.md("## Convergence & feasibility")


@app.cell
def _(A, clip, mo, runs, show):
    mo.stop(not runs)
    show(A.convergence(runs), clip=clip.value)


@app.cell
def _(A, clip, mo, run, show):
    mo.stop(run is None)
    mo.vstack([show(A.objective_over_time(run), clip=clip.value),
               show(A.feasibility(run), clip=clip.value),
               show(A.objective_distribution(run), clip=clip.value),
               show(A.generation_comparison(run), clip=clip.value)])


@app.cell
def _(mo):
    mo.md("## Trade-offs")


@app.cell
def _(mo, run):
    mo.stop(run is None)
    _metrics = [c for c in run.trials.columns if run.trials[c].dtype.kind == "f"]
    _xval = run.obj_metric if run.obj_metric in _metrics else _metrics[0]
    x = mo.ui.dropdown(_metrics, value=_xval, label="x")
    y = mo.ui.dropdown(_metrics, value=_metrics[-1], label="y")
    color = mo.ui.dropdown(["(none)", *_metrics], value="(none)", label="colour")
    mo.hstack([x, y, color], justify="start")
    return color, x, y


@app.cell
def _(A, clip, color, mo, run, show, x, y):
    mo.stop(run is None)
    mo.vstack([
        show(A.tradeoffs(run, x.value, y.value,
                         None if color.value == "(none)" else color.value), clip=clip.value),
        show(A.pareto(run, x.value, y.value), clip=clip.value),
    ])


@app.cell
def _(A, clip, mo, run, show):
    mo.stop(run is None)
    mo.vstack([show(A.constraint_traces(run), clip=clip.value),
               show(A.constraint_activity(run), clip=clip.value)])


@app.cell
def _(mo):
    mo.md("## Parameter space")


@app.cell
def _(A, clip, mo, run, show):
    mo.stop(run is None)
    mo.vstack([show(A.sensitivity(run), clip=clip.value),
               show(A.parameter_effects(run), clip=clip.value),
               show(A.parameter_traces(run), clip=clip.value),
               show(A.incumbent_path(run), clip=clip.value)])


@app.cell
def _(A, mo, run):
    mo.stop(run is None)
    # go.Parcoords: drag along an axis to brush (the rest fade), drag a label
    # to reorder. mo.ui.plotly exposes the brush in .value.
    pc = mo.ui.plotly(A.parallel_coordinates(run))
    pc
    return (pc,)


@app.cell
def _(mo, pc, run):
    mo.stop(run is None)
    _v = pc.value
    _groups = _v if isinstance(_v, list) else [_v] if isinstance(_v, dict) else []
    _flat = sorted({i for g in _groups if isinstance(g, dict)
                    for i in (g.get("indices") or [])})
    mo.stop(not _flat, mo.md("_drag along an axis above to brush a subset of trials._"))
    mo.ui.table(run.trials.iloc[_flat], selection=None,
                label=f"{len(_flat)} brushed trial(s)")


@app.cell
def _(mo):
    mo.md(
        "## Acquisition function\n\n"
        "Animated over the recorded GP-surface snapshots (`<run>/acqf/`): per "
        "the chosen parameter, the GP posterior (mean +- 2 sigma) for every "
        "metric plus the constrained-EI proxy, on a 1-D grid through the "
        "incumbent; and the 2-D contour of the objective posterior over the "
        "`viz.contour` pair. Slider / ▶ steps through the campaign. Empty if "
        "the run had `viz` disabled."
    )


@app.cell
def _(mo, run):
    mo.stop(run is None)
    _df = run.acqf_slices()
    mo.stop(_df.empty, mo.md("_no `acqf/` snapshots for this run._"))
    _params = sorted(_df["param"].unique())
    acqf_param = mo.ui.dropdown(_params, value=_params[0], label="slice param")
    acqf_param
    return (acqf_param,)


@app.cell
def _(A, acqf_param, mo, run):
    mo.stop(run is None or acqf_param.value is None)
    # a bare go.Figure -- marimo renders it with plotly's native slider / play
    # controls; mo.ui.plotly is the *selection* widget and swallows them.
    A.acqf_slice(run, acqf_param.value)  # snapshot=None -> animated


@app.cell
def _(A, mo, run):
    mo.stop(run is None)
    mo.stop(run.acqf_contour_frames().empty,
            mo.md("_no `acqf/` contour snapshots for this run._"))
    A.acqf_contour(run)


@app.cell
def _(mo):
    mo.md(
        "## Device diagnostics\n\n"
        "The incumbent trial's per-device operating point (region, saturation "
        "margin, gm/ID) plus `n_saturated` / `min_sat_margin` / `gain_margin`, "
        "and the same quantities plotted over every trial. Ax never sees these; "
        "they come from the run's `diagnostics.parquet`. Toggle **device "
        "diagnostics** in the sidebar."
    )


@app.cell
def _(A, clip, diag, mo, runs, show):
    mo.stop(not runs)
    mo.stop(not diag.value, mo.md("_enable **device diagnostics** in the sidebar._"))
    _parts = []
    for _r in runs:
        if not _r.has_diagnostics:
            _parts.append(mo.md(
                f"**{_r.name}** — _this run predates diagnostics logging — "
                "rerun to get them._"
            ))
            continue
        _ti = _r.best_trial_index
        if _ti is None:
            _parts.append(mo.md(f"**{_r.name}** — no feasible incumbent."))
        else:
            _g = _r.incumbent_diagnostics()
            _glob = "  ·  ".join(
                f"`{_k}` = {_g[_k]:g}"
                for _k in ("n_saturated", "min_sat_margin", "gain_margin") if _k in _g
            )
            _parts.append(mo.md(f"**{_r.name}** — incumbent = trial {_ti}"
                                + (f"\n\n{_glob}" if _glob else "")))
            _dd = _r.device_diagnostics()
            _parts.append(mo.ui.table(_dd, selection=None) if len(_dd)
                          else mo.md("_no per-device diagnostics logged._"))
        _parts.append(show(A.diagnostics_over_trials(_r), clip=clip.value))
    mo.vstack(_parts)


@app.cell
def _(mo):
    mo.md("## Timing & trials")


@app.cell
def _(A, clip, mo, run, show):
    mo.stop(run is None)
    show(A.timing(run), clip=clip.value)


@app.cell
def _(mo, run):
    mo.stop(run is None)
    mo.ui.table(run.trials, label=f"trials — {run.name}")


if __name__ == "__main__":
    app.run()

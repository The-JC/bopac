"""Compare strategies across seeds (marimo): which arm found the better design?

    uv run marimo edit --headless notebooks/strategies.py    # develop
    uv run marimo run  --headless notebooks/strategies.py    # read-only app (tunnel the port)

Point it at a results directory whose runs share a `batch_id` per arm -- what
`bopac-run --repeat N`, the board's experiments and `scripts/synthetic_study.py` write -- for
example the output of docs/examples/compare-strategies.md (`results_synthetic/compare`). It
reads the same quantities as the board's *By batch* view (`bopac.analysis.batch_summary`,
`convergence_by_batch`, `feasibility`).

Not part of the CI smoke test (`.github/workflows/ci.yml` exports only analyze.py and
gmid.py): it needs finished runs to show anything.
"""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd

    from bopac import analysis as A

    return A, mo, pd


@app.cell
def _(mo):
    results_dir = mo.ui.text(
        value="results_synthetic/compare", label="results directory", full_width=True)
    mo.vstack([
        mo.md("# bopac — strategy comparison across seeds"),
        mo.md("One line per **batch** (the runs that share a `batch_id`): median over its seeds, "
              "min-max band. Compare arms that used the *same* seeds."),
        results_dir,
    ])
    return (results_dir,)


@app.cell
def _(A, mo, results_dir):
    run_dirs = [p for p in A.discover_runs(results_dir.value) if (p / "manifest.json").is_file()]
    mo.stop(not run_dirs, mo.md(f"**No finished runs under `{results_dir.value}`.** "
                                "Run a study first (docs/examples/compare-strategies.md)."))
    runs = [A.load_run(p) for p in run_dirs]
    batches = sorted({r.batch_id or r.name for r in runs})
    picker = mo.ui.multiselect(options=batches, value=batches, label="batches")
    picker
    return picker, runs


@app.cell
def _(A, mo, picker, runs):
    chosen = [r for r in runs if (r.batch_id or r.name) in picker.value]
    mo.stop(not chosen, mo.md("_pick at least one batch above._"))
    summary = A.batch_summary(chosen)
    mo.vstack([
        mo.md("## By batch"),
        mo.md("`best_*` = best feasible objective at the end of each run (measured trials), "
              "`feasible_frac` = median share of the BO trials that were feasible."),
        mo.ui.table(summary, selection=None),
    ])
    return chosen, summary


@app.cell
def _(A, chosen, mo):
    mo.vstack([
        mo.md("## Convergence and feasibility"),
        mo.ui.plotly(A.convergence_by_batch(chosen)),
        mo.ui.plotly(A.feasibility(chosen)),
    ])
    return


@app.cell
def _(chosen, mo, pd):
    _rows = []
    for _r in chosen:
        _bo = _r.trials[_r.trials["trial_index"] >= _r.survey_n]
        _rows.append({
            "batch": _r.batch_id or _r.name,
            "run": _r.name,
            "seed": _r.manifest.get("seed"),
            "final best": _r.running_best().iloc[-1],
            "feasible BO trials": int(_r.feasible_mask().loc[_bo.index].sum()),
            "BO trials": len(_bo),
        })
    per_run = pd.DataFrame(_rows).sort_values(["batch", "seed"])
    mo.vstack([
        mo.md("## Every run\n\nThe spread between seeds is what a difference between two arms "
              "has to beat; with 2-3 seeds per arm only a large gap is worth believing."),
        mo.ui.table(per_run, selection=None),
    ])
    return


if __name__ == "__main__":
    app.run()

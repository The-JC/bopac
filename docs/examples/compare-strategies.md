# Compare two strategies

Plain BO against random dropout on the closed-form Miller stand-in (`miller_analytic`), two seeds each. The point of this
page is the *method*: same problem, same seeds, a few seeds per arm, one table and one figure. It runs in about three
minutes on two cores and needs no simulator. Everything below is the output of exactly these commands (repository root).

## Run the study

`scripts/synthetic_study.py` runs a grid of (problem, arm, seed) campaigns in parallel worker processes, writes one run
directory per campaign and tags every run with `batch_id = <prefix>-<problem>-<arm>`, which is what the board groups on:

```
$ python scripts/synthetic_study.py --problems miller_analytic --arms plain,random --seeds 0-1 \
      --trials 20 --survey 24 --workers 2 --threads-per-worker 2 --out results_synthetic/compare
4 job(s) to run, 0 already finished (skipped), 2 worker(s)
  done    miller_analytic/plain/seed0  (65s)  -> results_synthetic/compare/miller_analytic_settleTime_20261015-081103
  done    miller_analytic/plain/seed1  (61s)  -> results_synthetic/compare/miller_analytic_settleTime_20261015-081103-2
  done    miller_analytic/random/seed0  (152s)  -> results_synthetic/compare/miller_analytic_settleTime_20261015-081210
  done    miller_analytic/random/seed1  (138s)  -> results_synthetic/compare/miller_analytic_settleTime_20261015-081215

4/4 campaign(s) finished without error.
```

The arms are the `bo:` blocks in `ARMS`
of the script: `plain` is `{acqf: logei}`, `random` is `{strategy: dropout, dropout: {fill: best, select: random}}`.
`--seeds 0-1` gives both arms the same Sobol surveys (a *paired* comparison), `--survey 24` is `2d` for 12 parameters, the script is
**resumable** (a finished (problem, arm, seed, trials, survey) is skipped when you run it again, so you can add seeds later), and
`--threads-per-worker 2` keeps the campaigns from taking over a shared machine. The same comparison on a real circuit is
`bopac-run --config ... --repeat 5 --seed 0` once per arm, or the Launch page's *Experiments*.

## Read it: a table

```python
import pandas as pd
from bopac import analysis

pd.set_option("display.width", 200)
runs = [analysis.load_run(p) for p in sorted(analysis.discover_runs("results_synthetic/compare"))]
summary = analysis.batch_summary(runs)           # the board's "By batch" table
print(summary[["batch", "strategy", "runs", "bo_trials", "best_median", "best_min", "best_max",
               "feasible_frac"]].to_string(index=False))
for r in runs:
    print(r.name, r.batch_id, r.manifest["seed"], f"{r.running_best().iloc[-1]:.3g}",
          int(r.feasible_mask().sum()))
```

```
                     batch                              strategy  runs  bo_trials  best_median     best_min     best_max  feasible_frac
 syn-miller_analytic-plain                       Sobol+MBM:logei     2         20 1.075922e-07 8.487983e-08 1.303046e-07          0.375
syn-miller_analytic-random Sobol+Dropout:logei:dauto:best:random     2         20 1.174977e-07 1.019811e-07 1.330143e-07          0.350
miller_analytic_settleTime_20261015-081103 syn-miller_analytic-plain 0 8.49e-08 13
miller_analytic_settleTime_20261015-081103-2 syn-miller_analytic-plain 1 1.3e-07 3
miller_analytic_settleTime_20261015-081210 syn-miller_analytic-random 0 1.33e-07 9
miller_analytic_settleTime_20261015-081215 syn-miller_analytic-random 1 1.02e-07 6
```

How to read it: the best feasible settling time at the end of the run (`best_*`, in seconds, measured trials) is **108 ns
[85, 130]** for plain BO and **117 ns [102, 133]** for random dropout: the ranges overlap and the gap between the arms
(10 ns) is smaller than the spread between the two seeds of one arm (45 ns for plain BO). With 20 BO trials and two
seeds the honest result is *no difference*. `feasible_frac` is the median share of the BO trials that were feasible. The
one-line strategy name tells what ran (`dauto` = the default `d`, here 4 of 12).
Nothing here says that dropout is bad or good: the 300-trial comparisons in [Which strategy when](../strategies.md) are what to read for
that, and a run of 5-10 seeds with 60-100 trials is the smallest comparison worth drawing a conclusion from.

## Read it: a figure

The board draws the same aggregate. Start it on the study directory and open the compare link (`runs=` the four run names):

```
$ bopac-board --results results_synthetic/compare --port 6007
```

`http://127.0.0.1:6007/compare?runs=miller_analytic_settleTime_20261015-081103,miller_analytic_settleTime_20261015-081103-2,miller_analytic_settleTime_20261015-081210,miller_analytic_settleTime_20261015-081215`

The page has the summary table, *By batch* (median line and min-max band per arm, `analysis.convergence_by_batch`), the best values,
the sizing of each incumbent, feasibility and one *metric over trials* plot per constraint. Checked here without a browser: the compare
page's layout and every figure function build from these four runs without error. To draw the aggregate yourself, or in a
notebook, call `analysis.convergence_by_batch(runs)` (a Plotly figure) or open `notebooks/strategies.py`:

```
$ marimo run --headless notebooks/strategies.py
```

with the directory field set to `results_synthetic/compare` (exported to HTML here with `marimo export html`; the notebook is not part of the CI
smoke test). [Export a LaTeX figure](latex-figure.md) turns the same figure into pgfplots code for a thesis.

## Where to go from here

- More seeds: `--seeds 0-4` runs only the missing ones.
- More arms: `--arms plain,plain_old,random,turbo` (the kernel and trust-region arms of the [strategy page](../strategies.md)).
- Another problem: `--problems hartmann6_d12` or `ackley4_d25` ([problem catalog](../problems.md)).
- A figure set like the ones on the strategy page: `scripts/make_strategy_figures.py`.

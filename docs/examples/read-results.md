# Read the results of a run

The run of [A first campaign](first-campaign.md) left a directory; this page reads it with pandas and with the same
loader the board uses (`bopac.analysis`). Run from the repository root; replace the directory name by yours. Every
output below was produced by exactly this script.

```python
import json
from pathlib import Path

import pandas as pd
import yaml

from bopac import analysis

run_dir = Path("results_synthetic/miller_analytic_settleTime_20261015-003149")
print(sorted(p.name for p in run_dir.iterdir()))

manifest = json.loads((run_dir / "manifest.json").read_text())
for key in ("problem", "objective", "outcome_constraints", "survey_n", "seed", "trials",
            "generation_strategy", "counts"):
    print(f"{key:20} {manifest[key]}")

# every trial as it finished (also for a run that is still going): parameters, all metrics, timings
journal = pd.read_json(run_dir / "trials.jsonl", lines=True)
print(journal["generation_node"].value_counts().to_dict())
print(journal.loc[journal.trial_index >= 24, ["trial_index", "settleTime", "bo_s", "sim_s"]].head(3).to_string())

run = analysis.load_run(run_dir)                          # what the board and the notebooks use
feasible = run.feasible_mask()
print("objective", run.obj_metric, "| maximize", run.maximize, "| survey", run.survey_n)
print("feasible:", int(feasible.sum()), "of", len(run.trials),
      "| in the survey:", int(feasible[: run.survey_n].sum()))
best = run.running_best()                                 # best feasible value so far, per trial
print(best.iloc[[23, 24, 38, -1]].map("{:.3g}".format).to_string())

incumbent = yaml.safe_load((run_dir / "best.yaml").read_text())
print("best.yaml measured  settleTime:", f"{incumbent['measured']['settleTime']:.3g}")
print("best.yaml predicted settleTime:", [f"{v:.3g}" for v in incumbent["metrics"]["settleTime"]])

index = analysis.run_index("results_synthetic")           # one row per run directory (the board's table)
print(index[["name", "state", "trials_done", "feasible", "best_value"]].to_string())
```

```
['best.yaml', 'diagnostics.parquet', 'heartbeat', 'manifest.json', 'status.json', 'trials.jsonl', 'trials.parquet']
problem              miller_analytic
objective            -1 * settleTime
outcome_constraints  ['power <= 10e-6', 'gain >= 30', 'gbw >= 10e6']
survey_n             24
seed                 0
trials               20
generation_strategy  Sobol+MBM:logei
counts               {'completed': 20, 'abandoned': 0}
{'survey': 24, 'MBM': 20}
    trial_index    settleTime      bo_s     sim_s
24           24  1.002872e-07  2.333586  0.007663
25           25  2.094484e-07  1.671684  0.010040
26           26  7.613627e-07  0.845927  0.014830
objective settleTime | maximize False | survey 24
feasible: 10 of 44 | in the survey: 0
23         nan
24       1e-07
38       1e-07
43    9.88e-08
best.yaml measured  settleTime: 1.49e-07
best.yaml predicted settleTime: ['2.41e-06', '1.47e-11']
                                         name     state  trials_done  feasible best_value
0  miller_analytic_settleTime_20261015-003149  finished           20      True  1.491426e-07
```

## What each file is

| file | read it with | contains |
|---|---|---|
| `manifest.json` | `json` | what was run: problem, objective, constraints, parameters, survey size, seed, strategy name, counts, timing |
| `status.json` | `json` | lifecycle and timing; it exists from the first second of a run (the board's live view) |
| `trials.jsonl` | `pd.read_json(..., lines=True)` | one row per trial **as it finished**: parameters, every metric, `generation_node`, timings (`sim_s`, `bo_s`, `ask_s`, `tell_s`), `conv_*` columns |
| `trials.parquet` | `pd.read_parquet` | Ax's trial table: only the metrics the model saw (objective and constraints) |
| `diagnostics.parquet` | `pd.read_parquet` | every metric `evaluate()` returned, one row per completed trial (for a circuit also the per-device operating point) |
| `best.yaml` | `yaml.safe_load` | the incumbent: `parameters`, `netlist_parameters` (finger-split), `metrics` (the model's mean and sem) and `measured` |
| `heartbeat` | - | an empty file touched every 30 s |

([What a run writes](../board.md#what-a-run-writes) has the full list.)

## Three things the output shows

- **The survey found nothing feasible** (`in the survey: 0`), the first BO trial did. `survey: 24`, `feasible: 10 of 44`.
  A feasible fraction of 10 / 44 over the whole run is the figure to compare across strategies
  ([Compare two strategies](compare-strategies.md)).
- **`best.yaml` is not the best measured trial.** The running best feasible settling time (`Run.running_best()`) ends at 9.88e-8 s
  (trial 39); Ax's incumbent in `best.yaml` measured 1.49e-7 s, because Ax picks by the *model's* prediction (2.41e-6 s with a
  large error bar). The board's tables and convergence plots use the measured values; hand `measured` and
  `netlist_parameters` of `best.yaml` to a schematic, or take the parameters of the best trial from `trials.jsonl`.
- **The numbers are in SI units.** `settleTime` in seconds, `power` in watts, `gbw` in hertz. The board shows them with SI prefixes.

## The same in the board

```
$ bopac-board --results results_synthetic --port 6007
```

opens `http://127.0.0.1:6007/` (loopback only; from another machine `ssh -L 6007:localhost:6007 host`). The run's page has
the *Overview*, *Progress* (convergence, feasibility, model uncertainty), *Analysis* and *Acqf* tabs ([board](../board.md)). Port 6007
for `results_synthetic/` and 6006 for `results/` is only this project's habit.

# Examples

Five walk-throughs, all on **synthetic problems**: no Spectre, Virtuoso or OCEAN, no PDK, a few minutes each. Every
command and every script on these pages was run, and the output shown is what it printed (paths shortened, a few long
lines cut and marked `...`). Run them from the repository root, in this order or on their own:

| | what you do | takes |
|---|---|---|
| [A first campaign](first-campaign.md) | write a YAML, run `bopac-run`, understand its output, evaluate one point with `--eval` | 1 min |
| [Read the results](read-results.md) | read `manifest.json`, `trials.jsonl`, `trials.parquet` and `best.yaml` with pandas and `bopac.analysis` | seconds |
| [Compare two strategies](compare-strategies.md) | plain BO against random dropout over seeds with `scripts/synthetic_study.py`, one table, the board's compare view | 3 min |
| [Export a LaTeX figure](latex-figure.md) | `bopac-export-tex` on those runs, compiled with `pdflatex` | seconds |
| [Queue a synthetic job](queue-synthetic.md) | `bopac-queue` with a pool of one host: add, dry-run, run, read the log | 2 min |

Conventions used in the listings:

- `bopac-run`, `bopac-board`, `bopac-queue`, `bopac-export-tex` are the installed entry points. With
  [`uv`](https://docs.astral.sh/uv/) prefix them with `uv run` (or `uv run --no-sync` on a shared host, see
  [environment](../environment.md#python-environment-on-a-shared-home)); with an activated venv call them as written.
  `python` is the interpreter of that environment.
- Runs go to `results_synthetic/` (not committed, like `results/`), the simulation cache to `cache/`. The board on port 6007 is this
  project's habit for `results_synthetic/`; use any free port.
- A campaign without `threads:` lets BoTorch use every core of the machine. The examples set `threads: 2` or
  `--threads-per-worker 2`, which is also what to do on a shared host.
- BoTorch's acquisition optimiser is not seeded, so a plain-BO run does not repeat bit for bit: your numbers will differ from the ones
  shown, the pages tell you what to expect.

A notebook for the comparison, [`notebooks/strategies.py`](https://github.com/The-JC/bopac/blob/main/notebooks/strategies.py)
(marimo), reads any results directory with runs grouped by `batch_id`; it is not run by CI.
The figures on [Which strategy when](../strategies.md) are built by `scripts/make_strategy_figures.py` from larger studies of the same kind.

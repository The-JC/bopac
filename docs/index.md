# Project overview

BOPAC (Bayesian OPtimization for Analog Circuits) sizes analog transistor
circuits by running Bayesian optimization (via [Ax](https://ax.dev)/BoTorch)
against a real Spectre simulation — or a live Virtuoso/Maestro session — of
the circuit. Each BO trial proposes a set of design variables, renders or
sets them into a testbench, simulates it, extracts measured performance
metrics, and reports them back so the next trial can be proposed.

**New here?** The [examples](examples/index.md) run a complete campaign on a synthetic problem
in a few minutes, with no simulator: [first campaign](examples/first-campaign.md) →
[read the results](examples/read-results.md) → [compare two strategies](examples/compare-strategies.md).
[Which strategy when](strategies.md) says which optimiser to pick for a circuit, and the
[glossary](glossary.md) explains the terms (survey, incumbent, feasible, dropout, ...).

## Pipeline

```
Problem subclass  →  simulate (Spectre netlist | Virtuoso/Maestro)  →  metrics
       ↑                                                                  │
       └──────────────────── Ax generation strategy (BO) ◄────────────────┘
```

- **A `Problem` subclass** (`src/bopac/problems/`) declares the search
  space (parameter names, bounds, log/linear scaling), the objective and
  outcome constraints, and how to turn a proposed parameter set into
  something simulatable and a simulation result back into metrics. See
  [problems.md](problems.md) for the catalog of circuits already wired up.
  A circuit can also be defined without code: `problem: spec` builds one from a
  Maestro testbench (`bopac-new`, or the board's **New** tab).
- **Two simulation backends**: `SpectreProblem` renders a netlist template
  and calls Spectre directly (fast, disposable work directories, used by
  most problems); `VirtuosoProblem` drives a live ADE Maestro session
  through [virtuoso-bridge](https://github.com/Arcadia-1/virtuoso-bridge-lite)
  instead (used when the circuit only exists as a Virtuoso cellview).
  The synthetic problems need neither.
- **Ax** runs the actual optimization loop — a Sobol survey first, then a
  generation node chosen by `bo.strategy` (`src/bopac/optim/strategy.py`): Ax's
  BoTorch-modular node (`mbm`) with the configured acquisition function, the
  dropout node (`dropout`, `src/bopac/optim/dropout.py`) or a trust-region
  baseline (`turbo`). `src/bopac/optim/runner.py`
  drives the ask/tell loop and writes every trial's parameters + metrics to
  the run's journal as it goes.
- **A campaign config** (`configs/*.yaml`) picks the problem and tunes the
  run (trial budget, survey size, BO knobs, objective/constraint overrides).
  See [configs.md](configs.md) for the full field reference.

## Command-line tools

| Command | What it does | Page |
|---|---|---|
| `bopac-run` | run a campaign (`--config`), or evaluate one point (`--eval`) | [configs](configs.md#command-line-bopac-run) |
| `bopac-board` | the results board (Plotly/Dash) | [board](board.md) |
| `bopac-queue` | dispatch campaigns to a pool of hosts | [queue](queue.md) |
| `bopac-new` | import a Maestro testbench as a `spec` config | [problems](problems.md#spec-a-circuit-defined-in-yaml-no-subclass) |
| `bopac-export-tex` | turn a board figure into pgfplots LaTeX | [LaTeX figures](export-tex.md) |
| `bopac-maestro` | push a result's sizing into an open Maestro session | [README](https://github.com/The-JC/bopac/blob/main/README.md#push-the-best-sizing-into-virtuoso) |
| `bopac-gmid` | build a gm/ID lookup table | [gm/ID](gmid.md) |
| `bopac-build-ext` | build BoTorch's fused qLogEHVI kernel (multi-objective runs) | — |

## Repository layout

| Path | What's there |
|---|---|
| `src/bopac/problems/` | One module per circuit (`Problem` subclass), plus shared plumbing (`_ota_common.py`, `base.py`), the synthetic benchmarks (`synthetic.py`, `miller_analytic.py`) and netlist templates (`problems/netlists/*.scs`) |
| `src/bopac/optim/` | The BO loop itself: generation strategy, dropout and TuRBO nodes, campaign runner, run journal |
| `src/bopac/board/` | The Plotly/Dash results board (`bopac-board`) |
| `src/bopac/gmid/` | gm/ID device-characterization sweep + LUT (`bopac-gmid`) — see [gmid.md](gmid.md) |
| `src/bopac/measure.py` | Circuit-agnostic measurement primitives (AC/`stb`/`tran` response → gain, GBW, phase margin, slew rate, ...) shared across problems |
| `src/bopac/spectre.py`, `ocean.py` | Netlist rendering + direct Spectre invocation; OCEAN interpreters that evaluate Maestro measurement expressions |
| `src/bopac/virtuoso.py`, `maestro_push.py`, `backannotate.py` | Virtuoso/Maestro session plumbing, pushing a result's sizing back into a live cellview |
| `src/bopac/analysis.py` | Loads a finished/live run into the figures the board and `notebooks/analyze.py` both render |
| `src/bopac/campaign_queue.py`, `launch.py` | `bopac-queue`; detached campaign launches of the board |
| `src/bopac/export_tex.py`, `export_auto.py` | Plotly figure → pgfplots LaTeX (`bopac-export-tex`) |
| `src/bopac/new.py`, `draft.py` | `bopac-new` and the New tab: Maestro import, the editable `spec` draft and its serializer |
| `configs/` | One YAML per campaign (`problem:` selects the `Problem` subclass); `configs/gmid/` holds gm/ID characterization configs, `configs/synthetic/` the synthetic-study arms |
| `scripts/` | Study and figure scripts (`synthetic_study.py`, `make_doc_figures.py`, `make_strategy_figures.py`, ...) |
| `notebooks/` | `marimo` apps: `analyze.py` (plot-authoring scratchpad for the board's figures), `gmid.py` (gm/ID chart explorer + hand-sizing helper) and `strategies.py` (compare campaigns, not run in CI) |
| `results/` | One directory per campaign run (`status.json`, `trials.jsonl`, `best.yaml`, ...) — what the board reads (not committed) |
| `lut/` | Built gm/ID lookup tables (`.h5`), not committed — device data, not code |
| `docs/` | This directory: human-facing guides |

## Where to go next

- Run something and look at it: [examples](examples/index.md), then the [board](board.md).
- Which optimiser setting for which circuit, and how to read the curves: [Which strategy when](strategies.md).
- Campaign and gm/ID config file reference: [configs.md](configs.md).
- What circuits are already available to optimize: [problems.md](problems.md).
- Running many campaigns on several machines: [queue.md](queue.md); the settings file, scratch space and
  venv on a shared host: [environment.md](environment.md).
- Something does not work (licences, quota, a survey that never ends): [Troubleshooting](troubleshooting.md).
- Building a gm/ID lookup table: [gmid.md](gmid.md).
- The root [README.md](https://github.com/The-JC/bopac/blob/main/README.md): installation and the short
  day-to-day commands.

## Building these docs

The pages in `docs/` are plain Markdown, published with [MkDocs Material](https://squidfunk.github.io/mkdocs-material/)
to GitHub Pages by `.github/workflows/docs.yml` (the board header has a **Docs** link to the site;
set `BOPAC_DOCS_URL` to point it at a fork or mirror). Preview locally with

```bash
uv run --no-project --with "mkdocs<2" --with mkdocs-material mkdocs serve
```

(what the workflow uses: an isolated environment, so a shared project venv is not re-synced).
`mkdocs build --strict` fails on a broken link, a bad `#anchor` and a page missing from the nav, and
`tests/test_docs.py` checks the pages as well. The figures of `docs/images/` are drawn by
`scripts/make_doc_figures.py` (from real runs, see its docstring) and `scripts/make_strategy_figures.py` (from
synthetic runs, `python scripts/make_strategy_figures.py run --out DIR` then `plot --runs DIR`).

## Technology data stays out of the repository

Anything specific to a PDK -- the model library path and device names (`tech.yaml`, see
[problems](problems.md#adapting-to-your-pdk)), gm/ID lookup tables, CDF layout limits -- lives under
`tech/<node>/` (not committed). `lut/` is a local symlink to `tech/<node>/lut/`, so config paths such
as `lut/<device>.h5` keep working. Examples and figures in these docs use synthetic problems only.

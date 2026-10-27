# Bayesian OPtimization for Analog Circuits - BOPAC

[![Tests](https://github.com/The-JC/bopac/actions/workflows/ci.yml/badge.svg)](https://github.com/The-JC/bopac/actions/workflows/ci.yml)
![Python Version from PEP 621 TOML](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FThe-JC%2Fbopac%2Frefs%2Fheads%2Fmain%2Fpyproject.toml)

<p align="center">
  <img src="docs/images/boac_logo.svg" width="30%"/>
</p>

## What is BOPAC

BOPAC sizes analog transistor circuits with Bayesian optimization (Ax/BoTorch)
against a real Spectre simulation or a live Virtuoso/Maestro session — no
hand-tuned sizing scripts. Point it at a circuit, describe the search space
and objective in a config file, and it runs the ask/tell loop, writes every
trial to disk, and gives you a live web dashboard to watch and analyze the
campaign. See [`docs/index.md`](docs/index.md) for how the pieces fit
together.

## Status

BOPAC is research software; interfaces may still change. The optimizer, the
dashboard, the queue, the synthetic benchmarks and the whole test suite run
anywhere and need no simulator. Sizing a real circuit needs your own Cadence
Spectre (and, to import a testbench, Virtuoso/ADE) licences and your own
process design kit: **no PDK data is included.** The two transistor-level
example circuits (`miller`, `ota5t`) are templates whose device models and
model library you supply ([how](docs/problems.md#adapting-to-your-pdk)); they
have not been run against an open PDK. Cadence, Virtuoso, Spectre and Maestro
are trademarks of Cadence Design Systems, which has no connection to this
project.

## Documentation

Published at <https://the-jc.github.io/bopac/> (built from `docs/` by MkDocs).

- [`docs/examples/`](docs/examples/index.md) — five runnable walk-throughs on synthetic problems
  (no simulator): a first campaign, reading the results, comparing two strategies, a LaTeX figure,
  the queue. Start here.
- [`docs/strategies.md`](docs/strategies.md) — which optimiser setting for which circuit, what has been
  measured (with seed counts and caveats), how to read the curves.
- [`docs/index.md`](docs/index.md) — the pipeline, command-line tools, repo layout.
- [`docs/configs.md`](docs/configs.md) — every campaign / gm/ID config file field and the `bopac-run` flags.
- [`docs/problems.md`](docs/problems.md) — the circuits already wired up
  (`miller` and `ota5t` as templates for your PDK, the synthetic benchmarks, ...) and how to define one
  from a Maestro testbench.
- [`docs/board.md`](docs/board.md) — the results board, page by page, and what a run writes to disk.
- [`docs/queue.md`](docs/queue.md) — `bopac-queue`, campaigns on a pool of hosts.
- [`docs/environment.md`](docs/environment.md) — the `~/.config/bopac/env` settings file, scratch space, OCEAN
  licences, the venv on a shared host.
- [`docs/export-tex.md`](docs/export-tex.md) — board figures as pgfplots LaTeX.
- [`docs/gmid.md`](docs/gmid.md) — building and using a gm/ID lookup table.
- [`docs/troubleshooting.md`](docs/troubleshooting.md), [`docs/glossary.md`](docs/glossary.md).

## Prerequisites
The [virtuoso-bridge-lite](https://github.com/Arcadia-1/virtuoso-bridge-lite) package is installed with bopac
(`uv sync`), but a *connection* to Virtuoso and/or Spectre is only needed for real circuits: the synthetic
problems (`booth`, `miller_analytic`, `hartmann6_d12`, ...) run anywhere, which is what the
[examples](docs/examples/index.md) use.

## Installation
```bash
./install.sh
```
Base install, plus `saas` (fully-Bayesian `bo: {model: saas}`) and, if a
Rust toolchain (`cargo`/`rustc`) is on `PATH`, the fast PSF parser
(`rust/bopac_psf`, opt-in via `spectre_fast_psf_parser=True`) -- skipped
cleanly, not a hard failure, if no Rust toolchain is found. `./install.sh
--dev` also pulls in `pytest`/`ruff`/`pyright`/`marimo`; `./install.sh
--minimal` does a bare `uv sync` with none of the optional extras. Safe to
re-run any time, e.g. after `git pull` adds a new dependency. See
[`docs/configs.md`](docs/configs.md) for what each optional extra actually
unlocks, or run `uv sync --extra <name>` by hand if you'd rather not use the
script (pass every extra you want in one `uv sync` call, not one call per
extra -- `uv sync` reconciles the venv to exactly what's listed each time).

The venv holds torch and is several GB, so on a host with a local
`/scratch/$USER` the script creates it at `/scratch/$USER/venvs/<checkout>`,
turns `./.venv` into a symlink to it and points uv's download cache at
`/scratch/$USER/uv_cache` (an existing real `.venv` is set aside as
`.venv.old`). `BOPAC_VENV_DIR` picks another location, `--no-scratch` keeps a
plain in-checkout `.venv`. Scratch is host-local, so run the script once on
every host that runs campaigns (see
[Python environment on a shared home](docs/environment.md#python-environment-on-a-shared-home)).

## Start a run
```bash
uv run bopac-run --config configs/<CONFIG>
uv run bopac-run --config docs/examples/first_campaign.yaml --out results_synthetic   # no simulator needed
```

On a real terminal this shows a `rich` progress bar + a live table of recent
trials; with `rich` missing or stdout redirected (CI, `nohup`, pytest) it
falls back to one plain line per trial. Full config field reference,
including the generation-strategy (`bo:`) and acquisition-surface-recording
(`viz:`) blocks and the multi-objective (Pareto) syntax:
[`docs/configs.md`](docs/configs.md).

Without `threads:` in the config BoTorch uses every core of the machine; on a shared host set `threads: 2`-`8`
(or `--threads`). Each run writes `results/<problem>_<objective metric>_<timestamp>/` (`status.json`,
`trials.jsonl`, `heartbeat`, and at finalize `trials.parquet`, `best.yaml`,
`diagnostics.parquet`, `manifest.json`; `dashboard.html` only with `dashboard: true`) — see
[`docs/board.md`](docs/board.md#what-a-run-writes) for the full artifact
layout and what `best.yaml`'s four views of the incumbent mean.

## Watch / analyze a run
```bash
uv run bopac-board
```
Starts the campaign board (Plotly/Dash) — one web UI for both live
monitoring and post-run analysis, on loopback `127.0.0.1:6006`. Tab-by-tab
guide, remote SSH port forwarding, and reusing the same figures from
`notebooks/analyze.py`: [`docs/board.md`](docs/board.md).

## More tools
- `uv run bopac-queue ...` dispatches campaigns to a pool of hosts ([queue](docs/queue.md)).
- `uv run bopac-new --from-maestro LIB CELL` imports a Maestro testbench as a `problem: spec` config; the board's
  **New** tab does the same with tables and validation ([problems](docs/problems.md)).
- `uv run bopac-export-tex ...` turns a board figure into pgfplots LaTeX ([export-tex](docs/export-tex.md)).

## Push the best sizing into Virtuoso
```bash
uv run bopac-maestro results/<run>/
```
Sets the incumbent's design variables (from `best.yaml`'s
`netlist_parameters` — the finger-split sizing that was actually simulated)
in an already-open ADE Maestro session via virtuoso-bridge. `--run` also
runs the sim and prints Maestro's outputs next to bopac's; `--dry-run` just
shows what it would set; `--port` is the virtuoso-bridge port (default 65085, the bridge's own port changes
between sessions). If your cellview names its variables differently,
set `maestro_var_names` on the `Problem` subclass.

## gm/ID device characterization
```bash
uv run bopac-gmid --config configs/gmid/<model>.yaml
```
Sweeps one transistor in Spectre and writes a gm/ID lookup table to
`lut/<model>.h5`; `uv run marimo run --headless notebooks/gmid.py` is the
design-chart explorer + sizing helper. Needs a real Spectre/PDK. Full
guide: [`docs/gmid.md`](docs/gmid.md).

## License

MIT, see [`LICENSE`](LICENSE). In the optional Rust PSF reader
[`rust/bopac_psf`](rust/bopac_psf), `src/binary.rs` is LGPL-3.0-or-later (it ports libpsf);
[`NOTICE`](NOTICE) lists the third-party parts. Contributions: see
[`CONTRIBUTING.md`](CONTRIBUTING.md).

# Settings file and environment variables

bopac reads `~/.config/bopac/env` when the package is imported (`BOPAC_ENV_FILE` points elsewhere; an
empty value turns the file off). It is plain `KEY=VALUE` lines with `#` comments, an optional
`export` prefix and optional quotes (`~/` is expanded). A variable already set in the shell wins over the
file, so a one-off `BOPAC_SCRATCH=/tmp/x bopac-run ...` still works. Every entry point reads it
(`bopac-run`, `bopac-board`, `bopac-queue`, `bopac-new`, `python -m bopac...`).

```bash
python -m bopac.envfile --init   # write a commented template (only if the file does not exist)
python -m bopac.envfile          # every known key, its effective value, and where it comes from
```

```
$ BOPAC_PLAIN=1 python -m bopac.envfile
settings file: ~/.config/bopac/env
  VB_REMOTE_PORT       -                                            unset
  VB_CADENCE_CSHRC     -                                            unset
  ...
  BOPAC_PLAIN          1                                            environment
  BOPAC_NO_CPPEXT      -                                            unset
  NO_COLOR             -                                            unset
```

The last column says where a value comes from: `file`, `environment` (a variable set in the shell wins over
the file) or `unset`.

| key | what it does |
|---|---|
| `VB_REMOTE_PORT` | virtuoso-bridge port `bopac-new` connects to (else `~/.virtuoso-bridge/.env`, else 65432) |
| `VB_CADENCE_CSHRC` | cshrc the bridge sources before Spectre runs |
| `BOPAC_ALLOW_LAUNCH` | `1` lets the board's Launch tab run when the board listens on a non-loopback host |
| `BOPAC_BOARD_URL` | base URL of the board, used for compare links |
| `BOPAC_DOCS_URL` | documentation link in the board |
| `BOPAC_QUEUE_DIR` | state directory of `bopac-queue` (default `~/.cache/bopac/queue`); also read by the board's Queue tab |
| `BOPAC_ROOT` | repository root of the board's Launch / New tabs (default: the working directory) |
| `BOPAC_TECH_DIR` | technology data directory (vendor data, never committed; default `./tech`) |
| `BOPAC_TECH` | technology in use: the sub-directory of the tech dir with `lut/`, `cdf_limits.json` and `tech.yaml` (the PDK model path and device names, see [problems](problems.md#adapting-to-your-pdk); default: the only one). gm/ID configs that name `lut/<model>.h5` find the tables there, so no `lut` symlink is needed |
| `BOPAC_OCEAN` | the `ocean` command, e.g. `/path/to/cds_ic ocean` (else `ocean` on `PATH`, else a site default) |
| `BOPAC_OCEAN_WATCH` | seconds between parent checks of OCEAN interpreters (0 = off, default 5), see [OCEAN interpreters](#ocean-interpreters-and-licences) |
| `BOPAC_SCRATCH` | bulky temporary files: raw Spectre output, staged netlists, OCEAN logs, see [Scratch space](#scratch-space-for-temporary-files) |
| `BOPAC_DASHBOARD` | `1` writes the large Ax HTML dashboard (same as `dashboard: true`) |
| `BOPAC_PLAIN` | `1` prints plain progress instead of the live table (same as `--plain`) |
| `BOPAC_NO_CPPEXT` | `1` skips the optional C++ extension (BoTorch's fused qLogEHVI kernel, multi-objective runs only) |
| `NO_COLOR` | any value turns terminal colours off |
| `BOPAC_ENV_FILE` | the settings file itself (default `~/.config/bopac/env`; empty = none); only the shell can set it |

Read by bopac but not part of the file's template: `BOPAC_REPEAT_HOSTS` (comma-separated hosts for
`bopac-run --repeat`, normally in the `.env.hosts` file that is not committed, template
`.env.hosts.example`), `USER` (the scratch location) and, at install time only, `BOPAC_VENV_DIR` and
`UV_CACHE_DIR` ([below](#python-environment-on-a-shared-home)). `bopac-board` sets `HOST` and `PORT`
itself before it starts Dash, because tcsh exports `HOST` (the machine's full name) and Dash would
otherwise bind the board to that address instead of loopback.

## Scratch space for temporary files

Raw Spectre output is tens of MB per point and OCEAN writes logs, so these never go to the shared
home or to a RAM-backed `/tmp`. `bopac.scratch.scratch_root()` picks, in this order: `$BOPAC_SCRATCH`;
`/scratch/$USER/bopac_work` when the directory `/scratch/$USER` exists; the system temporary directory.
It holds the temporary directories of Spectre-direct problems (deleted after each evaluation unless
`spectre_work_dir` keeps them), the netlists a `problem: spec` campaign stages and the OCEAN logs.
Results (`results/`) and the simulation cache (`cache/`) stay in the working directory.

## OCEAN interpreters and licences

A `problem: spec` campaign evaluates its measurement expressions with `ocean_workers` persistent
`ocean -nograph` processes (`bopac.ocean`); each holds an ADE Assembler licence for as long as it lives.
Three things keep them from outliving the campaign:

- **Normal exit and `SIGTERM`.** `bopac-run` treats `SIGTERM` (what `kill`, `bopac-queue cancel` and a
  stalled-job kill send) like Ctrl-C: the campaign stops, the run is finalized as interrupted and the pool
  is closed (`atexit`).
- **The parent-death watchdog.** Every interpreter runs under a small shell that checks every
  `BOPAC_OCEAN_WATCH` seconds (default 5) whether the `bopac` process is still alive and takes the whole
  interpreter session down when it is not. This also covers `SIGKILL` and a crash, for which no handler
  runs. `BOPAC_OCEAN_WATCH=0` turns it off.
- **The reaper.** `python -m bopac.ocean` counts your `ocean -nograph` processes (the interpreter, its
  launcher and its watchdog shell each count) and those whose campaign is gone;
  `python -m bopac.ocean --kill` kills the orphans. It looks at your own processes only. The watchdog shell of
  an interpreter carries the pid of the campaign that started it, so the reaper asks whether that process still
  exists (and is not a zombie, nor a younger process that was handed the same pid): it does not matter how
  the campaign was started (board, queue, `python -m bopac.cli`, the `bopac-run` script, a script of your own).
  An interpreter with no watchdog shell (`BOPAC_OCEAN_WATCH=0`, or started before the watchdog existed) is
  judged by the processes above it: it is owned when a bopac process (`bopac.cli`, `bopac-run`, the board,
  `bopac-new`) is among them. `--kill` looks twice, half a second apart, and kills only what is an orphan
  both times.

```
$ python -m bopac.ocean
ocean interpreters: 0, orphaned: 0
```

What it looks like when licences run out is in [Troubleshooting](troubleshooting.md#every-metric-is-nil-and-the-run-stops-at-the-start).

## Python environment on a shared home

`./install.sh` creates the virtual environment and uv's download cache on local scratch when
`/scratch/$USER` exists: `.venv` becomes a symlink to `/scratch/$USER/venvs/<checkout name>` and
`UV_CACHE_DIR` defaults to `/scratch/$USER/uv_cache`, because the torch install is several GB and the home
quota is small. `BOPAC_VENV_DIR` picks another target, `--no-scratch` keeps a plain `.venv` in the checkout
(an existing real `.venv` is set aside as `.venv.old`, delete it once nothing uses it). Scratch is
local to a host while the checkout may sit on a shared home: every host that runs campaigns needs its own copy
at that path, so run `./install.sh` on each of them (the existing link is kept and only the missing target
directory is created).

A plain `uv run` or `uv sync` re-resolves and rewrites that environment in place, which can change the
torch build under running jobs. On such a host use `uv run --no-sync ...` or export `UV_NO_SYNC=1`, call the
scripts directly (`.venv/bin/bopac-run ...`, which never syncs), and keep `UV_CACHE_DIR` on a local disk:
the default cache lives in the home directory and a CUDA wheel set alone is several gigabytes. The torch wheels
come from the CPU-only index (`pytorch-cpu` in `pyproject.toml`), which saves about 2 GB per venv.

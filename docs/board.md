# The results board

```bash
uv run bopac-board
```

Starts the campaign board (Plotly/Dash) — one web UI for both live
monitoring and post-run analysis. It binds loopback on `127.0.0.1:6006`;
`--results runs/` points it at a different results directory, `--host` /
`--port` override the bind, `--debug` enables the reloader.

## Pages

- **Home** (`/`) lists every run under `results/`: live runs as cards on top
  (progress bar, running best, a `stale` badge if the process died -- its pid is gone on this host, or
  no `heartbeat` or journal write for 10 minutes, `STALE_AFTER_S` in `analysis.py`; one hour for runs
  from before the heartbeat existed; `analysis.run_index` reports the same `stale`, and no run
  directory is ever changed by looking), finished runs in sortable/filterable tables below, one collapsible table per
  `--repeat` batch. It refreshes every 5 s while anything is running (30 s otherwise). Tick runs
  and press **Compare selected** (two or more) or **Delete selected**.
- **A run page** (`/run/<name>`) has up to six tabs.
  - *Overview* — summary, incumbent/Pareto table, `manifest.json`, and the Ax-native
    `dashboard.html` when the run wrote one (it is opt-in: `dashboard: true`).
  - *Progress* — the live view (convergence, objective/feasibility/parameter
    traces, per-trial timing, model uncertainty and lengthscales), rebuilt every 3s while the run is
    running.
  - *Analysis* — sensitivity, parameter effects, generation comparison,
    trade-off and Pareto scatters (x/y/color dropdowns), parallel
    coordinates.
  - *Diagnostics* — per-device operating point over trials plus the
    incumbent's device table (only for runs that wrote
    `diagnostics.parquet`).
  - *Acqf* — the recorded GP-surface snapshots (see `viz:` in
    [configs.md](configs.md#acquisition-recording)) as an
    animation over the campaign (slice + contour). For `strategy: dropout` the
    surface is a whole-space GP fitted when the snapshot is taken.
  - *Dropout* — only for a run the dropout node drove: which dimensions were picked how often,
    the mutual-information scores, the fill-in sources and how often a step improved the incumbent.
    A `d = all` control run only shows the summary strip.
- **Compare** (`/compare?runs=a,b,c`) puts two or more finished runs side by side: a summary table,
  a *By batch* section (one line per `--repeat` batch: median and min-max band over its seeds, see
  [Which strategy when](strategies.md)), best values and the sizing of each incumbent (click a row's
  *copy...* for the design as YAML), convergence / feasibility / objective-distribution / sensitivity
  overlays and one *metric over trials* plot per constraint. **Export to LaTeX...** next to
  *ignore outliers* turns a figure into pgfplots code ([LaTeX figures](export-tex.md)). Board links in
  reports are just such URLs; the board listens on port 6006 for `results/` and, by this
  project's habit, 6007 for `results_synthetic/` (`bopac-board --results results_synthetic --port 6007`).
- Clicking a trial on any Progress/Analysis figure marks it across the
  whole tab; a global **ignore-outliers** toggle clips every axis to the
  bulk of the data.
- **New** defines a campaign from a Maestro testbench (or edits an existing
  `problem: spec` config) and checks, saves, tests and launches it. *Source*:
  import from your open Maestro session (library / cell / bridge port, read-only;
  exports the netlist, output expressions and a schematic screenshot into
  `specs/<name>/`) or load a config. A status line under the port field checks that
  virtuoso-bridge, Virtuoso, Maestro, Spectre and OCEAN are reachable (the first failing step
  and its fix; hover for every step; the Spectre / OCEAN result is cached for two minutes;
  `bopac-new --check-bridge` runs the same checks). Then edit tables — *Parameters* (search /
  fixed / derived / off, linear or log, bounds), *Device sizing* (finger splits
  and **gm/ID groups**: *Combine into total width* merges a finger-width and a
  finger-count variable into one searched total width, *Convert to gm/ID* turns a
  device into a gm/ID group in one step; deleting a finger-split row gives the per-finger width
  and the finger count back as parameters), *Measurements* (OCEAN expressions with
  failure floors; untranslatable ones come in disabled; **Add operating points** adds
  region / saturation margin / gm/ID for every MOS device, by default at import when
  the netlist writes them -- all enabled measurements are recorded per trial, only the
  objective and constraints are modelled), *Objective and
  constraints* (Maestro specs are pre-filled when a run has any; each constraint and the
  objective can take an operator -- log, log10, dB20, sqrt, abs -- with the bound typed in the
  metric's own units) and *Run
  settings* (a *preset* dropdown -- **Default** or **Fast**, dropout with a third of the dimensions per step -- fills the strategy settings in one step, see [configs.md](configs.md#presets); five collapsible groups -- budget & sampling, surrogate & acquisition, Dropout
  BO, simulation & compute, acquisition recording; choices such as the acquisition function,
  kernel, strategy, Spectre engine or the dropout validity model are dropdowns whose first
  entry is the inherited default from `configs/default.yaml`; only what you change is
  written, and the real `BoConfig` / `VizConfig` check the result, so e.g. `rbf` with `saas` is
  flagged before you save). A live YAML preview and static validation update on every edit;
  *Validate (deep)* builds the real `SpecProblem` (netlist names, floors, LUTs,
  LUT-vs-device-model warning). *Save* writes `configs/<name>.yaml` — it never
  overwrites a hand-written config, only one this tool wrote and only with the
  overwrite box ticked. *Test point* runs one Spectre + OCEAN evaluation of the
  *saved* config and shows the metrics next to Maestro's own values (only when
  it is Maestro's nominal point); *Launch* starts the saved config (Test point and
  Launch stay disabled while the form differs from the saved file; an orange *Unsaved changes*
  badge in the corner shows the same state, and leaving the page -- by closing the tab or through the
  navbar -- asks first). The launch machine picker and the *Launched ...* message sit right under
  the buttons. Same
  loopback-only guard as Launch. The page and `bopac-new` share one model and
  serializer (`bopac/draft.py`).
- **Launch** starts a campaign from the board — what `bopac-run` does on the
  command line. Pick a `configs/*.yaml`, optionally override trials / survey
  (`2d`) / batch size / threads / seed / repeat, and run it on this machine or a
  pool host (`.env.hosts`, or a chosen subset for `repeat > 1`; *Show host
  load* ranks the pool by `cload` if that tool is installed). A launch is an ordinary detached
  `bopac-run` process (`bopac/launch.py`), so the run appears on the Home page
  by itself; the Launch page lists launches with state, the run directories
  they opened, a log tail and **Stop** (SIGINT — the run is finalized in place,
  exactly like Ctrl-C). Each launch shows how it ended -- *running* (with the trials so far),
  *finished*, *stopped* (interrupted) or *failed* (with the last line of its traceback) -- and **Log**
  (Esc closes it) opens the whole log in a scrollable window (lines wrap; untick *wrap lines* for one line per log line) (it follows a running launch; untick *follow* to read
  back through it; **Copy log** puts the whole log on the clipboard). **Remove** (per launch) and **Remove all stopped** forget launches that have
  exited. Each asks first: *Remove, keep the runs* (only the record and log go) or *Remove and move
  runs to Trash* (the runs go to the Trash page, from where they can be restored); the dialog lists
  the runs concerned. The same choice is offered when removing a finished experiment. A running launch, or one on
  an unreachable host, cannot be removed. Launch records live in `runs/launches/`, so launches
  survive a board restart. Hosts are the same shared-NFS, same-venv pool as
  `--repeat`. Because it starts processes, the page is **disabled unless the
  board is bound to loopback** (`bopac-board` pins `127.0.0.1`; use the
  `ssh -L` tunnel below) or `BOPAC_ALLOW_LAUNCH=1` is set.
- **Queue** (`/queue`) shows the jobs and hosts of `bopac-queue`: [Campaign queue](queue.md#the-queue-tab).
  The New and Launch pages have an **Add to queue** button next to Launch.
- **Delete** soft-deletes a run to `results/.trash/`; the **Trash** page
  restores or permanently empties it.

## What a run writes

Each campaign writes `results/<problem>_<objective metric>_<timestamp>/` (for example
`ota5t_gbw_20261013-084523`; `-2`, `-3`, ... is appended when two runs start in the same second).

| File | When | What |
|---|---|---|
| `status.json` | live | lifecycle (`running` / `finished` / `interrupted`), pid, host, start and end time, planned trials, the survey size actually run, trial counts, timing split |
| `trials.jsonl` | live, one line per trial | `trial_index`, `trial_status` (`COMPLETED` / `ABANDONED`), `generation_node` (`survey`, `Sobol`, `MBM`, `Dropout`, `TuRBO`), every parameter, every metric `evaluate()` returned (also the diagnostics the model never sees), timings as `<name>_s`, the `conv_*` convergence columns ([configs](configs.md#convergence-tracking)) and, for the dropout node, the `dropout_*` provenance |
| `heartbeat` | live | empty file touched every 30 s by a thread of the campaign; the board reads its age to tell a slow round from a dead process (`bopac-queue` does not: a hung main thread leaves the thread beating, so it [watches the journal](queue.md#stalled-jobs)) |
| `acqf/` | live, if `viz:` is on | GP-surface snapshots (`slices/NNNN.parquet`, `contour/<x>__<y>/NNNN.parquet`, `meta.json`) for the Acqf tab |
| `trials.parquet` | finalize | Ax's trial table: the modelled metrics (objective and constraints) and the parameters |
| `diagnostics.parquet` | finalize | one row per completed trial with every metric, including the per-device operating point |
| `best.yaml` | finalize | the incumbent (or `pareto:` for a multi-objective run), see below |
| `manifest.json` | finalize | problem, objective, constraints, parameters with bounds and scaling, `--fix`ed parameters, survey size, seed, strategy name, counts, timing, `batch_id` |
| `dashboard.html` | finalize, **opt-in** | Ax's own report; only with `dashboard: true` or `BOPAC_DASHBOARD=1` (it is about 0.85 MB of embedded plotly.js) and never for an interrupted run |

An interrupted run (Ctrl-C, `SIGTERM`, the Launch page's **Stop**) is finalized in place with
`state: interrupted`; `bopac-run` then asks whether to keep or discard it (a detached run keeps it).
[Examples: read the results](examples/read-results.md) shows these files on a real run.

`best.yaml` holds the incumbent four ways: `parameters` (the BO search
variables), `netlist_parameters` (the same point split into per-finger
`w_*` + finger count `n_*`, i.e. exactly what was rendered into the
netlist), `metrics` (the GP's `[mean, sem]` prediction), and `measured`
(that trial's raw simulated values). The prediction and the measurement
can differ a lot — `measured` and `netlist_parameters` are what you hand
to a schematic (see [pushing a result into
Virtuoso](https://github.com/The-JC/bopac/blob/main/README.md#push-the-best-sizing-into-virtuoso)).

## Reusing the board's figures outside the board

`notebooks/analyze.py` is the plot-authoring scratchpad — `uv run marimo
edit --headless -p 2718 notebooks/analyze.py` to add/tweak a figure (each
is a function in `src/bopac/analysis.py`, edits picked up live), and `uv
run marimo export html notebooks/analyze.py -o report.html` for a static
report. The board renders the exact same `bopac.analysis` figures.

## Deploying / reaching it remotely

For a persistent instance, run it under gunicorn instead of the dev
server: `gunicorn "bopac.board.app:server" -b 127.0.0.1:6006`.

The board only ever binds loopback on the remote host — reach it by
forwarding its port over SSH, one tunnel for both the board and (if you
also run it) `marimo edit`:

```bash
ssh -N -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
    -L 6006:localhost:6006 you@host
```

Or put it in `~/.ssh/config` and just run `ssh bopac`:

```
Host bopac
    HostName compute-host.example.org
    User you
    LocalForward 6006 localhost:6006
    ServerAliveInterval 30
    ServerAliveCountMax 3
    ExitOnForwardFailure yes
```

For auto-reconnect after sleep, wrap it: `autossh -M 0 bopac`.

### Layout limits and gm/ID edits (New tab)

* **Layout limits.** The static check warns when a searched/fixed `l_*_um` or per-finger
  `wf_*_um` range reaches below the minimum the PDK's CDF callbacks enforce for the device the
  netlist uses. The limits are vendor data and are **not in the repository**: they live in
  `tech/<node>/cdf_limits.json` (git-ignored; `$BOPAC_TECH_DIR` overrides the `tech/` location). You write it yourself, by
  hand or with a probe of your PDK's CDF callbacks: `{"devices": {"<model>": {"l": [min, max], "wf": [min, max],
  "nf_min": n}}}`, lengths and widths in metres. Without the
  file there are simply no layout warnings. The same data sets the first-guess lower bound of every
  searched length (`l_*_um`) to the device's minimum L on import / reload (instead of `value / 3`);
  bounds you have edited are never touched.
* **gm/ID groups.** Typing a new name into a group's *current*, *gm/ID* or *L* cell adds a
  searched parameter of that name (guessed bounds, flagged for review) so the group never points at
  a missing parameter.
* **Run settings** each end with a *docs ↗* link to the config-reference section that explains the key
  (the published site, `BOPAC_DOCS_URL` overrides the address).
* **New campaigns start robust to failed measurements**: `strategy: dropout` with `d: all` (every
  dimension modelled, i.e. plain constrained logEI), `validity: gp` (a GP on "did this trial
  measure everything" steers away from points that fail) and `floored: drop` (a metric that could
  not be measured stays out of its own GP). `survey_target_feasible: 1` is set too: the survey keeps
  drawing Sobol points until one of them is feasible (see [`survey_target_feasible`](configs.md#survey-target-feasible)).
  They are written explicitly into the new config and
  can be changed under *Run settings* (the *Fast* preset is random dropout: it helped on high-dimensional
  circuits and not on a low-dimensional one, see [Presets](configs.md#presets)); existing configs are untouched. Multi-objective
  (`ehvi`) needs `strategy: mbm`.
* **Objective failure floor.** An objective metric without a constraint has no derivable failure
  floor, so you normally have to type one. With *failed-trial floors* = `drop` the floor is only the
  marker of "not measured" (its value never reaches the model), so it is optional: leave it blank
  and the tool writes the worst value the objective can take (`1e30` to minimise, `-1e30` to
  maximise, `1e-30` / `0` where `log` / `sqrt` / `abs` need it), marked `floor_auto: true` in the
  config. Switching back to `keep` brings the requirement back; a floor you type is always kept.
* **Progress bars.** Every launch shows trials done out of planned (survey + BO, from the run's
  `status.json`); a `--repeat` launch counts its runs together.
* **Experiments (Launch page).** Compare a run setting: choose a config, the setting and its values
  (a setting with fixed options -- a choice or on/off -- offers them as removable chips with autocomplete, all
  preselected when there are few; numbers and free text are typed, comma separated), the number of seeds and optionally trials / survey.
  The tool writes one variant config per value (`configs/_exp_<id>_<n>.yaml`: `extends: <config>`
  plus the one override; hidden from the config lists), launches each with `--repeat <seeds>` and the
  *same* `--seed`, so every value sees the same Sobol seeds (a paired comparison), and records the
  group in `runs/experiments/<id>.json`. Each value's runs form a batch of their own (`exp_<id>_<value>`),
  so the Compare page's *By batch* section shows one aggregated curve (median over the seeds) per value.
  Experiments launched before that shared one batch id; the card gives their arms separate ids once
  they have finished. The experiment card shows aggregate progress and, per
  value, how many runs found a feasible design, the median trial of the first feasible design and
  the best objective (median and range); **Compare runs** opens `/compare?runs=...` for all of them,
  **Stop** interrupts every arm, **Remove** forgets a finished experiment (record, variant configs,
  launch records; the runs are kept). A variant that `BoConfig` rejects (e.g. a dropout setting under
  `strategy: mbm`) is refused before anything launches.
* **Load setup.** Each campaign launch has a *Load setup* button that fills the launch form at the
  top (config, trials, survey, batch size, threads, seed, repeat, host / spread hosts) from that
  launch's recorded arguments and scrolls back up, to run it again or tweak it. An experiment's
  variant launch loads its base config (the varied setting is not a launch option); a test point
  has no setup to load.
* **Results on every launch.** Under the progress bar each launch shows what it has found so far:
  the best objective (for several runs the best, with the median and range), in how many runs a
  feasible design turned up, and after how many trials. A launch with several runs (`--repeat`, an
  experiment arm) has a *Compare all N runs* button that opens `/compare` for exactly those runs,
  and each experiment value has a *compare runs* link of its own.
* **Back-annotate (run page).** *back-annotate…* in the run header writes the incumbent (or the trial
  selected in a chart) back into the Maestro testbench it came from, as design variables -- the
  inverse of the New tab's import. Opening it only *reads*: it lists the open Maestro sessions,
  picks the one that is the run's own library / cell (a mismatch is refused unless you pick a
  session yourself), and shows each variable's value in Maestro now next to the best design. The
  apply button is enabled only if something differs; it then sets just the variables that differ
  and exist in the session (a name Maestro does not know is never created) and reads each one back.
  The bridge port defaults to `VB_REMOTE_PORT` in `~/.virtuoso-bridge/.env`. Like Launch it needs the
  board on loopback. A test-level variable in Maestro overrides the global one this sets. The same
  logic is `bopac.backannotate`; `bopac-maestro` (CLI) remains for the older hand-written problems.
* **Several Maestro tests (New tab).** *further tests to run in every trial* (next to **Import from
  Maestro**) adds more tests of the testbench to the primary one; each gets its own netlist
  (`specs/<name>/netlist_<test>.scs`) and the measurements table shows a `test` column (hidden for a
  single-test campaign). Reload keeps the campaign's tests. The import now uses the Maestro session
  that *is* the chosen library/cell, and refuses when it is not open. See `docs/problems.md`.

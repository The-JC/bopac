# Troubleshooting

Symptoms first, then what the code does and what to do. Machine names are generic: read "shared host" as
whatever pool your lab uses.

## Every metric is nil and the run stops at the start

**Symptom.** A `problem: spec` campaign (OCEAN evaluates the measurements) prints
`Point abandoned: OCEAN evaluation failed (...)` or reads nothing, and stops within the first 20 trials with

- `spec 'x': [...] were nil in all 20 trials so far although Spectre ran cleanly -- almost certainly a
  mistranslated signal name or a missing save`, or
- `OCEAN failed 3x in a row -- licence or install problem, aborting rather than abandoning the whole budget`.

It can look seed-specific: the same config passes on one host or one hour and fails the next.

**Cause 1: no ADE licence.** Every OCEAN worker (`ocean_workers`, default 2, times the `--repeat` children and
every other campaign of yours) holds an *ADE Assembler* licence for as long as it lives. When the pool is used up,
`ocean` starts but cannot open the results: `openResults` returns nil without an error, so every value is nil. bopac
retries such an evaluation (it restarts the interpreter up to three times with a growing pause) before it gives up.
Check the free licences with your site's licence tool (`lmstat -a`, or `cdslic` at some sites).

**Cause 2: orphaned interpreters hold the licences.** A campaign that was killed with `SIGKILL`, or that crashed
before its exit handler ran, used to leave its `ocean -nograph` processes behind (they live in their own session);
the leftovers of a few killed runs can use up a whole licence pool. Current versions stop the interpreters
themselves: `SIGTERM` is handled like Ctrl-C, and every interpreter runs under a watchdog that kills it within
`BOPAC_OCEAN_WATCH` seconds (default 5) after its campaign has died, `SIGKILL` included
([OCEAN interpreters](environment.md#ocean-interpreters-and-licences)). Orphans from older runs, or from a host
where the watchdog is switched off, are still possible:

```
$ python -m bopac.ocean
ocean interpreters: 0, orphaned: 0
```

`python -m bopac.ocean --kill` kills the orphans (your own processes only). An interpreter is an orphan when the
campaign that started it is gone, however that campaign was started (the board, the queue, `python -m bopac.cli`,
the `bopac-run` script, your own script): each interpreter's watchdog shell names the pid of its campaign, and the
reaper checks that this process still exists and is the same one. Only an interpreter without a watchdog
(`BOPAC_OCEAN_WATCH=0`, or started by an old version) is judged by whether a bopac process (`bopac.cli`,
`bopac-run`, the board) is above it. Run it on every host that ran campaigns.

**Cause 3: a genuinely mistranslated measurement.** If the licences are fine, check against Maestro's own numbers:
`bopac-run --config configs/<name>.yaml --eval` evaluates the nominal point and compares with the reference values
that `bopac-new` exported. A measurement that is nil at every point is a wrong name or a missing `save`.

## The survey never ends

**Symptom.** The run sits on `Survey: seeding the campaign with 24 Sobol point(s), extending until 2 feasible (max 96
Sobol)...`, the progress bar does not move and the board shows no BO trials.

`survey_target_feasible` keeps drawing batches of `survey_step` (default 16) further points from the same Sobol sequence
until that many survey points are feasible or `survey_max` points have been simulated (default four times the survey).
With a survey of `2d` on 12 parameters that is up to 96 simulations *before the first BO step*, and a circuit whose
feasible region is a fraction of a percent of the box (a few percent in `miller_analytic`, much less in the real
ones) can use all of them. Each pass prints `Survey: k/target feasible after n Sobol point(s) -- drawing 16 more...`; at the cap it ends with
`stopped at the N-point cap with k/target feasible -- BO starts from fewer feasible points than asked for`.

What to do, in this order:

1. Look at the survey lines of the log (or `trials.jsonl`: rows with `generation_node: survey`) and at *which
   constraint* fails most often; a constraint that no point meets means a wrong bound or unit, not a hard problem.
2. Give the survey a good design: `seed_points` (a `best.yaml` of an earlier run works, so does the Maestro nominal that
   the New tab seeds) or a smaller box.
3. Lower the target or the cap (`survey_target_feasible: 1`, `survey_max: 48`), or leave the survey fixed and let BO
   find the feasible region (`when_infeasible: pof` maximises the probability of feasibility until one trial is).
4. `prescreen: abandon` skips the full simulation of points whose DC operating point already violates a constraint; a DC-only
   run costs 30-45 % of a full one, so the points it rejects cost less than half.
5. A starting error `survey_target_feasible needs a survey (survey_n > 0) to extend` means `survey` is 0.

## A run was killed, and the board says "stale"

A campaign touches `<run>/heartbeat` every 30 s. A run whose `status.json` still says `running` but whose process is
gone (its pid, recorded in `status.json`, is dead on the board's host) or whose heartbeat is older than 10 minutes is shown
as `stale` (also in `analysis.run_index` and the Compare table), with a *Mark finished* button on its page. Nothing is
written to the run directory by showing it as stale; *Mark finished* is what rewrites `status.json`. This is what a `SIGKILL`, a host
that went away or a full disk leaves behind: no `manifest.json`, no `best.yaml`, no `trials.parquet`. `trials.jsonl`
holds every trial that finished, and the board reads it. `Ctrl-C`, `SIGTERM` (`kill`, `bopac-queue cancel`, the
Launch page's **Stop**) are different: the run is finalized as `interrupted` with all artifacts. Detached campaigns
(`setsid nohup ...`) used to ignore `SIGINT`; `bopac-run` now installs its handler itself, `kill -INT` works.

## No space left, or the home quota is full

Three things grow: `results/` (well under 1 MB of `trials.jsonl` and parquet per 500 trials; the `acqf/` snapshots add more), `cache/`
(simulation cache, one JSON per problem) and the temporary raw Spectre output.

- Raw output goes to [`BOPAC_SCRATCH`](environment.md#scratch-space-for-temporary-files) (a local disk), not to the
  home; `spectre_work_dir` keeps it on purpose and is the first thing to check when a quota is full.
- `dashboard.html` (about 0.85 MB per run) is only written with `dashboard: true` / `BOPAC_DASHBOARD=1`; a 600-run
  study once filled a home directory with it.
- The Python environment is several GB: use [`./install.sh`](environment.md#python-environment-on-a-shared-home), which
  puts it and uv's cache on `/scratch/$USER`. `uv cache clean` fails while another `uv` (for example `uv run bopac-board`)
  holds the cache lock.
- A full disk makes queued jobs fail immediately and kills runs mid-campaign (a run then shows as stale). Check `df -h` of
  the home and of `scratch` before a big study; `bopac-queue` skips a host whose `scratch` has less than `min_free_gb`.

## `uv run` changed the environment under running jobs

A plain `uv run` or `uv sync` re-resolves the project and rewrites the venv, which may swap the torch build under campaigns
that are still running. Use `uv run --no-sync`, set `UV_NO_SYNC=1`, or call `.venv/bin/bopac-run` directly. A job that fails
at once with `No such file or directory` for the interpreter usually means the venv does not exist on that host: scratch is
local to each host, so run `./install.sh` on every host of the pool.

## Everything is slow

- **`import torch` takes minutes** on a heavily loaded shared host. That is the machine, not a hang; look at CPU time in `ps`.
- **BO steps take much longer than the simulation.** Cap the threads (`threads: 8`, or 2 on a loaded host; **unset means no
  cap**), keep `batch_size` at 4 if the simulator is parallel, and remember that a GP fit grows with the number of trials
  and with D. `model: saas` (NUTS) is far slower per step than the default MAP fit; see
  [`bo.model`](configs.md#bo-model). The [strategy page](strategies.md#what-costs-time) has measured step times.
- **The same host runs everything at once.** Use [`bopac-queue`](queue.md) so each host only simulates a few campaigns.

## Jobs stay pending in `bopac-queue`

`bopac-queue status` shows the note. In order of likelihood: *Scheduler not running* (the Queue tab banner: start
`bopac-queue run`); `GUARD-SKIP` in the host table (load above `max_load`, or free space below `min_free_gb`: loosen the
limits in your hosts file); every slot taken (`ext_weight` charges 8 slots per bopac process the queue did not start, and a
config job weighs its `spectre_workers` / `ocean_workers`, see the [weight note](queue.md#adding-jobs)); `no host in the pool matches (hosts [...])` (a pinned host that is not in the
hosts file, or a `gpu` job with no `gpu: true` host); a host that does not answer ssh (the table shows the last ssh error).
Stray schedulers are the other classic: a second `bopac-queue run` with a different hosts file starts your jobs on *its*
hosts. Remote login shells are often tcsh, so a custom job command should not rely on bash syntax unless it is a list
(bopac wraps it in `bash -c`).

## `bopac-queue` killed a job as stalled

The job's note says why, for example `stalled: journal of <run> silent for 1923s (limit 1800s, heartbeat 12s old)`: the
journal `trials.jsonl` of the newest run directory in its log did not grow, while the heartbeat (a thread) was alive, i.e. the
process was stuck, not dead. Common causes are a mount that stopped answering (a process in state `D`) and a simulator that never
returns. A healthy job that was killed had a slow phase longer than the limit: the first journal line of a campaign only comes
when its whole survey is done (`first_trial_timeout_s`, 3 h), a round can be long with `model: saas` (`stall_timeout_s`, 30 min);
raise the limit for that job (`bopac-queue add --first-trial-timeout S`) or the pool, see [stalled jobs](queue.md#stalled-jobs).

If the note also says `LEFTOVER: pid 4711(D) ... on <host>`, those processes survived `SIGTERM`. A `D` process cannot be killed
before its mount answers again; check `ps -o pid,stat,wchan:30,args -p 4711` and `ls` the mount on that host, then `kill -9` by
hand. The queue does not do that for you, and it has already requeued the job.

## The board

- **Launch is disabled.** It starts processes, so it only works when the board listens on loopback (`bopac-board` pins
  `127.0.0.1`; reach it with `ssh -L 6006:localhost:6006 host`) or `BOPAC_ALLOW_LAUNCH=1` is set.
- **The board is reachable from other machines.** Under tcsh `HOST` is exported as the machine's name, which Dash would use
  as the bind address; `bopac-board` overwrites `HOST` / `PORT` from its own options, so `--host 127.0.0.1` means loopback.
- **A run does not appear.** The board lists the directory it was started with (`--results`, default `results/`); a run
  appears as soon as its `status.json` exists. Several boards can run on different ports for different result folders.

## Errors at start-up

| message | meaning |
|---|---|
| `unknown bo: config keys [...]` / `unknown bo.strategy` / `bo.dropout: is only meaningful with bo.strategy: dropout` | a typo or a block for the wrong strategy; the error lists the valid keys |
| `strategy: dropout/turbo use constrained qLogEI only; set acqf: logei` | `dropout` and `turbo` need `acqf: logei`, `model: botorch`, one objective and `obs_noise: 0` |
| `bo.sample_around_best: is only supported with bo.strategy: mbm` | the option belongs to Ax's node |
| `model: saas has a fixed kernel; kernel: ... isn't supported` | `saas` only takes an unset or `matern52` kernel |
| `prescreen: partial ... needs bo.strategy: dropout` | use `prescreen: abandon` with another strategy |
| `survey must be an int or a multiple of d like '2d'` | write `survey: 24` or `survey: 2d` |
| `Ax rejects ... numerically too small` | a parameter bound near zero (raw metres): use a scaled unit (um, fF, kOhm) in the problem |
| `GenerationStrategyRepeatedPoints` | the acquisition returned the same point again and again (a flat acquisition, for example when the optimum sits in a corner of the box); `dropout` and `turbo` replace such a proposal by a random one, Ax's `mbm` node can still stop on it |
| `No trial satisfied all outcome_constraints; skipping best.yaml` | normal for a campaign that never found a feasible design: everything else is still written |

## Two runs with the same seed propose different trials

Same config and `--seed` should give the same trials ([Reproducibility](configs.md#reproducibility)). Compare the two
runs' `manifest.json` (or `status.json` while running), key `provenance`:

- `code.commit` differs, or `code.dirty` is true: other code ran. A dirty checkout cannot be reproduced from the SHA.
- `threads.torch` differs: the thread count changes the order of floating-point sums, and BO then follows another
  trajectory after the first GP fit. `--repeat N` divides `--threads` by N, so a repeat child and a single run differ.
- `versions` or `host.cpu` differ: another library build or CPU type can change the last digits.
- `config.sha256`, `bo`, `viz`, `survey` or `batch_size` differ: the settings were not the same (a CLI override such as
  `--survey`, a changed `extends:` base).
- No `provenance` at all: the run predates 2026-10-15. Then `strategy: mbm` runs were never seeded beyond the survey,
  and dropout / TuRBO runs with `viz` on differ from the second round on.

## Cached results look stale

`cache/<problem>.json` is keyed on the simulated circuit, not on your netlist template or measurement code. After you change
those, run with `--no-cache` (or delete the file). A change of the shape of `evaluate()`'s result bumps the problem's
`cache_version` and drops old entries by itself.

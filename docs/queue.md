# Campaign queue (`bopac-queue`)

Runs on one master host and dispatches jobs (campaigns, synthetic-study arms, any command) over
ssh to worker hosts as soon as one has free capacity, so each host only simulates a few campaigns
at once. Nothing but the standard library and PyYAML is involved: there is no daemon database, the
state is one JSON file (`~/.cache/bopac/queue/state.json`, written atomically and re-read every
tick), so restarting `bopac-queue run` adopts the jobs that are still running, and `add` / `cancel`
work while the scheduler runs.

!!! note "Set up a hosts file first"
    Without `~/.config/bopac/queue_hosts.yaml` (or `--hosts-file`) the pool is the built-in default,
    four hosts of the author's lab with 24 slots each. Write your own file before the first `run`
    ([Pool settings](#pool-settings)).

## Quick start

A pool of this machine only, to try it out (`hosts.yaml`; `local` is the host the scheduler runs on and
is reached without ssh):

```yaml
hosts:
  local: {slots: 4}
max_load: 1000      # the guards would otherwise skip a busy machine
min_free_gb: 0
ext_weight: 0
scratch: .
```

```
$ bopac-queue --state-dir queue_demo --hosts-file hosts.yaml add --id hello -- echo hello from the queue
queued: hello
$ bopac-queue --state-dir queue_demo --hosts-file hosts.yaml run --exit-when-idle --interval 2
[queue] hello -> local pid 327693
00:24:39 pending 0  running 1
hosts: local ✅
HOST           LOAD     FREE DISK  PROCS                              FREE SLOTS
local          22.1        2.6 GB  3 (queue 1, other 2)               3/4
00:24:41 pending 0  running 0
hosts: local ✅
HOST           LOAD     FREE DISK  PROCS                              FREE SLOTS
local          23.0        2.6 GB  3 (queue 0, other 3)               4/4
$ bopac-queue --state-dir queue_demo --hosts-file hosts.yaml status
id                           status    host      w try  note
hello                        done      local     1   0  exit 0
$ cat queue_demo/logs/hello.log
hello from the queue
```

(Output of a real run on a loaded shared machine; the load, disk and process numbers are the
machine's. Every `--state-dir` / `--hosts-file` is optional and defaults to the two locations
above.)

## Adding jobs

```
bopac-queue add --config configs/miller.yaml --seed 3 --cwd ~/code       # a bopac-run campaign
bopac-queue add --synthetic ackley4_d25:random:2:100 --cwd ~/code      # PROBLEM:ARM:SEED:TRIALS[:SURVEY]
bopac-queue add --file jobs.yaml                                       # a list of job specs
bopac-queue add --id x -- python -u script.py                          # any command
```

| `add` option | |
|---|---|
| `--id` | job id (default: generated; ids must be unique) |
| `--config FILE`, `--seed N`, `-- args...` | a `bopac-run` campaign: the job runs `python -u -m bopac.cli --config FILE --plain [--seed N] args...` in `--cwd` |
| `--synthetic PROBLEM:ARM:SEED:TRIALS[:SURVEY]` | one arm of `scripts/synthetic_study.py` (one seed, one worker, two threads); `PROBLEM` is a synthetic problem such as `ackley4_d25` or `miller_analytic`, `ARM` a key of `ARMS` in that script (`plain`, `random`, `turbo`, `plain_old`, ...), `SURVEY` defaults to `4d`; `--out DIR` (default `results/syn_<problem>_<arm>_s<seed>`). `PROBLEM` and `ARM` are checked against `ALL_PROBLEMS` and `ARMS` of `scripts/synthetic_study.py` under `--cwd` before the job is queued, so a typo is refused with the valid names instead of failing later on a worker |
| `--file FILE` | a YAML list (or `{jobs: [...]}`), or a `.jsonl` file with one spec per line |
| `-- CMD...` | any command |
| `--cwd DIR` | the code directory the job runs in (default: the current directory) |
| `--weight N` | simulator workers the job needs (default: see below) |
| `--host H` | restrict to this host (repeatable) |
| `--gpu` | only on hosts marked `gpu: true` |
| `--stall-timeout S`, `--first-trial-timeout S`, `--startup-timeout S` | this job's own [progress limits](#stalled-jobs) in seconds, instead of the pool's |

A job spec has `id`, `command` (list or string) or `config` (+ `args`, `seed`, `python`), `cwd` (or
`code_dir`), `weight`, `hosts` (restrict), `gpu`, `env`, `log` (default
`<state dir>/logs/<id>.log`) and the progress limits `stall_timeout_s`, `first_trial_timeout_s`,
`startup_timeout_s`. A config job sets `PYTHONPATH=<cwd>/src` unless `env` says otherwise;
`python:` names the interpreter (default: the one that ran `bopac-queue add`).

!!! note "The weight of a config job"
    `weight` defaults to the larger of `spectre_workers` and `ocean_workers` of the config **as
    `bopac-run` loads it**: `extends:` is resolved (the base file is looked up next to the config,
    under the job's `--cwd`), so a config that gets `spectre_workers: 8` from `extends: default` is
    charged 8 slots. Neither key anywhere in the chain, or a config that cannot be read, is one
    slot; a campaign that relies on the code default (`spectre_workers` 4) is therefore
    under-charged, set the key or give `--weight` (or `weight:`) for it. An explicit weight always wins.

## Pool settings

`~/.config/bopac/queue_hosts.yaml` (or `--hosts-file`). Defaults in brackets:

| key | meaning |
|---|---|
| `hosts` | a list of names, or `{name: {slots: N, gpu: true}}`; `slots` is the simulator workers of that host (24) |
| `max_load` | a host whose 1-minute load is above this is skipped (24) |
| `min_free_gb` | a host with less free space in `scratch` is skipped (5) |
| `scratch` | the directory whose free space is checked (`~`) |
| `ext_weight` | slots charged for every bopac process on a host that the queue did not start (8) |
| `stall_timeout_s` | a running job whose newest run directory has a journal (`trials.jsonl`) that has not grown for this long is killed and requeued (1800); **before this version it was the age of the `heartbeat` file** |
| `first_trial_timeout_s` | the same for a run directory that has no journal line yet (10800) |
| `startup_timeout_s` | the same for a `bopac-run` job whose log names no run directory yet (3600) |
| `term_grace_s` | a process of a killed job that is still alive this long after `SIGTERM` is reported (120) |
| `dead_host_s` | a host that stays unreachable this long loses its jobs, which are requeued (600) |
| `max_retries` | how often a job is requeued before it is `failed` (1) |

```yaml
hosts:
  node1: {slots: 8}
  node2: {slots: 8}
  gpu-node: {slots: 4, gpu: true}
max_load: 16
min_free_gb: 10
```

## How a job is placed

- A host offers `slots - (weights of the queue's jobs on it) - ext_weight x (bopac processes it did
  not start)` free slots. It is skipped while its 1-minute load is above `max_load` or the free
  disk is below `min_free_gb`; the host table shows `GUARD-SKIP`. A job goes to the eligible host
  with the most free slots; a job that does not fit anywhere waits and does not block later ones. A
  job heavier than a whole host still runs there when the host is idle.
- `hosts` pins a job to named hosts. A job that no host in the pool can ever take (a `hosts` name that is
  not in the pool, or a `gpu` job with no `gpu` host) stays pending with a note that says so.
- **GPU hosts.** Mark the hosts that have a CUDA build of the venv with `gpu: true`
  (`gpu-node: {slots: 4, gpu: true}`) and queue GPU work with `gpu: true` in the spec or
  `bopac-queue add --gpu`: such a job only goes to `gpu` hosts, while ordinary jobs may still use
  them. A GPU job has to name that CUDA venv's interpreter itself (`python:` in a config spec, or
  the command). The host table marks GPU hosts `(gpu)`.
- A job is requeued (up to `max_retries`) on a non-zero exit, a vanished process, a campaign that
  [stopped making progress](#stalled-jobs), or a host that stays unreachable. Only jobs the queue
  started are ever killed (cancel, stall); `cancel` of a running job sends `SIGTERM` to its process
  group, which `bopac-run` handles like Ctrl-C (the run is finalized as interrupted and its OCEAN
  interpreters are closed).
- The job's command runs detached on the host (`setsid nohup bash -c ...`, ssh lands in tcsh,
  hence `bash -c`), its output goes to `log` and its exit code to `<log>.exit`. The log is rewritten
  at every launch; the run directory shown for the job is read from its **last** `run_dir:` line
  (the newest one this attempt has named).
- ssh is called with `-x` and `LogLevel=ERROR`; the last ssh error of an unreachable host is shown in
  the host table.

## Stalled jobs

A running job is judged by the **progress of its campaign**: every tick the scheduler reads, on the
job's host, the **last** `run_dir:` line of the job's log (the newest run directory this attempt has
named) and the age of `trials.jsonl` there, the journal with one line per finished trial. A job is
stalled when the journal has not grown for too long; it is then sent `SIGTERM` (see
[below](#after-the-kill)) and requeued like any failure, with the reason in its note, for example
`stalled: journal of miller_gbw_20261020-101500 silent for 1923s (limit 1800s, heartbeat 12s old)`.

| situation | limit | default | why this long |
|---|---|---|---|
| the newest run directory has journal lines | `stall_timeout_s` | 30 min | one line per trial, written when a round is done. A plain-BO round at 800 trials takes 4 to 5 minutes and a batch-size-1 round with a slow model fit up to about 10, so half an hour is three times the slower of the two |
| it has none yet | `first_trial_timeout_s` | 3 h | the survey is simulated as **one** parallel batch and journalled when all of it is done, so the first line can be late: a 100-point survey with slow simulations takes well over 30 minutes. Counted from the run directory's creation (`status.json`). A hang costs at most this long on a host |
| the log names no run directory yet | `startup_timeout_s` | 1 h | imports, config, problem setup (the OCEAN interpreters of a `spec` problem). Counted from the start of the job; only `bopac-run` jobs (`--config`) are judged before they name a run directory |

- **The heartbeat decides nothing.** `<run>/heartbeat` is touched by a thread of the campaign
  process, which goes on beating when the main thread hangs, typically in an uninterruptible wait on
  a mount that does not answer (a process in state `D`). Its age is only quoted in the note: a
  stalled job whose heartbeat is a few seconds old is a live process that does nothing.
- **A job with many campaigns** (`scripts/random_search_forever.py` runs one chunk after another) is
  judged by the campaign it is in now, not by the first one it started, and needs no keep-alive. A
  chunk is one survey batch, so such a job should get a `first_trial_timeout_s` of the chunk time plus
  a margin instead of the three hours:
  `bopac-queue add --id rs --first-trial-timeout 3600 -- python -u scripts/random_search_forever.py ...`
- **No attempt counts as silent for longer than it has run**, so a log that names an old run
  directory cannot stall a job that has just started; a poll that was cut short (a `stat` that
  hangs on a dead mount) is not judged at all.
- **Not judged:** jobs that never name a run directory in their log (a plain command, the
  campaigns of a `--synthetic` arm, which write to their own log files) and `--repeat` jobs, whose
  children's lines carry a `[i/N]` tag. They run until they exit or are cancelled.
- **Changing the limits.** In the hosts file (pool-wide), as `bopac-queue run --stall-timeout S
  --first-trial-timeout S --startup-timeout S --term-grace S` (beats the hosts file for that
  scheduler), or for one job with `add --stall-timeout S ...` / the spec keys of the same names,
  which beat the pool's. `stall_timeout_s` keeps its name, so an existing hosts file loads; it now
  means journal silence, not heartbeat age.

!!! warning "Before you restart a scheduler that has jobs running"
    The new rule judges the jobs that are already running from its first tick. Run
    `bopac-queue run --dry-run` first (same `--state-dir` / `--hosts-file`): it polls every running job
    once, changes nothing and prints `[queue] <id>: stalled: ... -> pending (dry run)` for each job the
    limits would kill. Raise a limit, or give that job its own, before the real restart.

### After the kill

A stalled or cancelled job gets `SIGTERM` for its process group, which `bopac-run` handles like
Ctrl-C. Before that the queue notes the job's processes: the group and everything below its leader
by parent links, which also finds a child that started its own session (the chunks of
`random_search_forever.py`). `term_grace_s` later (120 s, a campaign needs a moment to close its OCEAN
interpreters) it asks the host again. A process that is still alive goes into the job's note, after
` | LEFTOVER: `, and into the scheduler's output, with its host and pid:

```
[queue] WARNING rs-miller: pid 4711(D) 4730(S) on node3 still alive 150s after SIGTERM (D = stuck in the kernel, e.g. on a dead mount); the queue does not SIGKILL, deal with it by hand
```

`D` is an uninterruptible wait, mostly I/O on a mount that does not answer; no signal, `SIGKILL`
included, takes effect before the mount does. The queue never escalates to `SIGKILL` itself: look at
the process on that host, and kill it by hand once it can die. The warning stays on the job when it is
requeued; `bopac-queue retry` clears the note. The check is made once; a host that does not answer is
asked again for an hour. Zombies do not count.

## Running the scheduler

```
bopac-queue run [--interval 30] [--once] [--dry-run] [--exit-when-idle]
                [--stall-timeout S] [--first-trial-timeout S] [--startup-timeout S] [--term-grace S]
bopac-queue status | hosts | cancel <id> | retry <id>
```

`run` ticks every `--interval` seconds (30): it polls the running jobs, dispatches pending ones and
prints the host table. `--once` does one tick, `--dry-run` (which implies `--once`) prints what it
*would* launch and which running jobs it would [stall](#stalled-jobs), and changes nothing (it only
reads over ssh), `--exit-when-idle` stops when nothing is pending or running
(otherwise it keeps polling). Ctrl-C or `SIGTERM` stop the scheduler only: running jobs keep going and a
new `run` adopts them. `retry` puts a failed or cancelled job back (attempt counter reset);
`hosts` probes the pool once.

```
$ bopac-queue --state-dir queue_demo --hosts-file hosts.yaml add --id demo-syn --synthetic ackley4_d25:random:0:30
queued: demo-syn
$ bopac-queue --state-dir queue_demo --hosts-file hosts.yaml run --dry-run
[dry-run] would launch demo-syn (weight 1) on local: cd /path/to/bopac && python -u scripts/synthetic_study.py --problems ackley4_d25 --arms random --seeds 0 --trials 30 --survey 4d --workers 1 --threads-per-worker 2 --out results/syn_ackley4_d25_random_s0
```

(The first line of the `--dry-run` output, with the checkout and interpreter paths shortened; the
host table follows as in the quick start.) Every tick runs under the state file's lock, so two
schedulers never start the same job, but each one uses its *own* hosts file: a forgotten second
`bopac-queue run` with another (or the default) pool launches your pending jobs on those hosts. Run
exactly one scheduler per state directory and look for strays with `ps -u $USER | grep campaign_queue`.

## The Queue tab

`bopac-board` has a **Queue** tab (`/queue`): the host table (load, free disk, slots used, guard
status; press *Probe hosts*, the result is cached, the page never probes by itself), the job list with
cancel / retry per job and a link to each run, a **Log** button per job that opens its output in a
popup like the Launch page's (last 500 lines, adjustable; *follow* refreshes a running job and stays
at the end, plus wrap, to top, copy; the log file is read from the shared home, no ssh), and forms to
add a synthetic arm (`PROBLEM:ARM:SEED:TRIALS[:SURVEY]`, e.g. `ackley4_d25:random:2:100`, checked like `--synthetic` above) or a raw command. The New tab has **Add to queue**
(with an optional seed) next to Launch: it queues the saved config instead of launching it locally.
The Launch page (`/launch`) has the same button: it queues the form's request (config, trials,
survey, seed, threads, batch size) with the chosen host as a host constraint; the weight comes from
the config's `spectre_workers` / `ocean_workers` (see the note above), and `repeat > 1` is
not queued (add one job per seed).

The tab only reads and writes `state.json` (override the directory with `BOPAC_QUEUE_DIR`); it does
not run the scheduler. `bopac-queue run` touches `scheduler.heartbeat` every tick (its content is the
tick interval), and the tab warns "Scheduler not running" when the file is older than three
intervals plus a minute.

## State files

`<state dir>/state.json` (every job with status `pending`, `running`, `done`, `failed` or
`cancelled`, host, pid, run directory, retries, note), `lock` (an `flock` that serialises
`add` / `cancel` / the scheduler's writes), `scheduler.heartbeat` and `logs/<id>.log`. A job also
carries its own limits (`timeouts`) and, from a kill until `term_grace_s` later, the processes to look
for again (`reap`); both are written only when set. A state file from before the progress rule loads
without any change (the poll reads the same log and run directory, and no field is required), and one
written by a newer version with fields an older scheduler does not know is still readable; delete
`state.json` to forget everything (running jobs are not stopped by that).

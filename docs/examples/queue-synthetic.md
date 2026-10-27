# Queue a synthetic job

[`bopac-queue`](../queue.md) runs jobs on a pool of hosts. This walk-through uses a pool of one (this machine) and a
synthetic study arm, so it needs no ssh, no simulator and takes about two minutes. Run from the repository root; the
state goes to `queue_demo/` (delete it afterwards).

## The pool

[`docs/examples/queue_hosts.yaml`](queue_hosts.yaml):

```yaml
hosts:
  local: {slots: 4}
max_load: 1000      # the guards would otherwise skip a busy machine
min_free_gb: 0
ext_weight: 0       # do not charge slots for other bopac processes on this machine
scratch: .
```

`local` is the host the scheduler runs on and is reached without ssh. The guards (`max_load`, `min_free_gb`) are relaxed
because they would otherwise skip a busy machine; a real pool names its hosts and keeps them.

## Add a job, look at it, dry-run it

```
$ bopac-queue --state-dir queue_demo --hosts-file docs/examples/queue_hosts.yaml add --id syn-random-s0 --synthetic ackley4_d25:random:0:20 --out results_synthetic/queue_demo
queued: syn-random-s0
$ bopac-queue --state-dir queue_demo --hosts-file docs/examples/queue_hosts.yaml status
id                           status    host      w try  note
syn-random-s0                pending   -         1   0  
$ bopac-queue --state-dir queue_demo --hosts-file docs/examples/queue_hosts.yaml run --dry-run
[dry-run] would launch syn-random-s0 (weight 1) on local: cd /path/to/bopac && python -u scripts/synthetic_study.py --problems ackley4_d25 --arms random --seeds 0 --trials 20 --survey 4d --workers 1 --threads-per-worker 2 --out results_synthetic/queue_demo
08:14:21 pending 0  running 1
hosts: local ✅
HOST           LOAD     FREE DISK  PROCS                              FREE SLOTS
local          15.9        2.2 GB  1 (queue 1, other 0)               3/4
```

`--synthetic PROBLEM:ARM:SEED:TRIALS` is one arm of `scripts/synthetic_study.py`: the problem `ackley4_d25` (a 4-dimensional
Ackley function embedded in 25 dimensions), the arm `random` (random dropout; `plain`, `turbo`, `plain_old`, ... are the others,
see `ARMS` in that script), seed 0, 20 BO trials after a survey of `4d` = 100 points. `--dry-run` prints the command line that would run
and which host it would go to, and changes nothing (the checkout and interpreter paths are shortened above). The host table
shows the dry-run's pretend job as `queue 1`.

## Run it for real

```
$ bopac-queue --state-dir queue_demo --hosts-file docs/examples/queue_hosts.yaml run --exit-when-idle --interval 20
[queue] syn-random-s0 -> local pid 581447
08:14:25 pending 0  running 1
hosts: local ✅
HOST           LOAD     FREE DISK  PROCS                              FREE SLOTS
local          15.9        2.2 GB  2 (queue 1, other 1)               3/4
08:14:45 pending 0  running 1
...
08:16:05 pending 0  running 0
hosts: local ✅
HOST           LOAD     FREE DISK  PROCS                              FREE SLOTS
local           7.8        2.2 GB  0 (queue 0, other 0)               4/4
$ bopac-queue --state-dir queue_demo --hosts-file docs/examples/queue_hosts.yaml status
id                           status    host      w try  note
syn-random-s0                done      local     1   0  exit 0
$ cat queue_demo/logs/syn-random-s0.log
1 job(s) to run, 0 already finished (skipped), 1 worker(s)
  done    ackley4_d25/random/seed0  (86s)  -> results_synthetic/queue_demo/ackley4_d25_f_20261015-081431

1/1 campaign(s) finished without error.
$ cat queue_demo/logs/syn-random-s0.log.exit
0
```

(The load and PID are the machine's; one line per 20 s tick is cut at `...`.) Every tick the scheduler polls its running jobs (over ssh for a remote host),
starts what fits and prints the host table; `--exit-when-idle` stops it once nothing is pending or running. What
the queue keeps in `queue_demo/`:

| file | |
|---|---|
| `state.json` | every job with its status, host, pid, retries and note |
| `logs/<id>.log` | the job's output; the board's Queue tab shows it in a popup (*Log*) |
| `logs/<id>.log.exit` | its exit code (`0` = `done`; anything else requeues the job up to `max_retries`) |
| `scheduler.heartbeat` | touched every tick; the board warns *Scheduler not running* when it is stale |
| `lock` | an `flock` that serialises `add` / `cancel` and the scheduler |

The job's results are a normal results directory (`results_synthetic/queue_demo/ackley4_d25_f_...`), so
[the board](../board.md) and [Read the results](read-results.md) apply as they are.

## The same in the board

```
$ BOPAC_QUEUE_DIR=queue_demo bopac-board --results results_synthetic --port 6007
```

shows the job on the **Queue** tab (`/queue`): host table (press *Probe hosts*), the job with *Log*, *Cancel* and *Retry*, and
forms to add another arm or a command. The tab only reads and writes `queue_demo/state.json`; `bopac-queue run` is
the scheduler. Checked here without a browser: the page's store reads the job as `done` on `local` and reports the
scheduler as alive while its heartbeat is fresh.

## Clean up

```
$ rm -r queue_demo results_synthetic/queue_demo
```

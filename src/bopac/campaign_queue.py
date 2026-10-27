"""`bopac-queue`: a thin campaign queue run on one master host.

Dispatches every kind of run (config+seed campaigns, synthetic-study arms, any shell command)
to a pool of worker hosts over ssh as soon as a host has free capacity, so each host only
simulates a few campaigns at once. No daemon DB: the state is one JSON file (default
`~/.cache/bopac/queue/state.json`, written atomically, re-read every tick, so the scheduler is
restart-safe and `add` / `cancel` work while it runs).

Capacity is counted in simulator workers (`weight` of a job, `slots` of a host). Bopac processes
on a host that this queue did not start are counted too (`ext_weight` each). A host is skipped
while its 1-min load or free disk violates the guards. Only runs started by the queue are ever
killed (on cancel, or when their campaign stops making progress: the journal `trials.jsonl` of the
newest run directory the job's log names has not grown for too long; the campaign's heartbeat
thread proves nothing, a hung main thread keeps it alive). A process that survives the SIGTERM
(a D state on a dead mount) is reported with its host and pid, never killed harder.

The ssh layer is the injectable `Runner`: `(host, bash_script, timeout) -> (rc, stdout)`.
"""
from __future__ import annotations

import argparse
import difflib
import fcntl
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from bopac.config import load_config, resolve_survey

Runner = Callable[[str, str, float], tuple[int, str]]

#: the progress limits (seconds) of `PoolCfg`; a job may carry its own value of the first three
TIMEOUT_KEYS = ("stall_timeout_s", "first_trial_timeout_s", "startup_timeout_s", "term_grace_s")
JOB_TIMEOUT_KEYS = TIMEOUT_KEYS[:3]
#: tag in a job's note for processes of a killed job that are still alive (kept by `_set_note`)
LEFTOVER = " | LEFTOVER: "
#: a leftover check whose host never answers is dropped after this long
LEFTOVER_GIVE_UP_S = 3600.0

STATE_DIR = Path("~/.cache/bopac/queue").expanduser()
HOSTS_FILE = Path("~/.config/bopac/queue_hosts.yaml").expanduser()
# -x: no X11 forwarding (an inherited DISPLAY=localhost:N makes every ssh print
# "connect localhost port 60NN: Connection refused" when that forward is dead)
SSH_OPTS = ["-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ForwardX11=no",
            "-o", "LogLevel=ERROR"]
PENDING, RUNNING, DONE, FAILED, CANCELLED = "pending", "running", "done", "failed", "cancelled"
_PS = (r"ps -eo pid=,args= | grep -E '[p]ython[0-9.]* .*(bopac\.cli|synthetic_study\.py)'"
       r" | grep -v 'bash -c' | wc -l")


# -- ssh ---------------------------------------------------------------------------------

#: last ssh stderr line per host that failed (e.g. "Connection refused"), for the host status line
SSH_ERR: dict[str, str] = {}


def ssh_runner(host: str, script: str, timeout: float = 45.0) -> tuple[int, str]:
    """Run a bash script on `host` (ssh lands in tcsh, hence `bash -c`); a host that is this
    machine or `local` runs it directly. rc 124 = timeout (the script may still have run)."""
    if host == "local" or host == socket.gethostname().split(".")[0]:
        cmd = ["bash", "-c", script]
    else:
        cmd = ["ssh", *SSH_OPTS, host, "bash -c " + shlex.quote(script)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False,
                           stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode()
        SSH_ERR[host] = "timed out"
        return 124, out
    except OSError as exc:   # no ssh binary, fork failure
        SSH_ERR[host] = str(exc)
        return 255, ""
    if p.returncode == 255:   # ssh's own failure: refused, no route, auth, host key ...
        lines = [ln.strip() for ln in p.stderr.splitlines() if ln.strip()]
        SSH_ERR[host] = lines[-1] if lines else "ssh failed"
    else:
        SSH_ERR.pop(host, None)
    return p.returncode, p.stdout


def _kv(out: str) -> dict[str, str]:
    d: dict[str, str] = {}
    for line in out.splitlines():
        k, sep, v = line.partition("=")
        if sep and k.isupper():
            d[k] = v.strip()
    return d


# -- config ------------------------------------------------------------------------------

@dataclass
class HostCfg:
    name: str
    slots: int = 24          # simulator workers (about 3 campaigns of 8)
    gpu: bool = False        # has a CUDA build of the venv: the only hosts a `gpu` job may use


@dataclass
class PoolCfg:
    # without a hosts file the queue runs on this machine (`local`)
    hosts: list[HostCfg] = field(default_factory=lambda: [HostCfg("local")])
    max_load: float = 24.0        # skip a host above this 1-min load
    min_free_gb: float = 5.0      # skip a host below this free space in `scratch`
    scratch: str = "~"
    ext_weight: int = 8           # slots charged per bopac process the queue did not start
    # progress limits of a running job (kill + requeue), see `Scheduler._stalled`; a job may
    # override each one (`Job.timeouts`)
    stall_timeout_s: float = 1800.0        # journal of the newest run dir silent this long
    first_trial_timeout_s: float = 10800.0  # run dir without any journal line this long (survey)
    startup_timeout_s: float = 3600.0      # campaign job that names no run dir this long
    term_grace_s: float = 120.0       # a process alive this long after SIGTERM is reported
    dead_host_s: float = 600.0        # host unreachable this long: requeue its jobs
    max_retries: int = 1

    @classmethod
    def load(cls, path: Path | None) -> PoolCfg:
        p = Path(path) if path else HOSTS_FILE
        if not p.exists():
            return cls()
        raw = yaml.safe_load(p.read_text()) or {}
        cfg = cls()
        for k, v in raw.items():
            if k == "hosts":
                if isinstance(v, list):
                    cfg.hosts = [HostCfg(h) if isinstance(h, str) else HostCfg(**h) for h in v]
                else:
                    cfg.hosts = [HostCfg(n, **(o or {})) for n, o in v.items()]
            elif hasattr(cfg, k):
                setattr(cfg, k, v)
            else:
                raise ValueError(f"unknown key {k!r} in {p}")
        for k in TIMEOUT_KEYS:
            if not float(getattr(cfg, k)) > 0:
                raise ValueError(f"{k} must be > 0 seconds, got {getattr(cfg, k)!r} in {p}")
        return cfg


# -- jobs and state ----------------------------------------------------------------------

@dataclass
class Job:
    id: str
    command: list[str]
    cwd: str
    weight: int = 1
    hosts: list[str] = field(default_factory=list)   # empty = any
    gpu: bool = False                                # needs a host with `gpu: true`
    env: dict[str, str] = field(default_factory=dict)
    log: str = ""
    status: str = PENDING
    host: str | None = None
    pid: int | None = None
    run_dir: str | None = None
    retries: int = 0
    started: float | None = None
    last_seen: float | None = None   # last time the host answered a poll for this job
    note: str = ""
    cancel: bool = False
    #: this job's own progress limits (keys of `JOB_TIMEOUT_KEYS`), else the pool's
    timeouts: dict[str, float] = field(default_factory=dict)
    #: the processes of a job the queue killed, to be checked again after `term_grace_s`:
    #: `{host, at, procs}` (empty once checked)
    reap: dict[str, Any] = field(default_factory=dict)

    @property
    def exit_file(self) -> str:
        return self.log + ".exit"

    @property
    def is_campaign(self) -> bool:
        """A single `bopac-run` campaign: it names its run directory in the log, so one that never
        does is stuck. (`--repeat` relays its children's lines tagged `[i/N]`, which the poll does
        not read; any other kind of job is not judged before it names a run directory.)"""
        return ("--repeat" not in self.command
                and any(c == "bopac.cli" or Path(c).name == "bopac-run" for c in self.command))


_JOB_FIELDS = {f.name for f in fields(Job)}


def _job_dict(j: Job) -> dict[str, Any]:
    """The JSON form of a job. `gpu`, `timeouts` and `reap` are written only when set, so a state
    file without such jobs still loads in a scheduler that predates the fields."""
    d = asdict(j)
    for key in ("gpu", "timeouts", "reap"):
        if not d[key]:
            del d[key]
    return d


def config_weight(cwd: str, config: str) -> int:
    """The simulator workers a config job runs: the larger of `spectre_workers` and `ocean_workers`
    of the config as `bopac-run` loads it (`extends:` layered in, `config` and the files it extends
    looked up under the job's code directory `cwd`), else 1. A config that cannot be read, parsed
    or resolved weighs 1; the campaign itself will say why."""
    p = Path(config) if Path(config).is_absolute() else Path(cwd) / config
    try:
        raw = load_config(p)
        counts = [raw[k] for k in ("spectre_workers", "ocean_workers")
                  if isinstance(raw.get(k), int) and not isinstance(raw.get(k), bool)]
    except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError):
        return 1
    return max([1, *counts])


def make_job(spec: dict[str, Any], state_dir: Path = STATE_DIR) -> Job:
    """Normalise a job spec: `command` (list|str), or `config` (+`args`, `seed`) which expands to
    a `bopac.cli --plain` run. `code_dir`/`cwd` is where it runs (default: current dir)."""
    spec = {k: v for k, v in spec.items() if v is not None}
    cwd = str(Path(spec.pop("code_dir", None) or spec.pop("cwd", None) or Path.cwd()).resolve())
    jid = str(spec.pop("id", None) or f"job-{int(time.time() * 1000) % 10**9:x}")
    env = {str(k): str(v) for k, v in (spec.pop("env", None) or {}).items()}
    config = spec.pop("config", None)
    cmd = spec.pop("command", None)
    weight = spec.pop("weight", None)
    if config:
        args = [str(a) for a in spec.pop("args", None) or []]
        if spec.get("seed") is not None:
            args += ["--seed", str(spec.pop("seed"))]
        python = spec.pop("python", None) or sys.executable
        cmd = [python, "-u", "-m", "bopac.cli", "--config", config, "--plain", *args]
        env.setdefault("PYTHONPATH", f"{cwd}/src")
        weight = weight or config_weight(cwd, config)
    if not cmd:
        raise ValueError("job needs `command` or `config`")
    if isinstance(cmd, str):
        cmd = ["bash", "-c", cmd]
    hosts = spec.pop("hosts", None) or []
    timeouts = {k: float(spec.pop(k)) for k in JOB_TIMEOUT_KEYS if k in spec}
    if any(not v > 0 for v in timeouts.values()):
        raise ValueError(f"{', '.join(timeouts)}: must be > 0 seconds")
    return Job(id=jid, command=[str(c) for c in cmd], cwd=cwd, weight=int(weight or 1),
               hosts=[hosts] if isinstance(hosts, str) else list(hosts),
               gpu=bool(spec.pop("gpu", False)), env=env, timeouts=timeouts,
               log=str(spec.pop("log", None) or Path(state_dir) / "logs" / f"{jid}.log"))


class Store:
    """The JSON state file; every mutation is read-modify-write under a file lock."""

    def __init__(self, state_dir: Path = STATE_DIR) -> None:
        self.dir = Path(state_dir)
        self.path = self.dir / "state.json"

    def load(self) -> list[Job]:
        try:
            return [Job(**{k: v for k, v in j.items() if k in _JOB_FIELDS})
                    for j in json.loads(self.path.read_text())]
        except (OSError, ValueError):
            return []

    def save(self, jobs: list[Job]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps([_job_dict(j) for j in jobs], indent=1))
        tmp.replace(self.path)

    @contextmanager
    def locked(self) -> Iterator[list[Job]]:
        """Yield the job list; it is saved on exit."""
        self.dir.mkdir(parents=True, exist_ok=True)
        with (self.dir / "lock").open("w") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            jobs = self.load()
            yield jobs
            self.save(jobs)

    def add(self, new: list[Job]) -> None:
        with self.locked() as jobs:
            have = {j.id for j in jobs}
            for j in new:
                if j.id in have:
                    raise ValueError(f"duplicate job id {j.id!r}")
                jobs.append(j)

    def retry(self, jid: str) -> str:
        """Put a failed / cancelled job back in the queue (attempt counter reset)."""
        with self.locked() as jobs:
            for j in jobs:
                if j.id == jid:
                    if j.status in (FAILED, CANCELLED):
                        j.status, j.retries, j.note, j.cancel = PENDING, 0, "", False
                    return j.status
        raise KeyError(jid)

    @property
    def heartbeat(self) -> Path:
        return self.dir / "scheduler.heartbeat"

    def beat(self, interval: float) -> None:
        """Scheduler liveness: the file's mtime, its content the tick interval."""
        self.dir.mkdir(parents=True, exist_ok=True)
        self.heartbeat.write_text(f"{interval}\n")

    def scheduler_alive(self, now: float | None = None) -> bool:
        """True while the last beat is younger than 3 tick intervals (+ 60 s)."""
        try:
            age = (now or time.time()) - self.heartbeat.stat().st_mtime
            return age < 3 * float(self.heartbeat.read_text() or 30) + 60
        except (OSError, ValueError):
            return False

    def cancel(self, jid: str) -> str:
        with self.locked() as jobs:
            for j in jobs:
                if j.id == jid:
                    if j.status == PENDING:
                        j.status = CANCELLED
                    elif j.status == RUNNING:
                        j.cancel = True   # the scheduler kills it (it started it)
                    return j.status
        raise KeyError(jid)


# -- scheduler ---------------------------------------------------------------------------

def launch_script(j: Job) -> str:
    envs = " ".join(f"{k}={shlex.quote(v)}" for k, v in j.env.items())
    inner = (f"cd {shlex.quote(j.cwd)} && env {envs} {shlex.join(j.command)}; "
             f"echo $? > {shlex.quote(j.exit_file)}")
    return (f"mkdir -p {shlex.quote(str(Path(j.log).parent))} && rm -f {shlex.quote(j.exit_file)}; "
            f"setsid nohup bash -c {shlex.quote(inner)} > {shlex.quote(j.log)} 2>&1 < /dev/null & "
            f"echo REMOTE_PID=$!")


def poll_script(j: Job) -> str:
    """What the scheduler asks a host about a running job: `ALIVE`, `EXIT` (once the exit file
    exists), then the files of the NEWEST run directory the log names (the log is rewritten at
    every launch, so that is the newest of this attempt; `tac` stops at the last `run_dir:` line
    without reading a log of tens of MB from the top) as ages in seconds on the host's clock, each
    only when the file exists: `TRIALS_AGE` (the journal), `STATUS_AGE`, `HB_AGE` (reported, never
    judged). `RUN_DIR` comes last and doubles as the end marker: a poll cut short by a `stat` that
    hangs on a dead mount has none, and `Scheduler._stalled` then judges nothing."""
    log = shlex.quote(j.log)
    return (
        f"cd {shlex.quote(j.cwd)} 2>/dev/null; "
        f"kill -0 {j.pid} 2>/dev/null && echo ALIVE=1 || echo ALIVE=0; "
        f"[ -f {shlex.quote(j.exit_file)} ] && echo EXIT=$(cat {shlex.quote(j.exit_file)}); "
        f"RD=$(tac {log} 2>/dev/null | grep -a -m1 '^run_dir: /' | cut -c10-); "
        f"if [ -n \"$RD\" ]; then "
        f"for f in trials.jsonl:TRIALS_AGE status.json:STATUS_AGE heartbeat:HB_AGE; do "
        f"m=$(stat -c %Y \"$RD/${{f%%:*}}\" 2>/dev/null) && "
        f"echo ${{f##*:}}=$(( $(date +%s) - m )); done; fi; "
        f"echo RUN_DIR=$RD")


#: the awk of both scripts below identifies a process by pid AND start time (`lstart`, whitespace
#: turned into `_`), so a pid that was reused since is not taken for the old process. No `!` in
#: either: the remote login shell is often tcsh, which has opinions about it
_AWK_TREE = (
    "{ pp[$1] = $2; pg[$1] = $3; s[$1] = $4 \"_\" $5 \"_\" $6 \"_\" $7 \"_\" $8; ids[n++] = $1 } "
    "END { for (i = 0; i < n; i++) if (ids[i] == root || pg[ids[i]] == root) keep[ids[i]] = 1; "
    "for (c = 1; c; ) { c = 0; for (i = 0; i < n; i++) { p = ids[i]; if (p in keep) continue; "
    "if (pp[p] in keep) { keep[p] = 1; c = 1 } } } "
    "for (p in keep) printf \"%s@%s \", p, s[p] }")
_AWK_ALIVE = (
    "BEGIN { n = split(want, w, \" \"); for (i = 1; i <= n; i++) W[w[i]] = 1 } "
    "$2 ~ /^Z/ { next } "
    "($1 \"@\" $3 \"_\" $4 \"_\" $5 \"_\" $6 \"_\" $7) in W { printf \"%s(%s) \", $1, $2 }")


def kill_script(pid: int) -> str:
    """SIGTERM a job's process group (what `bopac-run` handles like Ctrl-C) and its leader, after
    printing `TREE=pid@start ...`: the leader, its process group and everything below them by
    parent links. That list is taken first, while the links exist; a child that started its own
    session (the chunks of `random_search_forever.py`) is outside the group and only found so."""
    return (f"echo TREE=$(ps -eo pid=,ppid=,pgid=,lstart= | awk -v root={pid} '{_AWK_TREE}'); "
            f"kill -TERM -- -{pid} 2>/dev/null; kill -TERM {pid} 2>/dev/null; true")


def leftover_script(procs: list[str]) -> str:
    """Which of the `TREE` processes of a killed job are still alive (`SURVIVORS=pid(state) ...`,
    zombies do not count). Read-only."""
    want = shlex.quote(" ".join(procs))
    return f"echo SURVIVORS=$(ps -eo pid=,stat=,lstart= | awk -v want={want} '{_AWK_ALIVE}')"


def _age(kv: dict[str, str], key: str) -> float | None:
    """A file age the poll reported, in seconds, else None (not there, or not a number)."""
    try:
        return float(kv[key])
    except (KeyError, ValueError):
        return None


def _set_note(j: Job, text: str) -> None:
    """Set a job's note but keep a leftover-process warning: the one a human must still act on."""
    i = j.note.find(LEFTOVER)
    j.note = text + (j.note[i:] if i >= 0 else "")


class Scheduler:
    def __init__(self, store: Store, pool: PoolCfg, runner: Runner = ssh_runner, *,
                 dry_run: bool = False, clock: Callable[[], float] = time.time,
                 log: Callable[[str], None] = print) -> None:
        self.store, self.pool, self.run, self.dry = store, pool, runner, dry_run
        self.clock, self.say = clock, log
        self.down_since: dict[str, float] = {}

    # host health + load -------------------------------------------------------------------
    def probe(self, host: str) -> dict[str, float] | None:
        _, out = self.run(host, (
            f"echo LOAD=$(cut -d' ' -f1 /proc/loadavg); "
            f"echo FREE_GB=$(df -Pk {self.pool.scratch} | awk 'NR==2{{print $4/1048576}}'); "
            f"echo NPROC=$({_PS})"), 30.0)
        kv = _kv(out)
        try:
            return {"load": float(kv["LOAD"]), "free_gb": float(kv["FREE_GB"]),
                    "nproc": float(kv["NPROC"])}
        except (KeyError, ValueError):
            return None

    def host_free(self, h: HostCfg, jobs: list[Job], info: dict[str, float]) -> int | None:
        """Free slots, or None when a guard says skip this host."""
        mine = [j for j in jobs if j.status == RUNNING and j.host == h.name]
        if info["load"] > self.pool.max_load or info["free_gb"] < self.pool.min_free_gb:
            return None
        ext = max(0, int(info["nproc"]) - len(mine))
        return h.slots - sum(j.weight for j in mine) - ext * self.pool.ext_weight

    def host_table(self, jobs: list[Job]) -> list[dict[str, Any]]:
        """One row per host (probe over ssh): load, free disk, slots, guard status."""
        rows: list[dict[str, Any]] = []
        for h in self.pool.hosts:
            info = self.probe(h.name)
            if info is None:
                rows.append({"host": h.name, "up": False, "slots": h.slots, "gpu": h.gpu,
                             "error": SSH_ERR.get(h.name, "no answer")})
                continue
            fr = self.host_free(h, jobs, info)
            mine = sum(j.host == h.name and j.status == RUNNING for j in jobs)
            rows.append({"host": h.name, "up": True, "slots": h.slots, "gpu": h.gpu,
                         "load": info["load"],
                         "free_gb": info["free_gb"], "nproc": int(info["nproc"]), "mine": mine,
                         "free": fr, "guard": fr is None,
                         "used": None if fr is None else h.slots - fr})
        return rows

    # one tick -----------------------------------------------------------------------------
    def tick(self) -> list[Job]:
        if self.dry:
            jobs = self.store.load()
            self._poll(jobs)
            self._dispatch(jobs)
            return jobs
        with self.store.locked() as jobs:
            self._poll(jobs)
            self._dispatch(jobs)
        return jobs

    def _requeue(self, j: Job, why: str) -> None:
        _set_note(j, why)
        j.host = j.pid = j.started = j.last_seen = None
        j.cancel = False
        if j.retries >= self.pool.max_retries:
            j.status = FAILED
        else:
            j.retries += 1
            j.status = PENDING
        self.say(f"[queue] {j.id}: {why} -> {j.status}" + (" (dry run)" if self.dry else ""))

    def _kill(self, j: Job) -> None:
        """SIGTERM the job's process group and remember what ran under it, so that
        `_check_leftovers` can say what survived. Nothing harder is ever sent from here."""
        if not (j.host and j.pid) or self.dry:
            return
        _, out = self.run(j.host, kill_script(j.pid), 30.0)
        self.say(f"[queue] {j.id}: SIGTERM to process group {j.pid} on {j.host}")
        procs = _kv(out).get("TREE", "").split()
        if procs:
            j.reap = {"host": j.host, "at": self.clock(), "procs": procs}

    def _check_leftovers(self, jobs: list[Job], now: float) -> None:
        """Look again at the processes of every job killed `term_grace_s` ago, whatever the job is
        doing by now (cancelled, requeued, even started again). One that is still alive, typically
        in a D state on a dead mount, goes to the job's note and to the log with its host and pid
        for a human to deal with: the queue does not escalate to SIGKILL."""
        for j in jobs:
            r = j.reap
            if not r or now - r["at"] < self.pool.term_grace_s:
                continue
            kv = _kv(self.run(r["host"], leftover_script(r["procs"]), 30.0)[1])
            if "SURVIVORS" not in kv:   # the host did not answer: ask again, for a while
                if now - r["at"] > LEFTOVER_GIVE_UP_S:
                    j.reap = {}
                    self.say(f"[queue] {j.id}: gave up asking {r['host']} whether the processes "
                             f"it killed are gone")
                continue
            j.reap = {}
            if kv["SURVIVORS"]:
                msg = (f"pid {kv['SURVIVORS']} on {r['host']} still alive {now - r['at']:.0f}s "
                       f"after SIGTERM (D = stuck in the kernel, e.g. on a dead mount); the queue "
                       f"does not SIGKILL, deal with it by hand")
                i = j.note.find(LEFTOVER)   # an older warning is replaced
                j.note = (j.note if i < 0 else j.note[:i]) + LEFTOVER + msg
                self.say(f"[queue] WARNING {j.id}: {msg}")

    def _stalled(self, j: Job, kv: dict[str, str], now: float) -> str | None:
        """Why the campaign of a running job counts as stalled, else None. Progress is the journal
        `trials.jsonl` of the NEWEST run directory the log names growing (a job that runs many
        campaigns, like `scripts/random_search_forever.py`, is judged by the one it is in now). The
        `heartbeat` is a thread that keeps beating while the main thread hangs, so it is reported
        in the note and decides nothing. Three limits, the job's own or the pool's:

        - `stall_timeout_s`: the journal (or `status.json`, which the finish rewrites) is this old;
        - `first_trial_timeout_s`: the run directory has no journal yet, which is normal for a
          while, as the survey is one parallel batch that is journalled when all of it is done;
        - `startup_timeout_s`: a `bopac-run` job has named no run directory (setup, imports).

        No attempt counts as silent for longer than it has run (`started`), and a poll without
        its end marker (`RUN_DIR`, see `poll_script`) is not judged."""
        if "RUN_DIR" not in kv:
            return None
        up = now - (j.started or now)
        trials, status = _age(kv, "TRIALS_AGE"), _age(kv, "STATUS_AGE")
        name = Path(kv["RUN_DIR"]).name
        if not name:
            if not j.is_campaign:
                return None
            idle, key, what = up, "startup_timeout_s", "no run directory named"
        else:
            idle = min([a for a in (trials, status) if a is not None] + [up])
            if trials is not None:
                key, what = "stall_timeout_s", f"journal of {name} silent"
            else:
                key, what = "first_trial_timeout_s", f"no journal line in {name}"
        limit: float = j.timeouts[key] if key in j.timeouts else getattr(self.pool, key)
        if idle <= limit:
            return None
        hb = _age(kv, "HB_AGE")
        beat = "" if hb is None else f", heartbeat {hb:.0f}s old"
        return f"stalled: {what} for {idle:.0f}s (limit {limit:.0f}s{beat})"

    def _poll(self, jobs: list[Job]) -> None:
        now = self.clock()
        if not self.dry:
            self._check_leftovers(jobs, now)
        for j in jobs:
            if j.status != RUNNING or not j.host:
                continue
            if j.cancel:
                self._kill(j)
                j.status, j.cancel = CANCELLED, False
                _set_note(j, "cancelled")
                continue
            _, out = self.run(j.host, poll_script(j), 45.0)
            kv = _kv(out)
            if "ALIVE" not in kv:   # ssh failed / host unreachable
                first = self.down_since.setdefault(j.host, now)
                if now - first > self.pool.dead_host_s:
                    self._requeue(j, f"host {j.host} unreachable")
                continue
            self.down_since.pop(j.host, None)
            j.last_seen = now
            if kv.get("RUN_DIR"):
                j.run_dir = kv["RUN_DIR"]
            if "EXIT" in kv:
                if kv["EXIT"] == "0":
                    j.status = DONE
                    _set_note(j, "exit 0")
                else:
                    self._requeue(j, f"exit {kv['EXIT']}")
            elif kv["ALIVE"] == "0":
                self._requeue(j, "process vanished without exit code")
            else:
                why = self._stalled(j, kv, now)
                if why is not None:
                    self._kill(j)
                    self._requeue(j, why)

    def _dispatch(self, jobs: list[Job]) -> None:
        pending = [j for j in jobs if j.status == PENDING]
        if not pending:
            return
        free: dict[str, int | None] = {}
        for h in self.pool.hosts:
            info = self.probe(h.name)
            if info is None:
                self.down_since.setdefault(h.name, self.clock())
                free[h.name] = None
                continue
            self.down_since.pop(h.name, None)
            free[h.name] = self.host_free(h, jobs, info)
        for j in pending:   # queue order; a job that fits nowhere does not block later ones
            elig = [h for h in self.pool.hosts
                    if (not j.hosts or h.name in j.hosts) and (h.gpu or not j.gpu)]
            if not elig:   # never schedulable as configured: say so instead of waiting silently
                want = ", ".join(([f"hosts {j.hosts}"] if j.hosts else []) + (["gpu"] * j.gpu))
                _set_note(j, f"no host in the pool matches ({want})")
                continue
            if j.note.startswith("no host in the pool"):
                _set_note(j, "")
            cands = [h for h in elig if self._fits(j, h, jobs, free)]
            if not cands:
                continue
            h = max(cands, key=lambda c: free[c.name] or 0)   # most free capacity first
            if self.dry:
                self.say(f"[dry-run] would launch {j.id} (weight {j.weight}) on {h.name}: "
                         f"cd {j.cwd} && {shlex.join(j.command)}")
                j.status, j.host = RUNNING, h.name   # in memory only: capacity for next jobs
                free[h.name] = (free[h.name] or 0) - j.weight
                continue
            pid = self._launch(j, h.name)
            if pid is None:
                why = f"launch on {h.name} failed"
                _set_note(j, why)
                j.retries += 1
                if j.retries > self.pool.max_retries:
                    j.status = FAILED
                self.say(f"[queue] {j.id}: {why}")
                continue
            j.status, j.host, j.pid = RUNNING, h.name, pid
            j.run_dir = None   # the previous attempt's run directory is not this one's progress
            j.started = j.last_seen = self.clock()
            free[h.name] = (free[h.name] or 0) - j.weight
            self.say(f"[queue] {j.id} -> {h.name} pid {pid}")

    @staticmethod
    def _fits(j: Job, h: HostCfg, jobs: list[Job], free: dict[str, int | None]) -> bool:
        f = free[h.name]
        if f is None:
            return False
        if f >= j.weight:
            return True
        # a job heavier than the whole host still runs there when the host is idle
        idle = not any(r.host == h.name and r.status == RUNNING for r in jobs)
        return idle and j.weight > h.slots and f > 0

    def _launch(self, j: Job, host: str) -> int | None:
        _, out = self.run(host, launch_script(j), 45.0)   # rc is not trusted (124 happens)
        kv = _kv(out)
        if kv.get("REMOTE_PID", "").isdigit():
            return int(kv["REMOTE_PID"])
        return None

    def loop(self, interval: float, *, once: bool = False, exit_when_idle: bool = False) -> None:
        while True:
            if not self.dry:
                self.store.beat(interval)
            jobs = self.tick()
            n = {s: sum(j.status == s for j in jobs) for s in (PENDING, RUNNING)}
            print(f"{time.strftime('%H:%M:%S')} pending {n[PENDING]}  running {n[RUNNING]}\n"
                  f"{_fmt_hosts(self.host_table(jobs))}", flush=True)
            if once or (exit_when_idle and not any(n.values())):
                return
            time.sleep(interval)


# -- CLI ---------------------------------------------------------------------------------

def _fmt(jobs: list[Job]) -> str:
    rows = [f"{'id':28} {'status':9} {'host':8} {'w':>2} {'try':>3}  note"]
    rows += [f"{j.id[:28]:28} {j.status:9} {j.host or '-':8} {j.weight:>2} {j.retries:>3}  {j.note}"
             for j in jobs]
    return "\n".join(rows)


#: the script a `--synthetic` job runs, relative to the job's code dir
SYNTHETIC_SCRIPT = "scripts/synthetic_study.py"
SYNTHETIC_FORMAT = "PROBLEM:ARM:SEED:TRIALS[:SURVEY]"


def synthetic_registry(cwd: str | Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """`(problems, arms)` that `<cwd>/scripts/synthetic_study.py` accepts: its `ALL_PROBLEMS` and
    the keys of its `ARMS`. The script is the command the job runs, so it decides what is valid;
    at module level it imports the standard library only, so reading it stays cheap (no torch)."""
    path = Path(cwd) / SYNTHETIC_SCRIPT
    if not path.is_file():
        raise ValueError(f"{SYNTHETIC_SCRIPT} not found under {Path(cwd).resolve()}")
    name = "_bopac_synthetic_study"
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module   # a dataclass in the script looks its own module up
    try:
        # run the source, not an import: an import would write a .pyc into the code directory
        exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
        return tuple(module.ALL_PROBLEMS), tuple(module.ARMS)
    except Exception as exc:   # whatever the script does wrong is the message
        raise ValueError(f"cannot read the problems and arms of {path}: {exc}") from exc
    finally:
        sys.modules.pop(name, None)


def _one_of(kind: str, value: str, valid: tuple[str, ...]) -> None:
    if value in valid:
        return
    near = difflib.get_close_matches(value, valid, n=1)
    hint = f" Did you mean {near[0]!r}?" if near else ""
    raise ValueError(f"unknown {kind} {value!r}.{hint} Valid {kind}s: {', '.join(valid)}")


def parse_synthetic(text: str, cwd: str | Path) -> tuple[str, str, str, str, str]:
    """Check `PROBLEM:ARM:SEED:TRIALS[:SURVEY]` for the study script under `cwd` and return
    `(problem, arm, seed, trials, survey)` as the command line wants them (survey defaults to
    `4d`). Raises `ValueError` with the reason: a typo is refused here, not found out by a job that
    starts on a worker host and fails."""
    parts = [f.strip() for f in text.strip().split(":")]
    if len(parts) not in (4, 5) or not all(parts):
        raise ValueError(f"expected {SYNTHETIC_FORMAT}, e.g. ackley4_d25:random:2:100 "
                         f"(a problem and an arm of {SYNTHETIC_SCRIPT}, one seed, BO trials)")
    problem, arm, seed, trials, *rest = parts
    survey = rest[0] if rest else "4d"
    try:
        numbers_ok = int(seed) >= 0 and int(trials) >= 1
    except ValueError:
        numbers_ok = False
    if not numbers_ok:
        raise ValueError(f"SEED must be a whole number >= 0 and TRIALS one >= 1, "
                         f"got {seed!r} and {trials!r}")
    try:
        resolve_survey(survey, 1)
    except ValueError as exc:
        raise ValueError(f"SURVEY: {exc}") from None
    problems, arms = synthetic_registry(cwd)
    _one_of("problem", problem, problems)
    _one_of("arm", arm, arms)
    return problem, arm, str(int(seed)), str(int(trials)), survey


def _specs_from_args(a: argparse.Namespace) -> list[dict[str, Any]]:
    if a.file:
        raw = Path(a.file).read_text()
        if Path(a.file).suffix == ".jsonl":
            specs = [json.loads(ln) for ln in raw.splitlines() if ln.strip().startswith("{")]
        else:
            specs = yaml.safe_load(raw)
        return specs if isinstance(specs, list) else specs["jobs"]
    base: dict[str, Any] = {"id": a.id, "cwd": a.cwd, "weight": a.weight, "hosts": a.host,
                            "gpu": getattr(a, "gpu", False) or None,
                            **{k: getattr(a, k, None) for k in JOB_TIMEOUT_KEYS}}
    if a.config:
        return [{**base, "config": a.config, "seed": a.seed, "args": a.extra}]
    if a.synthetic:   # PROBLEM:ARM:SEED:TRIALS[:SURVEY]  (survey defaults to 4d)
        p, arm, seed, trials, survey = parse_synthetic(a.synthetic, a.cwd or ".")
        out = a.out or f"results/syn_{p}_{arm}_s{seed}"
        cmd = [sys.executable, "-u", "scripts/synthetic_study.py", "--problems", p, "--arms", arm,
               "--seeds", seed, "--trials", trials, "--survey", survey, "--workers", "1",
               "--threads-per-worker", "2", "--out", out]
        env = {"BOPAC_PLAIN": "1", "OMP_NUM_THREADS": "2",
               "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
               "PYTHONPATH": f"{Path(a.cwd or '.').resolve()}/src"}
        return [{**base, "id": a.id or f"syn_{p}_{arm}_s{seed}", "command": cmd, "env": env,
                 "weight": a.weight or 1}]
    if a.extra:
        return [{**base, "command": a.extra}]
    raise SystemExit("add: give --config, --synthetic, --file or a command after --")


def _fmt_hosts(rows: list[dict]) -> str:
    out = ["hosts: " + "  ".join(
        f"{r['host']}{' (gpu)' if r.get('gpu') else ''} {'✅' if r['up'] else '❌'}" for r in rows)]
    if rows:
        out.append(f"{'HOST':8} {'LOAD':>10}  {'FREE DISK':>12}  {'PROCS':<33}  FREE SLOTS")
    for r in rows:
        if not r["up"]:
            out.append(f"{r['host']:8} unreachable ({r.get('error', 'no answer')})")
            continue
        free = "GUARD-SKIP" if r["guard"] else f"{r['free']}/{r['slots']}"
        other = max(r["nproc"] - r["mine"], 0)
        procs = f"{r['nproc']} (queue {r['mine']}, other {other})"
        out.append(f"{r['host']:8} {r['load']:10.1f}  {r['free_gb']:9.1f} GB  {procs:<33}  {free}")
    return "\n".join(out)


_TIMEOUT_HELP = {
    "stall_timeout_s": "journal of the newest run directory silent this long",
    "first_trial_timeout_s": "run directory without any journal line this long",
    "startup_timeout_s": "bopac-run job that names no run directory this long",
    "term_grace_s": "a process alive this long after SIGTERM is reported",
}


def _seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not value > 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of seconds > 0")
    return value


def _timeout_flags(parser: argparse.ArgumentParser, keys: tuple[str, ...], whose: str) -> None:
    """`--stall-timeout S` etc. for `keys`, stored under the key's name."""
    for k in keys:
        flag = "--" + k.removesuffix("_s").replace("_", "-")
        parser.add_argument(flag, dest=k, type=_seconds, metavar="S",
                            help=f"{whose} limit: {_TIMEOUT_HELP[k]} (seconds)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bopac-queue",
                                 description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--state-dir", type=Path, default=STATE_DIR)
    ap.add_argument("--hosts-file", type=Path, default=None, help=f"default {HOSTS_FILE}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("add", help="enqueue: --config X [--seed N] [-- bopac args], "
                       "--synthetic PROBLEM:ARM:SEED:TRIALS[:SURVEY], --file jobs.yaml|jsonl, "
                       "or -- CMD...")
    for flag in ("--id", "--config", "--synthetic", "--out", "--file"):
        s.add_argument(flag)
    s.add_argument("--seed", type=int)
    s.add_argument("--cwd", help="code dir (default: current)")
    s.add_argument("--weight", type=int, help="simulator workers (default: from config, else 1)")
    s.add_argument("--host", action="append", help="restrict to this host (repeatable)")
    s.add_argument("--gpu", action="store_true", help="only run on hosts marked `gpu: true`")
    _timeout_flags(s, JOB_TIMEOUT_KEYS, "this job's")
    s.add_argument("extra", nargs="*")
    r = sub.add_parser("run", help="scheduler loop (safe to restart)")
    r.add_argument("--interval", type=float, default=30.0)
    r.add_argument("--once", action="store_true", help="one tick, then exit")
    r.add_argument("--dry-run", action="store_true",
                   help="print launches and the stalls it would kill, change nothing")
    r.add_argument("--exit-when-idle", action="store_true",
                   help="stop when nothing is pending or running (default: keep polling)")
    _timeout_flags(r, TIMEOUT_KEYS, "the pool's")
    sub.add_parser("status", help="list jobs")
    c = sub.add_parser("cancel", help="cancel a pending job / kill a running one it started")
    c.add_argument("id")
    rt = sub.add_parser("retry", help="requeue a failed / cancelled job")
    rt.add_argument("id")
    sub.add_parser("hosts", help="probe hosts: load, disk, bopac processes, free slots")
    a = ap.parse_args(argv)
    store, pool = Store(a.state_dir), PoolCfg.load(a.hosts_file)
    if a.cmd == "add":
        try:
            new = [make_job(sp, store.dir) for sp in _specs_from_args(a)]
        except ValueError as exc:
            raise SystemExit(f"add: {exc}") from exc
        store.add(new)
        print("queued: " + ", ".join(j.id for j in new))
    elif a.cmd == "status":
        print(_fmt(store.load()))
    elif a.cmd == "retry":
        print(f"{a.id}: {store.retry(a.id)}")
    elif a.cmd == "cancel":
        print(f"{a.id}: {store.cancel(a.id)}")
    elif a.cmd == "hosts":
        print(_fmt_hosts(Scheduler(store, pool).host_table(store.load())))
    else:
        for k in TIMEOUT_KEYS:   # the command line beats the hosts file
            if getattr(a, k) is not None:
                setattr(pool, k, getattr(a, k))
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            Scheduler(store, pool, dry_run=a.dry_run).loop(
                a.interval, once=a.once or a.dry_run, exit_when_idle=a.exit_when_idle)
        except KeyboardInterrupt:
            print("\nscheduler stopped; running jobs keep going, restart `run` to resume")
            return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

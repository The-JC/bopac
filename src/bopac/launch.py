"""Launching `bopac-run` campaigns: host distribution + detached launch/stop.

Shared by `bopac.cli` (`--repeat` fan-out over `.env.hosts`) and the board's
Launch page (`bopac.board.pages.launch`). Deliberately light on imports --
the board must not pull in `cli.py` (rich, Ax, ...).

Two ways to start something here:

  * the *blocking* helpers `cli._run_repeated` was built on (`remote_command`:
    ssh, background the remote python, echo its PID, wait) -- unchanged;
  * `launch(LaunchRequest)`: start one campaign (or one `--repeat` manager)
    *detached* -- `start_new_session` locally, `setsid nohup ... &` over ssh --
    log to `runs/launch_<id>.log`, and write a small JSON record under
    `runs/launches/` so a job can still be listed and stopped after the
    board restarts. A launched campaign is a plain `bopac-run` process, so it
    shows up on the Runs page through its own `status.json`; this module only
    tracks the *launch* (pid, host, log, which run directory it opened).

Safety: argv lists only (never a shell string, except the one quoted script
`remote_*_command` builds with `shlex`); only configs under `<root>/configs/`
launch; hosts must come from the configured pool; numbers are validated.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

# -- host distribution (`.env.hosts`, `cload`) --------------------------------

HOSTS_ENV_FILE = Path(".env.hosts")
HOSTS_ENV_VAR = "BOPAC_REPEAT_HOSTS"
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]


def read_env_var(path: Path, key: str) -> str | None:
    """The value of `key=...` in a simple `KEY=VALUE` env file (`#` comments
    and blank lines skipped) -- no `python-dotenv` dependency pulled in just
    for one variable in one file. `None` if the file or the key is absent."""
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        if k.strip() == key:
            return v.strip()
    return None


def candidate_hosts(path: Path = HOSTS_ENV_FILE) -> list[str]:
    """Comma-separated `BOPAC_REPEAT_HOSTS` from `.env.hosts` (gitignored,
    per-machine -- see the committed `.env.hosts.example` template), or `[]`
    when the file/var is absent, in which case `--repeat` stays local-only
    (today's behavior, unchanged).

    The process environment's `BOPAC_REPEAT_HOSTS` wins over the file when
    set -- that is how the board's Launch page hands a `--repeat` manager a
    chosen subset of the pool without editing `.env.hosts`."""
    raw = os.environ.get(HOSTS_ENV_VAR) or read_env_var(path, HOSTS_ENV_VAR)
    if not raw:
        return []
    return [h.strip() for h in raw.split(",") if h.strip()]


_CLOAD_LINE = re.compile(
    r"^(?P<host>\S+)\s+up .*load average:\s*(?P<l1>[\d.]+)\s+(?P<l5>[\d.]+)\s+(?P<l15>[\d.]+)"
)


def _warn(msg: str) -> None:
    print(msg)


def _cload_loads(pool: str | None = None, *, timeout: float = 15.0) -> dict[str, float]:
    """Short-hostname -> 5-minute load average, from `cload <pool>` (a
    site-local `rup`-based tool; not a bopac dependency, must already be on
    `PATH` -- see `.env.hosts.example`). The pool is the argument or
    `$BOPAC_LOAD_POOL`; with neither, nothing is asked and `{}` comes back
    (the ranking then keeps the list order). The 5-min average, not 1-min:
    smooths a momentary blip without going as stale as 15-min. `{}` (never
    raised) on any failure -- missing binary, timeout, unparseable output,
    or a pool member `cload` itself can't reach (its `rup: hostN: RPC:
    Unknown host` lines just don't match `_CLOAD_LINE` and are skipped) --
    so a broken `cload` degrades to "unknown load for everyone" rather than
    crashing `--repeat`; `rank_hosts_by_load` treats that the same as any
    other unranked host."""
    pool = pool or os.environ.get("BOPAC_LOAD_POOL")
    if not pool:
        return {}
    try:
        proc = subprocess.run(
            ["cload", pool], capture_output=True, text=True, timeout=timeout, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        _warn(f"  cload {pool} failed ({exc}) -- host load unknown, using list order")
        return {}
    loads: dict[str, float] = {}
    for line in proc.stdout.splitlines():
        m = _CLOAD_LINE.match(line.strip())
        if m:
            loads[m.group("host")] = float(m.group("l5"))
    return loads


def host_loads(hosts: list[str], *, timeout: float = 8.0) -> dict[str, float]:
    """5-minute load averages of just `hosts`, asked in parallel with `rup` (what `cload` runs
    for every host of the pool, one after another -- ~1 s each, longer when a
    host does not answer). Falls back to `cload` when `rup` is missing or reports nothing.
    Short hostname -> load; `{}` (never raised) when nothing could be read."""
    if not hosts or shutil.which("rup") is None:
        return _cload_loads()

    def one(host: str) -> tuple[str, float] | None:
        try:
            out = subprocess.run(["rup", short_host(host)], capture_output=True, text=True,
                                 timeout=timeout, check=False, stdin=subprocess.DEVNULL).stdout
        except (OSError, subprocess.TimeoutExpired):
            return None
        for line in out.splitlines():
            m = _CLOAD_LINE.match(line.strip())
            if m:
                return m.group("host"), float(m.group("l5"))
        return None

    with ThreadPoolExecutor(max_workers=min(16, len(hosts))) as pool:
        found = [r for r in pool.map(one, hosts) if r]
    return dict(found) if found else _cload_loads()


def short_host(host: str) -> str:
    """`node3.example.org` -> `node3` -- `cload`'s own report only ever uses
    the short name, but `.env.hosts`'s list (or `ssh`) may use either."""
    return host.split(".", 1)[0]


def rank_hosts_by_load(hosts: list[str], *, quiet: bool = False) -> list[str]:
    """`hosts` sorted ascending by `cload`'s 5-min load average. A host
    `cload` didn't report (unreachable, a different pool, or `cload` itself
    failed) sorts after every ranked host, in its original order, rather
    than being dropped -- an unknown load isn't a reason to take a host out
    of rotation, just to prefer it less than one with a real reading against
    it."""
    loads = _cload_loads()
    ranked = sorted(hosts, key=lambda h: loads.get(short_host(h), math.inf))
    if not quiet:
        for h in ranked:
            load = loads.get(short_host(h))
            print(f"  {h}: load {load:.2f}" if load is not None else f"  {h}: load unknown")
    return ranked


def remote_command(host: str, cwd: Path, python_bin: str, args: list[str]) -> list[str]:
    """`ssh` argv that runs `args` (a `python -u -m bopac.cli ...` command
    line, already built by the caller) on `host`, from the *same* repo path
    (`.env.hosts.example` documents the shared-NFS assumption this relies
    on) with the *same* venv interpreter (`python_bin` is `sys.executable`,
    already an absolute path valid on every host in the pool).

    Backgrounds the remote python (`&`) and echoes its PID
    (`REMOTE_PID:<pid>`, parsed by `_pump_child`) *before* blocking on it
    (`wait $pid`) -- so a Ctrl-C in the parent can `ssh host kill -INT <pid>`
    the *actual* remote process directly (see `_interrupt_children`), rather
    than relying on the local `ssh` client's own exit to somehow reach it.
    It doesn't, reliably: confirmed the hard way once already (a `SIGTERM`
    to the parent `bopac-run` wrapper left every child running; had to `kill`
    each child PID directly) -- that was a *local* child, and a non-pty
    `ssh` connection dropping is, if anything, even less reliable about
    taking the remote process down with it.

    `bash -lc` as the remote interpreter regardless of the login shell `ssh`
    would otherwise hand the command line to (`tcsh` on this pool, per
    `docs/agents/handoff.md`) -- `$!`/`wait $pid` need POSIX job-control
    semantics `tcsh` doesn't share.

    The script goes to `ssh` as ONE quoted word (``"bash -lc '<script>'"``).
    `ssh` joins its remote-command arguments with spaces and hands the line
    to the remote *login* shell, so passing ``bash``, ``-lc``, ``<script>``
    as separate words (as this did until 2026-09-29) let tcsh split the
    script: ``bash -lc cd <repo>`` only changed directory inside a throwaway
    bash, tcsh then started python itself in the home directory
    (``FileNotFoundError: configs/<name>.yaml``) and choked on ``pid=$!``
    (``pid=<n>: Command not found``). Non-interactive tcsh does no history
    expansion, so the ``$!`` inside the single quotes is safe (verified
    against the pool).
    """
    script = (
        f"cd {shlex.quote(str(cwd))} && "
        f"{shlex.quote(python_bin)} -u -m bopac.cli {shlex.join(args)} & "
        f"pid=$!; echo REMOTE_PID:$pid; wait $pid"
    )
    return ["ssh", *SSH_OPTS, host, "bash -lc " + shlex.quote(script)]


def remote_detached_command(
    host: str, cwd: Path, python_bin: str, args: list[str], log_path: Path
) -> list[str]:
    """Like `remote_command`, but the remote python is fully detached
    (`setsid nohup`, stdin from /dev/null, output to `log_path` on the shared
    filesystem) and the ssh call returns as soon as it has echoed
    `REMOTE_PID:<pid>` -- for a launcher that must not stay connected."""
    script = (
        f"cd {shlex.quote(str(cwd))} && "
        f"setsid nohup {shlex.quote(python_bin)} -u -m bopac.cli {shlex.join(args)} "
        f"> {shlex.quote(str(log_path))} 2>&1 < /dev/null & "
        f"echo REMOTE_PID:$!"
    )
    return ["ssh", *SSH_OPTS, host, "bash -lc " + shlex.quote(script)]


# -- launch requests -----------------------------------------------------------

_SURVEY = re.compile(r"^\s*(\d+|\d+(?:\.\d+)?\s*\*?\s*[dD])\s*$")
_REMOTE_PID_RE = re.compile(r"REMOTE_PID:(\d+)")
_RUN_DIR_RE = re.compile(r"run_dir: (\S+)")
LAUNCH_DIR = "runs/launches"


class LaunchError(ValueError):
    """A launch request that is invalid (bad config path, unknown host, ...)."""


@dataclass
class LaunchRequest:
    """What the Launch page / a caller asks for. `None` = take it from the
    config. `host` None = run on this machine; `hosts` (only with
    `repeat > 1`) = the subset of the pool the `--repeat` manager spreads
    its children over (None = whatever `.env.hosts` says)."""

    config: str
    trials: int | None = None
    survey: int | str | None = None
    seed: int | None = None
    threads: int | None = None
    batch_size: int | None = None
    repeat: int = 1
    host: str | None = None
    hosts: list[str] | None = None
    fix: dict[str, float] = field(default_factory=dict)
    #: run ONE point through `evaluate()` (`bopac-run --eval`) and write the result
    #: as JSON to `json_out` (a path under `<root>/runs/`) instead of a campaign
    eval_only: bool = False
    json_out: str | None = None
    #: name of the batch the runs of a `--repeat` launch are grouped under on the board (default:
    #: `repeat_<timestamp>-<random>`); experiments use it to keep their arms apart
    batch_id: str | None = None


def list_configs(root: Path) -> list[str]:
    """Launchable configs: `<root>/configs/*.yaml`, minus the defaults layer and the variant
    configs an experiment generates (`_exp_*`, see `bopac.experiment`)."""
    d = Path(root) / "configs"
    return sorted(
        p.name for p in d.glob("*.yaml")
        if p.stem != "default" and not p.name.startswith("_exp_")
    ) if d.is_dir() else []


def _positive(name: str, v: int | None, *, lo: int = 1, hi: int = 100_000) -> None:
    if v is not None and not (isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi):
        raise LaunchError(f"{name} must be an integer in [{lo}, {hi}], got {v!r}")


def validate(req: LaunchRequest, root: Path) -> Path:
    """Check a request; return the resolved config path. Raises `LaunchError`."""
    root = Path(root).resolve()
    cfg_dir = (root / "configs").resolve()
    cfg = (root / req.config).resolve() if "/" in req.config else (cfg_dir / req.config).resolve()
    if cfg.suffix not in (".yaml", ".yml") or cfg.parent != cfg_dir or not cfg.is_file():
        raise LaunchError(f"config must be a .yaml file directly under {cfg_dir}: {req.config!r}")
    if cfg.stem == "default":
        raise LaunchError("configs/default.yaml is a defaults layer, not a campaign")
    _positive("trials", req.trials)
    _positive("seed", req.seed, lo=0, hi=2**31 - 1)
    _positive("threads", req.threads, hi=512)
    _positive("batch_size", req.batch_size, hi=512)
    _positive("repeat", req.repeat, hi=64)
    if req.survey is not None and not (
        (isinstance(req.survey, int) and not isinstance(req.survey, bool) and req.survey >= 0)
        or (isinstance(req.survey, str) and _SURVEY.match(req.survey))
    ):
        raise LaunchError(
            f"survey must be a count or a multiple of d like '2d', got {req.survey!r}")
    pool = set(candidate_hosts())
    if req.host is not None and req.host not in pool:
        raise LaunchError(f"host {req.host!r} is not in the configured pool {sorted(pool)}")
    if req.host is not None and req.repeat > 1:
        raise LaunchError("repeat > 1 is spread by the manager (choose `hosts`, not `host`)")
    for h in req.hosts or ():
        if h not in pool:
            raise LaunchError(f"host {h!r} is not in the configured pool {sorted(pool)}")
    for k, v in req.fix.items():
        if not re.fullmatch(r"[A-Za-z_]\w*", k) or not math.isfinite(float(v)):
            raise LaunchError(f"bad --fix entry {k!r}={v!r}")
    if req.batch_id is not None and not re.fullmatch(r"[\w.-]{1,80}", req.batch_id):
        raise LaunchError(
            f"batch id must be 1-80 letters, digits, '_', '.' or '-': {req.batch_id!r}")
    if req.eval_only:
        if req.repeat != 1 or req.host is not None or req.hosts:
            raise LaunchError("a test point runs once, on this machine")
        if req.json_out is not None:
            out = (root / req.json_out).resolve()
            if out.parent != (root / "runs").resolve() or out.suffix != ".json":
                raise LaunchError(f"json_out must be a .json file directly under {root}/runs/")
    elif req.json_out is not None:
        raise LaunchError("json_out only applies to a test point (eval_only)")
    return cfg


def build_args(req: LaunchRequest, config_rel: str) -> list[str]:
    """The `bopac.cli` arguments (after `-m bopac.cli`) for a request."""
    args = ["--config", config_rel, "--plain"]
    for flag, v in (("--trials", req.trials), ("--survey", req.survey), ("--seed", req.seed),
                    ("--threads", req.threads), ("--batch-size", req.batch_size)):
        if v is not None:
            args += [flag, str(v)]
    for k, v in req.fix.items():
        args += ["--fix", f"{k}={v:g}"]
    if req.batch_id:
        args += ["--batch-id", req.batch_id]
    if req.repeat > 1:
        args += ["--repeat", str(req.repeat)]
    if req.eval_only:
        args += ["--eval"]
        if req.json_out is not None:
            args += ["--json", req.json_out]
    return args


# -- jobs ----------------------------------------------------------------------


@dataclass
class Job:
    id: str
    created: str
    config: str
    args: list[str]
    host: str | None          # None: ran on `submit_host`
    submit_host: str
    pid: int
    log: str
    repeat: int = 1
    hosts: list[str] | None = None
    kind: str = "campaign"        # campaign | eval
    json_out: str | None = None   # an eval job's result file (relative to the root)

    @property
    def where(self) -> str:
        return self.host or self.submit_host


_LIVE: dict[str, subprocess.Popen] = {}  # local children of *this* process (so poll() reaps them)


def _jobs_dir(root: Path) -> Path:
    d = Path(root) / LAUNCH_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def launch(req: LaunchRequest, root: Path, *, python_bin: str | None = None) -> Job:
    """Validate and start a campaign detached; returns its `Job` record
    (also persisted under `runs/launches/`)."""
    root = Path(root).resolve()
    cfg = validate(req, root)
    python_bin = python_bin or sys.executable
    job_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"  # noqa: DTZ005
    log = root / "runs" / f"launch_{job_id}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    args = build_args(req, str(cfg.relative_to(root)))
    me = socket.gethostname()

    if req.host is not None and short_host(req.host) != short_host(me):
        cmd = remote_detached_command(req.host, root, python_bin, args, log)
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=45, check=False,
                                 stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as exc:
            raise LaunchError(f"ssh to {req.host} timed out") from exc
        m = _REMOTE_PID_RE.search(out.stdout)
        if not m:
            raise LaunchError(f"remote launch on {req.host} failed: "
                              f"{(out.stderr or out.stdout).strip()[:300]!r}")
        pid, host = int(m[1]), req.host
    else:
        env = dict(os.environ)
        if req.hosts:
            env[HOSTS_ENV_VAR] = ",".join(req.hosts)
        with log.open("w") as fh:
            proc = subprocess.Popen(
                [python_bin, "-u", "-m", "bopac.cli", *args], cwd=root, env=env,
                stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        _LIVE[job_id] = proc
        pid, host = proc.pid, None

    job = Job(id=job_id, created=datetime.now().isoformat(timespec="seconds"),  # noqa: DTZ005
              config=cfg.name, args=args, host=host, submit_host=me, pid=pid,
              log=str(log), repeat=req.repeat, hosts=req.hosts,
              kind="eval" if req.eval_only else "campaign", json_out=req.json_out)
    (_jobs_dir(root) / f"{job_id}.json").write_text(json.dumps(asdict(job), indent=2))
    return job


def list_jobs(root: Path, *, limit: int = 50) -> list[Job]:
    """Recorded launches, newest first."""
    files = sorted(_jobs_dir(root).glob("*.json"), reverse=True)[:limit]
    jobs = []
    for f in files:
        try:
            jobs.append(Job(**json.loads(f.read_text())))
        except (OSError, ValueError, TypeError):
            continue
    return jobs


def remove_job(
    root: Path, job_id: str, *, trash_runs: Callable[[list[Path]], object] | None = None,
) -> bool:
    """Forget one *stopped* launch: its record under `runs/launches/` and its log. Its runs are
    kept unless `trash_runs` is given -- it is called with the launch's run directories first (the
    board passes a function that moves them to the Trash). A launch that is still running, or
    whose host cannot be reached (state unknown), is left alone. Returns whether it was removed."""
    if not re.fullmatch(r"[\w-]+", job_id or ""):
        return False
    root = Path(root)
    job = next((j for j in list_jobs(root, limit=10_000) if j.id == job_id), None)
    if job is None or is_alive(job) is not False:
        return False
    if trash_runs is not None:
        trash_runs(run_dirs(job))     # before the log (where the run names are scraped) goes
    (_jobs_dir(root) / f"{job_id}.json").unlink(missing_ok=True)
    log = Path(job.log)
    if log.name == f"launch_{job_id}.log" and log.parent.resolve() == (root / "runs").resolve():
        log.unlink(missing_ok=True)
    _ALIVE_CACHE.pop((job.where, job.pid), None)
    _RUN_DIR_SCAN.pop(str(job.log), None)
    return True


def remove_stopped(
    root: Path, *, trash_runs: Callable[[list[Path]], object] | None = None,
) -> int:
    """Forget every launch that has exited; returns how many."""
    return sum(remove_job(root, j.id, trash_runs=trash_runs)
               for j in list_jobs(root, limit=10_000))


_ALIVE_CACHE: dict[tuple[str, int], tuple[float, bool | None]] = {}


def request_from_job(job: Job, root: Path | None = None) -> LaunchRequest:
    """The request that would start `job` again, read back from its recorded arguments (the
    "load setup" button). An experiment's variant config (`_exp_*`) is replaced by the base config
    it extends -- the varied setting is not a launch option. Raises `ValueError` for a test
    point (it is not a campaign)."""
    if job.kind == "eval":
        raise ValueError("a test point is not a campaign setup")
    args = list(job.args)

    def val(flag: str) -> str | None:
        return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) \
            else None

    def integer(flag: str) -> int | None:
        v = val(flag)
        return int(v) if v is not None and v.lstrip("-").isdigit() else None

    config = Path(val("--config") or job.config).name
    if config.startswith("_exp_") and root is not None:
        try:
            cfg = yaml.safe_load((Path(root) / "configs" / config).read_text()) or {}
            config = Path(str(cfg.get("extends") or config)).name
            config = config if config.endswith((".yaml", ".yml")) else config + ".yaml"
        except (OSError, yaml.YAMLError):
            pass
    survey: int | str | None = val("--survey")
    if isinstance(survey, str) and survey.isdigit():
        survey = int(survey)
    fix = {}
    for i, a in enumerate(args):
        if a == "--fix" and i + 1 < len(args) and "=" in args[i + 1]:
            k, v = args[i + 1].split("=", 1)
            try:
                fix[k] = float(v)
            except ValueError:
                continue
    return LaunchRequest(
        config=config, trials=integer("--trials"), survey=survey, seed=integer("--seed"),
        threads=integer("--threads"), batch_size=integer("--batch-size"),
        repeat=integer("--repeat") or job.repeat or 1, host=job.host, hosts=job.hosts, fix=fix,
    )


def _ssh(host: str, *remote: str, timeout: float = 8.0) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", *SSH_OPTS, host, *remote], capture_output=True, text=True,
                          timeout=timeout, check=False, stdin=subprocess.DEVNULL)


def is_alive(job: Job, *, max_age: float = 10.0) -> bool | None:
    """Is the launched process still running? `None` = can't tell (remote
    host unreachable). Remote answers are cached `max_age` seconds so a
    polling board doesn't open an ssh connection per refresh."""
    proc = _LIVE.get(job.id)
    if proc is not None:
        return proc.poll() is None
    if job.host is None and short_host(job.submit_host) == short_host(socket.gethostname()):
        try:
            os.kill(job.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    key = (job.where, job.pid)
    cached = _ALIVE_CACHE.get(key)
    if cached and time.monotonic() - cached[0] < max_age:
        return cached[1]
    try:
        alive: bool | None = _ssh(job.where, "kill", "-0", str(job.pid)).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        alive = None
    _ALIVE_CACHE[key] = (time.monotonic(), alive)
    return alive


#: log path -> (bytes scanned so far, run directories found): the `run_dir:` lines are printed once,
#: near the start of a log, so a scan limited to the log's tail loses them as the log grows -- scan
#: from where the last call stopped instead
_RUN_DIR_SCAN: dict[str, tuple[int, list[str], bytes]] = {}
_RUN_DIR_OVERLAP = 512     # a line may straddle two scans


def run_dirs(job: Job, *, tail_bytes: int | None = None) -> list[Path]:
    """Run directories the launch has opened, scraped from its log (the campaign prints
    `run_dir: <path>` once; a `--repeat` manager relays one per child). The whole log is read,
    but only once: later calls read just what was appended. `tail_bytes` is kept for old
    callers and ignored."""
    del tail_bytes
    key = str(job.log)
    scanned, found, head = _RUN_DIR_SCAN.get(key, (0, [], b""))
    try:
        with Path(job.log).open("rb") as fh:
            size = fh.seek(0, os.SEEK_END)
            fh.seek(0)
            now_head = fh.read(64)
            if size < scanned or now_head[: len(head)] != head:  # replaced: start over
                scanned, found = 0, []
            fh.seek(max(0, scanned - _RUN_DIR_OVERLAP))
            text = fh.read().decode(errors="replace")
    except OSError:
        return []
    found = list(found)
    for m in _RUN_DIR_RE.finditer(text):
        if m[1] not in found:
            found.append(m[1])
    _RUN_DIR_SCAN[key] = (size, found, now_head)
    root = Path(job.log).resolve().parent.parent  # <root>/runs/launch_<id>.log
    out: list[Path] = []
    for name in found:
        p = Path(name)
        p = p if p.is_absolute() else root / p  # the campaign prints it relative to its cwd
        if p not in out:
            out.append(p)
    return out


def log_tail(job: Job, lines: int = 40) -> str:
    try:
        with Path(job.log).open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 30_000))
            return "\n".join(fh.read().decode(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


@dataclass
class Outcome:
    """What a launch amounts to: a label (`running` / `finished` / `stopped` / `failed` /
    `unreachable`), a colour name for the badge, and a one-line detail."""

    label: str
    color: str
    detail: str = ""
    done: int = 0       # trials recorded so far (all of a --repeat launch's runs together)
    total: int = 0      # trials planned (survey + BO); 0 while unknown (not started yet)
    wall: float | None = None   # seconds: running = since it started, else start to finish

    @property
    def fraction(self) -> float | None:
        return min(1.0, self.done / self.total) if self.total else None


def progress(job: Job, runs: list[Path] | None = None) -> tuple[int, int]:
    """`(trials done, trials planned)` over a launch's runs. The plan is `survey_n +
    trials_planned` from each run's `status.json`; a `--repeat` manager whose children have not
    all started yet counts the missing ones at the same size, so the bar does not jump."""
    runs = run_dirs(job) if runs is None else runs
    done = sum(_trial_count(r) for r in runs)
    plans = []
    for r in runs:
        st = _run_state(r)
        plans.append(int(st.get("trials_planned") or 0) + int(st.get("survey_n") or 0))
    known = [p for p in plans if p]
    if not known:
        return done, 0
    per_run = max(known)
    return done, sum(known) + per_run * max(0, job.repeat - len(runs))


def _trial_count(run_dir: Path) -> int:
    try:
        with (run_dir / "trials.jsonl").open("rb") as fh:
            return sum(1 for _ in fh)
    except OSError:
        return 0


def _run_state(run_dir: Path) -> dict:
    try:
        return json.loads((run_dir / "status.json").read_text())
    except (OSError, ValueError):
        return {}


def failure_reason(job: Job) -> str | None:
    """The last line of the traceback a failed launch left in its log (`SpecError: ...`)."""
    text = log_tail(job, 400)
    i = text.rfind("Traceback (most recent call last)")
    if i < 0:
        return None
    lines = [ln for ln in text[i:].splitlines() if ln.strip()]
    return lines[-1].strip() if len(lines) > 1 else None


def fmt_duration(seconds: float | None) -> str:
    """`7m 32s`, `1h 12m`, `2d 3h` -- a wall time for a table cell ("—" when unknown)."""
    if seconds is None or seconds < 0:
        return "—"
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    if s < 86400:
        return f"{s // 3600}h {s % 3600 // 60:02d}m"
    return f"{s // 86400}d {s % 86400 // 3600}h"


def wall_seconds(job: Job, runs: list[Path], alive: bool | None) -> float | None:
    """How long the launch has run: since it was started while it is alive; once it has exited,
    from the earliest run start to the latest run finish (the log's last write when a run never
    wrote a finish time, e.g. it crashed)."""
    try:
        created = datetime.fromisoformat(job.created)
    except ValueError:
        return None
    if alive is not False:
        return (datetime.now() - created).total_seconds()  # noqa: DTZ005
    starts, ends = [], []
    for r in runs:
        st = _run_state(r)
        for key, bucket in (("started_at", starts), ("finished_at", ends)):
            try:
                bucket.append(datetime.fromisoformat(st[key]))
            except (KeyError, TypeError, ValueError):
                pass
    if starts and ends and len(ends) == len(runs):
        return (max(ends) - min(starts)).total_seconds()
    try:
        return max(0.0, Path(job.log).stat().st_mtime - created.timestamp())
    except OSError:
        return None


def run_progress(job: Job, runs: list[Path] | None = None) -> list[tuple[int, int]]:
    """`(done, planned)` of each of a launch's runs (planned 0 until it says so)."""
    runs = run_dirs(job) if runs is None else runs
    out = []
    for r in runs:
        st = _run_state(r)
        planned = int(st.get("trials_planned") or 0) + int(st.get("survey_n") or 0)
        out.append((_trial_count(r), planned))
    return out


def per_run_detail(job: Job, runs: list[Path]) -> str:
    """`seed 1: 271/271 · seed 2: 245/271 ...` for a launch with several runs, else ''."""
    if len(runs) < 2:
        return ""
    return " · ".join(f"#{i}: {d}/{t}" if t else f"#{i}: {d}"
                      for i, (d, t) in enumerate(run_progress(job, runs), 1))


def outcome(job: Job, alive: bool | None) -> Outcome:
    """The launch's status for the board: running (with trials so far), or -- once it has exited
    -- finished, stopped (interrupted) or failed (with the reason from the log). `wall` is how long
    it has run (running) or took (exited); a launch of several runs lists each run's progress."""
    runs = run_dirs(job)
    done, total = progress(job, runs)
    wall = wall_seconds(job, runs, alive)
    each = per_run_detail(job, runs)
    if alive is None:
        return Outcome("unreachable", "warning", "its host cannot be reached; state unknown",
                       done, total, wall)
    if alive:
        detail = (each or f"{done} trials so far") if runs else "starting"
        return Outcome("running", "success", detail, done, total, wall)
    if job.kind == "eval":
        result = Path(job.log).resolve().parent.parent / (job.json_out or "-")
        if job.json_out and result.is_file():
            return Outcome("finished", "success", "test point evaluated", 1, 1, wall)
        return Outcome("failed", "danger", failure_reason(job) or "no result written",
                       wall=wall)
    states = [_run_state(r).get("state") for r in runs]
    n_finished = sum(st == "finished" for st in states)
    n_stopped = sum(st == "interrupted" for st in states)
    if runs and n_finished + n_stopped == len(runs):
        if n_stopped:
            return Outcome("stopped", "warning", f"interrupted after {done} trials", done, total,
                           wall)
        many = f" in {len(runs)} runs" if len(runs) > 1 else ""
        return Outcome("finished", "success", f"{done} trials{many}", done, done, wall)
    why = failure_reason(job)
    if not runs:
        return Outcome("failed", "danger", why or "never started a run (see the log)", wall=wall)
    return Outcome("failed", "danger", why or f"ended without finalizing ({done} trials recorded)",
                   done, total, wall)


def log_text(job: Job, max_bytes: int = 1_500_000) -> str:
    """The launch's log for the viewer: all of it, or the last `max_bytes` (marked)."""
    try:
        size = Path(job.log).stat().st_size
        with Path(job.log).open("rb") as fh:
            fh.seek(max(0, size - max_bytes))
            text = fh.read().decode(errors="replace")
    except OSError:
        return "(no log)"
    if size > max_bytes:
        return f"... (earlier output omitted: showing the last {max_bytes // 1000} kB)\n{text}"
    return text


def stop(job: Job) -> bool:
    """Ask the campaign to stop: SIGINT, i.e. Ctrl-C -- `run_campaign` ends the
    BO loop and finalizes the run in place (best point, parquet, manifest). For a
    `--repeat` manager the same signal makes it interrupt every child. Returns
    whether a signal was delivered."""
    if job.host is None and short_host(job.submit_host) == short_host(socket.gethostname()):
        try:
            os.kill(job.pid, signal.SIGINT)
        except ProcessLookupError:
            return False
        return True
    try:
        return _ssh(job.where, "kill", "-INT", str(job.pid), timeout=15).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False

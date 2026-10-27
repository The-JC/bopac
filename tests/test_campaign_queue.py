"""Scheduler tests with a fake ssh runner (no real hosts)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

import bopac.campaign_queue as cq
from _study_script import write_study_script
from bopac.campaign_queue import (
    DONE,
    FAILED,
    PENDING,
    RUNNING,
    HostCfg,
    Job,
    PoolCfg,
    Scheduler,
    Store,
    config_weight,
    main,
    make_job,
)


class Fake:
    """Fake hosts: load/disk/external procs per host; launched jobs get increasing pids."""

    def __init__(self) -> None:
        self.load: dict[str, float] = {}
        self.free: dict[str, float] = {}
        self.nproc: dict[str, int] = {}
        self.down: set[str] = set()
        self.launched: list[tuple[str, str]] = []
        self.poll: dict[int, str] = {}   # pid -> poll output
        self.pid = 100
        self.hostof: dict[int, str] = {}
        self.killed: list[tuple[str, int]] = []   # (host, pid) of every SIGTERM script
        self.tree: dict[int, str] = {}            # pid -> the TREE= value its kill script prints
        self.survivors: dict[str, str] = {}       # host -> the SURVIVORS= value
        self.checks: list[str] = []               # hosts asked whether killed processes are gone

    def __call__(self, host: str, script: str, timeout: float) -> tuple[int, str]:
        if host in self.down:
            return 255, ""
        if "TREE=" in script:   # kill_script
            pid = int(script.split("-v root=")[1].split(maxsplit=1)[0])
            self.killed.append((host, pid))
            return 0, f"TREE={self.tree.get(pid, '')}\n"
        if "SURVIVORS=" in script:   # leftover_script
            self.checks.append(host)
            return 0, f"SURVIVORS={self.survivors.get(host, '')}\n"
        if "REMOTE_PID" in script:
            self.pid += 1
            self.launched.append((host, script))
            self.hostof[self.pid] = host
            return 124, f"REMOTE_PID={self.pid}\n"   # 124 on purpose: rc is not trusted
        if "LOAD=" in script:
            mine = sum(1 for p, h in self.hostof.items()
                       if h == host and 'ALIVE=0' not in self.poll.get(p, ''))
            return 0, (f"LOAD={self.load.get(host, 1)}\nFREE_GB={self.free.get(host, 100)}\n"
                       f"NPROC={self.nproc.get(host, 0) + mine}\n")
        if "ALIVE" in script:
            pid = int(script.split("kill -0 ")[1].split(maxsplit=1)[0])
            return 0, self.poll.get(pid, "ALIVE=1\n")
        return 0, ""


NOW = [1000.0]


def mk(tmp: Path, hosts: int = 2, slots: int = 4, **kw: Any) -> tuple[Scheduler, Fake, Store]:
    pool = PoolCfg(hosts=[HostCfg(f"h{i}", slots) for i in range(hosts)], ext_weight=2, **kw)
    fake, store = Fake(), Store(tmp)
    return Scheduler(store, pool, fake, log=lambda s: None, clock=lambda: NOW[0]), fake, store


def add(store: Store, *ws: int) -> None:
    store.add([make_job({"id": f"j{i}", "command": ["true"], "weight": w, "cwd": "/"}, store.dir)
               for i, w in enumerate(ws)])


def by(store: Store) -> dict[str, Job]:
    return {j.id: j for j in store.load()}


def test_capacity_and_order(tmp_path: Path) -> None:
    s, fake, store = mk(tmp_path)
    add(store, 2, 2, 2, 2, 2, 2)
    s.tick()
    j = by(store)
    assert [j[f"j{i}"].status for i in range(6)] == [RUNNING] * 4 + [PENDING] * 2
    assert [j[f"j{i}"].host for i in range(4)] == ["h0", "h1", "h0", "h1"]
    s.tick()   # nothing frees up, nothing new starts
    assert len(fake.launched) == 4


def test_guards_and_external(tmp_path: Path) -> None:
    s, fake, store = mk(tmp_path, max_load=10, min_free_gb=5)
    fake.load["h0"] = 50
    fake.free["h1"] = 1
    add(store, 1)
    s.tick()
    assert by(store)["j0"].status == PENDING
    fake.load["h0"], fake.free["h1"] = 1, 100
    fake.nproc["h0"] = 2   # external runs: 2 * ext_weight 2 = 4 slots, h0 full
    s.tick()
    assert by(store)["j0"].host == "h1"


def test_done_failed_requeue(tmp_path: Path) -> None:
    s, fake, store = mk(tmp_path, 1, max_retries=1)
    add(store, 1, 1)
    s.tick()
    fake.poll[101] = "ALIVE=0\nEXIT=0\nRUN_DIR=/r/a\n"
    fake.poll[102] = "ALIVE=0\nEXIT=3\n"
    s.tick()
    j = by(store)
    assert j["j0"].status == DONE and j["j0"].run_dir == "/r/a"
    assert j["j1"].retries == 1
    fake.poll[103] = "ALIVE=0\nEXIT=3\n"
    s.tick()
    assert by(store)["j1"].status == FAILED


def polled(*, trials: float | None = None, status: float | None = None, hb: float | None = None,
           run_dir: str = "/r/a") -> str:
    """What `poll_script` prints for a live process: the ages of the files of its newest run dir
    (a file that is not there has no line) and, last, the run dir."""
    ages = (("TRIALS_AGE", trials), ("STATUS_AGE", status), ("HB_AGE", hb))
    rows = ["ALIVE=1", *(f"{k}={v:g}" for k, v in ages if v is not None)]
    return "\n".join([*rows, f"RUN_DIR={run_dir}"]) + "\n"


def running(tmp: Path, *, since: float = 20_000.0, **kw: Any) -> tuple[Scheduler, Fake, Store]:
    """A scheduler with job `j0` (pid 101 on h0) that has been running for `since` seconds."""
    NOW[0] = 1000.0
    s, fake, store = mk(tmp, 1, **kw)
    add(store, 1)
    s.tick()
    NOW[0] += since
    return s, fake, store


def test_stall_requeue(tmp_path: Path) -> None:
    s, fake, store = running(tmp_path, stall_timeout_s=100)
    fake.poll[101] = polled(trials=500, status=9000, hb=3)
    s.tick()
    j = by(store)["j0"]
    assert j.retries == 1 and j.status == RUNNING and j.pid == 102
    assert len(fake.launched) == 2   # requeued and started again
    assert fake.killed == [("h0", 101)]
    # the note says what was silent and that the heartbeat thread was still beating
    assert "journal of a silent for 500s" in j.note and "heartbeat 3s old" in j.note


def test_a_live_heartbeat_does_not_keep_a_hung_campaign_alive(tmp_path: Path) -> None:
    """The main thread sits in an uninterruptible mount wait while the heartbeat thread goes on
    touching `heartbeat`: judged by progress, the job is stalled all the same."""
    s, fake, store = running(tmp_path)
    fake.poll[101] = polled(trials=1900, status=50_000, hb=4)
    s.tick()
    assert by(store)["j0"].retries == 1 and fake.killed == [("h0", 101)]


def test_the_heartbeat_is_not_progress_either_way(tmp_path: Path) -> None:
    """A stale heartbeat file (an old run, a campaign that never started it) neither kills a job
    whose journal is growing, nor does a fresh one save a job whose journal is silent."""
    s, fake, store = running(tmp_path)
    fake.poll[101] = polled(trials=20, status=5000, hb=99_999)
    s.tick()
    assert by(store)["j0"].retries == 0 and not fake.killed
    fake.poll[101] = "ALIVE=1\nHB_AGE=5\nRUN_DIR=\n"   # no ages, no run dir: not judged
    s.tick()
    assert by(store)["j0"].retries == 0 and not fake.killed


def test_a_growing_journal_is_progress_a_silent_one_is_not(tmp_path: Path) -> None:
    s, fake, store = running(tmp_path, stall_timeout_s=1800)
    for age in (1700, 40, 1750, 10):   # rounds of up to 29 minutes, the journal grows in between
        fake.poll[101] = polled(trials=age, status=30_000, hb=1)
        NOW[0] += 60
        s.tick()
        assert by(store)["j0"].status == RUNNING and not fake.killed
    fake.poll[101] = polled(trials=1801, status=30_000, hb=1)
    NOW[0] += 60
    s.tick()
    assert fake.killed == [("h0", 101)]


def test_slow_but_progressing_jobs_are_not_killed(tmp_path: Path) -> None:
    """A BO round of 10 minutes, a survey that has not journalled anything for two hours (one
    parallel batch, journalled when it is done) and a finished run that is closing down."""
    s, fake, store = running(tmp_path)
    fake.poll[101] = polled(trials=600, status=40_000)       # batch 1 with a slow model fit
    s.tick()
    fake.poll[101] = polled(status=7200)                     # survey: run dir 2 h old, no journal
    s.tick()
    fake.poll[101] = polled(trials=9000, status=300)         # finished 5 min ago (status rewritten)
    s.tick()
    assert by(store)["j0"].status == RUNNING and not fake.killed
    fake.poll[101] = polled(status=11_000)                   # the survey grace is over
    s.tick()
    j = by(store)["j0"]
    assert fake.killed == [("h0", 101)] and j.retries == 1


def test_a_job_is_never_silent_for_longer_than_it_has_run(tmp_path: Path) -> None:
    """The log names a run directory from long ago (a resumed one): only this attempt counts."""
    s, fake, _ = running(tmp_path, since=90.0, stall_timeout_s=100)
    fake.poll[101] = polled(trials=50_000, status=50_000)
    s.tick()
    assert not fake.killed


def test_initial_grace_before_a_run_directory_is_named(tmp_path: Path) -> None:
    """Imports and setup of a campaign take a while; a hang there is caught after
    `startup_timeout_s`, for `bopac-run` jobs only (other commands name no run dir by nature)."""
    NOW[0] = 1000.0
    s, fake, store = mk(tmp_path, 1, startup_timeout_s=3600)
    store.add([make_job({"id": "camp", "config": "c.yaml", "cwd": str(tmp_path)}, store.dir),
               make_job({"id": "rep", "config": "c.yaml", "args": ["--repeat", "3"],
                         "cwd": str(tmp_path)}, store.dir),
               make_job({"id": "cmd", "command": ["sleep", "99999"], "cwd": "/"}, store.dir)])
    s.tick()
    assert [j.id for j in store.load() if j.status == RUNNING] == ["camp", "rep", "cmd"]
    for pid in (101, 102, 103):
        fake.poll[pid] = "ALIVE=1\nRUN_DIR=\n"
    NOW[0] += 3000
    s.tick()
    assert not fake.killed   # still inside the startup grace
    NOW[0] += 700
    s.tick()
    assert fake.killed == [("h0", 101)]   # the campaign only
    j = by(store)
    assert j["camp"].retries == 1 and "no run directory named for 3700s" in j["camp"].note
    assert j["rep"].retries == j["cmd"].retries == 0


def test_a_run_directory_with_no_journal_yet_has_its_own_longer_grace(tmp_path: Path) -> None:
    s, fake, store = running(tmp_path, stall_timeout_s=100, first_trial_timeout_s=5000)
    fake.poll[101] = polled(status=4000)
    s.tick()
    assert not fake.killed
    fake.poll[101] = polled(status=5001)
    s.tick()
    assert "no journal line in a for 5001s (limit 5000s" in by(store)["j0"].note


def test_a_job_may_carry_its_own_limits(tmp_path: Path) -> None:
    NOW[0] = 1000.0
    s, fake, store = mk(tmp_path, 1, stall_timeout_s=100, first_trial_timeout_s=5000)
    store.add([make_job({"id": "chunky", "command": ["true"], "cwd": "/",
                         "first_trial_timeout_s": 600, "stall_timeout_s": 4000}, store.dir),
               make_job({"id": "plain", "command": ["true"], "cwd": "/"}, store.dir)])
    s.tick()
    NOW[0] += 20_000
    for pid in (101, 102):
        fake.poll[pid] = polled(status=1000, run_dir="/r/x")
    s.tick()
    assert by(store)["chunky"].retries == 1 and by(store)["plain"].retries == 0
    NOW[0] += 5000
    fake.poll[103] = polled(trials=3000, status=9000)   # the retry is within its own 4000 s
    s.tick()
    assert by(store)["chunky"].retries == 1
    with pytest.raises(ValueError, match="> 0"):
        make_job({"id": "z", "command": ["true"], "stall_timeout_s": 0})


def test_a_poll_cut_short_is_not_judged(tmp_path: Path) -> None:
    """`stat` on a dead mount hangs; the ssh timeout leaves the first lines of the poll only."""
    s, fake, store = running(tmp_path, stall_timeout_s=100, first_trial_timeout_s=100)
    fake.poll[101] = "ALIVE=1\nHB_AGE=2\n"
    s.tick()
    assert not fake.killed and by(store)["j0"].retries == 0


def test_dead_host_requeue(tmp_path: Path) -> None:
    s, fake, store = mk(tmp_path, 2, dead_host_s=60)
    add(store, 1)
    s.tick()
    fake.down.add("h0")
    s.tick()
    assert by(store)["j0"].status == RUNNING and by(store)["j0"].host == "h0"
    NOW[0] += 120
    s.tick()
    assert by(store)["j0"].host == "h1" and by(store)["j0"].retries == 1


def test_restart_safe_and_cancel(tmp_path: Path) -> None:
    s, fake, store = mk(tmp_path)
    add(store, 2, 2)
    s.tick()
    s2 = Scheduler(store, s.pool, fake, log=lambda m: None)   # "restart": fresh scheduler
    s2.tick()
    assert len(fake.launched) == 2   # running jobs adopted from the state file
    assert store.cancel("j0") == RUNNING
    s2.tick()
    assert by(store)["j0"].status == "cancelled"


def test_dry_run_changes_nothing(tmp_path: Path) -> None:
    s, fake, store = mk(tmp_path)
    s.dry = True
    add(store, 2)
    s.tick()
    assert fake.launched == [] and by(store)["j0"].status == PENDING


def test_host_constraint_and_config_weight(tmp_path: Path) -> None:
    (tmp_path / "c.yaml").write_text("spectre_workers: 3\n")
    j = make_job({"id": "a", "config": "c.yaml", "seed": 4, "cwd": str(tmp_path), "hosts": "h1"})
    assert j.weight == 3 and "--seed" in j.command and "--plain" in j.command
    s, _, store = mk(tmp_path / "st")
    store.add([j])
    s.tick()
    assert by(store)["a"].host == "h1"


def test_the_queue_no_longer_sets_the_dead_dashboard_variable(tmp_path: Path) -> None:
    """`BOPAC_NO_DASHBOARD` was read nowhere: the Ax dashboard is opt-in (`dashboard: true`,
    `BOPAC_DASHBOARD=1`), so there is nothing to switch off."""
    job = make_job({"id": "a", "config": "c.yaml", "cwd": str(tmp_path)}, tmp_path / "st")
    assert job.env == {"PYTHONPATH": f"{tmp_path.resolve()}/src"}
    write_study_script(tmp_path)
    hosts = tmp_path / "hosts.yaml"
    hosts.write_text("hosts: [h0]\n")
    argv = ["--state-dir", str(tmp_path / "st2"), "--hosts-file", str(hosts), "add", "--id", "syn",
            "--synthetic", "ackley4_d25:random:2:100", "--cwd", str(tmp_path)]
    assert main(argv) == 0
    env = by(Store(tmp_path / "st2"))["syn"].env
    assert "BOPAC_NO_DASHBOARD" not in env and env["BOPAC_PLAIN"] == "1"


def test_cli_refuses_a_synthetic_request_the_script_would_not_run(tmp_path: Path) -> None:
    write_study_script(tmp_path)
    hosts = tmp_path / "hosts.yaml"
    hosts.write_text("hosts: [h0]\n")

    def add(request: str) -> int | str | None:
        argv = ["--state-dir", str(tmp_path / "st"), "--hosts-file", str(hosts), "add",
                "--synthetic", request, "--cwd", str(tmp_path)]
        try:
            return main(argv)
        except SystemExit as exc:
            return str(exc.code)

    assert "unknown arm 'dropout'" in str(add("ackley4_d25:dropout:2:100"))
    assert "unknown problem 'ackley'" in str(add("ackley:random:2:100"))
    assert "expected PROBLEM:ARM:SEED:TRIALS" in str(add("ackley4_d25:random"))
    assert Store(tmp_path / "st").load() == []
    assert add("ackley4_d25:random:2:100:2d") == 0
    (job,) = Store(tmp_path / "st").load()
    assert job.command[job.command.index("--survey") + 1] == "2d"


def test_a_state_file_with_the_old_dashboard_variable_still_loads_and_runs(tmp_path: Path) -> None:
    old = {"id": "old", "command": ["python", "-m", "bopac.cli"], "cwd": "/", "weight": 1,
           "env": {"BOPAC_NO_DASHBOARD": "1", "PYTHONPATH": "/src"}, "log": str(tmp_path / "l.log"),
           "status": PENDING, "retries": 0}
    (tmp_path / "state.json").write_text(json.dumps([old]))
    s, fake, store = mk(tmp_path)
    assert by(store)["old"].env["BOPAC_NO_DASHBOARD"] == "1"
    s.tick()
    assert by(store)["old"].status == RUNNING
    assert "BOPAC_NO_DASHBOARD=1" in fake.launched[0][1]    # passed on as written, harmless


def _tree(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


def test_config_weight_resolves_extends(tmp_path: Path) -> None:
    """A config that gets its worker counts from `extends: default` is not a one-slot job."""
    code = _tree(tmp_path, {
        "configs/default.yaml": "spectre_workers: 8\nocean_workers: 2\nbatch_size: 4\n",
        "configs/tsa.yaml": "extends: default\nproblem: spec\ntrials: 150\n",
        "configs/own.yaml": "extends: default\nspectre_workers: 3\n",
        "configs/ocean_only.yaml": "ocean_workers: 5\n",
        "configs/chain.yaml": "extends: mid\n",
        "configs/mid.yaml": "extends: default\nspectre_workers: 6\n",
        "configs/nested/dir/c.yaml": "extends: ../../base.yaml\n",
        "configs/base.yaml": "spectre_workers: 7\n",
        "configs/plain.yaml": "problem: miller\n",
    })

    def weight(name: str) -> int:
        return config_weight(str(code), f"configs/{name}.yaml")

    assert weight("tsa") == 8             # the larger of spectre 8 / ocean 2, both from the base
    assert weight("own") == 3             # the config's own value overrides the base's
    assert weight("ocean_only") == 5
    assert weight("chain") == 6           # an extends of an extends
    assert weight("nested/dir/c") == 7    # `extends: path.yaml` is relative to the file
    assert weight("plain") == 1
    assert config_weight(str(tmp_path / "elsewhere"), str(code / "configs/tsa.yaml")) == 8
    job = make_job({"id": "a", "config": "configs/tsa.yaml", "cwd": str(code)}, tmp_path / "st")
    assert job.weight == 8
    job = make_job({"id": "b", "config": "configs/tsa.yaml", "cwd": str(code), "weight": 2},
                   tmp_path / "st")
    assert job.weight == 2                # an explicit weight wins


def test_config_weight_is_one_when_the_config_cannot_be_resolved(tmp_path: Path) -> None:
    code = _tree(tmp_path, {
        "configs/default.yaml": "spectre_workers: 8\n",
        "configs/missing_base.yaml": "extends: nowhere\nspectre_workers: 8\n",
        "configs/a.yaml": "extends: b\n",
        "configs/b.yaml": "extends: a\nspectre_workers: 8\n",
        "configs/broken.yaml": "spectre_workers: [8\n",
        "configs/list.yaml": "- spectre_workers\n- 8\n",
        "configs/empty.yaml": "",
        "configs/flag.yaml": "spectre_workers: true\n",
    })
    for name in ("missing_base", "a", "broken", "list", "empty", "flag", "no_such_file"):
        assert config_weight(str(code), f"configs/{name}.yaml") == 1, name
    # the job is still made: the campaign itself reports the real problem when it starts
    job = make_job({"id": "m", "config": "configs/missing_base.yaml", "cwd": str(code)},
                   tmp_path / "st")
    assert job.weight == 1


def test_run_stops_cleanly_on_sigterm(tmp_path):
    import signal
    import subprocess
    import sys
    import time

    hosts = tmp_path / "hosts.yaml"
    hosts.write_text("hosts: []\n")
    p = subprocess.Popen(
        [sys.executable, "-m", "bopac.campaign_queue", "--state-dir", str(tmp_path),
         "--hosts-file", str(hosts), "run", "--interval", "1"],
        stdout=subprocess.PIPE, text=True, env={**__import__("os").environ})
    time.sleep(3)
    p.send_signal(signal.SIGTERM)
    out, _ = p.communicate(timeout=20)
    assert p.returncode == 130 and "scheduler stopped" in out


def test_ssh_failure_is_reported_in_the_host_status_line(monkeypatch) -> None:
    import subprocess

    import bopac.campaign_queue as cq

    def refuse(cmd, **_kw):
        return subprocess.CompletedProcess(
            cmd, 255, "", "ssh: connect to host node9 port 22: Connection refused\n")

    monkeypatch.setattr(cq.subprocess, "run", refuse)
    rc, _ = cq.ssh_runner("node9", "true")
    assert rc == 255 and cq.SSH_ERR["node9"].endswith("Connection refused")
    text = cq._fmt_hosts([
        {"host": "node7", "up": True, "slots": 24, "load": 1.0, "free_gb": 9.0, "nproc": 0,
         "mine": 0, "free": 24, "guard": False},
        {"host": "node9", "up": False, "slots": 24, "error": cq.SSH_ERR["node9"]},
    ])
    first = text.splitlines()[0]
    assert "node7 ✅" in first and "node9 ❌" in first
    assert "Connection refused" in text


def _gpu_pool(tmp: Path, gpu_hosts: tuple[str, ...]) -> tuple[Scheduler, Fake, Store]:
    pool = PoolCfg(hosts=[HostCfg(f"h{i}", 4, gpu=f"h{i}" in gpu_hosts) for i in range(3)],
                   ext_weight=2)
    fake, store = Fake(), Store(tmp)
    return Scheduler(store, pool, fake, log=lambda s: None, clock=lambda: NOW[0]), fake, store


def test_gpu_job_runs_only_on_gpu_hosts(tmp_path: Path) -> None:
    s, _, store = _gpu_pool(tmp_path, ("h2",))
    store.add([make_job({"id": f"g{i}", "command": ["true"], "weight": 2, "cwd": "/", "gpu": True},
                        store.dir) for i in range(3)]
              + [make_job({"id": "c0", "command": ["true"], "weight": 2, "cwd": "/"}, store.dir)])
    s.tick()
    j = by(store)
    assert [j[f"g{i}"].status for i in range(3)] == [RUNNING, RUNNING, PENDING]   # h2: 4 slots
    assert j["g0"].host == j["g1"].host == "h2"
    assert j["c0"].status == RUNNING and j["c0"].host in ("h0", "h1")   # cpu jobs go anywhere


def test_gpu_job_without_gpu_host_says_why(tmp_path: Path) -> None:
    s, fake, store = _gpu_pool(tmp_path, ())
    store.add([make_job({"id": "g", "command": ["true"], "cwd": "/", "gpu": True}, store.dir),
               make_job({"id": "p", "command": ["true"], "cwd": "/", "hosts": ["nope"]},
                        store.dir)])
    s.tick()
    j = by(store)
    assert j["g"].status == j["p"].status == PENDING and not fake.launched
    assert "gpu" in j["g"].note and "nope" in j["p"].note
    s.pool.hosts[0].gpu = True   # pool fixed: the job starts and the stale note is cleared
    s.tick()
    assert by(store)["g"].status == RUNNING and by(store)["g"].note == ""


def test_gpu_flag_in_pool_file_cli_and_state(tmp_path: Path) -> None:
    import bopac.campaign_queue as cq

    hosts = tmp_path / "hosts.yaml"
    hosts.write_text("hosts:\n  a: {slots: 4, gpu: true}\n  b: {slots: 4}\n")
    pool = PoolCfg.load(hosts)
    assert [(h.name, h.gpu) for h in pool.hosts] == [("a", True), ("b", False)]
    d = tmp_path / "st"
    assert cq.main(["--state-dir", str(d), "add", "--id", "x", "--gpu", "--", "true"]) == 0
    assert cq.main(["--state-dir", str(d), "add", "--id", "y", "--", "true"]) == 0
    jobs = by(Store(d))
    assert jobs["x"].gpu and not jobs["y"].gpu
    raw = json.loads((d / "state.json").read_text())
    assert {r["id"]: "gpu" in r for r in raw} == {"x": True, "y": False}   # older schedulers load y
    assert "a (gpu)" in cq._fmt_hosts([{"host": "a", "gpu": True, "up": False, "slots": 4}])
    (d / "state.json").write_text(json.dumps([{**raw[1], "from_the_future": 1}]))
    assert list(by(Store(d))) == ["y"]   # unknown fields from a newer writer are ignored


# -- processes that survive the SIGTERM of a stalled or cancelled job -------------------------

def test_a_process_that_survives_the_kill_is_reported_with_host_and_pid(tmp_path: Path) -> None:
    s, fake, store = running(tmp_path, stall_timeout_s=100, term_grace_s=120)
    logs: list[str] = []
    s.say = logs.append
    fake.poll[101] = polled(trials=500, hb=2)
    fake.tree[101] = "101@Tue_Oct_20_10:00:00_2026 150@Tue_Oct_20_10:00:05_2026"
    s.tick()   # stalled: SIGTERM, requeued, started again as pid 102
    reap = by(store)["j0"].reap
    assert reap["host"] == "h0" and reap["procs"] == fake.tree[101].split()
    assert "reap" in json.loads((tmp_path / "state.json").read_text())[0]   # survives a restart
    NOW[0] += 60
    s.tick()
    assert not fake.checks and by(store)["j0"].reap   # not due yet: the campaign is still closing
    NOW[0] += 100
    fake.survivors["h0"] = "150(D) "
    s.tick()
    j = by(store)["j0"]
    assert j.reap == {} and fake.checks == ["h0"]
    assert "LEFTOVER: pid 150(D) on h0 still alive 160s after SIGTERM" in j.note
    assert any(m.startswith("[queue] WARNING j0: pid 150(D) on h0") for m in logs)
    assert any("SIGTERM to process group 101 on h0" in m for m in logs)
    # a later requeue of the same job keeps the warning next to its own reason
    fake.poll[102] = polled(trials=500)
    NOW[0] += 100
    s.tick()
    j = by(store)["j0"]
    assert j.status == FAILED and j.note.startswith("stalled: journal of a silent")
    assert "LEFTOVER: pid 150(D) on h0" in j.note
    s.tick()
    assert fake.checks == ["h0"]   # asked once, not on every tick


def test_nothing_is_reported_when_the_processes_are_gone(tmp_path: Path) -> None:
    s, fake, store = running(tmp_path, stall_timeout_s=100, term_grace_s=30)
    fake.poll[101] = polled(trials=500)
    fake.tree[101] = "101@a 150@b"
    s.tick()
    NOW[0] += 60
    s.tick()
    j = by(store)["j0"]
    assert fake.checks == ["h0"] and j.reap == {} and cq.LEFTOVER not in j.note


def test_a_cancelled_job_is_checked_and_a_host_that_is_down_is_asked_again(tmp_path: Path) -> None:
    NOW[0] = 1000.0
    s, fake, store = mk(tmp_path, 1, term_grace_s=30)
    logs: list[str] = []
    s.say = logs.append
    add(store, 1)
    s.tick()
    fake.tree[101] = "101@a 150@b"
    assert store.cancel("j0") == RUNNING
    s.tick()
    assert by(store)["j0"].status == cq.CANCELLED and by(store)["j0"].reap
    fake.down.add("h0")
    NOW[0] += 60
    s.tick()
    assert by(store)["j0"].reap   # the host does not answer: try again
    fake.down.clear()
    fake.survivors["h0"] = "101(S) 150(D) "
    s.tick()
    j = by(store)["j0"]
    assert j.status == cq.CANCELLED and j.note.startswith("cancelled | LEFTOVER: pid 101(S) 150(D)")
    # and a host that never answers is given up on
    fake.tree[102] = "999@z"
    store.retry("j0")
    s.tick()   # started again as pid 102
    NOW[0] += 5
    store.cancel("j0")
    s.tick()
    fake.down.add("h0")
    NOW[0] += cq.LEFTOVER_GIVE_UP_S + 1
    s.tick()
    assert by(store)["j0"].reap == {} and any("gave up asking h0" in m for m in logs)


def test_a_dry_run_kills_nothing_and_records_nothing(tmp_path: Path) -> None:
    s, fake, store = running(tmp_path, stall_timeout_s=100)
    logs: list[str] = []
    s.say = logs.append
    s.dry = True
    fake.poll[101] = polled(trials=500, hb=1)
    s.tick()
    j = by(store)["j0"]
    assert fake.killed == [] and j.status == RUNNING and j.retries == 0 and not j.reap
    assert any("stalled: journal of a silent for 500s" in m and m.endswith("(dry run)")
               for m in logs)


# -- state files and settings written before the progress rule ---------------------------------

def test_state_and_settings_from_before_the_progress_rule_still_load(tmp_path: Path) -> None:
    old = {"id": "old", "command": ["python", "-m", "bopac.cli"], "cwd": "/", "weight": 2,
           "log": str(tmp_path / "l.log"), "status": RUNNING, "host": "h0", "pid": 101,
           "run_dir": "/r/first", "retries": 1, "started": 900.0, "last_seen": 990.0,
           "note": "heartbeat stalled 2100s", "cancel": False}
    (tmp_path / "state.json").write_text(json.dumps([old]))
    NOW[0] = 1000.0
    s, fake, store = mk(tmp_path, 1, stall_timeout_s=1800)
    j = by(store)["old"]
    assert j.timeouts == {} and j.reap == {} and j.is_campaign
    # a poll of an old running job: the newest run dir has a live journal, so it carries on
    fake.poll[101] = polled(trials=30, status=5000, hb=99_999, run_dir="/r/second")
    s.tick()
    j = by(store)["old"]
    assert j.status == RUNNING and j.run_dir == "/r/second" and not fake.killed
    # and what is written back has none of the new fields unless they are set
    assert not {"timeouts", "reap"} & json.loads((tmp_path / "state.json").read_text())[0].keys()
    hosts = tmp_path / "hosts.yaml"
    hosts.write_text("hosts: [h0]\nstall_timeout_s: 900\nmax_retries: 3\n")
    pool = PoolCfg.load(hosts)
    assert pool.stall_timeout_s == 900 and pool.first_trial_timeout_s == 10800
    assert pool.startup_timeout_s == 3600 and pool.term_grace_s == 120


def test_new_job_fields_round_trip_and_are_ignored_by_a_scheduler_without_them(
        tmp_path: Path) -> None:
    store = Store(tmp_path)
    j = make_job({"id": "n", "command": ["true"], "first_trial_timeout_s": 3600}, tmp_path)
    j.reap = {"host": "h0", "at": 5.0, "procs": ["1@a"]}
    store.add([j])
    raw = json.loads((tmp_path / "state.json").read_text())[0]
    assert raw["timeouts"] == {"first_trial_timeout_s": 3600.0} and raw["reap"]["host"] == "h0"
    assert by(store)["n"] == j
    old_fields = set(cq._JOB_FIELDS) - {"timeouts", "reap"}   # an old scheduler's loader
    assert Job(**{k: v for k, v in raw.items() if k in old_fields}).id == "n"


def test_limits_in_the_hosts_file_and_on_the_command_line(tmp_path: Path, capsys) -> None:
    hosts = tmp_path / "hosts.yaml"
    hosts.write_text("hosts: [h0]\nfirst_trial_timeout_s: 7200\nterm_grace_s: 60\n")
    pool = PoolCfg.load(hosts)
    assert (pool.first_trial_timeout_s, pool.term_grace_s) == (7200, 60)
    hosts.write_text("hosts: [h0]\nstall_timeout_s: 0\n")
    with pytest.raises(ValueError, match="stall_timeout_s must be > 0"):
        PoolCfg.load(hosts)
    hosts.write_text("hosts: [h0]\n")
    st = tmp_path / "st"
    argv = ["--state-dir", str(st), "--hosts-file", str(hosts), "add", "--id", "a",
            "--first-trial-timeout", "3600", "--stall-timeout", "900", "--", "true"]
    assert main(argv) == 0
    assert by(Store(st))["a"].timeouts == {"first_trial_timeout_s": 3600.0,
                                           "stall_timeout_s": 900.0}
    assert main(["--state-dir", str(st), "add", "--id", "b", "--", "true"]) == 0
    assert by(Store(st))["b"].timeouts == {}
    for bad in ("0", "-5", "soon"):
        with pytest.raises(SystemExit):
            main(["--state-dir", str(st), "add", "--id", "c", "--startup-timeout", bad, "--", "x"])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["run", "--help"])
    out = capsys.readouterr().out
    assert all(f in out for f in ("--stall-timeout", "--first-trial-timeout",
                                  "--startup-timeout", "--term-grace"))


# -- the shell scripts against the real shell and real processes ---------------------------------

def _run_dir(root: Path, name: str, **ages: float | None) -> Path:
    """`root/name` with `trials.jsonl` / `status.json` / `heartbeat` of the given ages in seconds
    (`journal=`, `status=`, `hb=`; None or left out: the file does not exist)."""
    d = root / name
    d.mkdir(parents=True)
    for fname, key in (("trials.jsonl", "journal"), ("status.json", "status"), ("heartbeat", "hb")):
        age = ages.get(key)
        if age is not None:
            (d / fname).write_text("{}\n")
            t = time.time() - age
            os.utime(d / fname, (t, t))
    return d


def _job_on_this_machine(tmp: Path, pid: int, log_lines: list[str], **kw: Any) -> Job:
    log = tmp / "job.log"
    log.write_text("".join(ln + "\n" for ln in log_lines))
    return Job(id="e", command=["x"], cwd=str(tmp), log=str(log), status=RUNNING, host="local",
               pid=pid, started=time.time() - 20_000, **kw)


def test_scripts_sent_to_a_tcsh_login_shell_have_no_exclamation_mark(tmp_path: Path) -> None:
    job = _job_on_this_machine(tmp_path, 1, [])
    scripts = [cq.poll_script(job), cq.kill_script(1), cq.leftover_script(["1@a_b"]),
               cq.launch_script(job)]
    assert [s for s in scripts if "!" in s.replace("$!", "")] == []


def test_poll_script_reads_the_newest_run_dir_of_the_log(tmp_path: Path) -> None:
    first = _run_dir(tmp_path, "first", journal=5000, status=5200, hb=3)
    second = _run_dir(tmp_path, "second", journal=40, status=900)   # no heartbeat file
    job = _job_on_this_machine(tmp_path, os.getpid(), [
        "starting", f"run_dir: {first}", "Survey 0: {}", f"run_dir: {second}",
        "round 3 ... run_dir: not at the start of a line"])
    rc, out = cq.ssh_runner("local", cq.poll_script(job), 45.0)
    kv = cq._kv(out)
    assert rc == 0 and kv["ALIVE"] == "1" and kv["RUN_DIR"] == str(second)
    assert 39 <= float(kv["TRIALS_AGE"]) <= 50 and 899 <= float(kv["STATUS_AGE"]) <= 910
    assert "HB_AGE" not in kv and out.rstrip().endswith(f"RUN_DIR={second}")
    # nothing named yet / a log that is not there: an empty RUN_DIR, still the end marker
    for lines in ([], ["no run dir yet"]):
        kv = cq._kv(cq.ssh_runner("local", cq.poll_script(_job_on_this_machine(
            tmp_path, os.getpid(), lines)), 45.0)[1])
        assert kv["RUN_DIR"] == "" and "TRIALS_AGE" not in kv
    (tmp_path / "job.log").unlink()
    assert cq._kv(cq.ssh_runner("local", cq.poll_script(job), 45.0)[1])["RUN_DIR"] == ""
    # a run dir that has no files yet: just RUN_DIR
    bare = tmp_path / "bare"
    bare.mkdir()
    kv = cq._kv(cq.ssh_runner("local", cq.poll_script(_job_on_this_machine(
        tmp_path, os.getpid(), [f"run_dir: {bare}"])), 45.0)[1])
    assert kv["RUN_DIR"] == str(bare) and not {"TRIALS_AGE", "STATUS_AGE", "HB_AGE"} & kv.keys()


def test_poll_script_reads_run_dir_of_a_log_with_binary_bytes(tmp_path: Path) -> None:
    """A control byte in the log makes plain grep answer `Binary file (standard input) matches`
    instead of the line; that text was once taken for a run directory and the job was killed as
    'no journal line' after 3 h."""
    rd = _run_dir(tmp_path, "rd", journal=30, status=100)
    job = _job_on_this_machine(tmp_path, os.getpid(), [
        f"run_dir: {rd}", "rich progress \x00\x1b[2K\x07 garbage", "more output"])
    kv = cq._kv(cq.ssh_runner("local", cq.poll_script(job), 45.0)[1])
    assert kv["RUN_DIR"] == str(rd) and "TRIALS_AGE" in kv


def _children(pid: int) -> list[int]:
    out = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True,
                         check=False).stdout
    rows = [tuple(map(int, ln.split())) for ln in out.splitlines() if ln.strip()]
    found: list[int] = []
    todo = [pid]
    while todo:
        parent = todo.pop()
        kids = [c for c, p in rows if p == parent and c not in found]
        found += kids
        todo += kids
    return found


@pytest.fixture
def procs():
    """Processes a test starts; whatever is left of them (and of their children) is killed."""
    started: list[subprocess.Popen] = []
    yield started
    for p in started:
        for pid in [*_children(p.pid), p.pid]:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        p.wait()


def _stalled_job_on_this_machine(tmp: Path, p: subprocess.Popen, store: Store,
                                 journal_age: float) -> tuple[Scheduler, list[str]]:
    """A running job (the process `p`) whose newest run dir has a journal of the given age."""
    run = _run_dir(tmp, "run_new", journal=journal_age, status=journal_age + 100)
    _run_dir(tmp, "run_old", journal=5, status=5)   # the first one named is healthy: irrelevant
    job = _job_on_this_machine(tmp, p.pid, [f"run_dir: {tmp / 'run_old'}", f"run_dir: {run}"])
    store.save([job])
    logs: list[str] = []
    pool = PoolCfg(hosts=[], stall_timeout_s=600, term_grace_s=0)
    return Scheduler(store, pool, cq.ssh_runner, log=logs.append), logs


def test_the_whole_chain_against_real_processes(tmp_path: Path, procs: list) -> None:
    """Newest run dir wins, a stalled job's process tree is found (including a child with its own
    session), SIGTERM goes to the group, and what ignores it is reported with host and pids."""
    p = subprocess.Popen(["bash", "-c", "trap '' TERM; setsid sleep 601 & sleep 602 & wait"],
                         start_new_session=True)
    procs.append(p)
    for _ in range(100):
        if len(_children(p.pid)) >= 2:
            break
        time.sleep(0.05)
    kids = _children(p.pid)
    assert len(kids) == 2
    store = Store(tmp_path / "st")
    s, logs = _stalled_job_on_this_machine(tmp_path, p, store, journal_age=10)
    s.tick()
    assert by(store)["e"].status == RUNNING   # journal of the newest run dir is 10 s old
    _run_dir(tmp_path, "later", journal=2000)   # a newer run dir, silent
    job = by(store)["e"]
    Path(job.log).write_text(Path(job.log).read_text() + f"run_dir: {tmp_path / 'later'}\n")
    s.tick()   # stalled: SIGTERM to the group, tree recorded
    job = by(store)["e"]
    assert job.status == PENDING and job.retries == 1
    assert any("stalled: journal of later silent for" in m for m in logs)
    assert {pr.split("@")[0] for pr in job.reap["procs"]} == {str(p.pid), *map(str, kids)}
    time.sleep(0.3)
    assert p.poll() is None and all(Path(f"/proc/{k}").exists() for k in kids)   # SIGTERM ignored
    s.tick()   # term_grace_s 0: asks again, finds them
    job = by(store)["e"]
    assert job.reap == {} and cq.LEFTOVER in job.note
    warning = next(m for m in logs if "WARNING e:" in m)
    assert all(f"{k}(" in warning for k in [p.pid, *kids]) and "on local" in warning


def test_a_process_that_obeys_sigterm_is_not_reported(tmp_path: Path, procs: list) -> None:
    p = subprocess.Popen(["sleep", "603"], start_new_session=True)
    procs.append(p)
    store = Store(tmp_path / "st")
    s, logs = _stalled_job_on_this_machine(tmp_path, p, store, journal_age=2000)
    s.tick()
    assert by(store)["e"].reap["procs"][0].startswith(f"{p.pid}@")
    time.sleep(0.3)   # dead, but a zombie until p.wait() (not called yet): not a survivor
    s.tick()
    job = by(store)["e"]
    assert job.reap == {} and cq.LEFTOVER not in job.note
    assert not any("WARNING" in m for m in logs)


def test_run_dry_run_names_the_stalled_job_and_leaves_it_alone(tmp_path: Path, procs: list,
                                                               capsys) -> None:
    p = subprocess.Popen(["sleep", "604"], start_new_session=True)
    procs.append(p)
    store = Store(tmp_path / "st")
    _stalled_job_on_this_machine(tmp_path, p, store, journal_age=2000)
    before = (tmp_path / "st" / "state.json").read_text()
    hosts = tmp_path / "hosts.yaml"
    hosts.write_text("hosts: []\n")
    assert main(["--state-dir", str(tmp_path / "st"), "--hosts-file", str(hosts), "run",
                 "--dry-run", "--stall-timeout", "1500"]) == 0   # 2000 s of silence > 1500
    out = capsys.readouterr().out
    assert "[queue] e: stalled: journal of run_new silent for" in out and "(limit 1500s" in out
    assert "(dry run)" in out
    time.sleep(0.2)
    assert p.poll() is None   # nothing was signalled
    assert (tmp_path / "st" / "state.json").read_text() == before

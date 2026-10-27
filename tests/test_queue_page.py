"""The board's Queue tab and the New tab's "Add to queue", through Dash's callback endpoint."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import bopac.board.app as board_app
from _dash_driver import DashDriver
from _study_script import ARMS, PROBLEMS, write_study_script
from bopac import campaign_queue as cq
from bopac.board.pages import queue as page

_BASE = {"queue-synth.value": None, "queue-cmd.value": None, "queue-weight.value": None}
_WILD: dict = {"queue-cancel": [], "queue-retry": []}


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.setenv("BOPAC_ROOT", str(tmp_path))
    monkeypatch.setenv("BOPAC_QUEUE_DIR", str(tmp_path / "q"))
    write_study_script(tmp_path)
    return tmp_path, DashDriver(board_app.app)


def test_enqueue_forms(env) -> None:
    root, drv = env
    dep = drv.find("queue-jobs")
    out = drv.call(dep, {**_BASE, "queue-synth.value": "ackley4_d25:random:2:50"},
                   trigger="queue-add-synth.n_clicks", wildcards=_WILD)
    assert "Queued" in str(out["queue-msg.children"])
    drv.call(dep, {**_BASE, "queue-cmd.value": "echo hi", "queue-weight.value": 2},
             trigger="queue-add-cmd.n_clicks", wildcards=_WILD)
    jobs = {j.id: j for j in page.store().load()}
    assert len(jobs) == 2
    syn = jobs["syn_ackley4_d25_random_s2"]
    assert syn.command[syn.command.index("--trials") + 1] == "50"
    assert syn.command[syn.command.index("--arms") + 1] == "random"
    assert syn.cwd == str(root.resolve())
    assert any(j.weight == 2 and j.command == ["echo", "hi"] for j in jobs.values())
    out = drv.call(dep, {**_BASE, "queue-synth.value": "bad"},
                   trigger="queue-add-synth.n_clicks", wildcards=_WILD)
    msg = str(out["queue-msg.children"])
    assert "PROBLEM:ARM:SEED:TRIALS" in msg and "ackley4_d25:random:2:100" in msg
    assert "ackley:dropout" not in msg      # the old example named neither a problem nor an arm
    assert len(page.store().load()) == 2


@pytest.mark.parametrize(("text", "needle"), [
    ("ackley:random:2:50", "unknown problem 'ackley'"),                 # a typo, with a hint
    ("ackley4_d25:dropout:2:50", "unknown arm 'dropout'"),             # the old example's arm
    ("ackley4_d25:randm:2:50", "Did you mean 'random'?"),
    ("ackley4_d25:random:two:50", "SEED must be a whole number"),
    ("ackley4_d25:random:-1:50", "SEED must be a whole number"),
    ("ackley4_d25:random:2:0", "TRIALS"),
    ("ackley4_d25:random:2:50:soon", "SURVEY"),
    ("ackley4_d25:random:2", "expected PROBLEM:ARM:SEED:TRIALS"),
    ("ackley4_d25:random:2:50:4d:x", "expected PROBLEM:ARM:SEED:TRIALS"),
    ("ackley4_d25::2:50", "expected PROBLEM:ARM:SEED:TRIALS"),
])
def test_a_bad_synthetic_request_is_refused_before_it_is_queued(
        env, text: str, needle: str) -> None:
    _, drv = env
    out = drv.call(drv.find("queue-jobs"), {**_BASE, "queue-synth.value": text},
                   trigger="queue-add-synth.n_clicks", wildcards=_WILD)
    msg = str(out["queue-msg.children"])
    assert needle in msg and "danger" in msg and "Queued" not in msg
    assert page.store().load() == []
    if "unknown" in needle:     # the message names what would have been valid
        assert all(name in msg for name in (PROBLEMS if "problem" in needle else ARMS))


def test_a_synthetic_request_with_a_survey_and_padded_numbers(env) -> None:
    root, _ = env
    jid = page.enqueue_synthetic(" hartmann6_d12 : turbo : 03 : 20 : 8 ", root)
    (job,) = page.store().load()
    assert jid == job.id == "syn_hartmann6_d12_turbo_s3"
    cmd = job.command
    assert cmd[cmd.index("--seeds") + 1] == "3" and cmd[cmd.index("--survey") + 1] == "8"


def test_a_code_dir_without_a_working_study_script_refuses_the_request(env) -> None:
    root, drv = env
    script = root / "scripts" / "synthetic_study.py"
    script.unlink()
    out = drv.call(drv.find("queue-jobs"), {**_BASE, "queue-synth.value": "ackley4_d25:random:2:5"},
                   trigger="queue-add-synth.n_clicks", wildcards=_WILD)
    assert "scripts/synthetic_study.py not found" in str(out["queue-msg.children"])
    assert page.store().load() == []
    script.write_text("ARMS = {}\nraise RuntimeError('boom')\n")
    with pytest.raises(ValueError, match=r"cannot read the problems and arms.*boom"):
        page.enqueue_synthetic("ackley4_d25:random:2:5", root)


def test_the_real_study_script_accepts_what_the_docs_show() -> None:
    """The registries come from the repository's own `scripts/synthetic_study.py`."""
    repo = Path(__file__).resolve().parents[1]
    problems, arms = cq.synthetic_registry(repo)
    assert {"ackley4_d25", "miller_analytic", "hartmann6_d12"} <= set(problems)
    assert {"plain", "random", "turbo", "plain_old", "mi"} <= set(arms)
    assert cq.parse_synthetic("ackley4_d25:random:2:100", repo) == (
        "ackley4_d25", "random", "2", "100", "4d")
    assert cq.parse_synthetic("miller_analytic:plain_old:0:30:2d", repo)[4] == "2d"
    with pytest.raises(ValueError, match="unknown arm 'dropout'"):
        cq.parse_synthetic("ackley4_d25:dropout:2:100", repo)
    with pytest.raises(ValueError, match="unknown problem 'ackley'"):
        cq.parse_synthetic("ackley:random:2:100", repo)


def test_cancel_retry_and_scheduler_warning(env) -> None:
    root, drv = env
    jid = page.enqueue_config("c.yaml", 3, root)
    out = drv.call(drv.find("queue-jobs"), _BASE, wildcards=_WILD)
    assert "not running" in str(out["queue-sched.children"])
    assert jid in str(out["queue-jobs.children"])
    st = page.store()
    st.beat(30)
    out = drv.call(drv.find("queue-jobs"), _BASE, wildcards=_WILD)
    assert "Scheduler running" in str(out["queue-sched.children"])
    assert st.cancel(jid) == cq.CANCELLED
    assert st.retry(jid) == cq.PENDING


def test_scheduler_heartbeat(tmp_path: Path) -> None:
    st = cq.Store(tmp_path)
    assert not st.scheduler_alive()
    st.beat(30)
    assert st.scheduler_alive()
    assert not st.scheduler_alive(now=time.time() + 3600)


def test_host_and_job_tables() -> None:
    j = cq.Job(id="a", command=["x"], cwd="/", status=cq.RUNNING, host="h0", weight=8,
               run_dir="/r/run1")
    rows = [{"host": "h0", "up": True, "slots": 24, "load": 1.0, "free_gb": 50.0, "nproc": 1,
             "free": 16, "guard": False, "used": 8},
            {"host": "h1", "up": False, "slots": 24}]
    assert "8/24" in str(page.host_table(rows, [j]))
    assert "h0 (gpu)" in str(page.host_table([{**rows[0], "gpu": True}], [j]))
    assert "(gpu)" not in str(page.host_table(rows, [j]))
    assert "/run/run1" in str(page.job_table([j]))


def _click(key: dict) -> str:
    return json.dumps(key, separators=(",", ":")) + ".n_clicks"


def test_cancel_retry_through_page_callbacks(env) -> None:
    root, drv = env
    jid = page.enqueue_config("c.yaml", None, root)
    dep = drv.find("queue-jobs")
    key = {"kind": "queue-cancel", "id": jid}
    drv.call(dep, _BASE, wildcards={"queue-cancel": [(key, 1)], "queue-retry": []})
    assert page.store().load()[0].status == cq.PENDING   # no button fired: nothing happens
    out = drv.call(dep, _BASE, trigger=_click(key),
                   wildcards={"queue-cancel": [(key, 1)], "queue-retry": []})
    assert page.store().load()[0].status == cq.CANCELLED
    assert "Retry" in str(out["queue-jobs.children"])
    rkey = {"kind": "queue-retry", "id": jid}
    drv.call(dep, _BASE, trigger=_click(rkey),
             wildcards={"queue-cancel": [], "queue-retry": [(rkey, 1)]})
    assert page.store().load()[0].status == cq.PENDING


def test_new_tab_add_to_queue(env) -> None:
    root, drv = env
    out = drv.call(drv.find("new-launch-msg", input_id="new-enqueue"),
                   {"new-name.value": "demo", "new-qseed.value": 7},
                   trigger="new-enqueue.n_clicks")
    assert "Queued" in json.dumps(out["new-launch-msg.children"])
    (job,) = page.store().load()
    assert job.id.startswith("demo_s7_") and job.command[-2:] == ["--seed", "7"]
    assert "demo.yaml" in job.command and job.cwd == str(root.resolve())


def test_launch_page_add_to_queue(env, monkeypatch: pytest.MonkeyPatch) -> None:
    root, drv = env
    monkeypatch.setenv("BOPAC_REPEAT_HOSTS", "h0,h1")
    (root / "configs").mkdir()
    (root / "configs" / "booth.yaml").write_text("problem: booth\nspectre_workers: 4\n")
    form = {"launch-config.value": "booth.yaml", "launch-trials.value": 5,
            "launch-seed.value": 2, "launch-repeat.value": 1, "launch-host.value": "h1"}
    dep = drv.find("launch-msg", input_id="launch-enqueue")
    out = drv.call(dep, form, trigger="launch-enqueue.n_clicks")
    assert "Queued" in json.dumps(out["launch-msg.children"])
    (job,) = page.store().load()
    assert job.hosts == ["h1"] and job.weight == 4
    assert job.command[-4:] == ["--trials", "5", "--seed", "2"]
    out = drv.call(dep, {**form, "launch-repeat.value": 3}, trigger="launch-enqueue.n_clicks")
    assert "repeat" in json.dumps(out["launch-msg.children"])
    assert len(page.store().load()) == 1


def test_read_tail(tmp_path: Path) -> None:
    f = tmp_path / "j.log"
    f.write_text("a\n\x1b[32mgreen\x1b[0m\nc\nd\n")
    assert page.read_tail(str(f), 2) == "c\nd"
    assert page.read_tail(str(f), 10) == "a\ngreen\nc\nd"   # colours stripped
    assert page.read_tail(str(tmp_path / "missing.log")) is None
    f.write_text("")
    assert page.read_tail(str(f)) == ""


def test_read_tail_drops_the_line_cut_by_the_byte_limit(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(page, "LOG_MAX_BYTES", 40)
    f = tmp_path / "big.log"
    f.write_text("".join(f"line {i:03d}\n" for i in range(100)))
    out = page.read_tail(str(f), 500)
    assert out is not None and out.endswith("line 099")
    assert all(ln.startswith("line ") and len(ln) == 8 for ln in out.splitlines())


def test_log_view(tmp_path: Path) -> None:
    log = tmp_path / "x.log"
    j = cq.Job(id="x", command=["c"], cwd="/", status=cq.RUNNING, host="h0", log=str(log))
    assert page.log_view([j], None)[1] == ""
    assert "not in the queue" in page.log_view([j], "nope")[0]
    assert "not readable" in page.log_view([j], "x")[1]
    log.write_text("")
    assert page.log_view([j], "x")[1] == "(empty so far)"
    log.write_text("one\ntwo\n")
    title, text = page.log_view([j], "x")
    assert text == "one\ntwo" and "running on h0" in title


def test_job_table_has_a_log_button_for_every_status() -> None:
    jobs = [cq.Job(id=f"j{i}", command=["c"], cwd="/", status=s)
            for i, s in enumerate((cq.PENDING, cq.RUNNING, cq.DONE, cq.FAILED, cq.CANCELLED))]
    assert str(page.job_table(jobs)).count("queue-log") == 5


def test_log_popup_through_page_callbacks(env) -> None:
    root, drv = env
    jid = page.enqueue_config("c.yaml", None, root)
    job = page.store().load()[0]
    Path(job.log).parent.mkdir(parents=True, exist_ok=True)
    Path(job.log).write_text("hello\nworld\n")
    key = {"kind": "queue-log", "id": jid}
    wild = {"queue-log": [(key, 1)]}
    out = drv.call(drv.find("queue-log-modal"), {}, trigger=_click(key), wildcards=wild)
    assert out["queue-log-modal.is_open"] is True and out["queue-log-job.data"] == jid
    out = drv.call(drv.find("queue-log-modal"), {}, trigger="queue-log-close.n_clicks",
                   wildcards=wild)
    assert out["queue-log-modal.is_open"] is False
    with pytest.raises(AssertionError):   # a re-rendered table (no click) leaves the popup be
        drv.call(drv.find("queue-log-modal"), {}, wildcards={"queue-log": [(key, None)]})

    dep = drv.find("queue-log-body")
    base = {"queue-log-job.data": jid, "queue-log-modal.is_open": True,
            "queue-log-lines.value": 200, "queue-log-follow.value": True}
    out = drv.call(dep, base, trigger="queue-log-job.data")
    assert out["queue-log-body.children"] == "hello\nworld"
    assert jid in out["queue-log-title.children"]
    Path(job.log).write_text("hello\nworld\nagain\n")
    out = drv.call(dep, base, trigger="queue-tick.n_intervals")   # pending job + follow: refreshed
    assert out["queue-log-body.children"].endswith("again")
    for quiet in ({"queue-log-follow.value": False}, {"queue-log-modal.is_open": False},
                  {"queue-log-job.data": None}):
        with pytest.raises(AssertionError):   # 204: the popup keeps what it shows
            drv.call(dep, {**base, **quiet}, trigger="queue-tick.n_intervals")
    page.store().cancel(jid)   # a finished job is not refreshed by the tick; Refresh still reads
    with pytest.raises(AssertionError):
        drv.call(dep, base, trigger="queue-tick.n_intervals")
    out = drv.call(dep, base, trigger="queue-log-refresh.n_clicks")
    assert out["queue-log-body.children"].endswith("again")

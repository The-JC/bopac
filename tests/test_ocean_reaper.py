"""`python -m bopac.ocean --kill` must only ever kill the OCEAN interpreters of a campaign that is
gone -- they hold Cadence licences, and the hosts are shared with live campaigns."""

from __future__ import annotations

import getpass
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import psutil
import pytest

from bopac import ocean
from bopac.ocean import _WATCHDOG, _WATCHDOG_PARENT, _Proc, find_orphans, reap_orphans

SRC = Path(__file__).resolve().parents[1] / "src"


def _shell(parent: int) -> str:
    """The command line of the watchdog shell of a campaign with pid `parent`, as `ps` shows it."""
    script = _WATCHDOG.format(parent=parent, poll=5)
    return f"sh -c {script} ocean /usr/sepp/bin/cds_ic ocean -nograph -log a.log"


def _table(text: str) -> dict[int, _Proc]:
    """`pid ppid state age args` lines -> a process table."""
    procs = {}
    for ln in text.strip().splitlines():
        pid, ppid, state, age, args = ln.split(None, 4)
        procs[int(pid)] = _Proc(int(ppid), state, int(age), args)
    return procs


def _wrapped(parent: str) -> dict[int, _Proc]:
    """A campaign with pid 100 (command line `parent`) and one wrapped interpreter: the watchdog
    shell 101, its subshell 102, the launcher 103 and the interpreter 104."""
    return _table(f"""
        100 1 Sl 5000 {parent}
        101 100 Ss 4000 {_shell(100)}
        102 101 S 4000 {_shell(100)}
        103 101 S 4000 /usr/sepp/bin/cds_ic ocean -nograph -log a.log
        104 103 Sl 4000 /opt/cadence/bin/ocean -nograph -log a.log
        999 1 S 10 vim notes_about_ocean.txt
    """)


def test_the_parent_pattern_matches_the_watchdog_script() -> None:
    m = _WATCHDOG_PARENT.search(_WATCHDOG.format(parent=4242, poll=5))
    assert m is not None and m[1] == "4242"


@pytest.mark.parametrize("parent", [
    "/home/me/bopac/.venv/bin/python /home/me/bopac/.venv/bin/bopac-run --config c.yaml",
    "python -u -m bopac.cli --config c.yaml",
    "/home/me/.venv/bin/python scripts/my_study.py",    # any script that imports bopac.ocean
    "python -m pytest tests",
])
def test_a_live_campaign_keeps_its_interpreters_whatever_it_was_started_as(parent: str) -> None:
    found, orphans = find_orphans(_wrapped(parent))
    assert sorted(found) == [101, 102, 103, 104]      # the vim session is none of them
    assert orphans == []


def test_every_part_of_an_interpreter_is_orphaned_once_its_campaign_is_gone() -> None:
    procs = _wrapped("python -m bopac.cli")
    del procs[100]
    found, orphans = find_orphans(procs)
    assert sorted(orphans) == sorted(found) == [101, 102, 103, 104]


def test_a_zombie_campaign_is_gone() -> None:
    # `kill -0` still succeeds on a zombie, so the watchdog never fires; the reaper must
    procs = _wrapped("[python] <defunct>")
    procs[100] = _Proc(1, "Z", 5000, "[python] <defunct>")
    assert sorted(find_orphans(procs)[1]) == [101, 102, 103, 104]


def test_a_recycled_pid_is_not_the_campaign() -> None:
    procs = _wrapped("python -m bopac.cli")                                   # shell 101: 4000 s
    procs[100] = _Proc(1, "Ss", 60, "/usr/bin/some-daemon --unrelated")       # started much later
    assert sorted(find_orphans(procs)[1]) == [101, 102, 103, 104]
    # `ps` ages are whole seconds: a campaign and its shell, started together, may differ by one
    for age in (4000, 3999):
        procs[100] = _Proc(1, "Ss", age, "python -m bopac.cli")
        assert find_orphans(procs)[1] == []
    procs[100] = _Proc(1, "Ss", 3998, "python -m bopac.cli")
    assert sorted(find_orphans(procs)[1]) == [101, 102, 103, 104]


def test_two_campaigns_are_told_apart() -> None:
    procs = _wrapped("python -m bopac.cli")
    procs.update(_table(f"""
        200 1 S 900 python -m bopac.cli
        201 200 S 800 {_shell(777)}
        202 201 S 800 /opt/cadence/bin/ocean -nograph -log b.log
    """))                                                # 777 does not exist
    found, orphans = find_orphans(procs)
    assert sorted(orphans) == [201, 202] and 104 in found


def test_without_a_watchdog_the_interpreter_needs_a_campaign_above_it() -> None:
    procs = _table("""
        100 1 Sl 5000 python -m bopac.cli --config x.yaml
        101 100 S 4000 /usr/sepp/bin/cds_ic ocean -nograph -log a.log
        102 101 S 4000 ocean -nograph -log a.log
        150 1 Sl 5000 /home/me/.venv/bin/python /home/me/.venv/bin/bopac-run --config y.yaml
        151 150 S 4000 /usr/sepp/bin/cds_ic ocean -nograph -log c.log
        152 151 S 4000 ocean -nograph -log c.log
        160 1 S 5000 uv run bopac-run --config z.yaml
        161 160 Sl 5000 /home/me/.venv/bin/python /home/me/.venv/bin/bopac-run --config z.yaml
        162 161 S 4000 ocean -nograph -log d.log
        200 1 S 4000 /usr/sepp/bin/cds_ic ocean -nograph -log b.log
        201 200 S 4000 ocean -nograph -log b.log
        300 1 S 4000 python -m something.else
        301 1 S 4000 vim bopac-runbook.txt
    """)
    found, orphans = find_orphans(procs)
    assert sorted(found) == [101, 102, 151, 152, 162, 200, 201]
    assert sorted(orphans) == [200, 201]


def test_the_process_table_comes_from_ps(monkeypatch) -> None:
    out = (
        "  100     1 Sl     5000 python -m bopac.cli --config x.yaml\n"
        "  101   100 S      4000 sh -c while kill -0 100 2>/dev/null; do sleep 5; done ocean "
        "-nograph\n"
        "garbage line\n"
        "  102   101 Z         7 [ocean] <defunct>\n"
    )
    seen: list[list[str]] = []

    def fake_run(argv, **kw):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

    monkeypatch.setattr(ocean.subprocess, "run", fake_run)
    procs = ocean._process_table("me")
    assert sorted(procs) == [100, 101, 102]
    assert procs[101] == _Proc(100, "S", 4000, "sh -c while kill -0 100 2>/dev/null; do sleep 5; "
                                                "done ocean -nograph")
    assert procs[102].state == "Z" and procs[102].age == 7
    assert seen[0][:4] == ["ps", "-ww", "-u", "me"]      # full command lines, whatever the width

    def failing_run(argv, **kw):
        return subprocess.CompletedProcess(argv, 1, "", "ps: user name does not exist")

    monkeypatch.setattr(ocean.subprocess, "run", failing_run)
    with pytest.raises(ocean.OceanError, match="does not exist"):
        ocean._process_table("nobody-here")


def test_reap_orphans_kills_only_interpreters_without_a_live_campaign(monkeypatch) -> None:
    table = _wrapped("/home/me/.venv/bin/python /home/me/.venv/bin/bopac-run --config x.yaml")
    table.update(_table("""
        200 1 S 900 /usr/sepp/bin/cds_ic ocean -nograph -log b.log
        201 200 S 900 ocean -nograph -log b.log
        300 1 S 900 python -m something.else
    """))
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(ocean, "_process_table", lambda user: table)
    monkeypatch.setattr(ocean.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    total, orphans = reap_orphans(user="me", confirm_after=0)
    assert total == 6 and sorted(orphans) == [200, 201] and killed == []
    reap_orphans(kill=True, user="me", confirm_after=0)
    assert sorted(killed) == [(200, signal.SIGKILL), (201, signal.SIGKILL)]


def test_only_what_is_an_orphan_in_two_looks_in_a_row_is_killed(monkeypatch) -> None:
    first = _table("""
        200 1 S 900 /usr/sepp/bin/cds_ic ocean -nograph -log b.log
        201 1 S 900 ocean -nograph -log c.log
        202 1 S 900 ocean -nograph -log d.log
        203 1 S 900 ocean -nograph -log e.log
    """)
    second = {
        200: first[200],                                        # still an orphan: killed
        # 201 is gone (the pid is free for anything else now)
        202: _Proc(77, "S", 901, first[202].args),              # adopted by a bopac process
        203: _Proc(1, "S", 901, "python something -nograph ocean"),   # a different process now
        77: _Proc(1, "Sl", 5000, "python -m bopac.cli"),
    }
    looks = iter([first, second])
    killed: list[int] = []
    monkeypatch.setattr(ocean, "_process_table", lambda user: next(looks))
    monkeypatch.setattr(ocean.os, "kill", lambda pid, sig: killed.append(pid))
    _, orphans = reap_orphans(kill=True, user="me", confirm_after=0)
    assert killed == [200] and orphans == [200]


def test_the_process_tree_of_a_real_interpreter() -> None:
    """What `ps` shows for a started `ocean -nograph` (generic paths): the watchdog shell and its
    subshell, the site's launcher, a wrapper that starts a virtual display and the Virtuoso
    process itself, which spells the flag `-nographE`; helpers and the display carry neither
    flag. The Virtuoso process is the one that holds the licence."""
    tree = f"""
        100 1 Sl 5000 python -m bopac.cli --config x.yaml
        101 100 Ss 4000 {_shell(100)}
        102 101 S 4000 /usr/bin/perl /usr/sepp/bin/cds_ic ocean -nograph -log a.log
        103 101 S 4000 {_shell(100)}
        104 102 S 4000 /bin/bash /opt/eda/xvfb-run -a /opt/eda/virtuoso -ocean -nographE -log a.log
        105 104 S 4000 /usr/bin/Xvfb :7 -auth /tmp/xvfb-run_104/Xauthority -nolisten tcp
        106 104 Sl 4000 /opt/eda/virtuoso -ocean -nographE -log a.log
        107 106 S 3990 /opt/eda/cdsServIpc -c 41087 -x libManager -mpssession ocean104 -masterPID 6
        108 107 Sl 3990 /opt/eda/libManager -unmapped -mpssession ocean104 -masterPID 106
        109 103 S 1 sleep 5
        999 1 Sl 900 /opt/eda/virtuoso -nographE -log /home/me/CDS.log -beanhost h -beanport 7
    """
    live = _table(tree)
    found, orphans = find_orphans(live)
    assert sorted(found) == [101, 102, 103, 104, 106]
    assert orphans == []
    dead = {p: proc for p, proc in live.items() if p != 100}      # the campaign was SIGKILLed
    found, orphans = find_orphans(dead)
    assert sorted(orphans) == [101, 102, 103, 104, 106]           # the licence holder included
    # without a watchdog shell the ancestry decides
    unwrapped = _table(tree.replace(_shell(100), "/bin/true"))
    assert find_orphans(unwrapped) == ([102, 104, 106], [])
    del unwrapped[100]
    assert sorted(find_orphans(unwrapped)[1]) == [102, 104, 106]


def test_the_board_owns_the_interpreter_of_its_tool_check() -> None:
    # the board's New tab starts `ocean -nograph` for a moment to see that it runs (no watchdog)
    procs = _table("""
        100 1 Sl 5000 /home/me/.venv/bin/python /home/me/.venv/bin/bopac-board --host 0.0.0.0
        101 100 S 3 /usr/sepp/bin/cds_ic ocean -nograph
        102 101 S 3 ocean -nograph
    """)
    assert find_orphans(procs) == ([101, 102], [])


# -- real processes -----------------------------------------------------------------------------

linux_only = pytest.mark.skipif(sys.platform != "linux", reason="needs /bin/sh and /proc")


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"


def _rows(user: str, pid: int) -> str:
    """For a failure message: the process table around `pid` and every ocean-looking process."""
    return "\n".join(f"{k} {v}" for k, v in ocean._process_table(user).items()
                     if k == pid or v.ppid == pid or "ocean" in v.args)


def _wait(cond, seconds: float = 15.0) -> bool:
    deadline = time.monotonic() + seconds
    while not cond():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.2)
    return True


@linux_only
@pytest.mark.parametrize("watch", ["60", "0"], ids=["watchdog", "no-watchdog"])
def test_a_live_campaign_is_not_reaped_but_a_killed_one_is(
        tmp_path: Path, monkeypatch, watch: str) -> None:
    """A campaign started as `bin/bopac-run` owns an interpreter. While it lives nothing of it is an
    orphan; once it is SIGKILLed all of it is, and `reap_orphans(kill=True)` kills it.

    The watchdog polls only every 60 s here, so it does not take the interpreter down before the
    reaper looks at it. The kill is forwarded to this test's own processes only: any other orphan
    on the host is none of this test's business."""
    fake = tmp_path / "fake_ocean.sh"
    # no exec: the script, not `sleep`, stays the `ocean -nograph`
    fake.write_text("#!/bin/sh\necho @@READY\nsleep 733\n")
    fake.chmod(0o755)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    parent = bindir / "bopac-run"                    # what a console script looks like in `ps`
    parent.write_text(f"#!{sys.executable}\n" + textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {str(SRC)!r})
        from bopac.ocean import OceanWorker
        w = OceanWorker(cmd={str(fake)!r}, log_dir={str(tmp_path)!r}, start_timeout=60)
        w._ensure()
        print("child", w._proc.pid, flush=True)
        time.sleep(600)
    """))
    parent.chmod(0o755)
    p = subprocess.Popen([str(parent)], stdout=subprocess.PIPE, text=True,
                         env={**os.environ, "BOPAC_OCEAN_WATCH": watch})
    assert p.stdout is not None
    leader = int(p.stdout.readline().split()[1])
    me = getpass.getuser()
    real_kill = os.kill
    forwarded: list[int] = []
    try:
        # what is ours and looks like an `ocean -nograph` (found independently of the reaper)
        ours = set()
        for c in psutil.Process(p.pid).children(recursive=True):
            cmd = " ".join(c.cmdline())
            if "ocean" in cmd and "-nograph" in cmd:
                ours.add(c.pid)
        assert ours, "the test would not notice a reaper that sees nothing"
        orphans = set(reap_orphans(user=me)[1])
        assert not ours & orphans, "a live campaign's interpreter is an orphan\n" + _rows(me, p.pid)

        p.send_signal(signal.SIGKILL)
        p.wait()
        orphans = set(reap_orphans(user=me)[1])
        assert ours <= orphans, "the interpreter of a dead campaign is not\n" + _rows(me, p.pid)

        def kill_only_ours(pid: int, sig: int) -> None:
            if pid in ours:
                forwarded.append(pid)
                real_kill(pid, sig)

        monkeypatch.setattr(ocean.os, "kill", kill_only_ours)
        reap_orphans(kill=True, user=me)
        assert set(forwarded) == ours
        assert _wait(lambda: not any(_alive(pid) for pid in forwarded))
    finally:
        monkeypatch.undo()
        p.kill()
        p.wait()
        try:
            os.killpg(leader, signal.SIGKILL)
        except OSError:
            pass

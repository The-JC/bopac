"""An OCEAN interpreter must not outlive its campaign: it holds a Cadence licence."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs /bin/sh and process groups")


def _alive(pid: int) -> bool:
    """Running, not just still in the process table: an orphan that was killed stays a zombie
    until its new parent reaps it, which a CI container's PID 1 may never do."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"


def test_interpreter_dies_when_the_campaign_is_sigkilled(tmp_path: Path) -> None:
    fake = tmp_path / "fake_ocean.sh"
    fake.write_text("#!/bin/sh\necho @@READY\nexec sleep 731\n")
    fake.chmod(0o755)
    parent = tmp_path / "parent.py"
    parent.write_text(textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {str(SRC)!r})
        from bopac.ocean import OceanWorker
        w = OceanWorker(cmd={str(fake)!r}, log_dir={str(tmp_path)!r}, start_timeout=30)
        w._ensure()
        print("child", w._proc.pid, flush=True)
        time.sleep(600)
    """))
    env = {**os.environ, "BOPAC_OCEAN_WATCH": "1"}
    p = subprocess.Popen([sys.executable, str(parent)], stdout=subprocess.PIPE, text=True, env=env)
    assert p.stdout is not None
    child = int(p.stdout.readline().split()[1])
    assert _alive(child)
    p.send_signal(signal.SIGKILL)
    p.wait()
    deadline = time.monotonic() + 15
    while _alive(child) and time.monotonic() < deadline:
        time.sleep(0.5)
    assert not _alive(child)
    left = subprocess.run(["pgrep", "-fx", "sleep 731"], capture_output=True, check=False)
    assert left.stdout == b""


def test_watchdog_can_be_switched_off(monkeypatch) -> None:
    from bopac.ocean import _with_parent_watchdog

    monkeypatch.setenv("BOPAC_OCEAN_WATCH", "0")
    assert _with_parent_watchdog(["ocean", "-nograph"]) == ["ocean", "-nograph"]
    monkeypatch.setenv("BOPAC_OCEAN_WATCH", "5")
    argv = _with_parent_watchdog(["ocean", "-nograph"])
    assert argv[:2] == ["sh", "-c"] and argv[-2:] == ["ocean", "-nograph"]


def test_sigterm_is_handled_like_ctrl_c() -> None:
    from bopac import cli

    old_int, old_term = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        cli._restore_sigint()
        assert signal.getsignal(signal.SIGTERM) == cli._on_sigint
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGTERM)
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
        from bopac.optim import runner

        runner.INTERRUPT.clear()

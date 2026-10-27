"""Bulky temporary files (raw Spectre output, OCEAN logs) go to scratch, not home or /tmp."""

from __future__ import annotations

import tempfile
from pathlib import Path

from bopac import scratch


def test_env_override_wins(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BOPAC_SCRATCH", str(tmp_path / "work"))
    assert scratch.scratch_root() == tmp_path / "work"


def test_scratch_user_dir_is_used_when_it_exists(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("BOPAC_SCRATCH", raising=False)
    monkeypatch.setenv("USER", "nobody-test-user")
    assert scratch.scratch_root() == Path(tempfile.gettempdir())   # no /scratch/nobody-test-user
    real = Path("/scratch")
    if real.is_dir():
        user = next((p.name for p in real.iterdir() if p.is_dir()), None)
        if user:
            monkeypatch.setenv("USER", user)
            assert scratch.scratch_root() == real / user / "bopac_work"


def test_scratch_dir_is_created_under_the_root_and_removed(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BOPAC_SCRATCH", str(tmp_path / "work"))
    with scratch.scratch_dir("bopac_spectre_") as d:
        path = Path(d)
        assert path.parent == tmp_path / "work" and path.name.startswith("bopac_spectre_")
        assert path.is_dir()
    assert not path.exists()

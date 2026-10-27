"""~/.config/bopac/env: parsing, precedence, and the bridge-port lookup."""

from __future__ import annotations

from pathlib import Path

import pytest

from bopac import envfile, new


def test_parse_handles_comments_quotes_and_export() -> None:
    text = """
# a comment
VB_REMOTE_PORT=65358   # trailing comment
export BOPAC_SCRATCH="/scratch/x y"
BOPAC_OCEAN='/usr/sepp/bin/cds ocean'
EMPTY=
not a setting
BAD-KEY=1
BOPAC_TECH_DIR=~/tech
"""
    got = envfile.parse(text)
    assert got["VB_REMOTE_PORT"] == "65358"
    assert got["BOPAC_SCRATCH"] == "/scratch/x y"
    assert got["BOPAC_OCEAN"] == "/usr/sepp/bin/cds ocean"
    assert got["EMPTY"] == ""
    assert "BAD-KEY" not in got and "not a setting" not in got
    assert got["BOPAC_TECH_DIR"] == str(Path("~/tech").expanduser())


def test_file_fills_unset_variables_but_the_environment_wins(monkeypatch, tmp_path: Path) -> None:
    f = tmp_path / "env"
    f.write_text("BOPAC_ALLOW_LAUNCH=1\nBOPAC_SCRATCH=/from/file\n")
    monkeypatch.setenv("BOPAC_ENV_FILE", str(f))
    monkeypatch.delenv("BOPAC_ALLOW_LAUNCH", raising=False)
    monkeypatch.setenv("BOPAC_SCRATCH", "/from/shell")
    applied = envfile.load()
    assert applied == {"BOPAC_ALLOW_LAUNCH": "1"}
    import os

    assert os.environ["BOPAC_ALLOW_LAUNCH"] == "1" and os.environ["BOPAC_SCRATCH"] == "/from/shell"
    sources = {k: s for k, _, s in envfile.describe()}
    assert sources["BOPAC_ALLOW_LAUNCH"] == "file" and sources["BOPAC_SCRATCH"] == "environment"
    monkeypatch.delenv("BOPAC_ALLOW_LAUNCH")


def test_missing_or_disabled_file_is_fine(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BOPAC_ENV_FILE", str(tmp_path / "nope"))
    assert envfile.load() == {}
    monkeypatch.setenv("BOPAC_ENV_FILE", "")
    assert envfile.path() is None and envfile.load() == {}


def test_init_writes_a_template_once(monkeypatch, tmp_path: Path, capsys) -> None:
    f = tmp_path / "cfg" / "env"
    monkeypatch.setenv("BOPAC_ENV_FILE", str(f))
    assert envfile.main(["--init"]) == 0
    text = f.read_text()
    assert all(f"#{key}=" in text for key in envfile.KNOWN)
    assert envfile.parse(text) == {}                       # everything is commented out
    assert envfile.main(["--init"]) == 1
    assert "already exists" in capsys.readouterr().out


@pytest.mark.parametrize(("value", "expected"), [("12345", 12345), ("", None)])
def test_bridge_port_comes_from_the_environment_first(monkeypatch, value, expected) -> None:
    monkeypatch.setenv("VB_REMOTE_PORT", value)
    if expected is not None:
        assert new._default_port() == expected
    else:
        assert isinstance(new._default_port(), int)        # falls back to the bridge's own .env

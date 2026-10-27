"""Shared pytest fixtures / collection hooks.

The whole suite is designed to run offline: every test that would touch
Cadence monkeypatches `bopac.spectre` / `bopac.virtuoso`. A test that
genuinely needs a real Spectre run must be marked `@pytest.mark.spectre`;
those are skipped automatically wherever Spectre is unreachable (GitHub
Actions, most dev boxes), so CI never attempts a simulation.

`bopac.spectre` reaches Spectre through virtuoso-bridge, which resolves the
actual binary from `VB_SPECTRE_BIN` (its `~/.virtuoso-bridge/.env`), so
`shutil.which("spectre")` alone is not a reliable presence check on a bridge
host -- the real command is often `cds_spectre`. Detect any of those.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

# the user's ~/.config/bopac/env must not leak into the suite
os.environ["BOPAC_ENV_FILE"] = ""


@pytest.fixture(autouse=True)
def _no_tech_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A developer's own tech/ directory (PDK path, device names) must not leak into a test:
    every test sees an empty one unless it sets BOPAC_TECH_DIR itself."""
    monkeypatch.setenv("BOPAC_TECH_DIR", str(tmp_path / "no_tech"))
    monkeypatch.delenv("BOPAC_TECH", raising=False)


_HAVE_SPECTRE = bool(
    os.environ.get("VB_SPECTRE_BIN")
    or shutil.which("spectre")
    or shutil.which("cds_spectre")
)
_SKIP_SPECTRE = bool(os.environ.get("BOPAC_SKIP_SPECTRE")) or not _HAVE_SPECTRE


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if not _SKIP_SPECTRE:
        return
    why = (
        "BOPAC_SKIP_SPECTRE set"
        if os.environ.get("BOPAC_SKIP_SPECTRE")
        else "no virtuoso-bridge spectre found"
    )
    skip = pytest.mark.skip(reason=f"needs a real Spectre run ({why})")
    for item in items:
        if "spectre" in item.keywords:
            item.add_marker(skip)

"""Where bulky temporary files (raw Spectre output, OCEAN logs, staged netlists) go.

Raw output is tens of MB per point: it belongs on a local disk, not on the shared home
quota nor in a RAM-backed /tmp. Order: ``$BOPAC_SCRATCH``, then ``/scratch/$USER/bopac_work``
when ``/scratch/$USER`` exists, else the system temp dir."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def scratch_root() -> Path:
    env = os.environ.get("BOPAC_SCRATCH")
    if env:
        return Path(env)
    user = os.environ.get("USER", "")
    cand = Path("/scratch") / user
    return cand / "bopac_work" if user and cand.is_dir() else Path(tempfile.gettempdir())


def scratch_dir(prefix: str) -> tempfile.TemporaryDirectory[str]:
    """A temporary directory under `scratch_root()`, removed when the context exits."""
    root = scratch_root()
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=root)

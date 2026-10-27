"""What ran: the ``provenance`` block `run_campaign` writes into ``manifest.json``.

Captured when the campaign starts (a ``git pull`` during a ten-hour run must not change the
recorded commit) and also written into ``status.json`` then, so a run that is killed before it
finalizes still says what it was. Everything here is additive: a reader that does not know a key
ignores it, and old runs simply have no ``provenance``.

Bit-reproducibility of a campaign needs the same code (``code.commit``, ``code.dirty``), the same
resolved settings (``bo``, ``viz``, ``survey``, ``rng.seed``, the config's ``sha256``), the same
library versions and the same thread count; floating-point reductions in BLAS / OpenMP change with
the number of threads and can change with the CPU.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import socket
import subprocess
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

#: distributions whose version can change a campaign's numbers
LIBRARIES = ("torch", "numpy", "scipy", "ax-platform", "botorch", "gpytorch", "pandas")

#: thread-count environment variables the BLAS / OpenMP runtimes read at start-up
_THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def library_versions() -> dict[str, str | None]:
    """``{"python": "3.12.12", "torch": "2.14.1+cpu", ...}``; ``None`` for one not installed."""
    out: dict[str, str | None] = {"python": platform.python_version()}
    for dist in LIBRARIES:
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[dist] = None
    return out


def _git(args: list[str], cwd: Path) -> str | None:
    """stdout of ``git <args>`` in ``cwd``, or None when git is missing, fails or hangs.
    ``--no-optional-locks``: a campaign never takes the repository's index lock."""
    try:
        res = subprocess.run(
            ["git", "--no-optional-locks", *args], cwd=cwd, capture_output=True, text=True,
            timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip() if res.returncode == 0 else None


def code_version(package_dir: Path | None = None) -> dict[str, Any]:
    """``{"commit": <sha>, "dirty": <bool>}`` of the git checkout the running bopac is imported
    from. ``dirty`` is true when a tracked file differs from that commit (untracked files are not
    counted). Both None when the package is not a tracked file of a git checkout (an installed
    wheel, a copy inside some other repository, no git)."""
    pkg = package_dir or Path(__file__).resolve().parents[1]   # .../src/bopac
    if _git(["ls-files", "--error-unmatch", "__init__.py"], pkg) is None:
        return {"commit": None, "dirty": None}
    status = _git(["status", "--porcelain", "--untracked-files=no"], pkg)
    return {
        "commit": _git(["rev-parse", "HEAD"], pkg),
        "dirty": None if status is None else bool(status),
    }


def config_digest(cfg: Mapping[str, Any]) -> str:
    """sha256 of a resolved campaign config (``extends:`` merged), as canonical JSON (sorted
    keys), so the same settings give the same hash whatever the file's layout or comments."""
    blob = json.dumps(cfg, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def host_info() -> dict[str, Any]:
    return {"name": socket.gethostname(), "machine": platform.machine(), "cpu": _cpu_model(),
            "cores": os.cpu_count()}


def thread_info(threads: int | None) -> dict[str, Any]:
    """The requested cap and what torch actually runs with (after `run_campaign` capped it)."""
    import torch

    return {
        "requested": threads,
        "torch": torch.get_num_threads(),
        "torch_interop": torch.get_num_interop_threads(),
        "env": {v: os.environ.get(v) for v in _THREAD_ENV},
    }


def resolved_bo(bo: Any, n_dims: int) -> dict[str, Any] | None:
    """The ``bo:`` block with every default filled in (`BoConfig` holds them all), plus what
    only the problem's dimension resolves: the dropout node's ``d`` (``d_resolved``) and TuRBO's
    ``fail_tol`` (``fail_tol_resolved``). None when no `BoConfig` was given (Ax's default)."""
    if bo is None:
        return None
    from bopac.optim.dropout import DropoutConfig
    from bopac.optim.turbo import TurboConfig

    out = dataclasses.asdict(bo)
    if bo.strategy == "dropout":
        cfg = bo.dropout or DropoutConfig()
        out["dropout"] = {**dataclasses.asdict(cfg), "d_resolved": cfg.resolve_d(n_dims)}
    elif bo.strategy == "turbo":
        tc = bo.turbo or TurboConfig()
        out["turbo"] = {
            **dataclasses.asdict(tc),
            "fail_tol_resolved": tc.fail_tol if tc.fail_tol is not None else max(4, n_dims),
        }
    return out


def resolved_viz(viz: Any, batch_size: int) -> dict[str, Any]:
    """The ``viz:`` block, plus the intervals actually recorded at ``batch_size`` (whole rounds,
    `VizConfig.strides`)."""
    record_every, contour_every = viz.strides(batch_size)
    return {**dataclasses.asdict(viz), "record_every_effective": record_every,
            "contour_every_effective": contour_every}


def prescreen_mode(problem: Any) -> str | bool:
    """``"abandon"`` / ``"partial"`` when a `PrescreenedProblem` is among the problem's wrappers
    (`CachedProblem` / `PrescreenedProblem` hold theirs in ``_inner``, `FixedProblem` in
    ``_wrapped``), else False."""
    p = problem
    for _ in range(10):
        if p is None:
            break
        mode = getattr(p, "on_skip", None)
        if isinstance(mode, str):
            return mode
        p = getattr(p, "_inner", None) or getattr(p, "_wrapped", None)
    return False

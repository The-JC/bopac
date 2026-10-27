"""Cached `Run` access, figure memoisation, stale detection, trash ops.

Everything the Dash callbacks touch the filesystem through. `get_run` /
`figure` are memoised on a per-run *signature* (the mtimes of the five files
a run writes) so a finished run loads and every figure computes exactly once,
while a live run re-reads whenever it appends. All path handling goes through
`run_dir`, which refuses traversal and symlinks out of `results/`.
"""

from __future__ import annotations

import json
import shutil
import socket
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from bopac import analysis

DEFAULT_RESULTS = analysis.DEFAULT_RESULTS

#: mtimes of these define a run's signature -- any append bumps one of them.
_SIG_FILES = ("status.json", "manifest.json", "best.yaml", "trials.parquet", "trials.jsonl")

#: the stale thresholds and the pid / heartbeat probes live in `bopac.analysis` (the run index
#: needs them too); kept here under their old names
_STALE_AFTER_S = analysis.STALE_AFTER_S
_STALE_AFTER_NO_HEARTBEAT_S = analysis.STALE_AFTER_NO_HEARTBEAT_S


class RunBusyError(RuntimeError):
    """Raised by `trash_run` when the run is still actively `running`."""


# ------------------------------------------------------------------ paths

def run_dir(name: str, results_dir: str | Path = DEFAULT_RESULTS) -> Path:
    """`results/<name>/` as a `Path`, after rejecting anything that isn't a
    plain child directory name (no `/`, no `..`, no leading dot) and any
    symlink. Does not require the directory to exist."""
    if not name or name != Path(name).name or name.startswith("."):
        raise ValueError(f"unsafe run name: {name!r}")
    root = Path(results_dir).resolve()
    d = root / name
    if d.is_symlink():
        raise ValueError(f"{name!r} is a symlink")
    if d.exists() and root not in d.resolve().parents:
        raise ValueError(f"{name!r} escapes {root}")
    return d


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def _signature(d: Path) -> tuple[float, ...]:
    return tuple(_mtime(d / f) for f in _SIG_FILES)


def _dir_size(d: Path) -> int:
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file())


# --------------------------------------------------------------- run cache

# Bounded so a long-lived server browsing many runs (and, for figures, many
# `highlight=<trial>` variants) doesn't grow without limit. Insertion-ordered
# dict -> `next(iter(...))` is the oldest entry.
_RUN_CACHE_MAX = 64
_FIG_CACHE_MAX = 512

_RUN_CACHE: dict[tuple, analysis.Run] = {}


def _evict_oldest(cache: dict, keep: int) -> None:
    while len(cache) > keep:
        del cache[next(iter(cache))]


def get_run(name: str, results_dir: str | Path = DEFAULT_RESULTS) -> analysis.Run:
    """`analysis.load_run(results/<name>)`, memoised on the run signature. A
    finished run loads once; a live run reloads only when it appends."""
    d = run_dir(name, results_dir)
    key = (str(d), _signature(d))
    hit = _RUN_CACHE.get(key)
    if hit is not None:
        return hit
    run = analysis.load_run(d)
    for stale in [k for k in _RUN_CACHE if k[0] == str(d)]:
        del _RUN_CACHE[stale]
    _RUN_CACHE[key] = run
    _evict_oldest(_RUN_CACHE, _RUN_CACHE_MAX)
    return run


def get_index(results_dir: str | Path = DEFAULT_RESULTS) -> pd.DataFrame:
    """One row per run under `results/` -- a thin pass-through to
    `analysis.run_index` (itself mtime-cached; already returns a fresh copy
    callbacks may mutate)."""
    return analysis.run_index(results_dir)


# ------------------------------------------------------------- figure cache

_FIG_CACHE: dict[tuple, go.Figure] = {}


def _kw_key(kw: dict) -> tuple | None:
    try:
        return tuple(sorted((k, v if isinstance(v, (str, int, float, bool, type(None)))
                             else repr(v)) for k, v in kw.items()))
    except TypeError:
        return None


def figure(
    name: str, results_dir: str | Path, fn_name: str, **kw
) -> go.Figure:
    """`getattr(analysis, fn_name)(get_run(name), **kw)`, memoised on
    `(dir, signature, fn_name, kw)`. Finished-run figures compute once."""
    d = run_dir(name, results_dir)
    sig = _signature(d)
    kwk = _kw_key(kw)
    key = None if kwk is None else (str(d), sig, fn_name, kwk)
    if key is not None:
        hit = _FIG_CACHE.get(key)
        if hit is not None:
            return hit
    with analysis.no_stamp():  # the board's sticky run header identifies each figure
        fig = getattr(analysis, fn_name)(get_run(name, results_dir), **kw)
    if key is not None:
        for stale in [
            k for k in _FIG_CACHE
            if k[0] == str(d) and k[2] == fn_name and k[3] == kwk and k[1] != sig
        ]:
            del _FIG_CACHE[stale]
        _FIG_CACHE[key] = fig
        _evict_oldest(_FIG_CACHE, _FIG_CACHE_MAX)
    return fig


def compare_figure(names: list[str], results_dir: str | Path, fn_name: str, **kw) -> go.Figure:
    """`getattr(analysis, fn_name)([get_run(n) for n in names], **kw)` -- a
    multi-run figure for the compare page. Not cached (comparing is rare and the
    key would be unwieldy); each `get_run` is still memoised."""
    runs = [get_run(n, results_dir) for n in names]
    with analysis.no_stamp():
        return getattr(analysis, fn_name)(runs, **kw)


# ----------------------------------------------------------- stale detection

_pid_alive = analysis.pid_alive
_last_activity_age = analysis.last_activity_age


def _pid_alive_here(status: dict) -> bool:
    pid, host = status.get("pid"), status.get("host")
    return isinstance(pid, int) and host == socket.gethostname() and _pid_alive(pid) is True


def run_state(name: str, results_dir: str | Path = DEFAULT_RESULTS) -> str:
    """`status.json` `state`, with `"running"` downgraded to `"stale"` when the
    campaign process is provably gone (pid dead on this host) or -- for a
    process we can't probe directly (other host) -- no heartbeat / journal
    write for >10 min (>1 h for pre-heartbeat runs). A live pid on this host
    is authoritative: a slow round never makes a running campaign `stale`.
    Returns `running | finished | interrupted | stale | unknown`
    (`analysis.live_state`, the same answer the run index gives)."""
    return analysis.live_state(run_dir(name, results_dir))


def mark_finished(name: str, results_dir: str | Path = DEFAULT_RESULTS) -> str:
    """Rewrite a hard-killed campaign's `status.json` from `running` -> the
    terminal `interrupted` state so it drops out of the Home "running" list.

    Only touches a run that `run_state` already reports as `stale` (process
    gone / journal silent); refuses one that is genuinely `running`
    (`RunBusyError`) or already terminal (`ValueError`). Returns the new state.
    """
    state = run_state(name, results_dir)
    if state == "running":
        raise RunBusyError(f"{name} is still running -- stop it first")
    if state != "stale":
        raise ValueError(f"{name} is already {state!r}, not a stale run")

    d = run_dir(name, results_dir)
    status = analysis._read_json(d / "status.json")
    status["state"] = "interrupted"
    status.setdefault("finished_at", datetime.now(UTC).isoformat(timespec="seconds"))
    status["finished_by"] = "board:mark_finished"

    tmp = d / "status.json.tmp"
    tmp.write_text(json.dumps(status, indent=2))
    tmp.replace(d / "status.json")
    for key in [k for k in _RUN_CACHE if k[0] == str(d)]:
        del _RUN_CACHE[key]
    return "interrupted"


# ------------------------------------------------------------------- trash

def _trash_dir(results_dir: str | Path) -> Path:
    return Path(results_dir) / ".trash"


def trash_run(name: str, results_dir: str | Path = DEFAULT_RESULTS) -> Path:
    """Move `results/<name>` -> `results/.trash/<name>__<UTC ts>/`. Refuses
    (raises `RunBusyError`) while the run is actively `running` (a `stale` run
    is fair game) -- and, as defense in depth against a wrong `stale` label,
    while its recorded pid is alive on this host or its heartbeat / journal
    was touched within the stale window."""
    if run_state(name, results_dir) == "running":
        raise RunBusyError(f"{name} is still running -- stop it first")
    d = run_dir(name, results_dir)
    status = analysis._read_json(d / "status.json")
    if status.get("state") == "running":
        age = _last_activity_age(d)
        pid, host = status.get("pid"), status.get("host")
        provably_dead = (
            isinstance(pid, int) and host == socket.gethostname() and _pid_alive(pid) is False
        )
        if not provably_dead and (
            _pid_alive_here(status) or (age is not None and age <= _STALE_AFTER_S)
        ):
            raise RunBusyError(f"{name} shows recent activity -- stop it first")
    if not d.is_dir():
        raise FileNotFoundError(f"no such run: {name}")
    trash = _trash_dir(results_dir)
    trash.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dest = trash / f"{name}__{ts}"
    shutil.move(str(d), str(dest))
    return dest


def restore_run(trashed_name: str, results_dir: str | Path = DEFAULT_RESULTS) -> Path:
    """Move `results/.trash/<name>__<ts>/` back to `results/<name>/` (the
    `__<ts>` suffix stripped)."""
    if not trashed_name or trashed_name != Path(trashed_name).name:
        raise ValueError(f"unsafe trash name: {trashed_name!r}")
    src = _trash_dir(results_dir) / trashed_name
    if not src.is_dir():
        raise FileNotFoundError(f"not in trash: {trashed_name}")
    original = trashed_name.rsplit("__", 1)[0] or trashed_name
    dest = run_dir(original, results_dir)
    if dest.exists():
        raise FileExistsError(f"{original} already exists -- won't overwrite")
    shutil.move(str(src), str(dest))
    return dest


def list_trash(results_dir: str | Path = DEFAULT_RESULTS) -> list[dict]:
    """Soft-deleted runs, newest first: `name` (the `<name>__<ts>` dir),
    `original`, `trashed_at`, `size` (bytes)."""
    trash = _trash_dir(results_dir)
    if not trash.is_dir():
        return []
    out = []
    for entry in trash.iterdir():
        if not entry.is_dir() or entry.is_symlink():
            continue
        original, _, ts = entry.name.rpartition("__")
        out.append({
            "name": entry.name,
            "original": original or entry.name,
            "trashed_at": ts,
            "size": _dir_size(entry),
        })
    out.sort(key=lambda r: r["trashed_at"], reverse=True)  # <name>__<UTC ts>, ts sorts lexically
    return out


def empty_trash(results_dir: str | Path = DEFAULT_RESULTS) -> None:
    """`rmtree` the whole `results/.trash/`."""
    trash = _trash_dir(results_dir)
    if trash.is_dir() and not trash.is_symlink():
        shutil.rmtree(trash)

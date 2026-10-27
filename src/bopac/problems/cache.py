"""Transparent on-disk cache for expensive `Problem.evaluate()` calls.

Wraps any Problem so a previously-seen input (e.g. the shared center/Sobol
init points that recur across separate campaigns run to compare acquisition
functions) is served from disk instead of re-running the simulator. Ax never
sees the difference: same parameters/objective/outcome_constraints, same
evaluate() return shape, whether an input hit the cache or not.

Campaigns of the same problem run side by side (several processes, several
hosts on a shared home), each with its own in-memory dict, so a save does not
just write that dict: under an exclusive lock on `<file>.lock` it merges in
what other campaigns have written meanwhile, then replaces the file
atomically (`_save`).
"""

from __future__ import annotations

import fcntl
import json
import os
import socket
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from bopac import term
from bopac.problems.base import Problem

DEFAULT_CACHE_DIR = Path("cache")

#: Top-level key the cache file's own schema version rides under (see
#: `Problem.cache_version`) -- distinct from any real metric name, so it
#: can't collide with a cached `evaluate()` output dict.
_VERSION_KEY = "_cache_version"

#: How entries are keyed. 2 (2026-09-29): on `Problem.simulation_key` -- the
#: grid-snapped netlist values actually simulated, floats to 6 significant
#: digits -- instead of the BO parameters rounded to 9 decimals. A file
#: written with another (or no) key format is discarded like a version
#: mismatch: its keys would never match again anyway.
_KEY_FORMAT_KEY = "_key_format"
_KEY_FORMAT = 2
_KEY_SIG_DIGITS = 6

#: seconds a save waits for the file's lock before it merges and writes without it
_LOCK_TIMEOUT_S = 60.0
#: a scratch file nobody can be writing to any more: no live writer takes this long over a few MB
_STALE_TMP_S = 3600.0


class CachedProblem(Problem):
    """Caches `inner.evaluate()` by the simulated circuit (`simulation_key`), per problem name.

    The cache file (`<cache_dir>/<problem.name>.json`) persists across
    processes, so re-running the same problem — with a different acquisition
    function, or just re-running during development — reuses prior results
    for any input seen before.

    Entries are only ever valid for the `inner.cache_version` that wrote
    them -- see `Problem.cache_version`'s docstring for why a plain
    parameters-only key isn't enough once the *shape* of what `evaluate()`
    returns can change underneath an unchanged parameter set.
    """

    def __init__(self, inner: Problem, cache_dir: Path = DEFAULT_CACHE_DIR):
        self._inner = inner
        # Ax must not see the cache wrapper: forward the problem definition verbatim.
        self.name = inner.name
        self.parameters = inner.parameters
        self.objective = inner.objective
        self.outcome_constraints = inner.outcome_constraints
        self.cheap_truth = getattr(inner, "cheap_truth", False)

        self._version = getattr(inner, "cache_version", 1)
        self._path = Path(cache_dir) / f"{inner.name}.json"
        self._seen: tuple[int, int, int] | None = None   # (inode, size, mtime) last read / written
        self._remove_stale_tmp()
        self._cache = self._load()
        self._hits = 0
        self._misses = 0
        # Whether the most recent evaluate() / evaluate_batch() call was
        # served from cache -- run_campaign reads these to flag it in the
        # per-trial status line.
        self.last_hit: bool | None = None
        self.last_batch_hits: list[bool] = []
        # the inner problem's per-point stage timings (see
        # `SpectreProblem.last_batch_timings`), realigned to the full batch;
        # `{}` for a cache hit, which ran nothing.
        self.last_batch_timings: list[dict[str, float]] = []

    def setup(self) -> None:
        self._inner.setup()

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        """Serve `parameters` from the cache if its simulated circuit was
        seen before (see `_key`); otherwise run it through the inner problem and
        persist the result. A failed inner evaluate() (None) is not cached, so
        a flaky point gets a fresh attempt next time it's requested."""
        key = self._key(parameters)
        self.last_hit = key in self._cache
        self.last_batch_timings = [{}]
        if self.last_hit:
            self._hits += 1
            self._tell_inner(self._cache[key])
            return self._cache[key]

        outputs = self._inner.evaluate(parameters)
        self.last_batch_timings = list(getattr(self._inner, "last_batch_timings", None) or [{}])
        self._misses += 1
        if outputs is not None:
            self._cache[key] = outputs
            self._save()
        return outputs

    def evaluate_batch(
        self, parameters_list: Sequence[dict[str, float]]
    ) -> list[dict[str, float] | None]:
        """Serve cached points from disk; run only the misses through the
        inner problem's (possibly parallel) batch evaluator."""
        keys = [self._key(p) for p in parameters_list]
        results: list[dict[str, float] | None] = [None] * len(parameters_list)
        self.last_hit = None
        self.last_batch_hits = [key in self._cache for key in keys]

        miss_positions = []
        for i, key in enumerate(keys):
            if self.last_batch_hits[i]:
                self._hits += 1
                results[i] = self._cache[key]
                self._tell_inner(results[i])
            else:
                miss_positions.append(i)

        self.last_batch_timings = [{} for _ in keys]
        if miss_positions:
            fresh = self._inner.evaluate_batch([parameters_list[i] for i in miss_positions])
            inner_timings = list(getattr(self._inner, "last_batch_timings", None) or [])
            if len(inner_timings) == len(miss_positions):
                for i, stages in zip(miss_positions, inner_timings, strict=True):
                    self.last_batch_timings[i] = stages
            for i, outputs in zip(miss_positions, fresh, strict=True):
                self._misses += 1
                results[i] = outputs
                if outputs is not None:
                    self._cache[keys[i]] = outputs
            self._save()
        return results

    def _tell_inner(self, outputs: dict[str, float] | None) -> None:
        """A served-from-disk result never reaches the inner problem; let it know (if it wants
        to) so bookkeeping that watches results -- `SpecProblem`'s "was this metric ever
        measured" -- sees cached points too."""
        observe = getattr(self._inner, "observe_cached", None)
        if observe is not None and outputs is not None:
            observe(outputs)

    def unreliable_metrics(self, outputs: dict[str, float]) -> set[str]:
        return self._inner.unreliable_metrics(outputs)

    def floored_metrics(self, outputs: dict[str, float]) -> set[str]:
        return self._inner.floored_metrics(outputs)

    def teardown(self) -> None:
        self._inner.teardown()
        print(term.dim(f"cache[{self.name}]: {self._hits} hits, {self._misses} misses"))

    def _key(self, parameters: dict[str, float]) -> str:
        """JSON of `inner.simulation_key(parameters)` -- what is actually
        simulated (for a Spectre problem: the grid-snapped netlist values),
        so two BO points that produce the same circuit share one entry.
        Floats are written to `_KEY_SIG_DIGITS` significant digits so float
        noise in a derived value can't split an entry."""
        sim = self._inner.simulation_key(parameters)
        rounded = {
            name: (float(f"{value:.{_KEY_SIG_DIGITS}g}")
                   if isinstance(value, float) else value)
            for name, value in sim.items()
        }
        return json.dumps(rounded, sort_keys=True)

    def _load(self, *, quiet: bool = False) -> dict[str, dict[str, float]]:
        """Read the on-disk cache, or start empty if there is none yet, the
        file is unreadable (see the corrupt-file handling below), or its
        stamped `_cache_version` doesn't match `self._version` -- an old
        file (including every pre-versioning file, which has no version
        stamp at all and so never matches) is discarded wholesale rather
        than partially trusted: there's no way to tell *which* of its
        entries still match the current `evaluate()` shape without
        re-running them, which is exactly the cost this cache exists to
        avoid. `quiet` (a merge inside `_save`) leaves out the "discarding" notice: the
        file is about to be overwritten anyway."""
        try:
            with self._path.open("rb") as f:
                self._seen = _stamp(os.fstat(f.fileno()))
                raw = json.loads(f.read().decode())
        except FileNotFoundError:
            self._seen = None
            return {}
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            # A run killed mid-`_save()` leaves a truncated file. Don't let a
            # stale cache abort every future run -- set it aside and start fresh.
            broken = self._path.with_suffix(".json.corrupt")
            self._path.replace(broken)
            self._seen = None
            print(term.warn(
                f"cache[{self.name}]: {self._path} is corrupt ({exc}); "
                f"moved to {broken.name}, starting with an empty cache"
            ))
            return {}
        stored_version = raw.get(_VERSION_KEY) if isinstance(raw, dict) else None
        stored_format = raw.get(_KEY_FORMAT_KEY) if isinstance(raw, dict) else None
        if stored_version != self._version or stored_format != _KEY_FORMAT:
            if raw and not quiet:
                print(term.dim(
                    f"cache[{self.name}]: schema version / key format changed "
                    f"({stored_version!r}/{stored_format!r} -> "
                    f"{self._version!r}/{_KEY_FORMAT!r}) -- discarding "
                    f"{self._path}'s old entries"
                ))
            return {}
        return raw.get("entries", {})

    def _save(self) -> None:
        """Merge, then write the whole cache dict back out, atomically.

        Other campaigns of this problem hold their own dicts and rewrite the same file, so
        writing ours alone would drop whatever they added since we read it (last writer
        wins). Under an exclusive lock on `<file>.lock` -- a file of its own, since the data
        file is replaced by every write and a lock on it would protect nothing -- we re-read
        the file when it is not the one we last read or wrote (inode, size and mtime of the
        freshly opened file: the usual save finds it unchanged and costs no more than
        before), add the entries we do not have (ours win on a clash), and replace the file.
        Write-then-rename: `os.replace` is atomic, so `_load()` sees the old cache or the
        new one, never a partial JSON file."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked():
            if self._changed_on_disk():
                for key, outputs in self._load(quiet=True).items():
                    self._cache.setdefault(key, outputs)
            payload = {_VERSION_KEY: self._version, _KEY_FORMAT_KEY: _KEY_FORMAT,
                       "entries": self._cache}
            tmp = self._tmp_path()
            try:
                tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
                written = _stamp(tmp.stat())    # the inode, size and mtime the file keeps
                tmp.replace(self._path)  # atomic; _load() sees the old or new file, never a partial
            except BaseException:
                tmp.unlink(missing_ok=True)     # a full disk / quota must not strand a copy of it
                raise
            self._seen = written

    def _changed_on_disk(self) -> bool:
        """Is the file anything other than what this instance last read or wrote? (Opening it
        first makes NFS revalidate its attributes, so a write from another host is seen.)"""
        try:
            with self._path.open("rb") as f:
                return _stamp(os.fstat(f.fileno())) != self._seen
        except FileNotFoundError:
            return self._seen is not None

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Hold the exclusive lock on `<file>.lock` (released at exit, or when the process
        dies). Waits up to `_LOCK_TIMEOUT_S`; a filesystem without locks, or a lock that
        stays taken, only costs the protection (a warning for the latter): the save still
        merges and replaces atomically, so the loss window is the milliseconds of one save."""
        lock = self._path.with_name(self._path.name + ".lock")
        try:
            fh = lock.open("a")
        except OSError:
            yield
            return
        try:
            deadline = time.monotonic() + _LOCK_TIMEOUT_S
            while True:
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() > deadline:
                        print(term.warn(f"cache[{self.name}]: {lock.name} stayed locked for "
                                        f"{_LOCK_TIMEOUT_S:.0f}s; saving without it"))
                        break
                    time.sleep(0.05)
                except OSError:
                    break   # no locking on this filesystem
            yield
        finally:
            fh.close()

    def _tmp_path(self) -> Path:
        """`<problem>.json.<host>.<pid>.tmp`: the host, because the cache directory is often on
        a home shared by several hosts, where a pid alone is not an identity."""
        return self._path.with_suffix(f".json.{_HOST}.{os.getpid()}.tmp")

    def _remove_stale_tmp(self) -> None:
        """Delete the scratch files that killed saves leave behind (a SIGKILL between the
        write and the rename; they are as big as the cache, several MB each). Ours to delete:
        `<problem>.json.<this host>.<pid>.tmp` of a dead pid, and anything of this problem
        (also another host's, or the older `<problem>.json.<pid>.tmp`) not touched for
        `_STALE_TMP_S` (a live save is over in seconds)."""
        now = time.time()
        for f in self._path.parent.glob(f"{self._path.name}.*.tmp"):
            try:
                age = now - f.stat().st_mtime
                middle = f.name[len(self._path.name) + 1:-len(".tmp")]
                host, _, pid = middle.rpartition(".")
                dead = host == _HOST and pid.isdigit() and not _pid_alive(int(pid))
                if dead or age > _STALE_TMP_S:
                    f.unlink()
            except OSError:
                pass    # gone already (another campaign cleaned it), or not ours to remove


_HOST = socket.gethostname().split(".")[0].replace(".", "_") or "host"


def _stamp(st: os.stat_result) -> tuple[int, int, int]:
    return st.st_ino, st.st_size, st.st_mtime_ns


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True      # somebody else's live process
    return True

"""Live RSS + CPU% of this process and its Spectre subprocess children.

Exists so a user watching `bopac-run`'s progress display can catch a
runaway trial (unbounded memory growth, a spinning/hung Spectre worker)
from the CLI output itself, instead of having to SSH into the host
separately and check `ps`/`free`/`py-spy` after the fact.

Spectre always runs as a real local subprocess of the `bopac-run` process
(`bopac.spectre` -> `virtuoso_bridge`'s `SpectreSimulator.local`), so
walking this process's descendants (`psutil.Process.children(recursive=True)`)
reaches every concurrent Spectre worker `SpectreProblem.evaluate_batch`
spawned, not just the parent's own usage.
"""

from __future__ import annotations

import time

import psutil

_MIN_INTERVAL_S = 1.0  # no need to re-walk /proc faster than a display refreshes


class ProcStats:
    """`sample()` -> `(rss_bytes, cpu_pct)` summed over this process and
    every live descendant, throttled to about once a second regardless of
    how often `sample()` is called.

    `psutil.Process.cpu_percent()` reports the delta since the *previous*
    call on that same `Process` object (0.0 on a brand new one) -- child
    `Process` objects are cached across samples so a given child's CPU%
    doesn't read 0 forever; a child seen for the first time this tick
    legitimately reads 0 until the next sample picks it up again.
    """

    def __init__(self) -> None:
        # Constructed from `main()` (via `_make_reporter`) before the campaign
        # loop starts -- a `psutil.Error` here (e.g. `AccessDenied` reading our
        # own process under an unusual sandbox) must not abort a campaign
        # launch over a display nicety, so it degrades to an always-zero
        # `sample()` instead of propagating.
        self._root: psutil.Process | None = None
        try:
            root = psutil.Process()
            root.cpu_percent()  # prime the delta baseline for the root
            self._root = root
        except psutil.Error:
            pass
        self._children: dict[int, psutil.Process] = {}
        self._last_sample_at = 0.0
        self._last_result = (0, 0.0)

    def sample(self) -> tuple[int, float]:
        if self._root is None:
            return self._last_result
        now = time.monotonic()
        if now - self._last_sample_at < _MIN_INTERVAL_S:
            return self._last_result
        self._last_sample_at = now

        try:
            live = self._root.children(recursive=True)
        except psutil.Error:
            live = []
        seen: dict[int, psutil.Process] = {}
        procs = [self._root]
        for child in live:
            proc = self._children.get(child.pid, child)
            seen[child.pid] = proc
            procs.append(proc)
        self._children = seen  # drop entries for children that have since exited

        rss = 0
        cpu = 0.0
        for proc in procs:
            # A child can exit between `children()` listing it and the calls
            # below -- routine under a fast-turnover Spectre batch, not a bug.
            try:
                rss += proc.memory_info().rss
                cpu += proc.cpu_percent()
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue

        self._last_result = (rss, cpu)
        return self._last_result

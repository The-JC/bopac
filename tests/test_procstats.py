"""`bopac.procstats.ProcStats` -- throttling, CPU% delta caching across
calls, and tolerance of children that exit mid-sample. Everything here runs
against a fake `psutil.Process` tree (monkeypatched), never the real one --
matches the pattern `tests/test_cli.py` uses for `rich`/console fakes."""

from __future__ import annotations

import types

import psutil
import pytest

from bopac import procstats


class _FakeProc:
    def __init__(
        self, pid: int, rss: int, cpu: float, children: list[_FakeProc] | None = None,
        *, fail: str | None = None,
    ) -> None:
        self.pid = pid
        self._rss = rss
        self._cpu = cpu
        self._children = children or []
        self._fail = fail  # "memory_info" or "cpu_percent" -> raise NoSuchProcess there

    def children(self, recursive: bool = False) -> list[_FakeProc]:
        return self._children

    def memory_info(self) -> types.SimpleNamespace:
        if self._fail == "memory_info":
            raise psutil.NoSuchProcess(self.pid)
        return types.SimpleNamespace(rss=self._rss)

    def cpu_percent(self) -> float:
        if self._fail == "cpu_percent":
            raise psutil.NoSuchProcess(self.pid)
        return self._cpu


def _stats_with_root(monkeypatch: pytest.MonkeyPatch, root: _FakeProc) -> procstats.ProcStats:
    monkeypatch.setattr(procstats.psutil, "Process", lambda *a, **k: root)
    return procstats.ProcStats()


def test_construction_degrades_gracefully_when_psutil_cannot_read_self(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`ProcStats()` is built from `main()` before the campaign loop starts
    (`cli._make_reporter`) -- a `psutil.Error` reading our own process must
    not raise out of `__init__` and abort a campaign launch over what is
    only a display nicety; it should degrade to an always-zero `sample()`."""

    def _raise(*a: object, **k: object) -> _FakeProc:
        raise psutil.AccessDenied(1)

    monkeypatch.setattr(procstats.psutil, "Process", _raise)
    stats = procstats.ProcStats()  # must not raise
    assert stats.sample() == (0, 0.0)


def test_sample_sums_root_and_children(monkeypatch: pytest.MonkeyPatch) -> None:
    child = _FakeProc(pid=2, rss=500, cpu=100.0)
    root = _FakeProc(pid=1, rss=1000, cpu=20.0, children=[child])
    stats = _stats_with_root(monkeypatch, root)

    rss, cpu = stats.sample()
    assert rss == 1500
    assert cpu == 120.0


def test_sample_is_throttled(monkeypatch: pytest.MonkeyPatch) -> None:
    root = _FakeProc(pid=1, rss=1000, cpu=20.0)
    stats = _stats_with_root(monkeypatch, root)

    first = stats.sample()
    root._rss = 999_999  # a real change the throttled call must NOT see yet
    second = stats.sample()
    assert second == first

    stats._last_sample_at = 0.0  # force the throttle window to have elapsed
    third = stats.sample()
    assert third != first


def test_sample_swallows_a_child_that_exited_mid_walk(monkeypatch: pytest.MonkeyPatch) -> None:
    gone = _FakeProc(pid=2, rss=500, cpu=100.0, fail="memory_info")
    alive = _FakeProc(pid=3, rss=300, cpu=10.0)
    root = _FakeProc(pid=1, rss=1000, cpu=20.0, children=[gone, alive])
    stats = _stats_with_root(monkeypatch, root)

    rss, cpu = stats.sample()
    assert rss == 1000 + 300  # `gone`'s contribution dropped, not raised
    assert cpu == 20.0 + 10.0


def test_children_process_objects_are_cached_across_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`psutil.Process.children()` returns a *new* `Process` object every
    call, even for the same live pid -- `cpu_percent()` is a delta since the
    *previous* call on that specific object, so if the sampler used whatever
    `children()` handed back each tick instead of caching by pid, CPU% would
    silently read 0 forever. Confirm the first-seen `Process` object for a
    given pid is what actually gets sampled on the next tick, not the fresh
    one `children()` returns."""
    first_seen = _FakeProc(pid=2, rss=500, cpu=100.0)

    class _RootWithFreshChildren(_FakeProc):
        def children(self, recursive: bool = False) -> list[_FakeProc]:
            # a distinct object each call, same pid -- mirrors real psutil
            return [_FakeProc(pid=2, rss=500, cpu=100.0)]

    root = _RootWithFreshChildren(pid=1, rss=1000, cpu=20.0)
    monkeypatch.setattr(procstats.psutil, "Process", lambda *a, **k: root)
    stats = procstats.ProcStats()

    stats._children = {2: first_seen}  # type: ignore[assignment]  # _FakeProc stands in for psutil.Process
    stats.sample()

    assert stats._children[2] is first_seen

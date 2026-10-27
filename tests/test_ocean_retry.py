"""`OceanWorker.evaluate` restarts the interpreter and retries when an existing results
directory cannot be opened (licence / resource shortage), instead of silently returning nil."""

from __future__ import annotations

from pathlib import Path

from bopac.ocean import OceanWorker


class _Scripted(OceanWorker):
    """No real ocean process: `_read_until` answers from a script of open/not-open outcomes."""

    def __init__(self, opens: list[bool], **kw) -> None:
        super().__init__(cmd="ocean", open_backoff=0.0, **kw)
        self.opens = list(opens)
        self.restarts = 0
        self.calls = 0

    def _ensure(self) -> None:
        pass

    def _send(self, text: str) -> None:
        pass

    def _read_until(self, sentinel: str, timeout: float) -> list[str]:
        self.calls += 1
        opened = self.opens.pop(0) if self.opens else self.opens_default
        head = "@@OPEN t" if opened else "@@OPEN nil"
        return [head, "@@R gain 42.5", sentinel]

    opens_default = False

    def close_hard(self) -> None:
        self.restarts += 1


def test_retries_until_the_results_open(tmp_path: Path) -> None:
    w = _Scripted([False, False, True])
    vals = w.evaluate(tmp_path, {"gain": "x"})
    assert vals == {"gain": 42.5}
    assert w.open_retried == 2 and w.restarts == 2 and w.calls == 3


def test_gives_up_after_the_retry_budget(tmp_path: Path) -> None:
    w = _Scripted([], open_retries=2)
    vals = w.evaluate(tmp_path, {"gain": "x"})
    assert vals == {"gain": None}
    assert w.open_retried == 2 and w.calls == 3


def test_a_missing_directory_is_not_retried(tmp_path: Path) -> None:
    w = _Scripted([False])
    assert w.evaluate(tmp_path / "gone", {"gain": "x"}) == {"gain": None}
    assert w.open_retried == 0 and w.calls == 1


def test_a_clean_open_costs_nothing(tmp_path: Path) -> None:
    w = _Scripted([True])
    assert w.evaluate(tmp_path, {"gain": "x"}) == {"gain": 42.5}
    assert w.open_retried == 0 and w.restarts == 0 and w.calls == 1

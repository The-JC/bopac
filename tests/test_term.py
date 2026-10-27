import pytest

from bopac import term


def test_paint_is_noop_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(term, "_ENABLED", False)
    assert term.paint("hello", "red", "bold") == "hello"
    assert term.ok("done") == "done"
    assert term.bad("nope") == "nope"


def test_paint_wraps_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(term, "_ENABLED", True)
    painted = term.paint("hi", "green")
    assert painted == "\033[32mhi\033[0m"
    # composable helpers use the same code table
    assert term.warn("x") == "\033[33mx\033[0m"


def test_paint_without_styles_returns_plain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(term, "_ENABLED", True)
    assert term.paint("plain") == "plain"

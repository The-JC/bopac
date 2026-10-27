"""DC operating-point pre-screen (`bopac.problems.prescreen`). Offline:
Spectre is stubbed; the real-Spectre exactness check lives in the session
notes / plan doc (DC-only metrics identical on an LDO, <= 1.2e-5 relative
on miller, 0 feasible points skipped)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

from bopac.problems import prescreen as ps
from bopac.problems.miller import Miller

NETLISTS = Path(ps.__file__).parent / "netlists"


@pytest.mark.parametrize("deck", ["miller_cl_tb.scs", "ota5t_cl_tb.scs"])
def test_dc_only_deck_keeps_dc_and_info_drops_the_rest(deck: str) -> None:
    text = (NETLISTS / deck).read_text()
    dc = ps.dc_only_text(text)
    live = [ln for ln in dc.splitlines() if not ln.startswith("// [prescreen]")]
    live_text = "\n".join(live)
    assert "dcOp dc " in live_text and "dcOpInfo info " in live_text
    # no live statement is an expensive analysis any more
    assert not [ln for ln in live if ps._ANALYSIS_RE.match(ln)]
    # nothing else changed: every non-analysis line survives verbatim
    commented = [ln for ln in dc.splitlines() if ln.startswith("// [prescreen]")]
    assert len(live) + len(commented) == len(text.splitlines())
    assert commented, "expected at least one expensive analysis in the deck"


def test_violated_respects_margin() -> None:
    cons = ["power <= 10e-6", "gain >= 30"]
    assert ps.violated({"power": 11e-6}, cons) == ["power <= 10e-6"]
    assert ps.violated({"power": 10e-6 * (1 + 5e-5)}, cons) == []      # inside the margin
    assert ps.violated({"power": 9e-6, "gain": 20.0}, cons) == ["gain >= 30"]
    assert ps.violated({}, cons) == []                                  # nothing DC-known


def _supply(tail_a: float, stage2_a: float) -> dict:
    """The DC op-point currents of Miller's two supply devices."""
    return {"dcOpInfo_I0.N0:id": tail_a, "dcOpInfo_I0.N4:id": stage2_a}


def test_problems_declare_their_dc_metrics() -> None:
    miller = Miller.__new__(Miller)
    dc = miller.dc_metrics(_supply(5e-6, 5e-6))
    assert set(dc) == {"power"}
    assert dc["power"] == pytest.approx(8e-6)           # 0.8 V x (5 + 5) uA
    assert miller.dc_metrics({}) == {}                   # no supply op -> nothing to screen on
    assert miller.dc_metrics({"dcOpInfo_I0.N0:id": 5e-6}) == {}   # one supply device missing


class _FakeInner(Miller):
    """miller whose full evaluation is a stub (records what it was asked)."""

    def __init__(self) -> None:
        super().__init__(spectre_model_path=None)
        self.asked: list[dict] = []

    def evaluate_batch(
        self, parameters_list: Sequence[dict[str, float]]
    ) -> list[dict[str, float] | None]:
        self.asked += list(parameters_list)
        self.last_batch_timings = [{"simulate": 5.0} for _ in parameters_list]
        return [{"power": 8e-6, "gain": 40.0, "gbw": 20e6, "pm": 60.0, "settleTime": 1e-6}
                for _ in parameters_list]


def _fake_dc(monkeypatch, per_point: list[dict | None]) -> None:
    def result(d):
        if d is None:
            return SimpleNamespace(ok=False, data={}, errors=["no convergence"], metadata={})
        return SimpleNamespace(ok=True, data=d, errors=[], metadata={})
    monkeypatch.setattr(ps.spectre, "simulate_netlists",
                        lambda *a, **k: [result(d) for d in per_point])
    monkeypatch.setattr(ps.spectre, "simulate_netlist", lambda *a, **k: result(per_point[0]))
    monkeypatch.setattr(ps.spectre, "raise_for_environment_error", lambda *a, **k: None)


@pytest.mark.parametrize("on_skip", ["abandon", "partial"])
def test_wrapper_skips_and_merges_in_order(monkeypatch, on_skip: str) -> None:
    good = _supply(5e-6, 5e-6)    # power 8 uW, inside `power <= 10e-6`
    off = _supply(8e-6, 8e-6)     # power 12.8 uW, over the bound
    _fake_dc(monkeypatch, [off, good, None, good])
    inner = _FakeInner()
    pre = ps.PrescreenedProblem(inner, on_skip=on_skip)
    pts = [{p.name: p.bounds[0] * (1 + i) for p in Miller.parameters} for i in range(4)]
    out = pre.evaluate_batch(pts)

    assert inner.asked == [pts[1], pts[3]]          # only the survivors ran fully
    ran1, ran3 = out[1], out[3]
    assert ran1 is not None and ran3 is not None
    assert ran1["prescreen_skip"] == 0.0 and ran3["pm"] == 60.0
    assert out[2] is None                            # DC did not converge -> abandoned
    if on_skip == "partial":
        skipped = out[0]
        assert skipped is not None
        assert skipped["prescreen_skip"] == 1.0
        assert set(skipped) == {"power", "prescreen_skip"}
        assert skipped["power"] == pytest.approx(12.8e-6)
    else:
        assert out[0] is None
    assert len(pre.last_batch_timings) == 4
    assert "simulate" in pre.last_batch_timings[1] and "simulate" not in pre.last_batch_timings[0]
    assert (pre.skipped, pre.screened) == (2, 4)


def test_wrapper_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="on_skip"):
        ps.PrescreenedProblem(_FakeInner(), on_skip="maybe")
    from bopac.problems.booth import Booth
    with pytest.raises(TypeError, match="SpectreProblem"):
        ps.PrescreenedProblem(Booth())  # type: ignore[arg-type]


def test_dc_only_text_comments_backslash_continuations():
    text = 'a info what=oppoint\ntran tran stop=1n \\\n    write="x" \\\n    maxiters=5\ndcOp dc\n'
    out = ps.dc_only_text(text).splitlines()
    assert out[1].startswith("// [prescreen] tran")
    assert out[2].startswith("// [prescreen]") and out[3].startswith("// [prescreen]")
    assert out[4] == "dcOp dc"

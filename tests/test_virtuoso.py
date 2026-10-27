"""Offline tests for `bopac.virtuoso` -- the multi-test output merge.

`maeExportOutputView` is single-test, so `_read_outputs` exports each test a
session defines and merges. These fake the bridge client to check the CSV
parse + merge without a live Virtuoso.
"""

from __future__ import annotations

import time

import pytest

from bopac import virtuoso

_CSV = {
    "op_point": (
        ",Parameter,Nominal,,,,,\n,vac,1,,,,,\n\n"
        "Test,Output,Nominal,Spec,Weight,Pass/Fail,Min,Max\n"
        "op_point,vout_dc,1.032,,,,1.032,1.032\n"
        "op_point,iin_uA,572.4,,,,572.4,572.4\n"
        "op_point,/vout,,,,,,\n"  # waveform row -> skipped
    ),
    "ac_stb": (
        "Test,Output,Nominal,Spec,Weight,Pass/Fail,Min,Max\n"
        "ac_stb,PM_deg,-88.17,,,,-88.17,-88.17\n"
        "ac_stb,UGF_Hz,3.296e6,,,,3.296e6,3.296e6\n"
    ),
    "tran_step": (
        "Test,Output,Nominal,Spec,Weight,Pass/Fail,Min,Max\n"
        "tran_step,undershoot_mV,103,,,,103,103\n"
    ),
}


class _FakeClient:
    def __init__(self) -> None:
        self.exported: list[str] = []

    def execute_skill(self, expr: str, **_kw: object):
        class _R:
            output = ""
            errors: list = []

        if expr.startswith("maeGetSetup"):
            _R.output = '("op_point" "ac_stb" "tran_step")'
        elif expr.startswith("maeExportOutputView"):
            test = expr.split('?testName "', 1)[1].split('"', 1)[0]
            self.exported.append(test)
            self._pending = test
        return _R()

    def download_file(self, _remote: str, local: str) -> None:
        from pathlib import Path

        Path(local).write_text(_CSV[self._pending])


def test_read_outputs_merges_every_test() -> None:
    c = _FakeClient()
    out = virtuoso._read_outputs(c, "fnxSession9", "Interactive.1")
    assert c.exported == ["op_point", "ac_stb", "tran_step"]
    assert out == {
        "vout_dc": 1.032,
        "iin_uA": 572.4,
        "PM_deg": -88.17,
        "UGF_Hz": 3.296e6,
        "undershoot_mV": 103.0,
    }


def test_session_tests_parses_skill_list() -> None:
    c = _FakeClient()
    assert virtuoso._session_tests(c, "s") == ["op_point", "ac_stb", "tran_step"]


# --- parallel batch (corner per point) ---------------------------------------

_BATCH_CSV = {
    "op_point": (
        "Test,Output,Nominal,Spec,Weight,Pass/Fail,Min,Max,bo_0,bo_1\n"
        "op_point,vout_dc,1.0,,,,1,1,1.01,0.98\n"
        "op_point,iin_uA,500,,,,,,540,610\n"
        "op_point,/vout,,,,,,,,,\n"
    ),
    "ac_stb": (
        "Test,Output,Nominal,Spec,Weight,Pass/Fail,Min,Max,bo_0,bo_1\n"
        "ac_stb,PM_deg,60,,,,,,72,-5\n"
    ),
}


class _BatchClient:
    """Fake bridge for `simulate_batch`: records corner setup and serves the
    two-corner Detail CSVs. The run/wait step is patched out in the test."""

    def __init__(self) -> None:
        self.setup_skill = ""
        self.deleted_corners = 0

    def execute_skill(self, expr: str, **_kw: object):
        class _R:
            output = "t"
            errors: list = []

        if "maeGetSetup" in expr and "corners" in expr and "maeDeleteCorner" in expr:
            self.deleted_corners += 1
        elif expr.startswith("maeGetSetup") and '"corners"' not in expr:
            _R.output = '("op_point" "ac_stb")'
        elif expr.startswith("let((s)") and "maeSetCorner" in expr:
            self.setup_skill = expr
        elif expr.startswith("maeExportOutputView"):
            self._pending = expr.split('?testName "', 1)[1].split('"', 1)[0]
        return _R()

    def download_file(self, _remote: str, local: str) -> None:
        from pathlib import Path

        Path(local).write_text(_BATCH_CSV[self._pending])


def test_simulate_batch_one_corner_per_point(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(virtuoso, "_run_and_wait_local", lambda *a, **k: ("Interactive.3", "done"))
    c = _BatchClient()
    pts = [{"wf_ppass": "8", "c_cm": "3000"}, {"wf_ppass": "2", "c_cm": "500"}]
    out = virtuoso.simulate_batch(c, "fnxSession9", pts, timeout=5)

    assert out == [
        {"vout_dc": 1.01, "iin_uA": 540.0, "PM_deg": 72.0},
        {"vout_dc": 0.98, "iin_uA": 610.0, "PM_deg": -5.0},
    ]
    # both points' vars went into their own corner
    assert 'maeSetCorner("bo_0"' in c.setup_skill and 'maeSetCorner("bo_1"' in c.setup_skill
    assert 'maeSetVar("wf_ppass" "8" ?typeName "corner" ?typeValue \'("bo_0")' in c.setup_skill
    assert c.deleted_corners == 2  # cleared before + after


def test_simulate_batch_single_point_skips_corners(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(virtuoso, "simulate", lambda *a, **k: {"vout_dc": 1.0})
    c = _BatchClient()
    out = virtuoso.simulate_batch(c, "s", [{"wf_ppass": "8"}], timeout=5)
    assert out == [{"vout_dc": 1.0}] and c.deleted_corners == 0  # went through `simulate`


def test_dialog_dismisser_presses_ok_until_stopped() -> None:
    """The background OK-presser fires while the context is open (so ADE's
    '>100 points, continue?' modal can't wedge a batch run) and stops after."""
    calls: list[int] = []

    class _C:
        def dismiss_dialog(self, *_a: object, **_k: object) -> list:
            calls.append(1)
            return []

    c = _C()
    with virtuoso._dialog_dismisser(c, every=0.02):
        time.sleep(0.1)
    assert calls  # pressed at least once
    n = len(calls)
    time.sleep(0.1)
    assert len(calls) == n  # thread stopped when the context closed


def test_simulate_batch_chunks_below_point_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """>100 points would trip ADE's confirmation dialog -> split into runs."""
    chunks: list[int] = []

    def fake_chunk(_c: object, _s: str, chunk: list, _t: int) -> list[dict]:
        chunks.append(len(chunk))
        return [{"i": float(k)} for k in range(len(chunk))]

    monkeypatch.setattr(virtuoso, "_simulate_chunk", fake_chunk)
    pts = [{"x": str(k)} for k in range(250)]
    out = virtuoso.simulate_batch(object(), "s", pts, max_points_per_run=96)

    assert chunks == [96, 96, 58]      # 250 -> 96 + 96 + 58
    assert len(out) == 250 and out[0] == {"i": 0.0} and out[96] == {"i": 0.0}

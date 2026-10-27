"""End-to-end tests that run the *real* Spectre pipeline -- no monkeypatching.

Everything else in the suite stubs `bopac.spectre`; these do the opposite so
"does a rendered netlist actually simulate and parse" is covered by CI-shaped
tooling rather than a manual dance. They need a working `spectre` binary *and*
a PDK on disk. `spectre` is usually reached through virtuoso-bridge
(`VB_SPECTRE_BIN` -> `cds_spectre`), not a bare binary on PATH, so they are
marked `@pytest.mark.spectre` and `conftest.py` auto-skips them wherever no
bridge/binary is reachable (GitHub Actions, a dev box without the PDK). Run
them with

    pytest -m spectre

on a host wired to a simulator. Point `BOPAC_SPECTRE_MODEL_PATH` at the PDK
model root if it differs from `default_spectre_model_path` on the problem
class.

Assertions stay loose (finite / right sign / feasible-ish): the sizing points
below are arbitrary in-bounds guesses and the PDK will drift, so pinning exact
numbers would make these fragile without adding signal.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pandas as pd
import pytest

from bopac.optim.runner import run_campaign
from bopac.problems.miller import Miller
from bopac.problems.ota5t import Ota5T

pytestmark = pytest.mark.spectre

# Mid-range, in-bounds operating points (see each problem's `parameters`).
_OTA5T_POINT = {
    "w_dp": 5.0, "l_dp": 0.1, "w_mirror": 5.0, "l_mirror": 0.2,
    "w_tail": 10.0, "l_tail": 0.5, "ibias": 10.0, "vcm": 0.4,
}
_MILLER_POINT = {
    "w_in": 5.0, "l_in": 0.1, "w_mir": 5.0, "l_mir": 0.2,
    "w_tail": 10.0, "l_tail": 0.5, "w_s2": 10.0, "l_s2": 0.2,
    "w_l2": 10.0, "cc": 2.0, "rz": 1.0, "ibias": 10.0, "vcm": 0.4,
}


def _make(cls: type[Ota5T] | type[Miller]) -> Ota5T | Miller:
    """Real problem instance, honouring the optional PDK-path env override."""
    model = os.environ.get("BOPAC_SPECTRE_MODEL_PATH")
    return cls(spectre_model_path=model) if model else cls()


def _assert_healthy(metrics: dict[str, float] | None) -> None:
    assert isinstance(metrics, dict), "real Spectre run returned no metrics"
    for key in ("gbw", "gain", "pm", "power"):
        assert key in metrics, f"missing metric {key!r}"
        assert math.isfinite(metrics[key]), f"{key} not finite: {metrics[key]!r}"
    assert metrics["power"] > 0.0
    assert metrics["gbw"] > 0.0


def test_ota5t_evaluate_real_spectre() -> None:
    _assert_healthy(_make(Ota5T).evaluate(dict(_OTA5T_POINT)))


def test_miller_evaluate_real_spectre() -> None:
    _assert_healthy(_make(Miller).evaluate(dict(_MILLER_POINT)))


def test_run_campaign_ota5t_real_spectre(tmp_path: Path) -> None:
    """A short real campaign: two BO trials, no survey, real sims throughout."""
    run_campaign(_make(Ota5T), trials=2, out_dir=tmp_path, survey_n=0)

    run_dir = next(tmp_path.glob("ota5t_*"))
    assert (run_dir / "trials.parquet").is_file()
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "diagnostics.parquet").is_file()

    df = pd.read_parquet(run_dir / "trials.parquet")
    assert "gbw" in df.columns
    assert df["gbw"].apply(lambda v: pd.notna(v) and math.isfinite(v)).any()

    # diagnostics.parquet carries the per-device operating point Ax never sees
    diag = pd.read_parquet(run_dir / "diagnostics.parquet")
    assert "trial_index" in diag.columns
    assert any(c.startswith("region_") for c in diag.columns)
    assert json.loads((run_dir / "manifest.json").read_text())["schema"] >= 1

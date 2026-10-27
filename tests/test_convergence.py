"""`bopac.optim.convergence` -- per-trial surrogate-uncertainty logging
(both BO paths), the `cheap_truth` model-vs-truth columns, and the
lengthscale/effective-dimension columns.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from bopac.optim import convergence as cv
from bopac.optim.dropout import DropoutGenerator
from bopac.optim.runner import run_campaign
from bopac.optim.strategy import BoConfig
from bopac.problems.booth import Booth
from test_dropout import _state  # small shared _State builder

# -- conv_points --------------------------------------------------------------


def test_conv_points_deterministic_given_seed() -> None:
    a = cv.conv_points(3, seed=7, n=64)
    b = cv.conv_points(3, seed=7, n=64)
    assert np.array_equal(a, b)
    assert a.shape == (64, 3)
    assert ((a >= 0) & (a <= 1)).all()


def test_conv_points_seed_none_is_still_deterministic() -> None:
    a = cv.conv_points(2, seed=None, n=16)
    b = cv.conv_points(2, seed=None, n=16)
    assert np.array_equal(a, b)


def test_conv_points_differs_by_seed() -> None:
    a = cv.conv_points(2, seed=1, n=32)
    b = cv.conv_points(2, seed=2, n=32)
    assert not np.array_equal(a, b)


# -- eff_dim / lengthscale_columns --------------------------------------------


def test_eff_dim_one_dominant_dim() -> None:
    # one huge relevance, the rest ~0 -> participation ratio ~1
    r = [100.0, 1e-9, 1e-9, 1e-9]
    assert cv.eff_dim(r) == pytest.approx(1.0, abs=1e-4)


def test_eff_dim_equal_relevances_is_d() -> None:
    r = [1.0, 1.0, 1.0, 1.0]
    assert cv.eff_dim(r) == pytest.approx(4.0)


def test_lengthscale_columns_round_trips_json() -> None:
    cols = cv.lengthscale_columns({"x1": 0.5, "x2": 2.0})
    assert json.loads(str(cols["conv_lengthscales"])) == {"x1": 0.5, "x2": 2.0}
    assert cols["conv_eff_dim"] == pytest.approx(cv.eff_dim([4.0, 0.25]))


def test_lengthscale_columns_empty_input() -> None:
    assert cv.lengthscale_columns({}) == {}


# -- rmse_coverage -------------------------------------------------------------


def test_rmse_coverage_perfect_model_near_zero_rmse_full_coverage() -> None:
    rng = np.random.default_rng(0)
    truth = rng.normal(size=200)
    err = np.zeros_like(truth)       # mean == truth exactly
    sd = np.full_like(truth, 1.0)
    out = cv.rmse_coverage(err, sd, truth)
    assert out["conv_rmse_true"] == pytest.approx(0.0, abs=1e-9)
    assert out["conv_cover95"] == pytest.approx(1.0)
    assert 0.0 <= out["conv_cover95_near"] <= 1.0


def test_rmse_coverage_drops_non_finite() -> None:
    err = np.array([0.0, np.nan, 0.1, 0.2])
    sd = np.array([1.0, 1.0, 1.0, 1.0])
    truth = np.array([0.0, 1.0, 0.5, -0.5])
    out = cv.rmse_coverage(err, sd, truth)
    assert math.isfinite(out["conv_rmse_true"])


def test_rmse_coverage_all_nan_returns_empty() -> None:
    assert cv.rmse_coverage(np.array([np.nan]), np.array([np.nan]), np.array([np.nan])) == {}


# -- end to end: MBM -----------------------------------------------------------


def _mbm_bo(**kw) -> BoConfig:
    return BoConfig.from_dict({"acqf": "logei", "num_restarts": 2, "raw_samples": 16, **kw})


def test_mbm_conv_columns_present_on_bo_trials_absent_on_survey(tmp_path: Path) -> None:
    run_campaign(
        Booth(), trials=4, out_dir=tmp_path, survey_n=3, seed=0,
        bo=_mbm_bo(sobol_trials=0),
    )
    run_dir = next(tmp_path.glob("booth_*"))
    rows = [json.loads(ln) for ln in (run_dir / "trials.jsonl").read_text().splitlines()]
    survey_rows = [r for r in rows if r["generation_node"] == "survey"]
    bo_rows = [r for r in rows if r["generation_node"] == "MBM"]
    assert survey_rows and bo_rows
    for r in survey_rows:
        assert not any(k.startswith("conv_") for k in r)
    for r in bo_rows:
        assert r["conv_space"] == "full"
        for col in ("conv_acq", "conv_sd_cand", "conv_sd_mean"):
            assert math.isfinite(r[col])
        ls = json.loads(r["conv_lengthscales"])
        assert set(ls) == {"x1", "x2"}
        assert 1.0 <= r["conv_eff_dim"] <= 2.0 + 1e-6


def test_mbm_cheap_truth_columns_present_for_booth(tmp_path: Path) -> None:
    assert Booth.cheap_truth is True
    run_campaign(
        Booth(), trials=3, out_dir=tmp_path, survey_n=3, seed=1,
        bo=_mbm_bo(sobol_trials=0),
    )
    run_dir = next(tmp_path.glob("booth_*"))
    rows = [json.loads(ln) for ln in (run_dir / "trials.jsonl").read_text().splitlines()]
    bo_rows = [r for r in rows if r["generation_node"] == "MBM"]
    assert bo_rows
    for r in bo_rows:
        assert math.isfinite(r["conv_rmse_true"])
        assert 0.0 <= r["conv_cover95"] <= 1.0
        assert 0.0 <= r["conv_cover95_near"] <= 1.0


def test_mbm_no_cheap_truth_columns_absent() -> None:
    class NoTruthBooth(Booth):
        cheap_truth = False

    import tempfile

    with tempfile.TemporaryDirectory() as d:
        run_campaign(
            NoTruthBooth(), trials=3, out_dir=Path(d), survey_n=3, seed=2,
            bo=_mbm_bo(sobol_trials=0),
        )
        run_dir = next(Path(d).glob("boo*"))
        rows = [json.loads(ln) for ln in (run_dir / "trials.jsonl").read_text().splitlines()]
        bo_rows = [r for r in rows if r["generation_node"] == "MBM"]
        assert bo_rows
        for r in bo_rows:
            assert "conv_rmse_true" not in r
            # the non-truth columns are still there
            assert "conv_acq" in r


def test_mbm_conv_extra_does_not_perturb_torch_rng_state() -> None:
    """`mbm_conv_extra` must leave torch's global RNG exactly as it found
    it, on any path -- including the best-effort failure path (a client
    object that doesn't look like a real Ax `Client`), where it's
    tempting to assume "nothing ran, so nothing to protect" but a future
    refactor could easily sample before hitting the guard clause. A shift
    here could silently change the next round's MBM candidate proposals
    (`optimize_acqf`'s `raw_samples` draw from torch's global RNG)."""
    import torch

    torch.manual_seed(123)
    before = torch.get_rng_state().clone()
    out = cv.mbm_conv_extra({}, 0, "booth", {}, np.zeros((4, 2)), ["x1", "x2"])
    after = torch.get_rng_state()
    assert out == {}
    assert torch.equal(before, after)


def test_mbm_conv_extra_does_not_perturb_torch_rng_state_on_the_real_path() -> None:
    """Same guarantee, exercised on a real fitted MBM adapter (the path
    that actually calls `adapter.predict`), not just the early-exit one."""
    import torch
    from ax.api.client import Client
    from ax.api.configs import RangeParameterConfig

    from bopac.optim.convergence import conv_points
    from bopac.optim.strategy import build_generation_strategy

    client = Client()
    params = [
        RangeParameterConfig(name="x1", bounds=(-10.0, 10.0), parameter_type="float"),
        RangeParameterConfig(name="x2", bounds=(-10.0, 10.0), parameter_type="float"),
    ]
    client.configure_experiment(name="booth", parameters=params)
    client.configure_optimization(objective="-1 * booth", outcome_constraints=None)
    strat = build_generation_strategy(_mbm_bo(sobol_trials=4), seed=0, n_objectives=1)
    assert strat is not None
    client.set_generation_strategy(generation_strategy=strat)
    for _ in range(5):
        nt = client.get_next_trials(max_trials=1)
        for ti, p in nt.items():
            x1, x2 = float(p["x1"]), float(p["x2"])
            v = (x1 + 2 * x2 - 7) ** 2 + (2 * x1 + x2 - 5) ** 2
            client.complete_trial(trial_index=ti, raw_data={"booth": v})
    nt = client.get_next_trials(max_trials=1)
    (ti, p), = nt.items()

    torch.manual_seed(99)
    before = torch.get_rng_state().clone()
    out = cv.mbm_conv_extra(
        client, ti, "booth", dict(p), conv_points(2, seed=0, n=64), ["x1", "x2"],
    )
    after = torch.get_rng_state()
    assert "conv_sd_cand" in out  # the real path actually ran
    assert torch.equal(before, after)


# -- end to end: dropout -------------------------------------------------------


def _dropout_bo(**dropout) -> BoConfig:
    return BoConfig.from_dict({
        "acqf": "logei", "strategy": "dropout", "num_restarts": 2, "raw_samples": 16,
        "dropout": dropout,
    })


def test_dropout_conv_columns_present_subspace(tmp_path: Path) -> None:
    run_campaign(
        Booth(), trials=4, out_dir=tmp_path, survey_n=6, seed=0,
        bo=_dropout_bo(d=1),
    )
    run_dir = next(tmp_path.glob("booth_*"))
    rows = [json.loads(ln) for ln in (run_dir / "trials.jsonl").read_text().splitlines()]
    survey_rows = [r for r in rows if r["generation_node"] == "survey"]
    bo_rows = [r for r in rows if r["generation_node"] == "Dropout"]
    assert survey_rows and bo_rows
    for r in survey_rows:
        assert not any(k.startswith("conv_") for k in r)
    for r in bo_rows:
        assert r["conv_space"] == "subspace"
        for col in ("conv_acq", "conv_sd_cand", "conv_sd_mean"):
            assert math.isfinite(r[col])
        ls = json.loads(r["conv_lengthscales"])
        assert len(ls) == 1          # d = 1
        assert r["conv_eff_dim"] == pytest.approx(1.0)
        assert math.isfinite(r["conv_rmse_true"])     # Booth.cheap_truth is True
        assert 0.0 <= r["conv_cover95"] <= 1.0


def test_dropout_conv_space_full_when_d_equals_capital_d(tmp_path: Path) -> None:
    run_campaign(
        Booth(), trials=3, out_dir=tmp_path, survey_n=6, seed=0,
        bo=_dropout_bo(d="all"),
    )
    run_dir = next(tmp_path.glob("booth_*"))
    rows = [json.loads(ln) for ln in (run_dir / "trials.jsonl").read_text().splitlines()]
    bo_rows = [r for r in rows if r["generation_node"] == "Dropout"]
    assert bo_rows
    for r in bo_rows:
        assert r["conv_space"] == "full"
        assert len(json.loads(r["conv_lengthscales"])) == 2


def test_dropout_candidates_unaffected_by_conv_logging() -> None:
    """The conv_* computation in `_optimize_on` must never touch
    `self.rng`: two generators seeded identically, one with `truth_fn` set
    (exercises the extra `_conv_truth` code path) and one without, must
    propose byte-identical candidates."""
    from bopac.optim.dropout import AcqfBudget, DropoutConfig

    def truth_fn(params):
        x0, x1 = params["x0"], params["x1"]
        return (x0 + 2 * x1 - 7) ** 2 + (2 * x0 + x1 - 5) ** 2

    cfg = DropoutConfig(d=1)
    bud = AcqfBudget(num_restarts=2, raw_samples=16)
    gen_a = DropoutGenerator(cfg, bud, seed=11, truth_fn=truth_fn)
    gen_b = DropoutGenerator(cfg, bud, seed=11, truth_fn=None)

    st = _state(n=8, n_dims=3)
    gen_a.update(st)
    gen_b.update(st)

    for _ in range(3):
        u_a, _ = gen_a.candidate()
        u_b, _ = gen_b.candidate()
        assert np.array_equal(u_a, u_b)
    assert gen_a.rng.bit_generator.state == gen_b.rng.bit_generator.state


# -- conv_pred: the model's prediction at the proposed point ------------------


def _bo_rows(tmp_path: Path, node: str) -> list[dict]:
    run_dir = next(tmp_path.glob("booth_*"))
    rows = [json.loads(ln) for ln in (run_dir / "trials.jsonl").read_text().splitlines()]
    return [r for r in rows if r["generation_node"] == node]


def _check_pred(rows: list[dict]) -> None:
    assert rows
    for r in rows:
        pred = json.loads(r["conv_pred"])
        assert pred, "no metric predicted"
        for mean, sd in pred.values():
            assert math.isfinite(mean) and math.isfinite(sd) and sd >= 0.0


def test_mbm_logs_the_prediction_at_the_candidate(tmp_path: Path) -> None:
    bo = _mbm_bo(sobol_trials=0)
    run_campaign(Booth(), trials=4, out_dir=tmp_path, survey_n=3, seed=0, bo=bo)
    _check_pred(_bo_rows(tmp_path, "MBM"))


def test_dropout_logs_the_prediction_at_the_candidate(tmp_path: Path) -> None:
    run_campaign(Booth(), trials=4, out_dir=tmp_path, survey_n=6, seed=0, bo=_dropout_bo(d=1))
    rows = _bo_rows(tmp_path, "Dropout")
    _check_pred(rows)
    assert "booth" in json.loads(rows[0]["conv_pred"])


def test_turbo_logs_the_prediction_at_the_candidate(tmp_path: Path) -> None:
    bo = BoConfig.from_dict({
        "acqf": "logei", "strategy": "turbo", "num_restarts": 2, "raw_samples": 16,
    })
    run_campaign(Booth(), trials=4, out_dir=tmp_path, survey_n=6, seed=0, bo=bo)
    _check_pred(_bo_rows(tmp_path, "TuRBO"))


def test_a_replaced_proposal_logs_no_prediction() -> None:
    from bopac.optim.dropout import AcqfBudget, DropoutConfig

    gen = DropoutGenerator(DropoutConfig(d="all"), AcqfBudget(2, 16, 20), seed=0)
    st = _state()
    gen.update(st)
    assert st.U_all is not None
    known = st.U_all[0].copy()
    gen._candidate = lambda pending_u=None: (known, {"acqf": "ei", "conv_pred": '{"f": [0, 1]}'})  # type: ignore[method-assign]
    u, meta = gen.candidate()
    assert meta["conv_pred"] is None and meta["acqf"] == "random"
    assert not np.allclose(u, known)

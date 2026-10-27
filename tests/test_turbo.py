"""TuRBO-1 baseline (`strategy: turbo`, bopac.optim.turbo)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bopac.optim.dropout import AcqfBudget, Constraint, Space, _State
from bopac.optim.runner import run_campaign
from bopac.optim.strategy import BoConfig, build_generation_strategy
from bopac.optim.turbo import TurboConfig, TurboGenerator, TurboState, trust_box
from bopac.problems.synthetic import Hartmann6D12


def _tr() -> TurboState:
    return TurboState(length=0.8, succ_tol=3, fail_tol=4, length_min=2**-7, length_max=1.6,
                      length_init=0.8)


def test_region_grows_on_successes_and_shrinks_on_failures() -> None:
    tr = _tr()
    for _ in range(3):
        tr.update(True)
    assert tr.length == pytest.approx(1.6)
    for _ in range(4):
        tr.update(False)
    assert tr.length == pytest.approx(0.8)
    tr.update(False)
    tr.update(True)           # a success resets the failure streak
    for _ in range(3):
        tr.update(False)
    assert tr.length == pytest.approx(0.8)


def test_region_restarts_when_collapsed() -> None:
    tr = _tr()
    for _ in range(4 * 10):
        tr.update(False)
    assert tr.restarts >= 1 and tr.length >= tr.length_min


def test_trust_box_is_clipped_to_unit_cube() -> None:
    lo, hi = trust_box(np.array([0.05, 0.5]), 0.4)
    assert np.allclose(lo, [0.0, 0.3]) and np.allclose(hi, [0.25, 0.7])


def _state(n: int = 20, n_dims: int = 4, seed: int = 0) -> _State:
    rng = np.random.default_rng(seed)
    U = rng.random((n, n_dims))
    Y = {"f": ((U - 0.3) ** 2).sum(axis=1), "g": U[:, 0] + U[:, 1]}
    sp = Space(tuple(f"x{i}" for i in range(n_dims)), np.zeros(n_dims), np.ones(n_dims),
               np.zeros(n_dims, dtype=bool))
    return _State(sp, U, Y, np.arange(n), "f", -1.0, [Constraint("g", geq=False, bound=1.2)])


def test_generated_points_stay_inside_the_box_around_the_incumbent() -> None:
    gen = TurboGenerator(TurboConfig(length_init=0.3), AcqfBudget(2, 32, 50), seed=0)
    st = _state()
    gen.update(st)
    assert gen.tr is not None and gen.tr.fail_tol == 4
    u, meta = gen.candidate()
    assert gen.box is not None
    lo, hi = gen.box
    assert np.all(u >= lo - 1e-9) and np.all(u <= hi + 1e-9)
    assert np.all(hi - lo <= 0.3 + 1e-9) and meta["select"] == "turbo"
    feas = st.Y["g"] <= 1.2
    best = np.flatnonzero(feas)[np.argmin(st.Y["f"][feas])]
    assert np.all(lo <= st.U[best]) and np.all(st.U[best] <= hi)
    seen = set(gen._seen)
    gen.update(st)            # no new trials: counters untouched
    assert gen._seen == seen


def test_failed_gp_fit_is_retried_then_falls_back_to_the_box(monkeypatch) -> None:
    from botorch.exceptions.errors import ModelFittingError

    gen = TurboGenerator(TurboConfig(length_init=0.3), AcqfBudget(2, 32, 50), seed=0)
    gen.update(_state())
    real, calls = gen._optimize_on, []

    def flaky(dims, pending_u=None):
        calls.append(1)
        if len(calls) < 3:
            raise ModelFittingError("boom")
        return real(dims, pending_u)

    monkeypatch.setattr(gen, "_optimize_on", flaky)
    gen.candidate()
    assert len(calls) == 3 and gen.fit_failures == 0

    def always(dims, pending_u=None):
        raise ModelFittingError("boom")

    monkeypatch.setattr(gen, "_optimize_on", always)
    u, meta = gen.candidate()
    assert gen.box is not None and gen.fit_failures == 1 and meta["acq"] is None
    assert np.all(u >= gen.box[0] - 1e-9) and np.all(u <= gen.box[1] + 1e-9)


def test_config_validation() -> None:
    with pytest.raises(ValueError, match=r"unknown bo\.turbo"):
        TurboConfig.from_dict({"bogus": 1})
    with pytest.raises(ValueError, match="only meaningful"):
        BoConfig.from_dict({"acqf": "logei", "turbo": {}})
    bo = BoConfig.from_dict({"acqf": "logei", "strategy": "turbo"})
    strategy = build_generation_strategy(bo, seed=0)
    assert strategy is not None and strategy.name == "Sobol+TuRBO:logei"


def test_run_campaign_turbo_on_synthetic(tmp_path: Path) -> None:
    run_campaign(
        Hartmann6D12(), trials=15, out_dir=tmp_path, survey_n=0, seed=0, batch_size=1,
        bo=BoConfig.from_dict({"acqf": "logei", "strategy": "turbo", "sobol_trials": 5,
                               "num_restarts": 2, "raw_samples": 32, "max_acqf_iter": 50}),
    )
    run_dir = next(tmp_path.glob("hartmann6_d12_*"))
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["generation_strategy"] == "Sobol+TuRBO:logei"
    assert manifest["counts"]["completed"] == 15
    rows = [json.loads(ln) for ln in (run_dir / "trials.jsonl").read_text().splitlines()]
    assert any(r["generation_node"] == "TuRBO" for r in rows)


def test_repeated_proposal_is_replaced_by_a_point_in_the_trust_box(monkeypatch) -> None:
    gen = TurboGenerator(TurboConfig(length_init=0.3), AcqfBudget(2, 32, 50), seed=0)
    st = _state()
    gen.update(st)
    u_all = st.U_all
    assert u_all is not None
    row = int(np.argmin(st.Y["f"]))
    monkeypatch.setattr(gen, "_optimize_on", lambda dims, pending: (u_all[row].copy(), 0.0))
    u, meta = gen.candidate()
    assert gen.box is not None
    lo, hi = gen.box
    assert not (np.abs(u_all - u).max(axis=1) < 1e-6).any()
    assert np.all(u >= lo - 1e-9) and np.all(u <= hi + 1e-9)
    assert meta["acqf"] == "random"

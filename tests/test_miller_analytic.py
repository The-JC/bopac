"""`bopac.problems.miller_analytic`: closed-form stand-in for the real `miller` OTA."""

from __future__ import annotations

import numpy as np
import pytest

from bopac.problems import PROBLEMS
from bopac.problems.miller import Miller
from bopac.problems.miller_analytic import MillerAnalytic, MillerAnalyticRough

NAMES = ("miller_analytic", "miller_analytic_rough")


def _box_samples(p, n: int, seed: int = 0) -> list[dict[str, float]]:
    lo = np.array([q.bounds[0] for q in p.parameters])
    hi = np.array([q.bounds[1] for q in p.parameters])
    u = np.random.default_rng(seed).random((n, len(lo)))
    x = np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))
    x[:, -1] = lo[-1] + u[:, -1] * (hi[-1] - lo[-1])
    names = [q.name for q in p.parameters]
    return [dict(zip(names, row.tolist(), strict=True)) for row in x]


def test_registered_and_mirrors_real_miller():
    assert PROBLEMS["miller_analytic"] is MillerAnalytic
    assert PROBLEMS["miller_analytic_rough"] is MillerAnalyticRough
    for name in NAMES:
        p = PROBLEMS[name]()
        assert p.name == name
        assert p.parameters == Miller.parameters
        assert p.objective == Miller.objective
        assert tuple(p.outcome_constraints) == tuple(Miller.outcome_constraints)


@pytest.mark.parametrize("name", NAMES)
def test_deterministic_and_finite(name):
    pts = _box_samples(PROBLEMS[name](), 150)
    a = [PROBLEMS[name]().evaluate(x) for x in pts]
    b = [PROBLEMS[name]().evaluate(x) for x in pts]
    assert a == b
    for r in a:
        assert r is not None
        assert set(r) == {"gain", "gbw", "pm", "power", "settleTime"}
        assert all(np.isfinite(v) for v in r.values())
        assert 0.0 <= r["pm"] <= 150.0
        assert 0.0 < r["settleTime"] <= 2.42e-5
        assert r["gbw"] >= 1.0


@pytest.mark.parametrize("name", NAMES)
def test_feasible_fraction_is_neither_zero_nor_one(name):
    p = PROBLEMS[name]()
    res = [p.evaluate(x) for x in _box_samples(p, 1500, seed=1)]
    feas = [
        r is not None and r["power"] <= 10e-6 and r["gain"] >= 30 and r["gbw"] >= 10e6
        for r in res
    ]
    assert 0.003 < float(np.mean(feas)) < 0.2


def test_nominal_point_is_plausible():
    p = MillerAnalytic(roughness=0.0)
    r = p.evaluate({
        "w_in": 5.0, "l_in": 0.2, "w_mir": 5.0, "l_mir": 0.3, "w_tail": 10.0, "l_tail": 0.5,
        "w_s2": 10.0, "l_s2": 0.1, "w_l2": 5.0, "cc": 0.3, "rz": 20.0, "ibias": 5.0,
    })
    assert r is not None
    assert 40.0 < r["gain"] < 95.0
    assert 1e6 < r["gbw"] < 1e9
    assert 0.0 < r["pm"] <= 150.0
    assert r["power"] == pytest.approx(0.8 * 1.09 * 5e-6 * 0.5**0.62)


def test_roughness_perturbs_but_zero_is_smooth_model():
    pts = _box_samples(MillerAnalytic(), 40, seed=2)
    smooth, rough = MillerAnalytic(roughness=0.0), MillerAnalytic(roughness=0.3)
    assert any(smooth.evaluate(x) != rough.evaluate(x) for x in pts)


def test_hard_fail_patches_floor_the_measurements():
    p = MillerAnalyticRough()
    res = [p.evaluate(x) for x in _box_samples(p, 400, seed=3)]
    assert any(r is not None and r["gain"] == -60.0 for r in res)
    assert p.unreliable_metrics({"gbw": 1.0}) == {"gbw", "pm", "settleTime"}
    assert p.unreliable_metrics({"gbw": 5e6}) == set()

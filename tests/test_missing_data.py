"""Missing-data handling in our own generation node: floored placeholders
left out of the model (`bo.floored: drop`, `Problem.floored_metrics`),
per-metric training sets, and the validity model (`dropout.validity: gp`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bopac.optim.dropout import (
    AcqfBudget,
    Constraint,
    DropoutConfig,
    DropoutGenerator,
    Space,
    _State,
    model_targets,
)
from bopac.optim.runner import _ax_raw_data, run_campaign
from bopac.optim.strategy import BoConfig, build_generation_strategy
from bopac.problems.booth import Booth

# -- config ---------------------------------------------------------------------


def test_floored_config_validation() -> None:
    assert BoConfig.from_dict({"acqf": "logei"}).floored == "keep"
    bo = BoConfig.from_dict({"acqf": "logei", "strategy": "dropout", "floored": "drop"})
    assert bo.floored == "drop"
    # Ax's own MBM path takes it too (bopac.optim.non_block)
    assert BoConfig.from_dict({"acqf": "logei", "floored": "drop"}).floored == "drop"
    gs = build_generation_strategy(BoConfig.from_dict({"acqf": "logei", "floored": "drop"}))
    assert gs is not None and gs.name == "Sobol+MBM:logei:drop"
    with pytest.raises(ValueError, match="'keep' or 'drop'"):
        BoConfig.from_dict({"acqf": "logei", "strategy": "dropout", "floored": "nan"})


def test_validity_config_and_label() -> None:
    assert DropoutConfig().validity == "none"
    cfg = DropoutConfig(d="all", validity="gp")
    assert cfg.label == "dall:pareto:valid"
    assert DropoutConfig(fill="best", select="random", validity="gp").label == (
        "dauto:best:random:valid"
    )
    with pytest.raises(ValueError, match=r"dropout\.validity"):
        DropoutConfig(validity="classifier")
    gs = build_generation_strategy(BoConfig.from_dict({
        "acqf": "logei", "strategy": "dropout", "floored": "drop",
        "dropout": {"d": "all", "validity": "gp"},
    }), seed=0)
    assert gs is not None and gs.name.endswith(":valid")


# -- transforms -----------------------------------------------------------------


def test_model_targets_nan_aware() -> None:
    rng = np.random.default_rng(0)
    obj = rng.normal(size=20)
    g = rng.normal(size=20)
    cons = [Constraint("g", geq=True, bound=0.0)]
    full_metrics, full_T, full_b = model_targets({"f": obj, "g": g}, "f", -1.0, cons)
    g_missing = g.copy()
    g_missing[[3, 7, 11]] = np.nan
    _, T, b = model_targets({"f": obj, "g": g_missing}, "f", -1.0, cons)
    # the objective column is untouched by another metric's gaps
    np.testing.assert_allclose(T[:, 0], full_T[:, 0])
    # NaN stays NaN, and the constraint column is computed on its measured rows
    assert np.isnan(T[[3, 7, 11], 1]).all()
    seen = np.delete(g, [3, 7, 11])
    _, T_seen, b_seen = model_targets({"f": np.delete(obj, [3, 7, 11]), "g": seen}, "f", -1.0, cons)
    np.testing.assert_allclose(np.delete(T[:, 1], [3, 7, 11]), T_seen[:, 1])
    assert b == pytest.approx(b_seen)
    assert full_metrics == ["f", "g"] and full_b.keys() == b.keys()


def test_model_targets_rejects_unmeasured_metric() -> None:
    with pytest.raises(ValueError, match="never measured"):
        model_targets({"f": np.ones(3), "g": np.full(3, np.nan)}, "f", 1.0,
                      [Constraint("g", True, 0.0)])


# -- generator --------------------------------------------------------------------

_SPACE = Space(("a", "b"), np.zeros(2), np.ones(2), np.zeros(2, dtype=bool))
_BUDGET = AcqfBudget(num_restarts=2, raw_samples=32, max_acqf_iter=30)


def _state(n: int, seed: int, *, fail_right: bool) -> _State:
    """Objective improves towards a = 1 but every point with a > 0.6 fails
    (abandoned when ``fail_right``); constraint g is missing on some rows."""
    rng = np.random.default_rng(seed)
    U_all = rng.random((n, 2))
    valid = ~(U_all[:, 0] > 0.6) if fail_right else np.ones(n, dtype=bool)
    U_obs = U_all[valid]
    f = (1.0 - U_obs[:, 0]) + 0.1 * U_obs[:, 1]          # minimise -> large a
    g = U_obs[:, 1] - 0.1                                # g >= 0 mostly
    g_obs = g.copy()
    g_obs[::5] = np.nan                                  # not measured on some rows
    complete = np.isfinite(g_obs)
    return _State(
        space=_SPACE, U=U_obs[complete], Y={"f": f[complete], "g": g[complete]},
        trial_indices=np.flatnonzero(complete), obj_metric="f", obj_sign=-1.0,
        constraints=[Constraint("g", True, 0.0)],
        U_obs=U_obs, Y_obs={"f": f, "g": g_obs}, U_all=U_all,
        valid=valid if fail_right else np.ones(n, dtype=bool),
    )


def test_generator_runs_with_missing_metrics() -> None:
    gen = DropoutGenerator(DropoutConfig(d="all"), _BUDGET, seed=0)
    gen.update(_state(30, 1, fail_right=False))
    u, meta = gen.candidate()
    assert u.shape == (2,) and np.all((u >= 0) & (u <= 1))
    assert meta["d"] == 2 and meta["fill"] == "none"


def _unreachable_state(bound: float = 10.0) -> _State:
    """The toy state with a constraint (g >= bound) that no observed point satisfies."""
    import dataclasses

    return dataclasses.replace(_state(30, 1, fail_right=False),
                               constraints=[Constraint("g", True, bound)])


def test_when_infeasible_config_validation() -> None:
    assert DropoutConfig().when_infeasible == "ei"                    # unchanged default
    assert DropoutConfig.from_dict({"when_infeasible": "pof"}).when_infeasible == "pof"
    with pytest.raises(ValueError, match="when_infeasible"):
        DropoutConfig.from_dict({"when_infeasible": "feasibility"})
    bo = BoConfig.from_dict({"strategy": "dropout", "acqf": "logei",
                             "dropout": {"when_infeasible": "pof"}})
    assert bo.dropout is not None and bo.dropout.when_infeasible == "pof"


def test_pof_is_maximised_only_while_nothing_is_feasible() -> None:
    def propose(mode: str, state: _State) -> tuple[np.ndarray, dict]:
        gen = DropoutGenerator(DropoutConfig(d="all", when_infeasible=mode), _BUDGET, seed=0)
        gen.update(state)
        u, meta = gen.candidate()
        assert gen.last_acqf == meta["acqf"]
        return u, meta

    nothing = _unreachable_state()
    u_pof, meta = propose("pof", nothing)
    assert meta["acqf"] == "pof"
    # g = a2 - 0.1 on every observation, so the constraint moves with a2 -> 1: PoF climbs it
    assert u_pof[1] > 0.7
    assert propose("ei", nothing)[1]["acqf"] == "ei"                  # the old behaviour
    feasible = _state(30, 1, fail_right=False)                        # g >= 0 is met by most rows
    assert propose("pof", feasible)[1]["acqf"] == "ei"                # EI once one is feasible


def _scarce_state(*, complete: int, alive_below: float = 0.3) -> _State:
    """15 attempts of which those with a < `alive_below` are measurable, but only `complete` of
    them have every metric (too few to fit the objective / constraint models)."""
    rng = np.random.default_rng(3)
    U_all = rng.random((15, 2))
    valid = U_all[:, 0] < alive_below
    assert 3 <= int(valid.sum()) < 15
    rows = np.flatnonzero(valid)[:complete]
    U = U_all[rows]
    f, g = U[:, 0] + 0.1 * U[:, 1], U[:, 1] - 0.1
    return _State(space=_SPACE, U=U, Y={"f": f, "g": g}, trial_indices=rows, obj_metric="f",
                  obj_sign=-1.0, constraints=[Constraint("g", True, 0.0)],
                  U_obs=U, Y_obs={"f": f, "g": g}, U_all=U_all, valid=valid)


def test_with_too_little_data_the_node_explores_towards_measurable_points() -> None:
    st = _scarce_state(complete=2)
    gen = DropoutGenerator(DropoutConfig(d="all", validity="gp"), _BUDGET, seed=0)
    gen.update(st)
    u, meta = gen.candidate()
    assert meta["acqf"] == "valid" and meta["spec"] == "explore" and gen.last_acqf == "valid"
    assert u.shape == (2,) and np.all((u >= 0) & (u <= 1))
    assert u[0] < 0.5                                      # steered into the measurable region
    # no validity model (or no valid attempt at all): a uniform random point, never a crash
    plain = DropoutGenerator(DropoutConfig(d="all", validity="none"), _BUDGET, seed=0)
    plain.update(st)
    assert plain.candidate()[1]["acqf"] == "random"
    nothing = DropoutGenerator(DropoutConfig(d="all", validity="gp"), _BUDGET, seed=0)
    from dataclasses import replace
    nothing.update(replace(_scarce_state(complete=0), valid=np.zeros(15, dtype=bool)))
    u0, m0 = nothing.candidate()
    assert m0["acqf"] == "random" and np.all((u0 >= 0) & (u0 <= 1))
    # three fully measured trials: the normal path takes over
    normal = DropoutGenerator(DropoutConfig(d="all", validity="gp"), _BUDGET, seed=0)
    normal.update(_scarce_state(complete=3))
    assert normal.candidate()[1]["acqf"] in ("ei", "pof")


class OneCorner(Booth):
    """Measurable only where x1 > 5 and x2 > 5 (~6% of the box); elsewhere every objective and
    constraint metric is floored -- a circuit that rarely oscillates."""

    outcome_constraints = ["g >= -50"]
    SENTINEL = -1e6

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        out = super().evaluate(parameters)
        assert out is not None
        if parameters["x1"] > 5 and parameters["x2"] > 5:
            return {**out, "g": -out["booth"] / 1e4}
        return {"booth": 1e6, "g": self.SENTINEL, **{k: v for k, v in out.items()
                                                    if k not in ("booth", "g")}}

    def floored_metrics(self, outputs: dict[str, float]) -> set[str]:
        return {"g", "booth"} if outputs.get("g") == self.SENTINEL else set()


def test_a_rarely_measurable_circuit_still_reaches_the_bo_node(tmp_path: Path) -> None:
    """With `floored: drop` the dead points reach Ax as abandoned trials. Counting only trials
    with data, the Sobol node never handed over (random search for the whole budget)."""
    bo = BoConfig.from_dict({
        "acqf": "logei", "strategy": "dropout", "floored": "drop",
        "num_restarts": 2, "raw_samples": 32, "max_acqf_iter": 30,
        "dropout": {"d": "all", "validity": "gp"},
    })
    run_campaign(OneCorner(), trials=4, out_dir=tmp_path, survey_n=16, seed=0, bo=bo)
    run_dir = next(tmp_path.glob("booth_*"))
    rows = [json.loads(line) for line in (run_dir / "trials.jsonl").read_text().splitlines()]
    measured = [r for r in rows[:16] if r.get("g") != OneCorner.SENTINEL]
    assert len(measured) < 5                                # the survey alone cannot feed a GP
    assert {r["generation_node"] for r in rows[16:]} == {"Dropout"}
    assert json.loads((run_dir / "status.json").read_text())["state"] == "finished"


def _loop(validity: str, *, steps: int = 12, seed: int = 0) -> tuple[list[float], float, float]:
    """A short sequential loop on the `_state` toy problem: every proposal
    with a > 0.6 fails (becomes an invalid attempt), the rest are measured.
    Returns (the proposals' a values, best valid objective before, after)."""
    st = _state(30, seed, fail_right=True)
    assert st.U_all is not None and st.valid is not None
    assert st.U_obs is not None and st.Y_obs is not None
    U_all, valid = list(st.U_all), list(st.valid)
    U_obs, f_obs, g_obs = list(st.U_obs), list(st.Y_obs["f"]), list(st.Y_obs["g"])
    gen = DropoutGenerator(DropoutConfig(d="all", validity=validity), _BUDGET, seed=seed)

    def best_valid() -> float:
        f, g = np.array(f_obs), np.array(g_obs)
        ok = np.isfinite(g) & (g >= 0)
        return float(f[ok].min())

    before = best_valid()
    proposals: list[float] = []
    for _ in range(steps):
        Uo, fo, go = np.array(U_obs), np.array(f_obs), np.array(g_obs)
        complete = np.isfinite(go)
        gen.update(_State(
            space=_SPACE, U=Uo[complete], Y={"f": fo[complete], "g": go[complete]},
            trial_indices=np.flatnonzero(complete), obj_metric="f", obj_sign=-1.0,
            constraints=[Constraint("g", True, 0.0)],
            U_obs=Uo, Y_obs={"f": fo, "g": go}, U_all=np.array(U_all), valid=np.array(valid),
        ))
        u = gen.candidate()[0]
        U_all.append(u)
        proposals.append(float(u[0]))
        if u[0] > 0.6:
            valid.append(False)
        else:
            valid.append(True)
            U_obs.append(u)
            f_obs.append((1.0 - u[0]) + 0.1 * u[1])
            g_obs.append(u[1] - 0.1)
    return proposals, before, best_valid()


def test_validity_model_learns_from_failures() -> None:
    """The objective improves towards a = 1, into a region that always
    fails, and its true optimum sits on the failure boundary a = 0.6.
    Without the validity model failures never reach the model, so the loop
    re-proposes the same failing point and makes no progress. With EI x
    P(valid) it learns the boundary: some proposals land in the valid region
    and the best valid objective improves."""
    for seed in range(2):
        props, before, after = _loop("none", seed=seed)
        assert all(a > 0.6 for a in props)  # every proposal fails: stuck
        assert after == before
        props, before, after = _loop("gp", seed=seed)
        assert any(a <= 0.6 for a in props)
        assert after < before


# -- end to end -------------------------------------------------------------------


class DeadCorner(Booth):
    """Booth with a constraint metric that is 'not measurable' (floored to a
    sentinel) when x1 > 6 and a simulation that fails outright when x2 > 8."""

    outcome_constraints = ["g >= -50"]
    SENTINEL = -1e6

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        if parameters["x2"] > 8:
            return None
        out = super().evaluate(parameters)
        assert out is not None
        g = self.SENTINEL if parameters["x1"] > 6 else -out["booth"] / 10
        return {**out, "g": g}

    def floored_metrics(self, outputs: dict[str, float]) -> set[str]:
        return {"g"} if outputs.get("g") == self.SENTINEL else set()


def test_ax_raw_data_drops_floored_only_when_asked() -> None:
    p = DeadCorner()
    outputs = {"booth": 3.0, "g": DeadCorner.SENTINEL}
    assert _ax_raw_data(p, outputs) == outputs
    assert _ax_raw_data(p, outputs, drop_floored=True) == {"booth": 3.0}


def test_campaign_with_dropped_floors_and_validity(tmp_path: Path) -> None:
    bo = BoConfig.from_dict({
        "acqf": "logei", "strategy": "dropout", "floored": "drop",
        "num_restarts": 2, "raw_samples": 32, "max_acqf_iter": 30,
        "dropout": {"d": "all", "validity": "gp"},
    })
    run_campaign(DeadCorner(), trials=4, out_dir=tmp_path, survey_n=16, seed=0, bo=bo)
    run_dir = next(tmp_path.glob("booth_*"))
    rows = [json.loads(line) for line in (run_dir / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == 20
    assert {r["generation_node"] for r in rows[16:]} == {"Dropout"}
    # the journal keeps the floored value; the survey really hit both failure kinds
    assert any(r.get("g") == DeadCorner.SENTINEL for r in rows)
    assert any(r["trial_status"] == "ABANDONED" for r in rows)
    status = json.loads((run_dir / "status.json").read_text())
    assert status["state"] == "finished"
    assert "valid" in json.loads((run_dir / "manifest.json").read_text())["generation_strategy"]


class DeadEverything(DeadCorner):
    """Like DeadCorner, but the dead region floors *every* objective / constraint metric (a VCO
    that never oscillates: no frequency, power or swing)."""

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        out = super().evaluate(parameters)
        if out is not None and parameters["x1"] > 6:
            out = {**out, "booth": -self.SENTINEL}  # the objective metric is floored as well
        return out

    def floored_metrics(self, outputs: dict[str, float]) -> set[str]:
        return {"g", "booth"} if outputs.get("g") == self.SENTINEL else set()


def test_a_trial_with_every_metric_floored_is_abandoned_in_ax_not_an_error() -> None:
    from bopac.optim.runner import _tell_ax

    class Client:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def mark_trial_abandoned(self, *, trial_index: int) -> None:
            self.calls.append(f"abandon {trial_index}")

        def complete_trial(self, *, trial_index: int, raw_data: dict) -> None:
            self.calls.append(f"complete {trial_index} {sorted(raw_data)}")

    p, c = DeadEverything(), Client()
    dead = {"booth": 1e6, "g": DeadCorner.SENTINEL}
    assert _tell_ax(c, 0, p, dead, 0.0, drop_floored=True) is False        # nothing left to report
    assert _tell_ax(c, 1, p, {"booth": 3.0, "g": -1.0}, 0.0, drop_floored=True) is True
    assert _tell_ax(c, 2, p, dead, 0.0, drop_floored=False) is True        # `keep`: floors are data
    assert c.calls == ["abandon 0", "complete 1 ['booth', 'g']", "complete 2 ['booth', 'g']"]


def test_campaign_survives_a_survey_point_with_every_metric_floored(tmp_path: Path) -> None:
    bo = BoConfig.from_dict({
        "acqf": "logei", "strategy": "dropout", "floored": "drop",
        "num_restarts": 2, "raw_samples": 32, "max_acqf_iter": 30,
        "dropout": {"d": "all", "validity": "gp"},
    })
    run_campaign(DeadEverything(), trials=4, out_dir=tmp_path, survey_n=16, seed=0, bo=bo)
    run_dir = next(tmp_path.glob("booth_*"))
    rows = [json.loads(line) for line in (run_dir / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == 20 and any(r.get("g") == DeadCorner.SENTINEL for r in rows)
    assert json.loads((run_dir / "status.json").read_text())["state"] == "finished"


# -- problems' floored_metrics ----------------------------------------------------


def test_ota_floored_metrics() -> None:
    from bopac.problems._ota_common import _NO_UGF_GBW, _NO_UGF_PM, _SETTLE_BAD_S
    from bopac.problems.miller import Miller

    p = Miller.__new__(Miller)  # floored_metrics needs no simulator state
    dead = {"gain": -80.0, "gbw": _NO_UGF_GBW, "pm": _NO_UGF_PM, "power": 1e-6}
    assert p.floored_metrics(dead) == {"gbw", "pm"}
    live = {"gain": 60.0, "gbw": 1e8, "pm": 0.0, "power": 1e-6}   # pm 0 alone is a reading
    assert p.floored_metrics(live) == set()
    assert "settleTime" in p.floored_metrics({**live, "settleTime": _SETTLE_BAD_S})


# -- Ax's MBM on non-block data (bopac.optim.non_block) ---------------------------


def _first_output(samples, X=None):  # noqa: N803 -- BoTorch passes X= by keyword
    return samples[..., 0]


def _datasets():
    import torch
    from botorch.utils.datasets import SupervisedDataset

    x = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]], dtype=torch.double)
    obj = SupervisedDataset(X=x, Y=torch.tensor([[1.0], [3.0], [2.0], [5.0]], dtype=torch.double),
                            feature_names=["a", "b"], outcome_names=["f"])
    # the constraint metric was floored (dropped) on trials 1 and 3
    con = SupervisedDataset(X=x[[2, 0]], Y=torch.tensor([[-1.0], [-2.0]], dtype=torch.double),
                            feature_names=["a", "b"], outcome_names=["g"])
    return {"f": obj, "g": con}


def test_block_subset_and_union() -> None:
    import torch

    from bopac.optim import non_block as nb

    td = _datasets()
    assert not nb.is_block(td)
    sub = nb.block_subset(td)
    assert sub is not None and nb.is_block(sub)
    assert torch.equal(sub["f"].X, sub["g"].X) and len(sub["f"].X) == 2
    # rows stay paired: trial 0 -> f=1, g=-2; trial 2 -> f=2, g=-1
    pairs = {tuple(x.tolist()): (float(f), float(g))
             for x, f, g in zip(sub["f"].X, sub["f"].Y[:, 0], sub["g"].Y[:, 0], strict=True)}
    assert pairs == {(0.1, 0.2): (1.0, -2.0), (0.5, 0.6): (2.0, -1.0)}
    assert len(nb.union_x(td)) == 4


def test_ei_best_f_uses_trials_with_every_metric() -> None:
    from botorch.acquisition import input_constructors as ic
    from botorch.acquisition.logei import qLogExpectedImprovement
    from botorch.acquisition.objective import GenericMCObjective

    from bopac.optim import non_block as nb

    nb.register()
    nb.register()   # idempotent
    ctor = ic.get_acqf_input_constructor(qLogExpectedImprovement)
    assert getattr(ctor, nb._MARK)
    obj = GenericMCObjective(_first_output)
    kw = ctor(model=_FakeModel(), training_data=_datasets(), objective=obj)
    # trial 3 (f=5) never measured g, so it can't be the incumbent: best is 2
    assert float(kw["best_f"]) == 2.0


class _FakeModel:
    num_outputs = 2

    def posterior(self, x):  # never called when complete trials exist
        raise AssertionError("block data exists -- no model fallback expected")


def test_campaign_mbm_with_dropped_floors(tmp_path: Path) -> None:
    bo = BoConfig.from_dict({
        "acqf": "logei", "floored": "drop",
        "num_restarts": 2, "raw_samples": 32, "max_acqf_iter": 30,
    })
    run_campaign(DeadCorner(), trials=3, out_dir=tmp_path, survey_n=16, seed=0, bo=bo)
    run_dir = next(tmp_path.glob("booth_*"))
    rows = [json.loads(line) for line in (run_dir / "trials.jsonl").read_text().splitlines()]
    assert {r["generation_node"] for r in rows[16:]} == {"MBM"}
    assert any(r.get("g") == DeadCorner.SENTINEL for r in rows[:16])  # survey hit a floor
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["generation_strategy"] == "Sobol+MBM:logei:drop"
    assert json.loads((run_dir / "status.json").read_text())["state"] == "finished"


def test_ei_best_f_falls_back_to_the_model_without_complete_trials() -> None:
    import torch
    from botorch.acquisition import input_constructors as ic
    from botorch.acquisition.logei import qLogExpectedImprovement
    from botorch.acquisition.objective import GenericMCObjective

    from bopac.optim import non_block as nb

    nb.register()
    td = _datasets()
    td["g"] = td["g"].__class__(X=td["f"].X[[1]] + 0.05, Y=td["g"].Y[:1],
                                feature_names=["a", "b"], outcome_names=["g"])
    assert nb.block_subset(td) is None

    class Mean:
        num_outputs = 2

        def posterior(self, x):
            return type("P", (), {"mean": torch.stack([x[:, 0] * 10, -x[:, 1]], dim=-1)})()

    obj = GenericMCObjective(_first_output)
    kw = ic.get_acqf_input_constructor(qLogExpectedImprovement)(
        model=Mean(), training_data=td, objective=obj)
    # model mean of f at the observed points is 10 * a; the largest a is 0.7
    assert float(kw["best_f"]) == pytest.approx(7.0)

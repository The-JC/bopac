"""`bo: {strategy: dropout}` -- bopac.optim.dropout (cBO-style dropout BO)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from ax.api.configs import RangeParameterConfig

from bopac.analysis import load_run
from bopac.optim import dropout as dmod
from bopac.optim.dropout import (
    AcqfBudget,
    Constraint,
    DropoutConfig,
    DropoutGenerator,
    Space,
    _State,
    best_index,
    fill_point,
    model_targets,
    paper_fom,
    pareto_front,
    rank_by_mi,
    satisfaction_scores,
)
from bopac.optim.runner import run_campaign
from bopac.optim.strategy import BoConfig, build_generation_strategy
from bopac.optim.viz import VizConfig
from bopac.problems.base import Problem
from bopac.problems.booth import Booth

# -- config ------------------------------------------------------------------


def test_dropout_config_defaults_and_resolve_d() -> None:
    cfg = DropoutConfig()
    assert (cfg.fill, cfg.fill_noise, cfg.mi_neighbors, cfg.spec) == ("pareto", 0.01, 3, "uniform")
    assert cfg.resolve_d(12) == 4    # miller
    assert cfg.resolve_d(30) == 10   # D = 30
    assert cfg.resolve_d(45) == 10   # capped
    assert cfg.resolve_d(2) == 1
    assert DropoutConfig(d="all").resolve_d(12) == 12
    assert DropoutConfig(d=50).resolve_d(12) == 12   # clamped
    assert DropoutConfig(d=3).resolve_d(12) == 3


@pytest.mark.parametrize(
    "bad",
    [
        {"d": 0}, {"d": -1}, {"d": "some"}, {"d": True}, {"fill": "median"},
        {"fill_noise": -0.1}, {"mi_neighbors": 0}, {"spec": "worst"}, {"typo": 1},
    ],
)
def test_dropout_config_rejects_bad_values(bad: dict) -> None:
    with pytest.raises(ValueError, match=r"dropout|strategy"):
        DropoutConfig.from_dict(bad)


def test_bo_config_parses_dropout_block() -> None:
    bo = BoConfig.from_dict(
        {"acqf": "logei", "strategy": "dropout", "dropout": {"d": 3, "fill": "best"}}
    )
    assert bo.strategy == "dropout"
    assert bo.dropout == DropoutConfig(d=3, fill="best")
    assert bo.customises_strategy
    # strategy: dropout with no dropout: block -> defaults
    assert BoConfig.from_dict({"strategy": "dropout"}).dropout == DropoutConfig()
    # baseline unchanged
    assert BoConfig.from_dict({"acqf": "logei"}).strategy == "mbm"


@pytest.mark.parametrize(
    "bad",
    [
        {"acqf": "logei", "dropout": {"d": 3}},            # dropout: without strategy
        {"strategy": "dropout", "dropout": {"fill": "x"}},
    ],
)
def test_bo_config_rejects_bad_dropout_blocks(bad: dict) -> None:
    with pytest.raises(ValueError, match=r"dropout|strategy"):
        BoConfig.from_dict(bad)


@pytest.mark.parametrize(
    ("bo", "n_obj"),
    [
        ({"strategy": "dropout", "acqf": "lognei"}, 1),
        ({"strategy": "dropout", "acqf": "logei"}, 2),
        ({"strategy": "dropout", "acqf": "logei", "model": "saas"}, 1),
        ({"strategy": "dropout", "acqf": "logei", "obs_noise": 0.01}, 1),
    ],
)
def test_build_dropout_strategy_rejects_unsupported_combinations(bo: dict, n_obj: int) -> None:
    with pytest.raises(ValueError, match=r"dropout|strategy"):
        build_generation_strategy(BoConfig.from_dict(bo), seed=0, n_objectives=n_obj)


def test_build_dropout_strategy_is_sobol_then_dropout() -> None:
    gs = build_generation_strategy(
        BoConfig.from_dict({"acqf": "logei", "strategy": "dropout", "dropout": {"d": 4}}), seed=1,
    )
    assert gs is not None
    assert gs.name == "Sobol+Dropout:logei:d4:pareto"
    assert [n.name for n in gs._nodes] == ["Sobol", "Dropout"]
    assert gs._nodes[1].fallback_specs == {}   # never a silent Sobol fallback


# -- numerics -----------------------------------------------------------------


def test_space_normalize_roundtrip_log_and_linear() -> None:
    sp = Space(("a", "b"), np.array([0.02, 0.1]), np.array([25.0, 100.0]), np.array([True, False]))
    X = np.array([[0.02, 0.1], [25.0, 100.0], [math.sqrt(0.02 * 25.0), 50.05]])
    U = sp.normalize(X)
    np.testing.assert_allclose(U, [[0, 0], [1, 1], [0.5, 0.5]], atol=1e-12)
    np.testing.assert_allclose(sp.denormalize(U), X, rtol=1e-12)
    # out-of-range U is clipped into the box, never outside it
    Xc = sp.denormalize(np.array([[-0.1, 1.2]]))
    assert Xc[0, 0] == 0.02 and Xc[0, 1] == 100.0


def test_mi_ranking_recovers_active_dims() -> None:
    rng = np.random.default_rng(0)
    U = rng.random((250, 12))
    y = np.sin(6 * U[:, 3]) + 2 * (U[:, 8] - 0.5) ** 2 + 0.8 * U[:, 10]
    dims, scores = rank_by_mi(U, y, 3, n_neighbors=3, rng=np.random.default_rng(1))
    assert set(dims) == {3, 8, 10}
    inactive = np.delete(scores, [3, 8, 10])
    assert scores[[3, 8, 10]].min() > inactive.max()


def test_mi_ranking_ties_break_randomly_not_by_index() -> None:
    U = np.random.default_rng(0).random((50, 8))
    y = np.ones(50)   # constant spec -> all-zero MI
    picks = {tuple(rank_by_mi(U, y, 2, rng=np.random.default_rng(s))[0]) for s in range(20)}
    assert len(picks) > 5   # not always (0, 1)


def test_satisfaction_scores_and_pareto_front() -> None:
    # minimise obj; constraint g >= 1
    Y = {"obj": np.array([5.0, 3.0, 1.0, 4.0, 1.0]), "g": np.array([2.0, 1.5, 0.0, 1.0, -1.0])}
    cons = [Constraint("g", geq=True, bound=1.0)]
    S = satisfaction_scores(Y, "obj", -1.0, cons)
    np.testing.assert_allclose(S[:, 0], [-5, -3, -1, -4, -1])
    np.testing.assert_allclose(S[:, 1], [0, 0, -1, 0, -2])   # slack clipped at threshold
    # rows 0/3 dominated by row 1 (feasible, better obj); row 4 dominated by row 2
    assert set(pareto_front(S)) == {1, 2}
    assert best_index(Y, "obj", -1.0, cons) == 1
    # none feasible -> least (scaled) violation
    Y2 = {"obj": np.array([1.0, 2.0]), "g": np.array([0.0, 0.9])}
    assert best_index(Y2, "obj", -1.0, cons) == 1


def test_fill_point_noise_and_clipping() -> None:
    rng = np.random.default_rng(0)
    src = np.array([0.0, 0.9, 1.0, 0.5, 0.3])
    pts = np.array([
        fill_point(np.array([0.123, 0.456]), [1, 4], 5, src, noise=0.05, rng=rng)
        for _ in range(2000)
    ])
    assert pts.min() >= 0.0 and pts.max() <= 1.0
    np.testing.assert_array_equal(pts[:, 1], 0.123)   # selected dims exact, no noise
    np.testing.assert_array_equal(pts[:, 4], 0.456)
    assert abs(pts[:, 3].mean() - 0.5) < 0.005         # copied + N(0, 0.05)
    assert abs(pts[:, 3].std() - 0.05) < 0.005
    assert 0.4 < (pts[:, 0] == 0.0).mean() < 0.6       # clipped at the lower edge
    assert 0.4 < (pts[:, 2] == 1.0).mean() < 0.6       # ...and the upper one
    # zero noise -> exact copy
    p = fill_point(np.array([0.7]), [2], 5, src, noise=0.0, rng=rng)
    np.testing.assert_array_equal(p, [0.0, 0.9, 0.7, 0.5, 0.3])
    # no source -> uniform in the dropped dims
    p = fill_point(np.array([0.7]), [2], 5, None, noise=0.0, rng=rng)
    assert p[2] == 0.7 and ((p >= 0) & (p <= 1)).all()


def test_model_targets_match_ax_transform_conventions() -> None:
    Y = {"t": np.array([1.0, 2.0, 3.0, 4.0, 1000.0]), "p": np.array([1e-6, 2e-6, 3e-6, 5e-6, 2e-5])}
    cons = [Constraint("p", geq=False, bound=1e-5)]
    metrics, T, b = model_targets(Y, "t", -1.0, cons)
    assert metrics == ["t", "p"]
    assert T.shape == (5, 2)
    np.testing.assert_allclose(T.mean(0), 0, atol=1e-12)
    # the minimised objective's 1000 outlier got winsorised to the Tukey upper
    # fence q3 + 1.5 IQR = 4 + 1.5 * 2 = 7 (Ax: _get_tukey_cutoffs)
    t = np.array([1.0, 2.0, 3.0, 4.0, 7.0])
    np.testing.assert_allclose(T[:, 0], (t - t.mean()) / t.std())
    # p: no clipping (2e-5 < fence 2.2e-5); bilog around 1e-5 is ~identity at
    # this scale, so the standardised bound is the plain z-score of 1e-5
    p = Y["p"]
    np.testing.assert_allclose(b["p|<=|1e-05"], (1e-5 - p.mean()) / p.std(), rtol=1e-4)


# -- generator -----------------------------------------------------------------


def _state(n: int = 40, n_dims: int = 6, seed: int = 0) -> _State:
    rng = np.random.default_rng(seed)
    U = rng.random((n, n_dims))
    Y = {"f": (U[:, 0] - 0.3) ** 2 + 0.1 * U[:, 1], "g": U[:, 2] + U[:, 0]}
    sp = Space(tuple(f"x{i}" for i in range(n_dims)), np.zeros(n_dims), np.ones(n_dims),
               np.zeros(n_dims, dtype=bool))
    return _State(sp, U, Y, np.arange(n), "f", -1.0, [Constraint("g", geq=False, bound=1.2)])


def test_generator_d_all_is_plain_bo_without_fill(monkeypatch: pytest.MonkeyPatch) -> None:
    """d = D: every dim comes from the acqf optimum over the full space -- no
    MI ranking, no fill-in source, no noise."""
    gen = DropoutGenerator(DropoutConfig(d="all", fill_noise=0.5), AcqfBudget(), seed=0)
    gen.update(_state())
    seen = {}

    def fake_opt(dims, pending_u):
        seen["dims"] = list(dims)
        return np.linspace(0.1, 0.6, len(dims)), 0.0

    monkeypatch.setattr(gen, "_optimize_on", fake_opt)
    u, meta = gen.candidate()
    assert seen["dims"] == list(range(6))
    np.testing.assert_allclose(u, np.linspace(0.1, 0.6, 6))
    assert meta["fill"] == "none" and meta["fill_src"] is None and meta["d"] == 6


def test_generator_real_fit_returns_in_box_candidate_with_provenance() -> None:
    gen = DropoutGenerator(
        DropoutConfig(d=2, spec="objective"), AcqfBudget(num_restarts=2, raw_samples=32), seed=0,
    )
    gen.update(_state())
    u, meta = gen.candidate(pending_u=np.full((1, 6), 0.5))
    assert u.shape == (6,) and ((u >= 0) & (u <= 1)).all()
    assert meta["spec"] == "f" and meta["d"] == 2 and "x0" in meta["dims"]
    assert meta["fill"] == "pareto" and meta["fill_src"] is not None
    assert set(meta["mi"]) == {f"x{i}" for i in range(6)}


# -- end to end --------------------------------------------------------------


class _BoothC(Booth):
    """Booth + a real (sometimes violated) constraint."""

    name = "boothc"
    outcome_constraints = ("slack <= 5",)

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        out = super().evaluate(parameters)
        assert out is not None
        return {**out, "slack": parameters["x1"] + parameters["x2"], "diag": 1.0}


def _dropout_bo(**dropout) -> BoConfig:
    return BoConfig.from_dict({
        "acqf": "logei", "strategy": "dropout", "num_restarts": 2, "raw_samples": 32,
        "dropout": dropout,
    })


def test_run_campaign_dropout_booth_end_to_end(tmp_path: Path) -> None:
    run_campaign(
        _BoothC(), trials=5, out_dir=tmp_path, survey_n=6, seed=0, batch_size=2,
        bo=_dropout_bo(d=1),
        # viz on: the recorder snapshots the whole-space GP of the dropout node
        viz=VizConfig(enabled=True, record_every=1, n_grid=8, contour=(("x1", "x2"),)),
    )
    run_dir = next(tmp_path.glob("boothc_*"))
    for f in ("best.yaml", "trials.parquet", "manifest.json", "diagnostics.parquet"):
        assert (run_dir / f).exists(), f
    snaps = sorted((run_dir / "acqf" / "slices").glob("*.parquet"))
    assert snaps, "no acquisition snapshot was written for the dropout strategy"
    assert list((run_dir / "acqf" / "contour" / "x1__x2").glob("*.parquet"))
    import pandas as pd

    slices = pd.read_parquet(snaps[-1])
    assert {"x1", "x2"} <= set(slices["param"]) and {"booth", "slack"} <= set(slices["metric"])
    assert slices[["mean", "sigma", "acqf"]].notna().all().all() and (slices["sigma"] >= 0).all()
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["generation_strategy"] == "Sobol+Dropout:logei:d1:pareto"
    assert manifest["counts"] == {"completed": 5, "abandoned": 0}

    rows = [json.loads(ln) for ln in (run_dir / "trials.jsonl").read_text().splitlines()]
    bo_rows = [r for r in rows if r["generation_node"] != "survey"]
    assert len(bo_rows) == 5
    for r in bo_rows:
        assert r["generation_node"] == "Dropout"
        assert r["dropout_spec"] in {"booth", "slack"}
        assert r["dropout_d"] == 1 and r["dropout_dims"] in {"x1", "x2"}
        assert r["dropout_fill"] == "pareto" and r["dropout_fill_src"] >= 0
        assert "x1=" in r["dropout_mi"]

    run = load_run(run_dir)   # provenance columns never leak into params/metrics
    assert run.param_names == ["x1", "x2"]
    assert not any(c.startswith("dropout_") for c in run.diagnostics_frame().columns)
    live = load_run(run_dir)
    assert "dropout_spec" not in live.extra_metric_names


def test_run_campaign_dropout_finalizes_with_nothing_feasible(tmp_path: Path) -> None:
    class Never(_BoothC):
        name = "never"
        outcome_constraints = ("slack >= 1000",)

    run_campaign(Never(), trials=2, out_dir=tmp_path, survey_n=5, seed=0, bo=_dropout_bo())
    run_dir = next(tmp_path.glob("never_*"))
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "trials.parquet").exists()
    assert not (run_dir / "best.yaml").exists()


def test_trial_provenance_none_for_non_dropout_trials(tmp_path: Path) -> None:
    run_campaign(Booth(), trials=2, out_dir=tmp_path, survey_n=3, seed=0,
                 bo=BoConfig(acqf="logei", num_restarts=2, raw_samples=16))
    rows = [json.loads(ln) for ln in next(tmp_path.glob("booth_*")).joinpath(
        "trials.jsonl").read_text().splitlines()]
    assert not any(k.startswith("dropout_") for r in rows for k in r)


# -- synthetic high-D: Hartmann6 embedded in 30-D + one constraint -------------

_H_A = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14],
                 [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]])
_H_P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                        [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]])
_H_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
_ACTIVE = [3, 7, 12, 18, 22, 27]


def hartmann6(x: np.ndarray) -> float:
    inner = (_H_A * (x[None, :] - _H_P) ** 2).sum(axis=1)
    return float(-(_H_ALPHA * np.exp(-inner)).sum())


class Hartmann30(Problem):
    name = "hartmann30"
    parameters = [
        RangeParameterConfig(name=f"x{i:02d}", bounds=(0.0, 1.0), parameter_type="float")
        for i in range(30)
    ]
    objective = "-1 * h"
    outcome_constraints = ["c <= 1.4"]

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        x = np.array([parameters[f"x{i:02d}"] for i in range(30)])
        xa = x[_ACTIVE]
        return {"h": hartmann6(xa), "c": float(xa[0] + xa[1] + xa[4])}


def _best_feasible(run_dir: Path) -> float:
    rows = [json.loads(ln) for ln in (run_dir / "trials.jsonl").read_text().splitlines()]
    vals = [r["h"] for r in rows if r["trial_status"] == "COMPLETED" and r["c"] <= 1.4]
    return min(vals) if vals else 0.0


@pytest.mark.slow
def test_dropout_at_least_matches_plain_logei_on_hartmann6_in_30d(tmp_path: Path) -> None:
    """Budget: 20 Sobol + 25 BO trials, 3 seeds per arm, median compared.

    Two claims, checked separately:
    1. the d=all control (this module's GP / transforms / acqf, no dropout)
       tracks Ax's own MBM logei -- a hard assertion, it validates the
       implementation;
    2. dropout (default d = 10 of 30) does at least as well as plain MBM --
       the paper's claim. **Measured 2026-09-26 it does not** here: medians
       MBM -3.05, d=all -2.94, dropout -2.53 (Hartmann6 min -3.32). The
       KSG-MI ranking on 20-45 points keeps only 2-4 of the 6 active dims in
       its top 10, and Ax's MBM (dim-scaled lengthscale prior) is already
       strong at 30-D. Recorded as an xfail rather than loosened until it
       passes -- see docs/agents/dropout-bo-plan.md §4."""
    budget = {"num_restarts": 2, "raw_samples": 64}
    arms = {
        "logei": BoConfig.from_dict({"acqf": "logei", **budget}),
        "d_all": BoConfig.from_dict(
            {"acqf": "logei", "strategy": "dropout", "dropout": {"d": "all"}, **budget}
        ),
        "dropout": BoConfig.from_dict({"acqf": "logei", "strategy": "dropout", **budget}),
    }
    res: dict[str, list[float]] = {}
    for arm, bo in arms.items():
        for seed in (0, 1, 2):
            out = tmp_path / f"{arm}_{seed}"
            run_campaign(
                Hartmann30(), trials=25, out_dir=out, survey_n=20, seed=seed, bo=bo, threads=4,
            )
            res.setdefault(arm, []).append(_best_feasible(next(out.iterdir())))
    med = {k: float(np.median(v)) for k, v in res.items()}
    print(f"hartmann30 best feasible (lower better): {res}  medians {med}")
    # control == MBM within noise: the median of 3 seeds moves by ~0.4 between platforms (CI on
    # Python 3.12 saw 0.47, then 0.66 after a runner change, where a local run saw 0.23); a broken
    # control is off by >1, so 0.9 still catches it
    assert abs(med["d_all"] - med["logei"]) <= 0.9, res
    if med["dropout"] > med["logei"] + 0.1:
        pytest.xfail(f"dropout worse than MBM on Hartmann6-in-30D at this budget: {med}")


def test_module_has_no_top_level_heavy_imports() -> None:
    src = Path(dmod.__file__).read_text().split('"""', 2)[2]
    top = [ln for ln in src.splitlines() if ln.startswith(("import ", "from "))]
    assert not any(m in ln for ln in top for m in ("torch", "botorch", "sklearn", "ax."))


# -- select: random (MI ablation) -------------------------------------------------


def test_select_config_validation_and_label() -> None:
    assert DropoutConfig().select == "mi"
    assert DropoutConfig.from_dict({"select": "random"}).select == "random"
    with pytest.raises(ValueError, match=r"dropout\.select"):
        DropoutConfig.from_dict({"select": "shap"})
    assert DropoutConfig(fill="best").label == "dauto:best"          # mi: unchanged
    assert DropoutConfig(fill="best", select="random").label == "dauto:best:random"


def _stub_opt(monkeypatch: pytest.MonkeyPatch, gen: DropoutGenerator) -> None:
    monkeypatch.setattr(gen, "_optimize_on", lambda dims, p: (np.full(len(dims), 0.5), 0.0))


def test_select_random_is_seeded_and_never_calls_mi(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a, **k):
        raise AssertionError("MI must not be computed for select: random")

    monkeypatch.setattr(dmod, "rank_by_mi", boom)

    def run(seed: int) -> list[list[str]]:
        gen = DropoutGenerator(
            DropoutConfig(d=2, fill="best", select="random"), AcqfBudget(), seed=seed,
        )
        gen.update(_state())
        _stub_opt(monkeypatch, gen)
        out = []
        for _ in range(6):
            _, meta = gen.candidate()
            assert meta["select"] == "random" and meta["d"] == 2
            assert all(v is None for v in meta["mi"].values())
            out.append(meta["dims"])
        return out

    a = run(3)
    assert a == run(3)                              # reproducible under the seed
    assert len({tuple(x) for x in a}) > 1           # ...and actually random
    assert run(4) != a


def test_select_mi_default_stream_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """`select: mi` (the default) draws exactly the same dims / fill / point
    sequence as a config that never mentions `select`."""
    def run(cfg: DropoutConfig) -> list[tuple]:
        gen = DropoutGenerator(cfg, AcqfBudget(), seed=7)
        gen.update(_state())
        _stub_opt(monkeypatch, gen)
        out = []
        for _ in range(4):
            u, m = gen.candidate()
            out.append((tuple(m["dims"]), m["fill_src"], tuple(np.round(u, 12))))
        return out

    assert run(DropoutConfig(d=2)) == run(DropoutConfig(d=2, select="mi"))


def test_dropout_kernel_matern52_uses_matern_with_default_prior() -> None:
    """The dropout node's own GPs honour bo.kernel the same way the MBM
    path does: None -> SingleTaskGP's default, matern52 -> Matern-5/2 with
    the same dimension-scaled prior."""
    import torch
    from botorch.models import SingleTaskGP
    from gpytorch.kernels import MaternKernel

    from bopac.optim.dropout import AcqfBudget, DropoutConfig, DropoutGenerator

    assert DropoutGenerator(DropoutConfig(), AcqfBudget())._covar_module(3) is None
    k = DropoutGenerator(DropoutConfig(), AcqfBudget(), kernel="matern52")._covar_module(3)
    assert k is not None
    assert isinstance(k, MaternKernel) and k.nu == 2.5
    X, Y = torch.rand(5, 3, dtype=torch.double), torch.rand(5, 1, dtype=torch.double)
    default = SingleTaskGP(X, Y)
    assert tuple(k.lengthscale.shape) == tuple(default.covar_module.lengthscale.shape)
    assert float(k.lengthscale_prior.loc) == pytest.approx(
        float(default.covar_module.lengthscale_prior.loc)
    )


def test_dropout_strategy_name_carries_kernel_label() -> None:
    from bopac.optim.strategy import BoConfig, build_generation_strategy

    gs = build_generation_strategy(
        BoConfig.from_dict({"acqf": "logei", "strategy": "dropout", "kernel": "matern52"}), seed=0
    )
    assert gs is not None
    assert gs.name.endswith(":matern52")


# -- select: MI variants (mi_local / mi_weighted / mi_feasible) -------------------


def test_mi_variant_config_validation_and_labels() -> None:
    for sel in ("mi_local", "mi_weighted", "mi_feasible"):
        assert DropoutConfig(fill="best", select=sel).label == f"dauto:best:{sel}"
    with pytest.raises(ValueError, match=r"mi_local_k"):
        DropoutConfig(mi_local_k=3)
    with pytest.raises(ValueError, match=r"mi_floor"):
        DropoutConfig(mi_floor=1.5)


def test_sample_by_scores_respects_floor() -> None:
    rng = np.random.default_rng(0)
    scores = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # floor 0: all mass on dim 0 -> always drawn first; the rest can't be drawn
    # without replacement past the one nonzero dim, so ask for 1
    assert all(dmod.sample_by_scores(scores, 1, 0.0, rng) == [0] for _ in range(20))
    # floor 1: uniform -- every dim shows up
    seen = {i for _ in range(200) for i in dmod.sample_by_scores(scores, 2, 1.0, rng)}
    assert seen == set(range(6))
    # all-zero scores: uniform, no division by zero
    assert len(set(dmod.sample_by_scores(np.zeros(6), 3, 0.2, rng))) == 3


def _capture_mi_rows(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    seen: list[int] = []
    real = dmod.rank_by_mi

    def spy(u, y, d, **kw):
        seen.append(len(u))
        return real(u, y, d, **kw)

    monkeypatch.setattr(dmod, "rank_by_mi", spy)
    return seen


def test_mi_local_ranks_on_the_trials_nearest_the_incumbent(monkeypatch) -> None:
    seen = _capture_mi_rows(monkeypatch)
    st = _state(n=60)
    gen = DropoutGenerator(DropoutConfig(d=2, fill="best", select="mi_local", mi_local_k=25),
                           AcqfBudget(), seed=0)
    gen.update(st)
    _stub_opt(monkeypatch, gen)
    rows = gen._mi_rows()
    inc = dmod.best_index(st.Y, st.obj_metric, st.obj_sign, st.constraints)
    assert len(rows) == 25 and rows[0] == inc
    far = np.setdiff1d(np.arange(60), rows)
    d_in = np.linalg.norm(st.U[rows] - st.U[inc], axis=1).max()
    assert (np.linalg.norm(st.U[far] - st.U[inc], axis=1) >= d_in).all()
    _, meta = gen.candidate()
    assert seen == [25] and meta["select"] == "mi_local"


def test_mi_feasible_uses_feasible_rows_once_there_are_enough(monkeypatch) -> None:
    seen = _capture_mi_rows(monkeypatch)
    st = _state(n=80)
    ok = dmod.feasible_mask(st.Y, st.constraints)
    assert dmod._MI_MIN_ROWS <= ok.sum() < 80
    gen = DropoutGenerator(DropoutConfig(d=2, select="mi_feasible"), AcqfBudget(), seed=0)
    gen.update(st)
    _stub_opt(monkeypatch, gen)
    gen.candidate()
    assert seen == [int(ok.sum())]
    # too few feasible -> every trial
    tight = _State(st.space, st.U, st.Y, st.trial_indices, "f", -1.0,
                   [dmod.Constraint("g", geq=False, bound=0.1)])
    gen.update(tight)
    assert len(gen._mi_rows()) == 80


def test_mi_weighted_draws_more_subsets_than_top_d(monkeypatch) -> None:
    def subsets(sel: str) -> int:
        gen = DropoutGenerator(DropoutConfig(d=2, spec="objective", select=sel, mi_floor=0.5),
                               AcqfBudget(), seed=1)
        gen.update(_state(n=60))
        _stub_opt(monkeypatch, gen)
        return len({frozenset(gen.candidate()[1]["dims"]) for _ in range(30)})

    assert subsets("mi_weighted") > subsets("mi")


@pytest.mark.parametrize("select", ["mi_local", "mi_weighted", "mi_feasible"])
def test_run_campaign_mi_variants_end_to_end(tmp_path: Path, select: str) -> None:
    run_campaign(_BoothC(), trials=4, out_dir=tmp_path, survey_n=12, seed=0,
                 bo=_dropout_bo(d=1, fill="best", select=select, mi_local_k=8))
    run_dir = next(tmp_path.glob("boothc_*"))
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["generation_strategy"] == f"Sobol+Dropout:logei:d1:best:{select}"
    rows = [json.loads(ln) for ln in (run_dir / "trials.jsonl").read_text().splitlines()]
    bo_rows = [r for r in rows if r["generation_node"] == "Dropout"]
    assert len(bo_rows) == 4
    assert all(r["dropout_select"] == select and "x1=" in r["dropout_mi"] for r in bo_rows)


class _BoothTwoSided(_BoothC):
    """A two-sided constraint -- two constraints on the same metric, like
    an oscillator's `log_f_osc >= a` / `log_f_osc <= b`."""

    outcome_constraints = ("slack <= 5", "slack >= -5")


def test_run_campaign_dropout_with_a_two_sided_constraint(tmp_path: Path) -> None:
    """Used to crash in `best_index` (the metric's column came out twice:
    shapes (N,) vs (N, 2)) once the survey ended."""
    run_campaign(_BoothTwoSided(), trials=3, out_dir=tmp_path, survey_n=8, seed=0,
                 bo=_dropout_bo(d=1, fill="best", select="random"))
    run_dir = next(tmp_path.glob("boothc_*"))
    rows = [json.loads(ln) for ln in (run_dir / "trials.jsonl").read_text().splitlines()]
    bo_rows = [r for r in rows if r["generation_node"] == "Dropout"]
    assert len(bo_rows) == 3
    assert {r["dropout_spec"] for r in bo_rows} <= {"booth", "slack"}
    assert json.loads((run_dir / "status.json").read_text())["state"] == "finished"


def test_model_targets_one_column_per_metric_with_a_two_sided_constraint() -> None:
    ys = {"f": np.arange(10.0), "g": np.linspace(-1, 1, 10)}
    cons = [Constraint("g", geq=True, bound=-0.5), Constraint("g", geq=False, bound=0.5)]
    metrics, targets, bounds = model_targets(ys, "f", -1.0, cons)
    assert metrics == ["f", "g"] and targets.shape == (10, 2)
    assert len(bounds) == 2   # one standardised bound per constraint


def test_mi_paper_fom_picks_informative_var_and_clipping_saturates() -> None:
    rng = np.random.default_rng(0)
    U = rng.random((200, 6))
    # objective depends on dim 2; constraint metric on dim 4 but always satisfied
    Y = {"obj": -(U[:, 2] - 0.5) ** 2, "g": 10.0 + U[:, 4]}
    cons = [Constraint("g", geq=True, bound=1.0)]
    fom = paper_fom(Y, "obj", 1.0, cons)
    assert fom.shape == (200,)
    dims, scores = rank_by_mi(U, fom, 1, rng=np.random.default_rng(1))
    assert dims == [2]
    assert scores[4] < 0.5 * scores[2]       # saturated constraint adds nothing
    np.testing.assert_allclose(fom, paper_fom({**Y, "g": Y["g"] + 5}, "obj", 1.0, cons))
    # a violated constraint does contribute
    Y2 = {"obj": np.zeros(200), "g": U[:, 4]}
    cons2 = [Constraint("g", geq=True, bound=2.0)]
    dims2, _ = rank_by_mi(U, paper_fom(Y2, "obj", 1.0, cons2), 1, rng=np.random.default_rng(1))
    assert dims2 == [4]


def test_mi_paper_is_a_valid_select() -> None:
    assert DropoutConfig(select="mi_paper").select == "mi_paper"


def test_a_repeated_proposal_is_replaced_by_a_random_point():
    """A flat acquisition returns the same (already tried) point every time; Ax de-duplicates and
    gives up after five tries. The generator must hand out a new point instead."""
    from types import SimpleNamespace

    import numpy as np

    from bopac.optim import dropout as dp

    gen = dp.DropoutGenerator.__new__(dp.DropoutGenerator)
    gen.rng = np.random.default_rng(0)
    gen.last_acqf = None
    tried = np.array([[0.2, 0.4], [0.5, 0.5]])
    gen.state = SimpleNamespace(U_all=tried)  # type: ignore[assignment]
    gen._candidate = lambda pending_u=None: (np.array([0.5, 0.5]), {"acqf": "logei", "acq": 1.0})
    u, meta = gen.candidate()
    assert not (np.abs(tried - u).max(axis=1) < 1e-6).any()
    assert meta["acqf"] == "random" and gen.last_acqf == "random"
    # a new point is left alone
    gen._candidate = lambda pending_u=None: (np.array([0.9, 0.1]), {"acqf": "logei"})
    assert gen.candidate()[0].tolist() == [0.9, 0.1]


def test_dropout_adapter_predicts_in_the_metrics_own_units():
    """The whole-space surrogate behind the Acqf tab: mean close to the data, a smaller sigma at a
    trained point than far from any, and a constraint metric (bilog-transformed for the GP)
    reported back in its own units."""
    from types import SimpleNamespace

    rng = np.random.default_rng(0)
    space = dmod.Space(("a", "b"), np.array([1.0, 0.0]), np.array([100.0, 10.0]),
                     np.array([True, False]))
    U = rng.random((14, 2))
    a, b = space.denormalize(U).T
    obj = 3.0 * np.log10(a) + b
    con = 5.0 * U[:, 0] + 100.0            # a constraint metric far from its bound
    st = dmod._State(space, U, {"obj": obj, "con": con}, np.arange(14), "obj", 1.0,
                   [dmod.Constraint("con", True, 102.0)])
    adapter = dmod.DropoutAdapter(st, lambda d: None, seed=0)
    assert adapter.outcomes == ["obj", "con"]

    def at(x, y):
        return SimpleNamespace(parameters={"a": x, "b": y})

    mean, cov = adapter.predict([at(float(a[0]), float(b[0])), at(1.0, 0.0)])
    assert abs(mean["obj"][0] - obj[0]) < 0.5 and abs(mean["con"][0] - con[0]) < 1.0
    assert cov["obj"]["obj"][0] >= 0 and cov["con"]["con"].shape == (2,)


# -- fit cache: a round's candidates share one fit per dims -----------------------------------


def _round(gen: DropoutGenerator, n: int = 4) -> list[np.ndarray]:
    """What Ax's node does for one round: `n` candidates, each seeing the earlier ones pending."""
    pending: list[np.ndarray] = []
    out = []
    for _ in range(n):
        u, _meta = gen.candidate(np.array(pending) if pending else None)
        pending.append(u)
        out.append(u)
    return out


@pytest.mark.parametrize("cfg", [
    DropoutConfig(d="all"),
    DropoutConfig(d="all", validity="gp"),
    DropoutConfig(d=3, select="random"),
], ids=["d_all", "d_all_validity", "d_3_random"])
def test_fit_cache_gives_the_same_candidates_with_fewer_fits(cfg: DropoutConfig) -> None:
    results = {}
    for cached in (False, True):
        budget = AcqfBudget(num_restarts=2, raw_samples=32, max_acqf_iter=30)
        gen = DropoutGenerator(cfg, budget, seed=3)
        gen.cache_fits = cached
        st = _state(n=30, seed=1)
        if cfg.validity == "gp":   # some failed attempts, so the validity GP exists
            st.valid = np.arange(30) % 5 != 0
        gen.update(st)
        results[cached] = (_round(gen), gen.fits_done, gen.rng.random())
    (plain, fits_plain, next_draw), (cached_c, fits_cached, next_draw_c) = (
        results[False], results[True])
    for a, b in zip(plain, cached_c, strict=True):
        np.testing.assert_array_equal(a, b)   # bit-identical, not just close
    assert next_draw == next_draw_c           # the generator's own stream is left where it was
    assert fits_plain == 4
    assert fits_cached <= fits_plain
    if cfg.d == "all":
        assert fits_cached == 1


def test_fit_cache_is_cleared_when_the_round_changes() -> None:
    budget = AcqfBudget(num_restarts=2, raw_samples=32, max_acqf_iter=30)
    gen = DropoutGenerator(DropoutConfig(d="all"), budget, seed=0)
    gen.update(_state(n=30, seed=1))
    _round(gen, 2)
    assert gen.fits_done == 1
    gen.update(_state(n=34, seed=1))   # new data: must refit
    _round(gen, 2)
    assert gen.fits_done == 2


def test_turbo_fit_cache_gives_the_same_candidates() -> None:
    from bopac.optim.turbo import TurboConfig, TurboGenerator

    outs = []
    for cached in (False, True):
        gen = TurboGenerator(TurboConfig(length_init=0.3), AcqfBudget(2, 32, 30), seed=0)
        gen.cache_fits = cached
        gen.update(_state(n=30, seed=1))
        outs.append((_round(gen), gen.fits_done))
    for a, b in zip(outs[0][0], outs[1][0], strict=True):
        np.testing.assert_array_equal(a, b)
    assert outs[0][1] == 4 and outs[1][1] == 1

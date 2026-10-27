"""`bopac.problems.synthetic` (ground-truth benchmarks for the dropout-BO
MI-selection study) + the `scripts/synthetic_study.py` /
`scripts/synthetic_analysis.py` pipeline around them."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from bopac.optim.dropout import rank_by_mi
from bopac.problems import PROBLEMS as ALL_PROBLEMS
from bopac.problems.synthetic import (
    _PIN_A,
    _PIN_BOUND,
    HARTMANN6_ARGMIN,
    HARTMANN6_MIN,
    PROBLEMS,
    Ackley4D25,
    DenseFlatD30,
    DenseGeoD30,
    Hartmann6D12,
    Hartmann6D30,
    Hartmann6D30Pinned,
)

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"


def _ev(p, point: dict[str, float]) -> dict[str, float]:
    """`p.evaluate(point)`, asserted non-None -- every synthetic problem
    always measures (never abandons), so `None` here would itself be the bug
    under test, not something to special-case."""
    out = p.evaluate(point)
    assert out is not None
    return out


def _load_script(name: str):
    """Import `scripts/<name>.py` as a module -- `scripts/` isn't a package."""
    path = SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ============================== problems ====================================


def test_synthetic_problems_registered():
    for name, cls in PROBLEMS.items():
        assert ALL_PROBLEMS[name] is cls


@pytest.mark.parametrize(
    "cls",
    [Hartmann6D30, Hartmann6D12, Ackley4D25, Hartmann6D30Pinned, DenseGeoD30, DenseFlatD30],
)
def test_active_dims_subset_of_parameters(cls):
    p = cls()
    names = {pc.name for pc in p.parameters}
    assert set(p.active_dims) <= names
    assert len(p.active_dims) == len(set(p.active_dims))  # no duplicate positions
    for metric, dims in p.relevant_dims.items():
        assert set(dims) <= set(p.active_dims), f"{metric}'s relevant dims must be active dims"


@pytest.mark.parametrize(
    ("cls", "k"),
    [
        (Hartmann6D30, 6), (Hartmann6D12, 6), (Ackley4D25, 4), (Hartmann6D30Pinned, 7),
        (DenseGeoD30, 30), (DenseFlatD30, 30),
    ],
)
def test_active_dims_count(cls, k):
    assert len(cls().active_dims) == k


def test_hartmann6_d30_and_d12_use_independent_permutations():
    """Not the same active positions just because both embed hartmann6 --
    the seeded permutation must actually differ per-D (not a sub-selection
    of a shared one), or a bug that always returns `range(k)` would pass."""
    a30 = set(Hartmann6D30()._active_idx)
    a12 = set(Hartmann6D12()._active_idx)
    assert a30 != set(range(6))  # not simply the first k
    assert a12 != set(range(6))


@pytest.mark.parametrize("cls", [Hartmann6D30, Hartmann6D12, Ackley4D25, Hartmann6D30Pinned])
def test_inactive_dims_have_no_effect(cls):
    """Varying every inactive dim leaves both metrics bit-identical --
    "no effect", not "small effect"."""
    p = cls()
    rng = np.random.default_rng(0)
    base = {n: float(rng.random()) for n in p._names}
    out1 = _ev(p, base)
    inactive = [n for n in p._names if n not in p.active_dims]
    assert inactive  # every problem here has some
    perturbed = dict(base)
    for n in inactive:
        perturbed[n] = float(rng.random())
    out2 = _ev(p, perturbed)
    assert out1 == out2


def test_hartmann6_optimum_matches_multistart():
    """Cross-check the recalled textbook minimum/minimizer against an
    independent scipy multistart -- this is the number `HARTMANN6_MIN` and
    `HARTMANN6_ARGMIN` are claimed to equal."""
    from scipy.optimize import minimize

    from bopac.problems.synthetic import hartmann6

    rng = np.random.default_rng(0)
    best = None
    for _ in range(40):  # fewer restarts than the docstring's 200 -- just a spot-check
        x0 = rng.random(6)
        res = minimize(hartmann6, x0, bounds=[(0, 1)] * 6, method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    assert best.fun == pytest.approx(HARTMANN6_MIN, abs=1e-4)
    assert np.allclose(best.x, HARTMANN6_ARGMIN, atol=1e-3)


def _set_active(p, values: dict[str, float]) -> dict[str, float]:
    point = dict.fromkeys(p._names, 0.5)
    point.update(values)
    return point


def test_hartmann6_d30_optimum_attained_at_documented_point():
    p = Hartmann6D30()
    point = _set_active(p, dict(zip(p.active_dims, HARTMANN6_ARGMIN, strict=True)))
    out = _ev(p, point)
    assert out["f"] == pytest.approx(p.optimum, abs=1e-6)
    assert out["c"] <= 1.5  # feasible there


def test_hartmann6_d12_optimum_attained_at_documented_point():
    p = Hartmann6D12()
    point = _set_active(p, dict(zip(p.active_dims, HARTMANN6_ARGMIN, strict=True)))
    out = _ev(p, point)
    assert out["f"] == pytest.approx(p.optimum, abs=1e-6)


def test_ackley4_d25_optimum_at_box_center_on_active_dims():
    p = Ackley4D25()
    point = _set_active(p, dict.fromkeys(p.active_dims, 0.5))
    out = _ev(p, point)
    assert out["f"] == pytest.approx(p.optimum, abs=1e-9)
    # any other value on an active dim must be worse (0 is the unique Ackley min)
    point2 = dict(point)
    point2[p.active_dims[0]] = 0.6
    assert _ev(p, point2)["f"] > p.optimum


def test_hartmann6_d30_optimum_not_random_sample_beaten():
    """Random sampling should never find a feasible point better than the
    documented optimum (a loose but cheap sanity check against a wrong
    sign/scale in the construction)."""
    p = Hartmann6D30()
    rng = np.random.default_rng(3)
    for _ in range(3000):
        point = {n: float(rng.random()) for n in p._names}
        out = _ev(p, point)
        if out["c"] <= 1.5:
            assert out["f"] >= p.optimum - 1e-9


# -- dense problems -----------------------------------------------------------


@pytest.mark.parametrize("cls", [DenseGeoD30, DenseFlatD30])
def test_dense_optimum_attained_at_center(cls):
    p = cls()
    out = _ev(p, dict(zip(p._names, p._centers, strict=True)))
    assert out["f"] == pytest.approx(p.optimum, abs=1e-9)
    assert out["c"] <= 1.5  # feasible there (both centers' c0+c1 well under 1.5)


@pytest.mark.slow  # 80-restart L-BFGS-B over D=30, x2 problems -- a few seconds each
@pytest.mark.parametrize(("cls", "seed"), [(DenseGeoD30, 1), (DenseFlatD30, 2)])
def test_dense_optimum_matches_multistart(cls, seed):
    """Cross-check the claimed `optimum = 0.0` the way the docstrings do:
    an 80-restart L-BFGS-B multistart should find nothing better, converging
    close to the documented center."""
    from scipy.optimize import minimize

    p = cls()
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(80):
        x0 = rng.random(p._D)
        res = minimize(p._raw_f, x0, bounds=[(0, 1)] * p._D, method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    assert best.fun == pytest.approx(p.optimum, abs=1e-6)
    assert np.allclose(best.x, p._centers, atol=1e-2)


@pytest.mark.parametrize("cls", [DenseGeoD30, DenseFlatD30])
def test_dense_every_dim_has_nonzero_effect(cls):
    """The opposite claim of `test_inactive_dims_have_no_effect`: on the
    dense problems, perturbing ANY one dim (from an off-center baseline, so
    the perturbation isn't masked by sitting exactly on a critical point)
    changes `f`."""
    p = cls()
    rng = np.random.default_rng(0)
    base = {n: float(rng.random()) for n in p._names}
    f0 = _ev(p, base)["f"]
    for n in p._names:
        perturbed = dict(base)
        perturbed[n] = (perturbed[n] + 0.37) % 1.0
        assert _ev(p, perturbed)["f"] != pytest.approx(f0), f"{n} had no effect"


@pytest.mark.parametrize("cls", [DenseGeoD30, DenseFlatD30])
def test_dense_active_dims_is_everything(cls):
    p = cls()
    assert set(p.active_dims) == set(p._names)


# -- importance (all problems) ------------------------------------------------


@pytest.mark.parametrize(
    "cls",
    [Hartmann6D30, Hartmann6D12, Ackley4D25, Hartmann6D30Pinned, DenseGeoD30, DenseFlatD30],
)
def test_importance_sums_to_one(cls):
    p = cls()
    imp = p.importance
    assert set(imp) == set(p._names)
    assert sum(imp.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(v >= 0.0 for v in imp.values())


@pytest.mark.parametrize("cls", [Hartmann6D30, Hartmann6D12, Ackley4D25])
def test_sparse_importance_is_flat_one_over_k_on_active_dims(cls):
    """The documented construction for the "symmetric" sparse problems:
    exactly `1/k` on every active dim, exactly 0 on every inactive one --
    not a Monte Carlo estimate, so this must hold exactly."""
    p = cls()
    k = len(p.active_dims)
    imp = p.importance
    for n in p._names:
        expected = 1.0 / k if n in p.active_dims else 0.0
        assert imp[n] == pytest.approx(expected, abs=1e-12)


def test_pinned_importance_is_dominated_by_the_pin_dim():
    """The documented construction for `Hartmann6D30Pinned`: NOT flat
    `1/7` -- the pin dim's importance share should be large (it dominates
    the objective's variance by construction) and every inactive dim's
    share should be exactly 0 (no MC noise there -- only the 7 active dims
    are ever passed to the estimator)."""
    p = Hartmann6D30Pinned()
    imp = p.importance
    assert imp[p.pinned_dim] > 0.9  # measured ~0.98
    inactive = [n for n in p._names if n not in p.active_dims]
    assert all(imp[n] == 0.0 for n in inactive)
    # the 6 hartmann dims split a small remainder, each far below a flat 1/7
    for n in p.active_dims[:6]:
        assert 0.0 < imp[n] < (1.0 / 7)


@pytest.mark.parametrize("cls", [DenseGeoD30, DenseFlatD30])
def test_dense_importance_has_no_zero_shares(cls):
    """Every one of the 30 dims gets a strictly positive importance share
    (consistent with `test_dense_every_dim_has_nonzero_effect`) -- unlike
    the sparse/pinned problems, there are no dims the MC estimator should
    report as exactly 0 here."""
    p = cls()
    imp = p.importance
    assert all(v > 0.0 for v in imp.values())


def test_dense_geo_importance_tracks_construction_weights():
    """`DenseGeoD30`'s MC-estimated `importance` should rank dims in
    (approximately) the same order as the construction's own geometric
    weights `_weights` -- confirms the geometric-decay construction
    actually produces geometrically-decaying measured importance, not just
    geometrically-decaying input weights."""
    p = DenseGeoD30()
    imp = p.importance
    imp_vec = np.array([imp[n] for n in p._names])
    corr = np.corrcoef(imp_vec, p._weights)[0, 1]
    assert corr > 0.8


def test_dense_flat_importance_is_approximately_uniform():
    p = DenseFlatD30()
    imp = p.importance
    vals = np.array(list(imp.values()))
    # every dim within ~2x of the flat 1/30 mean -- loose, MC-noise-tolerant
    assert vals.min() > 0.5 * vals.mean()
    assert vals.max() < 2.0 * vals.mean()


# -- pinned construction ------------------------------------------------------


def test_pinned_optimum_on_constraint_boundary():
    p = Hartmann6D30Pinned()
    point = _set_active(p, dict(zip(p.active_dims[:6], HARTMANN6_ARGMIN, strict=True)))
    point[p.pinned_dim] = _PIN_BOUND
    out = _ev(p, point)

    assert out["c"] == pytest.approx(_PIN_BOUND)
    assert out["f"] == pytest.approx(p.optimum, abs=1e-6)
    assert p.optimum == pytest.approx(HARTMANN6_MIN - _PIN_A * _PIN_BOUND, abs=1e-9)

    # nudging x_p inward (more slack, away from the boundary) strictly
    # raises f -- it was already at its best feasible value
    inward = dict(point)
    inward[p.pinned_dim] = _PIN_BOUND - 0.1
    assert _ev(p, inward)["f"] > out["f"]

    # nudging x_p outward violates the constraint
    outward = dict(point)
    outward[p.pinned_dim] = _PIN_BOUND + 0.1
    assert _ev(p, outward)["c"] > _PIN_BOUND


def test_pinned_dim_ranks_top_by_mutual_information():
    """The claim the whole problem is built to demonstrate: MI against the
    objective (and trivially, against the constraint, since `c` IS x_p)
    ranks the pinned dim highest, over ordinary Sobol-ish coverage of the
    box -- not a cherry-picked point."""
    p = Hartmann6D30Pinned()
    names = p._names
    rng = np.random.default_rng(42)
    n = 150
    U = rng.random((n, len(names)))
    F = np.empty(n)
    C = np.empty(n)
    for i in range(n):
        out = _ev(p, dict(zip(names, U[i], strict=True)))
        F[i], C[i] = out["f"], out["c"]

    dims_f, _ = rank_by_mi(U, F, 10, n_neighbors=3, rng=np.random.default_rng(0))
    assert names[dims_f[0]] == p.pinned_dim

    dims_c, _ = rank_by_mi(U, C, 10, n_neighbors=3, rng=np.random.default_rng(0))
    assert names[dims_c[0]] == p.pinned_dim


# ============================== study runner ================================


@pytest.fixture(scope="module")
def study_mod():
    return _load_script("synthetic_study")


@pytest.fixture(scope="module")
def analysis_mod():
    return _load_script("synthetic_analysis")


def test_study_runner_tiny_end_to_end_and_resumable(tmp_path: Path, study_mod):
    out = tmp_path / "out"
    jobs = [
        study_mod.Job(problem="hartmann6_d12", arm=arm, seed=0, trials=4, survey=10,
                      out_dir=str(out), batch_prefix="test", threads=1)
        for arm in ("plain", "random")
    ]
    results = [study_mod._run_job(j) for j in jobs]
    for r in results:
        assert r["error"] is None, r
        assert r["run_dir"] is not None
        assert (Path(r["run_dir"]) / "study.json").is_file()
        assert (Path(r["run_dir"]) / "status.json").is_file()

    run_dirs_before = {p for p in out.iterdir() if p.is_dir() and p.name != "logs"}
    assert len(run_dirs_before) == 2

    # resumability: _already_done must now report both triples as finished,
    # so a second "study" pass submits zero jobs for them
    done = study_mod._already_done(out)
    assert done == {
        ("hartmann6_d12", "plain", 0, 4, 10), ("hartmann6_d12", "random", 0, 4, 10),
    }

    run_dirs_after = {p for p in out.iterdir() if p.is_dir() and p.name != "logs"}
    assert run_dirs_after == run_dirs_before  # nothing re-run, no new directories


def test_study_runner_main_skips_already_finished(tmp_path: Path, study_mod, monkeypatch):
    out = tmp_path / "out2"
    argv = [
        "synthetic_study.py", "--problems", "hartmann6_d12", "--arms", "plain",
        "--seeds", "0", "--trials", "4", "--survey", "10", "--workers", "1",
        "--out", str(out),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert study_mod.main() == 0
    assert len({p for p in out.iterdir() if p.is_dir() and p.name != "logs"}) == 1

    monkeypatch.setattr(sys, "argv", argv)  # run again -- should skip, not duplicate
    assert study_mod.main() == 0
    assert len({p for p in out.iterdir() if p.is_dir() and p.name != "logs"}) == 1


@pytest.mark.slow  # 3 tiny campaigns in a row -- ~20s, over the "not slow" budget
def test_analysis_runs_on_tiny_study_output(tmp_path: Path, study_mod, analysis_mod):
    out = tmp_path / "out"
    for arm in ("plain", "random", "mi"):
        j = study_mod.Job(problem="hartmann6_d12", arm=arm, seed=0, trials=4, survey=10,
                          out_dir=str(out), batch_prefix="test", threads=1)
        r = study_mod._run_job(j)
        assert r["error"] is None, r

    index = analysis_mod.discover_runs([out])
    assert len(index) == 3

    long_df, agg_df, feedback = analysis_mod.summarize(index)
    assert not long_df.empty
    assert set(long_df["arm"]) == {"plain", "random", "mi"}
    assert "recall_mean" in long_df.columns
    # plain has no dropout steps at all -> recall columns are NaN there
    plain_row = long_df[long_df["arm"] == "plain"].iloc[0]
    assert plain_row.get("recall_mean") != plain_row.get("recall_mean")  # NaN
    mi_row = long_df[long_df["arm"] == "mi"].iloc[0]
    assert 0.0 <= mi_row["recall_mean"] <= 1.0

    # importance-weighted selection score: defined wherever recall is (same
    # dropout-step data), meaningless-on-dense-problems caveat doesn't apply
    # to hartmann6_d12 but the metric must still compute and behave sanely
    # here too.
    assert "imp_score_mean" in long_df.columns
    assert plain_row.get("imp_score_mean") != plain_row.get("imp_score_mean")  # NaN
    assert 0.0 <= mi_row["imp_score_mean"] <= 1.0 + 1e-9
    assert mi_row["imp_score_chance"] == mi_row["imp_score_chance"]  # not NaN

    # importance-aware MI ranking quality: needs run.obj_metric + enough
    # trials for posthoc_mi to compute at least one checkpoint -- present on
    # every arm (recomputed from data), logged only on the mi arm.
    assert "mi_imp_corr_recomputed_final" in long_df.columns
    assert "mi_imp_corr_logged_mean" in mi_row.index
    assert -1.0 <= mi_row["mi_imp_corr_recomputed_final"] <= 1.0

    analysis_out = tmp_path / "analysis"
    analysis_out.mkdir()
    problems_seen = sorted({k[0] for k in index})
    analysis_mod.write_markdown(agg_df, feedback, problems_seen, analysis_out)
    assert (analysis_out / "summary.md").is_file()
    assert "hartmann6_d12" in (analysis_out / "summary.md").read_text()


@pytest.mark.parametrize("d", [5, 15, 20])
@pytest.mark.parametrize("selector", ["random", "mi"])
def test_d_sweep_arms_resolve_to_right_d_and_select(study_mod, selector, d):
    """`scripts/synthetic_study.py`'s `random_dN`/`mi_dN` arms must actually
    configure `dropout.d = N` and `dropout.select = selector` -- the d sweep
    is meaningless if, say, `mi_d15` silently fell back to the default
    `d`."""
    from bopac.optim.strategy import BoConfig

    arm = f"{selector}_d{d}"
    bo = BoConfig.from_dict(study_mod.ARMS[arm])
    assert bo.strategy == "dropout"
    assert bo.dropout is not None
    assert bo.dropout.d == d
    assert bo.dropout.select == selector
    assert bo.dropout.resolve_d(30) == d  # D=30 is what the sweep is meant for


def test_d_sweep_table_builds_on_tiny_run(tmp_path: Path, study_mod, analysis_mod):
    """End-to-end on a tiny `hartmann6_d12` study: `plain` (d=D=12),
    `random`/`mi` (D=12's default resolved d = 4), and `random_d5`/`mi_d5`
    (d=5, explicit) should show up as 3 distinct `d` points for 2
    selectors (`random`, `mi`) plus `plain`'s own single d=12 point --
    `d_sweep_table` groups by the *actual* resolved `d` read back from each
    run's dropout steps, not by parsing the arm name, so `random`'s d=4 and
    `random_d5`'s d=5 must land in separate rows even though both arms'
    name starts with `random`."""
    out = tmp_path / "out"
    # random_d15: D=12 clamps `dropout.d = 15` down to 12 (`resolve_d`), so
    # this run's actual dropout steps optimize all 12 dims every time (a
    # "d=D control" arm, same as `plain` except still routed through the
    # dropout node) -- a real, non-NaN d=12 data point for the `random`
    # selector, unlike `plain` itself (no dropout steps at all, so
    # `importance_weighted_score` has nothing to compute and leaves it NaN).
    arms = ("plain", "random", "mi", "random_d5", "mi_d5", "random_d15")
    for arm in arms:
        j = study_mod.Job(problem="hartmann6_d12", arm=arm, seed=0, trials=4, survey=10,
                          out_dir=str(out), batch_prefix="test", threads=1)
        r = study_mod._run_job(j)
        assert r["error"] is None, r

    index = analysis_mod.discover_runs([out])
    assert len(index) == len(arms)
    long_df, _agg_df, _feedback = analysis_mod.summarize(index)
    assert set(long_df["selector"].dropna()) == {"plain", "random", "mi"}

    sweep = analysis_mod.d_sweep_table(long_df)
    assert not sweep.empty
    assert set(sweep["problem"]) == {"hartmann6_d12"}
    points = set(zip(sweep["selector"], sweep["d"], strict=True))
    assert ("plain", 12.0) in points
    assert ("random", 4.0) in points  # D=12's default resolved d
    assert ("random", 5.0) in points  # random_d5's explicit d
    assert ("mi", 4.0) in points
    assert ("mi", 5.0) in points
    assert ("random", 12.0) in points  # random_d15, clamped to D=12 by resolve_d
    assert "imp_score_chance_median" in sweep.columns
    # chance level moves with d -- the whole point of reporting it per-row
    # instead of once. hartmann6_d12's flat 1/6 importance on its 6 active
    # dims makes chance *constant* (k/D = 0.5) for every d <= k (4 and 5
    # here both are, since the top-d sum then grows linearly in d too), but
    # d=12 > k leaves only the 6 active dims' importance to sum to 1
    # regardless of d, so its chance (1.0) is visibly different.
    row_random_4 = sweep[(sweep["selector"] == "random") & (sweep["d"] == 4.0)].iloc[0]
    row_random_12 = sweep[(sweep["selector"] == "random") & (sweep["d"] == 12.0)].iloc[0]
    assert row_random_4["imp_score_chance_median"] == pytest.approx(0.5)
    assert row_random_12["imp_score_chance_median"] == pytest.approx(1.0)


def test_run_dir_found_in_a_colored_log(study_mod) -> None:
    """Started from a terminal, the runner prints `run_dir:` through
    `term.dim` (ANSI-colored); the study script must still find it, or it
    never writes `study.json` and neither resume nor the analysis see the
    run (that happened on the 2026-10-03 calibration)."""
    colored = "\x1b[2mrun_dir: results_synthetic/hartmann6_d30_f_20261003-185940\x1b[0m\n"
    m = study_mod._RUN_DIR_RE.search(study_mod._ANSI_RE.sub("", colored))
    assert m is not None
    assert m.group("path") == "results_synthetic/hartmann6_d30_f_20261003-185940"

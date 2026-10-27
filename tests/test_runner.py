import json
from pathlib import Path

import pandas as pd
import pytest

from bopac.optim import runner as runner_mod
from bopac.optim.runner import _ax_raw_data, run_campaign
from bopac.optim.strategy import BoConfig
from bopac.optim.viz import VizConfig
from bopac.problems.booth import Booth
from bopac.problems.cache import CachedProblem
from bopac.problems.fixed import FixedProblem


class BoothPlusDiag(Booth):
    """Booth + a (varying, always-satisfied) constraint metric + a diagnostic
    metric that is in neither the objective nor the constraints."""

    outcome_constraints = ("slack <= 1e6",)

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        out = super().evaluate(parameters)
        return {**out, "slack": parameters["x1"], "diag": parameters["x2"]} if out else None


def test_run_campaign_caps_torch_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    seen: list[int] = []
    monkeypatch.setattr(torch, "set_num_threads", seen.append)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda n: None)

    run_campaign(Booth(), trials=1, out_dir=tmp_path, threads=3)
    assert seen == [3]


def test_run_campaign_leaves_threads_alone_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    monkeypatch.setattr(
        torch, "set_num_threads",
        lambda n: pytest.fail("threads must not be touched without threads="),
    )
    run_campaign(Booth(), trials=1, out_dir=tmp_path)


def test_run_campaign_caps_jax_threads_only_for_saas_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """threads= alone (model: botorch, the default) must not touch XLA_FLAGS
    -- jax may not even be installed for a non-saas campaign. model: saas
    must cap it the same way _cap_torch_threads caps torch (regression:
    an uncapped NUTS fit spawned one LLVM JIT compile per core at once on a
    many-core host, all hitting 'Cannot allocate memory' simultaneously)."""
    import os

    from bopac.optim import runner as runner_mod

    monkeypatch.delenv("XLA_FLAGS", raising=False)
    run_campaign(Booth(), trials=1, out_dir=tmp_path, threads=3)
    assert "XLA_FLAGS" not in os.environ

    monkeypatch.delenv("XLA_FLAGS", raising=False)
    seen: list[int] = []
    monkeypatch.setattr(runner_mod, "_cap_jax_threads", lambda t, cpu_slot=0: seen.append(t))
    run_campaign(Booth(), trials=1, out_dir=tmp_path, threads=3, bo=BoConfig(model="saas"))
    assert seen == [3]


def test_run_campaign_clears_jax_caches_once_per_round_for_saas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """model: saas must call jax.clear_caches() once per ask round (not per
    trial within a batch) -- regression: an uncleared JAX compilation cache,
    one never-freed executable per distinct (ever-growing) training-set
    shape, drove a real campaign to 'LLVM ERROR: Unable to allocate section
    memory!' reproducibly ~19 rounds in. model: botorch (the default) must
    never touch jax.clear_caches at all.

    Round count isn't simply ceil(trials/batch_size): Ax's generation node
    can return fewer trials than asked for at a Sobol->MBM/SAASBO transition
    boundary, adding an extra round. So count rounds independently (via a
    spy on Client.get_next_trials) instead of hard-coding an assumed count.
    """
    import jax
    from ax.api.client import Client

    calls = []
    monkeypatch.setattr(jax, "clear_caches", lambda: calls.append(1))
    rounds = []
    real_get_next_trials = Client.get_next_trials

    def spy_get_next_trials(self, *args, **kwargs):
        rounds.append(1)
        return real_get_next_trials(self, *args, **kwargs)

    monkeypatch.setattr(Client, "get_next_trials", spy_get_next_trials)
    run_campaign(Booth(), trials=6, out_dir=tmp_path, batch_size=2, bo=BoConfig(model="saas"))
    assert len(calls) == len(rounds)
    assert len(calls) > 1  # sanity: this campaign actually took multiple rounds

    calls.clear()
    run_campaign(Booth(), trials=6, out_dir=tmp_path, batch_size=2)  # bo=None -> default model
    assert calls == []


def test_cap_jax_threads_sets_affinity_and_blas_env_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """regression (2026-09-23), second cut: neither `--xla_cpu_multi_thread_
    eigen=false` (v1 -- JAX's own recipe for going fully *single*-threaded,
    since Eigen backs XLA CPU's matmuls) nor a bare `intra_op_parallelism_
    threads=N` / `inter_op_parallelism_threads=N` pair (v2 -- crashed;
    neither flag exists in this jaxlib build, confirmed by grepping its
    compiled DebugOptions symbols) actually bounds JAX's CPU thread pool.
    The real, empirically-verified lever is OS CPU affinity (XLA sizes its
    Eigen pool from sched_getaffinity() at backend init)."""
    import os

    from bopac.optim.runner import _cap_jax_threads

    for var in ("XLA_FLAGS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)

    original_affinity = os.sched_getaffinity(0)
    try:
        _cap_jax_threads(2)
        assert len(os.sched_getaffinity(0)) == min(2, len(original_affinity))
    finally:
        os.sched_setaffinity(0, original_affinity)

    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "2"
    assert os.environ["NUMEXPR_NUM_THREADS"] == "2"
    # v1's flag must never come back -- it's the fully-single-threaded trap,
    # not a cap, and it's what actually caused the single-core pinning.
    assert "xla_cpu_multi_thread_eigen=false" not in os.environ.get("XLA_FLAGS", "")


def test_core_slice_gives_repeat_children_disjoint_cores() -> None:
    """regression (2026-09-26): every `--repeat` child used to pin to
    `allowed[:threads]`, so two SAAS children on one 28-core host shared
    cores 0-3. Slot k must take the k-th slice, wrapping past the end."""
    from bopac.optim.runner import _core_slice

    allowed = list(range(28))
    assert _core_slice(allowed, 4, 0) == {0, 1, 2, 3}
    assert _core_slice(allowed, 4, 1) == {4, 5, 6, 7}
    assert _core_slice(allowed, 4, 7) == {0, 1, 2, 3}  # 28/4 = 7 slots, wraps
    assert _core_slice([0, 2, 4, 6, 8], 3, 1) == {6, 8, 0}  # wraps mid-slice


def test_pin_all_threads_moves_threads_created_before_the_cap() -> None:
    """regression (2026-09-26): `sched_setaffinity(0, ...)` only moved the
    calling thread -- scipy's OpenBLAS pool, spawned at import, kept the
    full host mask and busy-spun on every core. Every existing thread of
    the process must end up inside the pinned set."""
    import os
    import threading

    original = os.sched_getaffinity(0)
    if len(original) < 2:
        pytest.skip("needs >= 2 schedulable CPUs")
    from bopac.optim.runner import _pin_all_threads

    stop = threading.Event()
    worker = threading.Thread(target=stop.wait, daemon=True)
    worker.start()  # created *before* the pin, like the OpenBLAS pool
    assert worker.native_id is not None
    target = {min(original)}
    try:
        _pin_all_threads(target)
        assert os.sched_getaffinity(worker.native_id) == target
        for task in Path("/proc/self/task").iterdir():
            assert os.sched_getaffinity(int(task.name)) == target
    finally:
        stop.set()
        worker.join()
        _pin_all_threads(original)


class _BoothWithStageTimings(Booth):
    """Booth reporting a fake per-point stage breakdown, the way
    SpectreProblem does via `last_batch_timings`."""

    def evaluate_batch(self, parameters_list):
        out = super().evaluate_batch(parameters_list)
        self.last_batch_timings = [
            {"spectre": 1.0 + i, "psf_parse": 0.5, "extract": 0.01}
            for i in range(len(parameters_list))
        ]
        return out


def test_run_campaign_journals_per_point_stage_timings(tmp_path: Path) -> None:
    """Each trial's own stage times (not batch-averaged, unlike sim_s) land in
    trials.jsonl as `<stage>_s`, through a CachedProblem wrapper too."""
    problem = CachedProblem(_BoothWithStageTimings(), cache_dir=tmp_path / "cache")
    run_campaign(problem, trials=4, out_dir=tmp_path, batch_size=2)
    run_dir = next(tmp_path.glob("booth_*"))
    rows = [json.loads(x) for x in (run_dir / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    for r in rows:
        assert r["psf_parse_s"] == 0.5 and r["extract_s"] == 0.01
    assert sorted(r["spectre_s"] for r in rows) == [1.0, 1.0, 2.0, 2.0]


def test_run_campaign_with_custom_generation_strategy(tmp_path: Path) -> None:
    """`bo:` config -> client.set_generation_strategy with a Sobol->MBM(LogEI)
    strategy. Uses enough trials to actually reach the MBM node."""
    run_campaign(
        Booth(), trials=8, out_dir=tmp_path,
        bo=BoConfig(acqf="logei", sobol_trials=5, num_restarts=2, raw_samples=16),
    )
    run_dir = next(tmp_path.glob("booth_*"))
    assert (run_dir / "trials.parquet").exists()


def test_ax_raw_data_keeps_only_objective_and_constraint_metrics() -> None:
    p = BoothPlusDiag()
    kept = _ax_raw_data(p, {"booth": 1.0, "slack": 0.0, "diag": 5.0, "extra": 9.0})
    assert kept == {"booth": 1.0, "slack": 0.0}  # objective + constraint only


def test_ax_raw_data_attaches_relative_sem_when_obs_noise_set() -> None:
    p = BoothPlusDiag()
    kept = _ax_raw_data(p, {"booth": 200.0, "slack": 0.0, "diag": 5.0}, obs_noise=0.01)
    assert kept["booth"] == (200.0, 2.0)          # 1% of |value|
    assert kept["slack"] == (0.0, 1e-2)          # _MIN_SEM floor, never exactly 0
    assert "diag" not in kept                     # still filtered


class _BoothWithFloor(BoothPlusDiag):
    """`booth` is floored to 0.0 (unreliable) whenever `slack < 0`."""

    def unreliable_metrics(self, outputs: dict) -> set:
        return {"booth"} if outputs.get("slack", 0.0) < 0.0 else set()


def test_ax_raw_data_default_unreliable_metrics_is_a_no_op() -> None:
    """A problem that never overrides `unreliable_metrics` sees byte-for-byte
    the same `_ax_raw_data` output as before this mechanism existed."""
    p = BoothPlusDiag()
    assert _ax_raw_data(p, {"booth": 1.0, "slack": 0.0, "diag": 5.0}) == {
        "booth": 1.0, "slack": 0.0,
    }


def test_ax_raw_data_attaches_a_large_sem_to_unreliable_metrics() -> None:
    p = _BoothWithFloor()
    kept = _ax_raw_data(p, {"booth": 0.0, "slack": -1.0})
    assert kept["booth"][0] == 0.0
    assert kept["booth"][1] >= 1e2                # huge relative to any real booth value
    # not flagged this trial -> still a tuple (see below), but _MIN_SEM
    assert kept["slack"] == (-1.0, 1e-2)


def test_ax_raw_data_unreliable_wins_over_obs_noise() -> None:
    """A floored metric always gets the huge SEM, never the (much smaller)
    obs_noise-scaled one, even when obs_noise is also set."""
    p = _BoothWithFloor()
    kept = _ax_raw_data(p, {"booth": 0.0, "slack": -1.0}, obs_noise=0.01)
    assert kept["booth"][1] >= 1e2
    assert kept["slack"] == (-1.0, 0.01)          # obs_noise still applies to the real one


def test_ax_raw_data_every_metric_gets_a_sem_once_a_problem_uses_unreliable_metrics() -> None:
    """Once `unreliable_metrics` is overridden at all, every kept metric is a
    (value, sem) tuple on every trial -- even one where nothing is flagged
    this time -- never a bare value. Mixing bare values (no sem reported)
    and tuples (a sem reported) for the *same* metric across different
    trials is what caused the real NaN crash this mechanism regressed on
    (see the run_campaign-level regression test below): BoTorch's per-metric
    noise tensor can't have some rows with a real sem and others with none."""
    p = _BoothWithFloor()
    kept = _ax_raw_data(p, {"booth": 42.0, "slack": 1.0})
    assert kept == {"booth": (42.0, 1e-2), "slack": (1.0, 1e-2)}  # slack >= 0 -> nothing floored


def test_min_sem_floor_stays_above_botorchs_own_inferred_noise_floor() -> None:
    """regression (2026-09-24): the SEM floor used to be `1e-12` -- squared
    to `Yvar = 1e-24` by Ax, fed straight into BoTorch's fully-Bayesian NUTS
    path as `K = K_noiseless + 1e-24*I` with *no* safety floor applied (that
    only happens when BoTorch infers noise itself; see
    `PyroModel.sample_noise` -- `train_Yvar_jax is not None` skips
    `MIN_INFERRED_NOISE_LEVEL` entirely). Crashed a real `model: saas`
    campaign with `MultivariateNormal ... invalid covariance_matrix`, even
    after fixing the actual NaN-producing bug that first looked like the
    cause -- this floor being unsafely tiny was the real root cause.
    `_MIN_SEM` must stay >= sqrt(MIN_INFERRED_NOISE_LEVEL) so an externally
    supplied Yvar is at least as conservative as what BoTorch would have
    picked on its own."""
    from botorch.models.utils.gpytorch_modules import MIN_INFERRED_NOISE_LEVEL

    from bopac.optim.runner import _MIN_SEM

    assert _MIN_SEM**2 >= MIN_INFERRED_NOISE_LEVEL


def test_unreliable_sem_ratio_against_min_sem_stays_in_the_empirically_safe_range() -> None:
    """regression (2026-09-24): `_UNRELIABLE_SEM` was `1e9` -- against
    `_MIN_SEM = 1e-2`, a ratio of 1e11 (1e22 in Yvar) on the *same metric's*
    covariance diagonal (a problem's flagged-unreliable rows carry
    `_unreliable_sem(v)`, its reliable rows carry `_MIN_SEM`, once
    `unreliable_metrics` is overridden at all -- see `_ax_raw_data`). JAX's
    fully-Bayesian NUTS runs in float32 by default (no `jax_enable_x64`
    anywhere in this repo or in Ax/BoTorch), and `jnp.linalg.cholesky` on a
    matrix with that much diagonal spread comes back NaN, rejected by
    numpyro's `MultivariateNormal` at construction: `ValueError:
    MultivariateNormal distribution got invalid covariance_matrix
    parameter.` -- byte-for-byte the same crash a real oscillator
    `model: saas` campaign hit reproducibly on its very first post-survey
    fit.

    `1e9` was confirmed to crash by replaying that campaign's actual
    80-trial survey through a real `ax.api.Client` + the real `SAASBO`
    generation strategy. That same replay showed `1e4` (ratio 1e6) fitting
    cleanly -- but a *different* real campaign then hit the identical crash
    at `1e4` anyway: the safe ratio depends on the specific data's own
    `K_noiseless` conditioning, not a fixed threshold, so a boundary
    confirmed safe against one replay isn't reliable in general. `1e2`
    (ratio 1e4) is the value confirmed safe in continued real use after
    `1e4` crashed live. This asserts the ratio stays at or below that
    confirmed-safe point, not somewhere back up near the known-unsafe `1e4`
    (ratio 1e6)."""
    from bopac.optim.runner import _MIN_SEM, _UNRELIABLE_SEM

    assert _UNRELIABLE_SEM / _MIN_SEM <= 1e4


class _SometimesFloored(Booth):
    """Objective `gbw`, three constraints. Half the points 'have no UGF' and
    floor gbw/pm (like `stb_ota_metrics`); the rest report real values. Every
    completed trial still carries all four Ax metrics -> a block design, which
    qLogEI's acqf construction requires (regression: a Miller run crashed with
    'Currently only block designs are supported')."""

    objective = "gbw"
    outcome_constraints = ("gain >= 30", "power <= 1e-3", "pm >= 55")

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        x1 = parameters["x1"]
        if x1 < 0.0:  # 'dead loop' half of the space
            return {"gain": -6.0, "gbw": 1.0, "pm": 0.0, "power": 1e-4}
        return {"gain": 40.0, "gbw": 1e6 * (x1 + 11.0), "pm": 70.0, "power": 1e-4}

    def evaluate_batch(self, parameters_list):
        return [self.evaluate(p) for p in parameters_list]


def test_run_campaign_survives_floored_metrics_reaching_mbm(tmp_path: Path) -> None:
    run_campaign(
        _SometimesFloored(), trials=8, out_dir=tmp_path, survey_n=8, seed=1,
        bo=BoConfig(acqf="logei", sobol_trials=4, num_restarts=2, raw_samples=16),
    )
    run_dir = next(tmp_path.glob("booth_*"))
    assert (run_dir / "trials.parquet").exists()
    df = pd.read_parquet(run_dir / "trials.parquet")
    assert (df["gbw"] == 1.0).any() and (df["gbw"] > 1e6).any()  # both kinds present


class _SometimesFlooredUnreliable(_SometimesFloored):
    """Same shape as `_SometimesFloored`, but flags the floor as such via
    `unreliable_metrics` -- the new (2026-09-22) mechanism -- instead of
    reporting it as if it were an exact, precise gbw=1.0 reading. Must
    survive the exact same real-MBM/logei acqf construction that motivated
    `_SometimesFloored` in the first place: `unreliable_metrics` still
    reports a value for gbw on every trial (never omits it), just with a
    huge SEM, so it can't reintroduce the 'block design' crash."""

    def unreliable_metrics(self, outputs: dict) -> set:
        return {"gbw"} if outputs.get("gain", 0.0) < 0.0 else set()


def test_run_campaign_survives_unreliable_metrics_reaching_mbm(tmp_path: Path) -> None:
    run_campaign(
        _SometimesFlooredUnreliable(), trials=8, out_dir=tmp_path, survey_n=8, seed=1,
        bo=BoConfig(acqf="logei", sobol_trials=4, num_restarts=2, raw_samples=16),
    )
    run_dir = next(tmp_path.glob("booth_*"))
    assert (run_dir / "trials.parquet").exists()
    df = pd.read_parquet(run_dir / "trials.parquet")
    assert (df["gbw"] == 1.0).any() and (df["gbw"] > 1e6).any()  # both kinds present
    # the journal records which trials were floored, so the board can mask them
    rows = [json.loads(line) for line in (run_dir / "trials.jsonl").read_text().splitlines()]
    flagged = {r["trial_index"] for r in rows if r.get("unreliable_metrics") == ["gbw"]}
    assert flagged == {r["trial_index"] for r in rows if r.get("gain", 0.0) < 0.0}
    assert flagged


def test_ax_raw_data_sees_unreliable_metrics_through_cache_and_fix_wrappers(
    tmp_path: Path,
) -> None:
    """`CachedProblem`/`FixedProblem` (the CLI's default wrapping) must forward
    `unreliable_metrics`, else a floor silently reaches the GP as exact."""
    p = FixedProblem(CachedProblem(_BoothWithFloor(), cache_dir=tmp_path), {"x2": 0.0})
    kept = _ax_raw_data(p, {"booth": 0.0, "slack": -1.0})
    assert kept["booth"][1] >= 1e2
    assert kept["slack"] == (-1.0, 1e-2)
    assert _ax_raw_data(
        CachedProblem(BoothPlusDiag(), cache_dir=tmp_path), {"booth": 1.0, "slack": 0.0}
    ) == {"booth": 1.0, "slack": 0.0}


class _MooBooth(Booth):
    """Two objectives (maximise x1, minimise x2) + a trivial always-met
    constraint -- a Pareto run through the full loop."""

    objective = "x1, -1 * x2"
    outcome_constraints = ("g >= 0.0",)

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        return {"x1": parameters["x1"], "x2": parameters["x2"], "g": 1.0}

    def evaluate_batch(self, parameters_list):
        return [self.evaluate(p) for p in parameters_list]


def test_run_campaign_multi_objective_writes_a_pareto_front(tmp_path: Path) -> None:
    run_campaign(_MooBooth(), trials=8, out_dir=tmp_path, survey_n=6, seed=1)
    run_dir = next(tmp_path.glob("booth_*"))

    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["multi_objective"] is True
    assert [o["metric"] for o in manifest["objectives"]] == ["x1", "x2"]

    status = json.loads((run_dir / "status.json").read_text())
    assert status["state"] == "finished"
    assert status["objective"] == "x1, -1 * x2"
    assert status["counts"]["completed"] == 8

    import yaml
    best = yaml.safe_load((run_dir / "best.yaml").read_text())
    assert best["objectives"] == ["x1", "x2"]
    assert len(best["pareto"]) >= 1
    pt = best["pareto"][0]
    assert "parameters" in pt and {"x1", "x2"} <= pt["metrics"].keys()


def test_run_campaign_diagnostic_metric_recorded_not_modelled(tmp_path: Path) -> None:
    """A metric outside objective/constraints must not reach the surrogate
    (a custom LogEI acqf crashes on unmodelled outcomes) but is still recorded
    in the trial journal + diagnostics.parquet."""
    run_campaign(
        BoothPlusDiag(), trials=8, out_dir=tmp_path,
        bo=BoConfig(acqf="logei", sobol_trials=5, num_restarts=2, raw_samples=16),
    )
    run_dir = next(tmp_path.glob("booth_*"))
    lines = [
        json.loads(x)
        for x in (run_dir / "trials.jsonl").read_text().splitlines() if x.strip()
    ]
    completed = [r for r in lines if r["trial_status"] == "COMPLETED"]
    assert completed and all("diag" in r and "booth" in r for r in completed)
    assert "diag" in pd.read_parquet(run_dir / "diagnostics.parquet").columns


def test_run_campaign_writes_diagnostics_parquet(tmp_path: Path) -> None:
    """Every completed trial's full evaluate() output (incl. the non-Ax `diag`
    metric) lands in `diagnostics.parquet`, and the manifest marks the schema."""
    run_campaign(
        BoothPlusDiag(), trials=8, out_dir=tmp_path,
        bo=BoConfig(acqf="logei", sobol_trials=5, num_restarts=2, raw_samples=16),
    )
    run_dir = next(tmp_path.glob("booth_*"))
    dp = run_dir / "diagnostics.parquet"
    assert dp.exists()
    df = pd.read_parquet(dp)
    assert "diag" in df.columns and "trial_index" in df.columns

    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["schema"] == 1
    assert manifest["diagnostics"] is True
    assert len(df) == manifest["counts"]["completed"]


def test_run_campaign_records_acqf_snapshots(tmp_path: Path) -> None:
    """viz: config -> GP-slice (and contour) surfaces are flushed to
    `<run>/acqf/` as per-snapshot parquet, with a meta.json header."""
    run_campaign(
        Booth(), trials=8, out_dir=tmp_path, survey_n=4, seed=0,
        bo=BoConfig(acqf="logei", sobol_trials=4, num_restarts=2, raw_samples=16),
        viz=VizConfig(
            enabled=True, record_every=1, n_grid=12, contour_n_grid=8,
            contour=(("x1", "x2"),),
        ),
    )
    run_dir = next(tmp_path.glob("booth_*"))
    slices = sorted((run_dir / "acqf" / "slices").glob("*.parquet"))
    assert slices, "expected recorded GP-slice snapshots"
    meta = json.loads((run_dir / "acqf" / "meta.json").read_text())
    assert meta["contours"] == [["x1", "x2"]]  # read by analysis.acqf_contour
    assert sorted((run_dir / "acqf" / "contour" / "x1__x2").glob("*.parquet"))

    df = pd.read_parquet(slices[0])
    assert set(df.columns) == {
        "param", "metric", "grid_i", "x", "mean", "sigma", "acqf", "true",
    }
    assert {"x1", "x2"} <= set(df["param"])


def test_run_campaign_booth(tmp_path: Path) -> None:
    """Exercises the full pipeline offline: Ax loop, journal artifacts,
    and result persistence, with no Virtuoso session needed. `dashboard`
    defaults off (see `test_run_campaign_dashboard_is_opt_in`) -- explicitly
    on here to also exercise `export_dashboard` end to end."""
    run_campaign(Booth(), trials=3, out_dir=tmp_path, dashboard=True)

    runs = list(tmp_path.glob("booth_*"))
    assert len(runs) == 1
    run_dir = runs[0]

    assert (run_dir / "best.yaml").exists()
    assert (run_dir / "trials.parquet").exists()
    assert (run_dir / "trials.jsonl").exists()
    assert (run_dir / "dashboard.html").exists()
    assert not (tmp_path / "tb").exists()


def test_run_campaign_dashboard_is_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`dashboard` defaults to off (no `dashboard=` arg, no
    `BOPAC_DASHBOARD`): the ~0.85 MB HTML report is skipped unless asked
    for, either way."""
    monkeypatch.delenv("BOPAC_DASHBOARD", raising=False)
    run_campaign(Booth(), trials=1, out_dir=tmp_path / "default")
    assert not (next((tmp_path / "default").glob("booth_*")) / "dashboard.html").exists()

    monkeypatch.setenv("BOPAC_DASHBOARD", "1")
    run_campaign(Booth(), trials=1, out_dir=tmp_path / "envvar")
    assert (next((tmp_path / "envvar").glob("booth_*")) / "dashboard.html").exists()

    monkeypatch.delenv("BOPAC_DASHBOARD", raising=False)
    run_campaign(Booth(), trials=1, out_dir=tmp_path / "explicit", dashboard=True)
    assert (next((tmp_path / "explicit").glob("booth_*")) / "dashboard.html").exists()


def test_run_campaign_batch_size_asks_ax_for_a_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """batch_size=4 must ask Ax for up to 4 points per round, not 1 at a
    time. Doesn't assert a rigid round count/`calls` sequence -- Ax's own
    `get_next_trials` can legitimately return fewer than requested around a
    Sobol->MBM generation-node transition (confirmed empirically: "N trials
    requested but only 1 could be generated" is a real, non-error Ax log
    line, not a bug in the loop here), so the number of rounds it takes to
    reach `trials` total isn't something this loop controls. What the loop
    *does* control -- and what must hold regardless -- is that it never asks
    for more than `batch_size` and that every trial in the budget still gets
    journalled once Ax eventually delivers it."""
    from ax.api.client import Client

    calls: list[int] = []
    real_get_next_trials = Client.get_next_trials

    def _counting_get_next_trials(self, max_trials=1, **kwargs):
        calls.append(max_trials)
        return real_get_next_trials(self, max_trials=max_trials, **kwargs)

    monkeypatch.setattr(Client, "get_next_trials", _counting_get_next_trials)

    run_campaign(Booth(), trials=8, out_dir=tmp_path, batch_size=4)

    assert calls[0] == 4  # first round always asks for a full batch
    assert all(c <= 4 for c in calls)  # never asks for more than batch_size
    run_dir = next(tmp_path.glob("booth_*"))
    lines = [
        json.loads(x)
        for x in (run_dir / "trials.jsonl").read_text().splitlines() if x.strip()
    ]
    assert len(lines) == 8
    assert {r["trial_status"] for r in lines} == {"COMPLETED"}


def test_run_campaign_batch_size_defaults_to_one_trial_per_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No batch_size= given -> the old one-at-a-time behaviour, unchanged."""
    from ax.api.client import Client

    calls: list[int] = []
    real_get_next_trials = Client.get_next_trials

    def _counting_get_next_trials(self, max_trials=1, **kwargs):
        calls.append(max_trials)
        return real_get_next_trials(self, max_trials=max_trials, **kwargs)

    monkeypatch.setattr(Client, "get_next_trials", _counting_get_next_trials)

    run_campaign(Booth(), trials=3, out_dir=tmp_path)

    assert calls == [1, 1, 1]


def test_status_json_lifecycle(tmp_path: Path) -> None:
    """status.json goes running -> finished; trials.jsonl has one line per
    trial with the metric + `*_s` timing keys."""
    run_campaign(Booth(), trials=3, out_dir=tmp_path)
    run_dir = next(tmp_path.glob("booth_*"))

    status = json.loads((run_dir / "status.json").read_text())
    assert status["state"] == "finished"
    assert status["trials_planned"] == 3
    assert status["counts"] == {"completed": 3, "abandoned": 0}
    assert "started_at" in status and "finished_at" in status
    # recorded up-front so a running run resolves its objective before manifest.json
    assert status["objective"] == "-1 * booth"
    assert status["outcome_constraints"] == [] and status["survey_n"] == 0

    lines = [
        json.loads(x)
        for x in (run_dir / "trials.jsonl").read_text().splitlines() if x.strip()
    ]
    assert len(lines) == 3
    for r in lines:
        assert "booth" in r
        assert {"sim_s", "bo_s", "ask_s", "tell_s"} <= r.keys()
        assert r["trial_status"] == "COMPLETED"


class AlwaysInfeasible(Booth):
    """Booth with an outcome_constraint no trial can ever satisfy.

    Regression test for get_best_parameterization() raising AssertionError
    (via Ax's none_throws) instead of returning None when no trial
    satisfies every outcome_constraint -- a normal outcome for a
    constrained campaign, not an error condition. run_campaign() must not
    lose the trial data already collected when that happens.

    Ax forbids constraining the objective metric itself outside the
    multi-objective case, so this reports a second, always-failing metric
    to constrain instead of reusing "booth".
    """

    outcome_constraints = ["never >= 1"]  # never is always 0

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        outputs = super().evaluate(parameters)
        return {**outputs, "never": 0.0} if outputs is not None else None


def test_run_campaign_survives_no_feasible_trial(tmp_path: Path) -> None:
    run_campaign(AlwaysInfeasible(), trials=3, out_dir=tmp_path, dashboard=True)

    runs = list(tmp_path.glob("booth_*"))
    assert len(runs) == 1
    run_dir = runs[0]

    assert not (run_dir / "best.yaml").exists()
    assert (run_dir / "trials.parquet").exists()
    assert (run_dir / "dashboard.html").exists()


class CtrlCAfter(Booth):
    """Booth that raises KeyboardInterrupt on its Nth evaluate(), simulating a
    Ctrl-C partway through the loop."""

    # Not actually a "pure, instant, side-effect-free" objective (it's
    # call-count-stateful and deliberately raises) -- Booth's own
    # `cheap_truth = True` would otherwise have `conv_rmse_true`'s ~1024
    # extra evaluate() calls (run outside the loop this test means to
    # interrupt) trip `stop_after` before the real loop even starts.
    cheap_truth = False
    stop_after = 2

    def __init__(self) -> None:
        super().__init__()
        self._calls = 0

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        self._calls += 1
        if self._calls > self.stop_after:
            raise KeyboardInterrupt
        return super().evaluate(parameters)


def test_ctrl_c_keeps_partial_run_when_declined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_mod, "_ask_yes_no", lambda *a, **k: False)
    run_campaign(CtrlCAfter(), trials=10, out_dir=tmp_path)  # must not raise

    run_dir = next(tmp_path.glob("booth_*"))
    assert (run_dir / "trials.parquet").exists()
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["interrupted"] is True
    assert manifest["counts"]["completed"] == 2
    assert not (run_dir / "dashboard.html").exists()  # skipped on interrupt

    status = json.loads((run_dir / "status.json").read_text())
    assert status["state"] == "interrupted"
    assert status["counts"] == {"completed": 2, "abandoned": 0}


def test_ctrl_c_deletes_run_when_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_mod, "_ask_yes_no", lambda *a, **k: True)
    run_campaign(CtrlCAfter(), trials=10, out_dir=tmp_path)

    assert not list(tmp_path.glob("booth_*"))


class _RecordingReporter:
    """Duck-typed ProgressReporter that just records every call."""

    def __init__(self) -> None:
        self.entered = self.exited = False
        self.surveys: list[tuple[int, int, int, float]] = []
        self.trials: list[dict] = []

    def __enter__(self) -> "_RecordingReporter":
        self.entered = True
        return self

    def __exit__(self, *exc: object) -> bool:
        self.exited = True
        return False

    def survey_done(
        self, seeded: int, abandoned: int, feasible: int, elapsed: float, skipped: int = 0
    ) -> None:
        self.surveys.append((seeded, abandoned, feasible, elapsed))

    def trial(
        self, trial_index, node, obj_value, abandoned, feasible, best, t_sim, t_bo, elapsed, eta,
        skipped=False,
    ):
        self.trials.append(
            {
                "trial_index": trial_index, "node": node, "obj_value": obj_value,
                "abandoned": abandoned, "feasible": feasible, "best": best,
                "t_sim": t_sim, "t_bo": t_bo, "elapsed": elapsed, "eta": eta,
            }
        )


def test_run_campaign_drives_progress_reporter(tmp_path: Path) -> None:
    rep = _RecordingReporter()
    run_campaign(Booth(), trials=5, out_dir=tmp_path, progress=rep)

    assert rep.entered and rep.exited
    assert rep.surveys == []  # no survey => survey_done never fires
    assert len(rep.trials) == 5
    for t in rep.trials:
        assert isinstance(t["trial_index"], int)
        assert isinstance(t["node"], str) and t["node"]
        assert isinstance(t["obj_value"], float)  # Booth is unconstrained -> always ok
        assert t["abandoned"] is False
        assert t["feasible"] is True
        assert t["t_sim"] >= 0.0 and t["t_bo"] >= 0.0
        assert t["elapsed"] >= 0.0 and t["eta"] >= 0.0
    assert all(isinstance(t["best"], float) for t in rep.trials)


def test_run_campaign_progress_reporter_survey_done(tmp_path: Path) -> None:
    rep = _RecordingReporter()
    run_campaign(Booth(), trials=3, out_dir=tmp_path, survey_n=4, seed=0, progress=rep)

    assert len(rep.surveys) == 1
    seeded, abandoned, feasible, elapsed = rep.surveys[0]
    assert seeded + abandoned == 4
    assert 0 <= feasible <= seeded  # Booth is unconstrained -> every seeded point feasible
    assert feasible == seeded
    assert elapsed >= 0.0
    assert len(rep.trials) == 3


class CtrlCAfterDiag(CtrlCAfter, BoothPlusDiag):
    """Ctrl-C partway through a run that also emits a non-Ax diagnostic metric."""


def test_ctrl_c_still_writes_diagnostics_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupted run still finalizes diagnostics.parquet (the write sits
    next to trials.parquet, which runs for interrupted campaigns too)."""
    monkeypatch.setattr(runner_mod, "_ask_yes_no", lambda *a, **k: False)
    run_campaign(CtrlCAfterDiag(), trials=10, out_dir=tmp_path)

    run_dir = next(tmp_path.glob("booth_*"))
    df = pd.read_parquet(run_dir / "diagnostics.parquet")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["interrupted"] is True
    assert manifest["diagnostics"] is True
    assert "diag" in df.columns
    assert len(df) == manifest["counts"]["completed"] == 2


class SwallowedCtrlC(Booth):
    """Booth whose Nth evaluate() records an interrupt request the way the SIGINT handler does but
    raises nothing -- a `KeyboardInterrupt` that was lost inside a ctypes callback
    (threadpoolctl's library scan), printed as "Exception ignored" and dropped."""

    # see CtrlCAfter -- call-count-stateful, broken by conv_rmse_true's extra calls
    cheap_truth = False
    stop_after = 2

    def __init__(self) -> None:
        super().__init__()
        self._calls = 0

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        self._calls += 1
        if self._calls == self.stop_after:
            runner_mod.INTERRUPT.set()
        return super().evaluate(parameters)


def test_an_interrupt_whose_exception_was_lost_still_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_mod, "_ask_yes_no", lambda *a, **k: False)
    runner_mod.INTERRUPT.clear()
    run_campaign(SwallowedCtrlC(), trials=30, out_dir=tmp_path, survey_n=0)  # must not run on
    run_dir = next(tmp_path.glob("booth_*"))
    status = json.loads((run_dir / "status.json").read_text())
    assert status["state"] == "interrupted"
    assert status["counts"]["completed"] <= 3                  # it stopped at a trial boundary
    assert not runner_mod.INTERRUPT.is_set()                   # consumed


def test_a_stop_before_the_first_trial_finalizes_instead_of_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_mod, "_ask_yes_no", lambda *a, **k: False)
    runner_mod.INTERRUPT.clear()
    runner_mod.INTERRUPT.set()                                  # requested before anything ran
    run_campaign(Booth(), trials=5, out_dir=tmp_path, survey_n=4, seed=0)
    run_dir = next(tmp_path.glob("booth_*"))
    status = json.loads((run_dir / "status.json").read_text())
    assert status["state"] == "interrupted" and status["counts"]["completed"] == 0
    assert not runner_mod.INTERRUPT.is_set()


def test_the_sigint_handler_records_the_request_and_raises() -> None:
    import signal

    from bopac import cli

    runner_mod.INTERRUPT.clear()
    with pytest.raises(KeyboardInterrupt):
        cli._on_sigint(signal.SIGINT, None)
    assert runner_mod.INTERRUPT.is_set()                        # survives a swallowed exception
    runner_mod.INTERRUPT.clear()
    old = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)            # started by a `&` background shell
        cli._restore_sigint()
        assert signal.getsignal(signal.SIGINT) is cli._on_sigint
    finally:
        signal.signal(signal.SIGINT, old)

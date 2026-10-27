"""Reproducibility: the random-number discipline of a campaign (`bopac.optim.rng`).

Same config + seed must give the same trials, with or without acqf recording; the recorder's
GP fits run on their own thread and must never touch the candidate stream.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest

from bopac.optim import dropout as dmod
from bopac.optim.dropout import AcqfBudget, Constraint, DropoutConfig, DropoutGenerator, Space
from bopac.optim.rng import TORCH_RNG_LOCK, derive_seed
from bopac.optim.viz import VizConfig
from bopac.problems.synthetic import Hartmann6D12


def _state(n: int = 30, n_dims: int = 6, seed: int = 1) -> dmod._State:
    rng = np.random.default_rng(seed)
    U = rng.random((n, n_dims))
    Y = {"f": (U[:, 0] - 0.3) ** 2 + 0.1 * U[:, 1], "g": U[:, 2] + U[:, 0]}
    sp = Space(tuple(f"x{i}" for i in range(n_dims)), np.zeros(n_dims), np.ones(n_dims),
               np.zeros(n_dims, dtype=bool))
    return dmod._State(sp, U, Y, np.arange(n), "f", -1.0, [Constraint("g", geq=False, bound=1.2)])


def _round(gen: DropoutGenerator, n: int = 4) -> list[np.ndarray]:
    """One round as Ax's node runs it: `n` candidates, each seeing the earlier ones pending."""
    pending: list[np.ndarray] = []
    for _ in range(n):
        u, _meta = gen.candidate(np.array(pending) if pending else None)
        pending.append(u)
    return pending


def _budget() -> AcqfBudget:
    return AcqfBudget(num_restarts=2, raw_samples=32, max_acqf_iter=30)


# -- derived seeds -------------------------------------------------------------------------------


def test_derive_seed_is_pinned_and_independent_per_key() -> None:
    """Pinned values: changing the derivation changes every seeded campaign's trials, so it must
    not happen by accident."""
    assert derive_seed(0, "ask", 24) == 3031142302
    assert derive_seed(0, "acqf-snapshot", 24) == 1408979296
    seeds = {derive_seed(s, "ask", n) for s in range(4) for n in (24, 28, 32)}
    assert len(seeds) == 12                                  # no collisions across seeds / rounds
    assert all(0 <= s < 2**32 for s in seeds)                # numpy.random.seed accepts it
    assert derive_seed(-1, "x") == derive_seed(2**64 - 1, "x")   # any int seed works


# -- the dropout node's acqf snapshot -------------------------------------------------------------


def test_snapshot_adapter_does_not_move_the_candidate_stream() -> None:
    """Taking an Acqf-tab snapshot between rounds used to draw its seed from the generator's own
    stream, so a campaign with recording on proposed other points than one without."""
    def run(snapshots: bool):
        gen = DropoutGenerator(DropoutConfig(d=3, select="random"), _budget(), seed=5)
        gen.update(_state())
        out = []
        for _ in range(2):
            if snapshots:
                assert gen.snapshot_adapter() is not None
            out.append(gen.candidate()[0])
        return out, gen.rng.random()

    (a, next_a), (b, next_b) = run(False), run(True)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)
    assert next_a == next_b


def test_snapshot_seed_is_derived_from_the_seed_and_the_data() -> None:
    def snap_seed(seed: int, n: int) -> int:
        gen = DropoutGenerator(DropoutConfig(), _budget(), seed=seed)
        adapter = gen.snapshot_adapter(_state(n=n))
        assert adapter is not None
        return adapter._seed

    assert snap_seed(3, 30) == snap_seed(3, 30) == derive_seed(3, "acqf-snapshot", 30)
    assert snap_seed(3, 30) != snap_seed(3, 31)
    assert snap_seed(3, 30) != snap_seed(4, 30)


# -- the recorder thread vs the campaign thread ----------------------------------------------------


def _recorder_like_hammer(stop: threading.Event, fits: list[int]) -> None:
    """What the acqf recorder does on its own thread: fit whole-space surrogates
    (`DropoutAdapter._fit`, a seeded `fork_rng` section) -- here in a tight loop."""
    st = _state(n=24, seed=9)
    while not stop.is_set():
        dmod.DropoutAdapter(st, lambda d: None, seed=7)._fit()
        fits.append(1)


def test_recorder_fits_on_another_thread_do_not_change_candidates() -> None:
    """torch's generator is process-global: a seeded section on the recorder thread used to
    interleave with the campaign thread's own (`_optimize_on`) and change its raw samples. Under
    `TORCH_RNG_LOCK` the candidates are bit-identical with the recorder busy or idle. (Without
    the lock this fails nearly every time: measured 5 of 5 runs.)"""
    def run() -> list[np.ndarray]:
        gen = DropoutGenerator(DropoutConfig(d="all"), _budget(), seed=11)
        gen.cache_fits = False          # a fit per candidate: more seeded sections to race
        gen.update(_state())
        return _round(gen, 3)

    reference = run()
    raced_fits = 0
    for _attempt in range(3):   # on a loaded host the recorder-like thread can be starved
        stop, fits = threading.Event(), []
        hammer = threading.Thread(target=_recorder_like_hammer, args=(stop, fits), daemon=True)
        hammer.start()
        try:
            raced = run()
        finally:
            stop.set()
            hammer.join(timeout=60)
        for x, y in zip(reference, raced, strict=True):
            np.testing.assert_array_equal(x, y)
        raced_fits += len(fits)
        if raced_fits >= 2:
            break
    assert raced_fits, "the recorder-like thread never ran"


def test_rng_lock_is_reentrant() -> None:
    """The runner holds it around a whole ask; the dropout node takes it again inside."""
    with TORCH_RNG_LOCK, TORCH_RNG_LOCK:
        pass


def test_mbm_conv_pred_does_not_follow_dict_order() -> None:
    """Ax returns its predictions in set order, which follows the process's string hash; the
    journalled `conv_pred` must not, or the same campaign writes a different `trials.jsonl`."""
    from types import SimpleNamespace

    from bopac.optim.convergence import _mbm_predict

    class _Adapter:
        transforms = {"StandardizeY": SimpleNamespace(Ystd={"f": 2.0})}

        def predict(self, obsf):
            n = len(obsf)
            mean = {"z": np.zeros(n), "f": np.ones(n), "a": np.full(n, 2.0)}
            return mean, {m: {m: np.ones(n)} for m in mean}

    cfgs = {"x": SimpleNamespace(lower=0.0, upper=1.0, log_scale=False)}
    out = _mbm_predict(_Adapter(), "f", {"x": 0.5}, np.array([[0.25]]), ["x"], cfgs)
    assert out is not None and list(out[3]) == ["a", "f", "z"]


# -- campaigns: acqf recording at round boundaries, on vs off -------------------------------------


def test_viz_strides_are_whole_rounds() -> None:
    assert VizConfig(enabled=True, record_every=8).strides(4) == (8, 8)
    assert VizConfig(enabled=True, record_every=5).strides(4) == (8, 8)
    assert VizConfig(enabled=True, record_every=5, contour_every=10).strides(4) == (8, 12)
    assert VizConfig(enabled=True, record_every=5).strides(5) == (5, 5)
    assert VizConfig(enabled=True, record_every=5).strides(1) == (5, 5)


_FAST = {"num_restarts": 2, "raw_samples": 32, "max_acqf_iter": 20}

#: one small campaign per arm the paper compares (fast optimiser budgets)
ARMS: dict[str, dict] = {
    "plain": {"acqf": "logei", **_FAST},
    "plain_old": {"acqf": "logei", "kernel": "old_prior", **_FAST},
    "dropout_random": {"acqf": "logei", "strategy": "dropout", **_FAST,
                       "dropout": {"d": 3, "fill": "best", "select": "random"}},
    "dropout_all_valid_pof": {"acqf": "logei", "strategy": "dropout", "floored": "drop", **_FAST,
                              "dropout": {"d": "all", "when_infeasible": "pof",
                                          "validity": "gp"}},
    "turbo": {"acqf": "logei", "strategy": "turbo", **_FAST},
}


class ReproHartmann(Hartmann6D12):
    """`hartmann6_d12` (D = 12) with a tight constraint (4.5 % of the box feasible, so the survey
    has no feasible point and `when_infeasible: pof` is exercised) and a failing corner
    (abandoned trials, so the validity GP is exercised)."""

    name = "repro_hartmann"
    outcome_constraints = ("c <= 0.3",)
    cheap_truth = True   # the conv_* truth columns and the Acqf tab's true slice, too

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        out = super().evaluate(parameters)
        if parameters[self.active_dims[2]] > 0.85:
            return None
        return out


def _campaign(tmp: Path, arm: str, *, seed: int | None = 0, viz_every: int | None = 8,
              threads: int | None = None, survey: int = 12, trials: int = 12) -> Path:
    """`ReproHartmann`, batch size 4, the final runs' `viz: {record_every: 8}` (3 rounds: a
    snapshot after the survey, one after round 2, the final one). Returns the run directory."""
    from bopac.optim.runner import run_campaign
    from bopac.optim.strategy import BoConfig

    problem = ReproHartmann()
    viz = (VizConfig.from_dict({"record_every": viz_every, "n_grid": 5}) if viz_every
           else VizConfig(enabled=False))
    out = tmp / f"{arm}-{seed}-{viz_every}-{threads}"
    run_campaign(problem, trials=trials, out_dir=out, survey_n=survey, seed=seed, threads=threads,
                 bo=BoConfig.from_dict(ARMS[arm]), viz=viz, progress=None, batch_size=4)
    return next(out.iterdir())


def _trials(run_dir: Path) -> list[dict]:
    """`trials.jsonl` without the timing columns."""
    rows = [json.loads(ln) for ln in (run_dir / "trials.jsonl").read_text().splitlines()]
    return [{k: v for k, v in r.items() if not k.endswith("_s")} for r in rows]


def _canon(run_dir: Path) -> str:
    """`_trials` as one canonical string: every parameter, metric and provenance column of every
    trial, compared bit for bit (and NaN equals NaN)."""
    return json.dumps(_trials(run_dir), sort_keys=True)


def _snapshots(run_dir: Path) -> list[int]:
    return sorted(int(p.stem) for p in (run_dir / "acqf" / "slices").glob("*.parquet"))


def test_acqf_recording_does_not_change_dropout_trials(tmp_path: Path) -> None:
    """viz on (snapshots after the survey and every 2nd round, fitted on the recorder's thread)
    and viz off propose the same trials, bit for bit."""
    on = _campaign(tmp_path, "dropout_random", viz_every=8)
    off = _campaign(tmp_path, "dropout_random", viz_every=None)
    assert _canon(on) == _canon(off)
    assert _snapshots(on) and not (off / "acqf").exists()


def test_acqf_snapshots_are_taken_at_round_boundaries(tmp_path: Path, capsys) -> None:
    """batch size 4, record_every 8: after the survey (labelled with the first BO trial), after
    every 2nd round, and at the end -- never mid-round. record_every 5 is rounded up to the
    batch grid (8) with a warning."""
    run = _campaign(tmp_path, "plain", viz_every=5, trials=16)
    assert "not a multiple of batch_size 4" in capsys.readouterr().out
    survey_n = 12
    assert _snapshots(run) == [survey_n, survey_n + 8, survey_n + 16 - 1]


def test_a_short_round_does_not_end_the_recording(tmp_path: Path, monkeypatch) -> None:
    """Ax can return fewer candidates than asked; the rounds then start at 0, 3, 7, 11, 15 BO
    trials, never a multiple of 8 again. The snapshot is taken at the first round boundary at or
    past each multiple instead (here after 11), not dropped for the rest of the campaign."""
    from ax.api.client import Client

    real, calls = Client.get_next_trials, []

    def first_round_short(self, max_trials, **kw):
        calls.append(max_trials)
        return real(self, max_trials=3 if len(calls) == 1 else max_trials, **kw)

    monkeypatch.setattr(Client, "get_next_trials", first_round_short)
    run = _campaign(tmp_path, "plain", trials=16)
    survey_n = 12
    assert _snapshots(run) == [survey_n, survey_n + 11, survey_n + 16 - 1]


# -- seeding: Ax's MBM node, unseeded runs, two processes ------------------------------------------


def _bo_rows(run_dir: Path) -> list[dict]:
    return [r for r in _trials(run_dir) if r["generation_node"] != "survey"]


def test_seeded_mbm_campaign_does_not_depend_on_the_global_rng(tmp_path: Path) -> None:
    """Ax's MBM node draws its raw samples and MC base samples from torch's global generator,
    which a new process seeds from the OS: `seed` used to fix only the survey. Now every ask runs
    from a seed derived from the campaign seed, whatever state the global generators are in."""
    import random

    import torch

    runs = []
    for k, junk in enumerate((123, 456)):
        torch.manual_seed(junk)
        np.random.seed(junk)  # noqa: NPY002 -- the legacy global state is the point here
        random.seed(junk)
        runs.append(_campaign(tmp_path / str(k), "plain", viz_every=None, trials=8))
    assert _bo_rows(runs[0]) and _canon(runs[0]) == _canon(runs[1])
    best = [r / "best.yaml" for r in runs]   # the end-of-run model query is seeded too
    assert best[0].is_file() == best[1].is_file()
    if best[0].is_file():
        assert best[0].read_text() == best[1].read_text()


def test_unseeded_campaigns_stay_random(tmp_path: Path) -> None:
    a = _campaign(tmp_path / "a", "plain", seed=None, viz_every=None, trials=4)
    b = _campaign(tmp_path / "b", "plain", seed=None, viz_every=None, trials=4)
    pa, pb = (
        [[r[k] for k in sorted(r) if k.startswith("x")] for r in _bo_rows(run)] for run in (a, b)
    )
    assert pa and pa != pb


_CHILD = """
import json, sys
from pathlib import Path
sys.path.insert(0, {tests!r})
import test_repro as T
out = {{arm: T._canon(T._campaign(Path(sys.argv[1]), arm, viz_every=8, threads=2))
       for arm in T.ARMS}}
Path(sys.argv[2]).write_text(json.dumps(out))
"""


@pytest.mark.slow
def test_same_seed_in_another_process_with_recording_gives_the_same_trials(tmp_path: Path) -> None:
    """Every arm the paper compares, batch size 4: a fresh process recording the acqf surface as
    the final runs do (`record_every: 8`) proposes exactly the trials this process proposes with
    recording off. So the seed reproduces a campaign across processes, and recording changes
    nothing. (Same thread count on both sides: BLAS sums depend on it. The `conv_pred` column
    used to differ here: its metric order followed the process's string hash.)"""
    import os
    import subprocess
    import sys

    import bopac

    script = tmp_path / "child.py"
    script.write_text(_CHILD.format(tests=str(Path(__file__).parent)))
    src = str(Path(bopac.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [src, *filter(None, [os.environ.get("PYTHONPATH")])])}
    # another string-hash seed than this process: no output may depend on set / dict order
    env["PYTHONHASHSEED"] = "1" if os.environ.get("PYTHONHASHSEED") != "1" else "2"
    child = subprocess.Popen(
        [sys.executable, str(script), str(tmp_path / "child"), str(tmp_path / "child.json")],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    here = {arm: _canon(_campaign(tmp_path / "here", arm, viz_every=None, threads=2))
            for arm in ARMS}
    _out, err = child.communicate(timeout=1200)
    assert child.returncode == 0, err[-3000:]
    there = json.loads((tmp_path / "child.json").read_text())
    for arm in ARMS:
        assert there[arm] == here[arm], f"{arm}: the two processes proposed different trials"


# -- provenance: manifest.json / status.json -------------------------------------------------------

OLD_RUNS = Path(__file__).parent / "data" / "old_run"   # a pre-provenance synthetic run, trimmed


def test_manifest_records_what_ran(tmp_path: Path) -> None:
    from bopac.analysis import load_run

    run = _campaign(tmp_path, "dropout_random", viz_every=5, trials=4)
    manifest = json.loads((run / "manifest.json").read_text())
    status = json.loads((run / "status.json").read_text())
    assert manifest["batch_size"] == status["batch_size"] == 4
    prov = manifest["provenance"]
    assert {"code", "versions", "host", "threads", "bo", "viz", "survey", "prescreen",
            "rng"} <= set(prov)
    commit = prov["code"]["commit"]
    assert commit is None or (len(commit) == 40 and isinstance(prov["code"]["dirty"], bool))
    assert {"python", "torch", "numpy", "ax-platform", "botorch", "gpytorch"} <= set(
        prov["versions"])
    assert prov["host"]["name"] and prov["threads"]["torch"] >= 1
    bo = prov["bo"]
    assert bo["strategy"] == "dropout" and bo["acqf"] == "logei" and bo["raw_samples"] == 32
    assert bo["dropout"]["d"] == 3 and bo["dropout"]["d_resolved"] == 3
    assert bo["dropout"]["fill"] == "best" and bo["dropout"]["validity"] == "none"
    assert bo["floored"] == "keep" and bo["kernel"] is None
    assert prov["viz"]["record_every"] == 5 and prov["viz"]["record_every_effective"] == 8
    assert prov["survey"]["n"] == 12 and prov["prescreen"] is False
    assert prov["rng"] == {"seed": 0, "ask_seeds": [[12, derive_seed(0, "ask", 12)]]}
    # status.json has the same block from the start (without the per-round seeds)
    assert status["provenance"]["bo"] == bo and status["provenance"]["rng"] == {"seed": 0}
    assert load_run(run).manifest["provenance"]["rng"]["seed"] == 0


def test_resolved_defaults_that_need_the_dimension() -> None:
    from bopac.optim.provenance import resolved_bo
    from bopac.optim.strategy import BoConfig

    auto_d = resolved_bo(BoConfig.from_dict({"acqf": "logei", "strategy": "dropout"}), 30)
    assert auto_d is not None and auto_d["dropout"]["d"] is None
    assert auto_d["dropout"]["d_resolved"] == 10 and auto_d["dropout"]["when_infeasible"] == "ei"
    turbo = resolved_bo(BoConfig.from_dict({"acqf": "logei", "strategy": "turbo"}), 12)
    assert turbo is not None and turbo["turbo"]["fail_tol_resolved"] == 12
    assert resolved_bo(None, 12) is None


def test_code_version_outside_a_checkout_is_null(tmp_path: Path) -> None:
    from bopac.optim.provenance import code_version

    assert code_version(tmp_path) == {"commit": None, "dirty": None}


def test_config_digest_ignores_key_order_and_sees_values() -> None:
    from bopac.optim.provenance import config_digest

    a = config_digest({"trials": 10, "bo": {"acqf": "logei", "strategy": "dropout"}})
    b = config_digest({"bo": {"strategy": "dropout", "acqf": "logei"}, "trials": 10})
    assert a == b and a != config_digest({"trials": 11, "bo": {"acqf": "logei"}})


def test_cli_passes_the_config_path_and_hash(tmp_path: Path, monkeypatch) -> None:
    from bopac import cli
    from bopac.config import load_config
    from bopac.optim.provenance import config_digest

    (tmp_path / "base.yaml").write_text("trials: 3\ncache: false\nbatch_size: 4\n")
    cfg = tmp_path / "booth.yaml"
    cfg.write_text("extends: base\nproblem: booth\n")
    seen: dict = {}
    monkeypatch.setattr(cli, "run_campaign", lambda problem, **kw: seen.update(kw))
    monkeypatch.setattr("sys.argv", ["bopac-run", "--config", str(cfg), "--seed", "3"])
    assert cli.main() == 0
    config = seen["provenance"]["config"]
    assert config["path"] == str(cfg.resolve())
    assert config["sha256"] == config_digest(load_config(cfg))   # the merged `extends:` content
    assert config["argv"] == ["--config", str(cfg), "--seed", "3"]
    assert seen["seed"] == 3 and seen["batch_size"] == 4


def test_runs_without_provenance_still_load(tmp_path: Path) -> None:
    """Old manifests have no `provenance` / `batch_size`: the analysis, the run index and the
    board's data layer read them as before (copied, never written in `tests/data`)."""
    import shutil

    from bopac.analysis import load_run, run_index
    from bopac.board import data as board_data

    root = tmp_path / "results"
    shutil.copytree(OLD_RUNS, root)
    name = "ackley4_d25_f_20261009-081302"
    run = load_run(root / name)
    assert "provenance" not in run.manifest and run.obj_metric == "f"
    assert len(run.trials) == 20 and run.manifest["seed"] == 4
    assert list(run_index(root)["name"]) == [name]
    assert board_data.get_run(name, root).obj_metric == "f"
    assert len(board_data.get_index(root)) == 1

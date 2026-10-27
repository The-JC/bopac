import math
from pathlib import Path

import pytest
from virtuoso_bridge.models import ExecutionStatus, SimulationResult

from bopac import spectre, tech
from bopac.optim.runner import run_campaign
from bopac.problems.ota5t import Ota5T


class OfflineOta5T(Ota5T):
    """Ota5T with a synthetic evaluate() instead of a real simulation.

    Proves the Problem plumbs correctly through run_campaign/Ax, including
    the outcome_constraints path, without needing Spectre or a live
    Virtuoso session. Objective/constraints are pinned here (not inherited)
    so the test stays stable as Ota5T's real spec evolves -- and tuned so
    the always-generated center point is feasible.
    """

    objective = "gain"
    outcome_constraints = ("power <= 1e-3", "gbw >= 1e6")

    def setup(self) -> None:
        pass

    def teardown(self) -> None:
        pass

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        gain = parameters["w_dp"] / parameters["l_dp"]
        power = parameters["w_tail"] * 1e-6  # <= 2e-4, always feasible
        gbw = parameters["w_dp"] * 1e7 / parameters["l_mirror"]
        return {"gain": gain, "power": power, "gbw": gbw}

    def evaluate_batch(self, parameters_list):
        # stay synthetic -- SpectreProblem.evaluate_batch would shell out to
        # a real Spectre run for the --survey step
        return [self.evaluate(p) for p in parameters_list]


def test_pz_abandon_on_bad_read_defaults_off() -> None:
    """`ota5t` has no pz aux deck at all (`pz_aux_prefix` stays `None`) -- the
    abandon-on-bad-pz-read toggle `miller.py` opts into must
    default to `False` so nothing about ota5t's behavior changes."""
    assert Ota5T.pz_aux_prefix is None
    assert Ota5T.pz_abandon_on_bad_read is False


def test_run_campaign_ota5t(tmp_path: Path) -> None:
    run_campaign(OfflineOta5T(), trials=3, out_dir=tmp_path, dashboard=True)

    runs = list(tmp_path.glob("ota5t_*"))
    assert len(runs) == 1
    run_dir = runs[0]

    assert (run_dir / "best.yaml").exists()
    assert (run_dir / "trials.parquet").exists()
    assert (run_dir / "dashboard.html").exists()
    assert (run_dir / "status.json").exists()


def test_best_yaml_exports_finger_split_sizing_and_measured_metrics(tmp_path: Path) -> None:
    import yaml

    run_campaign(OfflineOta5T(), trials=4, survey_n=2, seed=0, out_dir=tmp_path)
    best = yaml.safe_load((next(tmp_path.glob("ota5t_*")) / "best.yaml").read_text())

    # the BO search vars, and the same point split into fingers as rendered
    assert "w_dp" in best["parameters"]
    nl = best["netlist_parameters"]
    assert {"n_dp", "n_mirror", "n_tail"} <= nl.keys()
    assert nl["w_dp"] * nl["n_dp"] == pytest.approx(best["parameters"]["w_dp"])  # width preserved
    assert "stb_stop" not in nl  # _size_params, not _netlist_params

    # raw simulated values for the incumbent trial, next to the GP prediction
    assert best["measured"].keys() >= {"gain", "gbw", "power"}
    assert isinstance(best["metrics"]["gain"], list)          # (mean, sem)
    assert not isinstance(best["measured"]["gain"], list)


def _stb_loop(a0: float, poles: list[float]) -> dict:
    """`stb.stb`-derived data (merged as `stb_<trace>`): T(f) = a0/prod(1+jf/p)."""
    freq = [10.0 ** (k / 20) for k in range(200)]
    tf = []
    for f in freq:
        v = complex(a0)
        for p in poles:
            v /= complex(1.0, f / p)
        tf.append(v)
    return {"stb_freq": freq, "stb_loopGain": tf}


def _stb_ok(a0_lin: float) -> dict:
    """A healthy single-pole loop of DC gain `a0_lin` + a tail op point --
    enough for `_extract_metrics` to succeed."""
    return {**_stb_loop(a0_lin, [1e5]), "dcOpInfo_I0.N0:id": -1e-4}


def test_extract_metrics_from_fabricated_psf_data() -> None:
    """`stb` loop gain (merged as stb_loopGain) + dcOpInfo_<inst>:<param> for
    the op point. Single-pole loop A0=100 (40 dB), pole 1e5 -> UGF ~ 1e7,
    PM ~ 90 deg."""
    problem = Ota5T()
    data = _stb_loop(100.0, [1e5])
    data["dcOpInfo_I0.N0:id"] = -2e-4  # tail drain current (negative by convention)
    # op point: tail (N0) in triode, the other four in saturation
    for inst in ("I0.N0", "I0.N1", "I0.N2", "I0.P0", "I0.P1"):
        s = -1 if inst.startswith("I0.P") else 1
        data[f"dcOpInfo_{inst}:region"] = 1 if inst == "I0.N0" else 2
        data[f"dcOpInfo_{inst}:vds"] = s * (0.02 if inst == "I0.N0" else 0.30)
        data[f"dcOpInfo_{inst}:vdssat"] = s * 0.09
        data.setdefault(f"dcOpInfo_{inst}:id", s * 1e-5)

    metrics = problem._extract_metrics(data)

    assert metrics is not None
    assert metrics["gain"] == pytest.approx(40.0, abs=0.1)  # 20*log10(100)
    assert metrics["power"] == pytest.approx(2e-4 * 0.8)
    assert metrics["gbw"] == pytest.approx(1e7, rel=0.03)   # loop UGF
    assert metrics["pm"] == pytest.approx(90.0, abs=2.0)
    assert metrics["n_saturated"] == 4.0
    assert metrics["min_sat_margin"] == pytest.approx(0.02 - 0.09)  # the tail, in triode
    # per-device diagnostics: dots in the instance path -> underscores
    assert metrics["region_I0_N0"] == 1.0  # tail: triode
    assert metrics["region_I0_P1"] == 2.0  # mirror out: saturation
    assert metrics["satmargin_I0_N0"] == pytest.approx(0.02 - 0.09)


def test_netlist_params_splits_total_width_into_fingers() -> None:
    p = Ota5T()._netlist_params(
        {"w_dp": 3.2, "l_dp": 0.1, "w_mirror": 0.4, "l_mirror": 0.2,
         "w_tail": 8.0, "l_tail": 0.3, "vbias": 0.4}
    )
    # n = round(W_total / 1.0 um), floored at 1; w_* becomes per-finger
    assert p["n_dp"] == 3 and p["w_dp"] == pytest.approx(3.2 / 3)
    assert p["n_mirror"] == 1 and p["w_mirror"] == pytest.approx(0.4)  # round(0.4)->0->1
    assert p["n_tail"] == 8 and p["w_tail"] == pytest.approx(1.0)
    # device width is preserved: per-finger * count == total
    assert p["w_dp"] * p["n_dp"] == pytest.approx(3.2)
    # lengths / vbias untouched
    assert p["l_tail"] == 0.3 and p["vbias"] == 0.4


def test_evaluate_passes_derived_fingers_to_netlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict = {}

    def fake_simulate_netlist(path, params, *, env=None, work_dir=None, **kw):
        seen["params"] = params
        return _ok_result(50.0)

    monkeypatch.setattr(spectre, "simulate_netlist", fake_simulate_netlist)
    Ota5T().evaluate(
        {"w_dp": 5.0, "l_dp": 0.1, "w_mirror": 2.0, "l_mirror": 0.2,
         "w_tail": 3.0, "l_tail": 0.3, "vbias": 0.4}
    )
    p = seen["params"]
    assert (p["n_dp"], p["n_mirror"], p["n_tail"]) == (5, 2, 3)
    assert p["w_dp"] * p["n_dp"] == pytest.approx(5.0)  # total width preserved


def test_extract_metrics_returns_none_on_missing_data() -> None:
    problem = Ota5T()
    assert problem._extract_metrics({}) is None
    assert problem._extract_metrics({"ac_freq": [1.0], "ac_OUT": [1.0]}) is None  # no stb


def test_metric_extraction_raising_abandons_one_point_not_the_campaign(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A bug in the measure chain on one Sobol point must abandon that point,
    not blow up `evaluate_batch` and take the whole survey with it."""

    class Boom(Ota5T):
        def _extract_metrics(
            self, data: dict, parameters: dict[str, float] | None = None
        ) -> dict[str, float] | None:
            raise ValueError("math domain error")

    result = SimulationResult(status=ExecutionStatus.SUCCESS, data={"stb_freq": [1.0]})
    assert Boom()._metrics_from_result(result, None) is None
    assert "extraction raised" in capsys.readouterr().out


def test_evaluate_widens_the_stb_sweep_then_re_simulates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First sim: |T| still > 1 at the sweep top -> widen. Second sim: a
    clean loop with a real UGF -> full metrics."""
    stops: list[float] = []

    def fake_sim(path, params, *, env=None, work_dir=None, **kw):
        stops.append(params["stb_stop"])
        if params["stb_stop"] < 1e12:                      # truncated first pass
            return SimulationResult(status=ExecutionStatus.SUCCESS, data={
                "stb_freq": [1.0, params["stb_stop"]],
                "stb_loopGain": [50 + 0j, 5 + 0j],
                "dcOpInfo_I0.N0:id": -1e-4,
            })
        return SimulationResult(status=ExecutionStatus.SUCCESS, data=_stb_ok(100.0))

    monkeypatch.setattr(spectre, "simulate_netlist", fake_sim)
    m = Ota5T().evaluate({"w_dp": 1.0, "l_dp": 0.1})

    assert stops == [pytest.approx(100e9), pytest.approx(1e13)]   # one widen
    assert m is not None and "gbw" in m


def test_evaluate_gives_up_widening_at_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """|T| stays > 1 even after widening to the cap -> stop, complete with the
    real DC gain + floored gbw/pm, don't loop forever."""
    stops: list[float] = []

    def fake_sim(path, params, *, env=None, work_dir=None, **kw):
        stops.append(params["stb_stop"])
        return SimulationResult(status=ExecutionStatus.SUCCESS, data={
            "stb_freq": [1.0, params["stb_stop"]],
            "stb_loopGain": [50 + 0j, 5 + 0j],
            "dcOpInfo_I0.N0:id": -1e-4,
        })

    monkeypatch.setattr(spectre, "simulate_netlist", fake_sim)
    m = Ota5T().evaluate({"w_dp": 1.0, "l_dp": 0.1})

    assert len(stops) == 2 and stops[-1] >= 5e12          # widened once, then capped
    assert m is not None
    assert m["gbw"] == 1.0 and m["pm"] == 0.0             # floored
    assert m["gain"] == pytest.approx(20 * math.log10(50), abs=0.1)


def test_dead_loop_completes_infeasible_with_floored_gbw(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """|T| DC < 1 -> no UGF and no point widening. Don't abandon: complete with
    the real DC loop gain + power, and gbw/pm floored to worst-case so Ax sees
    a block design (all four metrics) yet the `gain` constraint kills it."""
    problem = Ota5T()
    data = {
        "stb_freq": [1.0, 1e3, 1e9],
        "stb_loopGain": [0.5 + 0j, 0.4 + 0j, 0.01 + 0j],
        "dcOpInfo_I0.N0:id": -1e-4,
    }
    m = problem._extract_metrics(data)
    assert m is not None
    assert set(m) >= {"gain", "gbw", "pm", "power"}       # block design
    assert m["gbw"] == 1.0 and m["pm"] == 0.0
    assert m["gain"] == pytest.approx(20 * math.log10(0.5), abs=0.1)   # -6.02 dB
    assert m["power"] == pytest.approx(1e-4 * 0.8)
    assert "never reaches unity" in capsys.readouterr().out


def test_truncated_loop_asks_to_widen_the_sweep() -> None:
    """|T| DC >= 1 but no unity crossing below the sweep top (still under the
    cap) -> a re-simulate request, not metrics."""
    problem = Ota5T()
    data = {
        "stb_freq": [1.0, 1e6, 1e9],
        "stb_loopGain": [50 + 0j, 20 + 0j, 3 + 0j],   # |T| still 3 at 1 GHz
        "dcOpInfo_I0.N0:id": -1e-4,
    }
    assert problem._extract_metrics(data) == {"_widen": True}


def test_evaluate_passes_model_path_to_spectre(monkeypatch: pytest.MonkeyPatch) -> None:
    """The netlist includes its model library as $SPECTRE_MODEL_PATH-relative;
    evaluate() must forward the configured path as the Spectre env so the
    include resolves."""
    seen: dict = {}

    def fake_simulate_netlist(path, params, *, env=None, **kw):
        seen["env"] = env
        return SimulationResult(
            status=ExecutionStatus.SUCCESS,
            data=_stb_ok(10.0),
        )

    monkeypatch.setattr(spectre, "simulate_netlist", fake_simulate_netlist)

    # no tech.yaml and no explicit path: only the placeholders, no model path
    Ota5T().evaluate({"w_dp": 1.0, "l_dp": 0.1})
    assert seen["env"] == tech.NETLIST_PLACEHOLDERS

    seen.clear()
    Ota5T(spectre_model_path="/opt/pdk/models").evaluate({"w_dp": 1.0})
    assert seen["env"] == {**tech.NETLIST_PLACEHOLDERS, "SPECTRE_MODEL_PATH": "/opt/pdk/models"}

    seen.clear()
    Ota5T(spectre_model_path=None).evaluate({"w_dp": 1.0})  # explicit None: no model path
    assert seen["env"] == tech.NETLIST_PLACEHOLDERS


def test_spectre_debug_prints_log(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_simulate_netlist(path, params, *, env=None, work_dir=None, **kw):
        return SimulationResult(
            status=ExecutionStatus.SUCCESS,
            data=_stb_ok(10.0),
            metadata={"spectre_log": "spectre completes with 0 errors"},
        )

    monkeypatch.setattr(spectre, "simulate_netlist", fake_simulate_netlist)

    Ota5T(spectre_debug=True).evaluate({"w_dp": 1.0})
    assert "spectre completes with 0 errors" in capsys.readouterr().out

    # not in debug mode, a successful trial stays quiet
    Ota5T().evaluate({"w_dp": 1.0})
    assert "Spectre log" not in capsys.readouterr().out


def test_failed_trial_dumps_log_even_without_debug(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_simulate_netlist(path, params, *, env=None, work_dir=None, **kw):
        return SimulationResult(
            status=ExecutionStatus.FAILURE,
            errors=["convergence failure"],
            metadata={"spectre_log": "ERROR: no DC solution found"},
        )

    monkeypatch.setattr(spectre, "simulate_netlist", fake_simulate_netlist)

    assert Ota5T().evaluate({"w_dp": 1.0}) is None
    assert "ERROR: no DC solution found" in capsys.readouterr().out


def test_spectre_work_dir_is_per_trial(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list = []

    def fake_simulate_netlist(path, params, *, env=None, work_dir=None, **kw):
        seen.append(work_dir)
        return SimulationResult(
            status=ExecutionStatus.SUCCESS,
            data=_stb_ok(10.0),
        )

    monkeypatch.setattr(spectre, "simulate_netlist", fake_simulate_netlist)

    problem = Ota5T(spectre_work_dir=tmp_path)
    problem.evaluate({"w_dp": 1.0})
    problem.evaluate({"w_dp": 2.0})
    assert seen == [tmp_path / "trial_0000", tmp_path / "trial_0001"]


def _ok_result(gain_lin: float) -> SimulationResult:
    return SimulationResult(status=ExecutionStatus.SUCCESS, data=_stb_ok(gain_lin))


def test_evaluate_batch_runs_in_parallel_and_keeps_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict = {}

    def fake_simulate_netlists(path, overrides_list, *, env=None, max_workers=4, **kw):
        seen["n"] = len(overrides_list)
        seen["workers"] = max_workers
        seen["env"] = env
        return [_ok_result(10.0 * (i + 1)) for i in range(len(overrides_list))]

    monkeypatch.setattr(spectre, "simulate_netlists", fake_simulate_netlists)

    problem = Ota5T(spectre_workers=6)
    points = [{"w_dp": float(i)} for i in range(4)]
    out = problem.evaluate_batch(points)

    assert seen == {"n": 4, "workers": 6, "env": tech.NETLIST_PLACEHOLDERS}
    assert all(m is not None for m in out)
    assert [round(m["gain"], 2) for m in out if m] == [20.0, 26.02, 29.54, 32.04]


def test_evaluate_batch_falls_back_to_sequential_for_single_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"batch": 0, "single": 0}
    monkeypatch.setattr(
        spectre, "simulate_netlists",
        lambda *a, **k: calls.__setitem__("batch", calls["batch"] + 1) or [],
    )

    def fake_single(path, params, *, env=None, work_dir=None, **kw):
        calls["single"] += 1
        return _ok_result(10.0)

    monkeypatch.setattr(spectre, "simulate_netlist", fake_single)

    Ota5T().evaluate_batch([{"w_dp": 1.0}])
    assert calls == {"batch": 0, "single": 1}


def test_run_campaign_survey_seeds_trials(tmp_path: Path) -> None:
    """--survey N attaches N simulated Sobol points before the BO loop, so
    the parquet holds survey + loop trials."""
    run_campaign(OfflineOta5T(), trials=2, out_dir=tmp_path, survey_n=5, seed=0)

    run_dir = next(tmp_path.glob("ota5t_*"))
    import pandas as pd

    df = pd.read_parquet(run_dir / "trials.parquet")
    assert len(df) == 5 + 2

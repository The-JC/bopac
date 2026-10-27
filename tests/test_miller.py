"""Offline tests for the Miller two-stage OTA problem.

Shares `bopac.sizing` + `bopac.problems._ota_common` with `Ota5T`, so this
only checks the Miller-specific wiring: the parameter set (cc/rz BO-scaled),
the finger split over five widths, the seven-device / two-supply metric
extraction, and the netlist.
"""

import math
from pathlib import Path

import pytest
from virtuoso_bridge.models import ExecutionStatus, SimulationResult

from bopac import spectre, tech
from bopac.problems import PROBLEMS
from bopac.problems.miller import Miller

_NETLIST = (
    Path(__file__).parent.parent
    / "src" / "bopac" / "problems" / "netlists" / "miller_cl_tb.scs"
)
_PZ_NETLIST = (
    Path(__file__).parent.parent
    / "src" / "bopac" / "problems" / "netlists" / "miller_pz_tb.scs"
)
# The `subckt miller` body itself -- shared by both decks above (an `include` in the
# file, inlined into the rendered text).
_OTA_NETLIST = (
    Path(__file__).parent.parent
    / "src" / "bopac" / "problems" / "netlists" / "miller_ota.scs"
)
_OTA_SUBCKT_TEXT = _OTA_NETLIST.read_text()
_ENV = {**tech.NETLIST_PLACEHOLDERS, "SPECTRE_MODEL_PATH": "/pdk"}


def test_registered() -> None:
    assert PROBLEMS["miller"] is Miller


def test_parameter_set() -> None:
    names = [p.name for p in Miller.parameters]
    assert names == [
        "w_in", "l_in", "w_mir", "l_mir", "w_tail", "l_tail",
        "w_s2", "l_s2", "w_l2", "cc", "rz", "ibias",
    ]
    # N4 is the third leg of the N3/N0 mirror -> shares l_tail, no own length
    assert "l_l2" not in names
    # vcm is fixed (Miller.vcm_fixed), not a BO parameter
    assert "vcm" not in names
    assert Miller.vcm_fixed == 0.4
    assert Miller.objective == "-1 * settleTime"
    assert "pm >= 55" not in Miller.outcome_constraints  # settleTime already penalizes ringing
    assert "gbw >= 10e6" in Miller.outcome_constraints  # gbw: constraint, not the objective
    # cc / rz are BO-scaled (pF / kOhm) -> O(0.01..20), not raw 1e-14
    cc = next(p for p in Miller.parameters if p.name == "cc")
    assert cc.bounds[0] >= 1e-3 and cc.bounds[1] <= 1e3


def test_netlist_params_split_five_widths_into_fingers() -> None:
    p = Miller()._netlist_params({
        "w_in": 3.2, "w_mir": 0.4, "w_tail": 8.0, "w_s2": 12.0, "w_l2": 5.0,
        "l_in": 0.1, "cc": 0.15, "rz": 0.4, "ibias": 10.0, "vcm": 0.4,
    })
    assert (p["n_in"], p["n_mir"], p["n_tail"], p["n_s2"], p["n_l2"]) == (3, 1, 8, 12, 5)
    assert p["w_in"] * p["n_in"] == pytest.approx(3.2)   # total width preserved
    assert p["cc"] == 0.15 and p["rz"] == 0.4 and p["l_in"] == 0.1  # untouched (netlist scales)


def test_mos_tb_renders_without_leftover_tokens() -> None:
    m = Miller()
    params = m._netlist_params({p.name: p.bounds[0] * 2 for p in m.parameters})
    text = spectre.render_netlist(_NETLIST, params, env=_ENV)
    assert "$" not in text
    param_line = next(ln for ln in text.splitlines() if ln.startswith("parameters "))
    assert "\\" not in param_line and "," not in param_line  # one line, no x,y pairs
    assert "/pdk/models.scs" in text
    assert "stb stb start=1" in text and "probe=IPRB0" in text
    assert "IPRB0 (net5 OUT) iprobe" in text          # unity feedback OUT -> INn
    # the subckt body (device geometry, N4's shared length, ...) lives in its own
    # shared file -- inlined into the rendered text, placeholders expanded
    assert "subckt miller INn INp OUT VDD VSS ibias" in text
    assert [ln for ln in text.splitlines() if ln.startswith("include")] == [
        'include "/pdk/models.scs" section=tt'
    ]
    assert "N1 (net18 INn net19 VSS) nfet w=" in text and "P2 (OUT o1 VDD VSS) pfet w=" in text
    assert "nf=n_in" in _OTA_SUBCKT_TEXT   # finger count follows the BO width split
    # N4 (2nd-stg sink) shares the mirror length l_tail (no independent l_l2)
    n4 = next(ln for ln in _OTA_SUBCKT_TEXT.splitlines() if ln.strip().startswith("N4 "))
    assert "l=l_tail*1e-6" in n4 and "l_l2" not in _OTA_SUBCKT_TEXT
    # the closed-loop tran step (fMax) -- V2 alone drives net2 (dc + AC mag
    # + pulse in one source); the old separate sine source is gone entirely,
    # since two independent sources at net2 is a rigid-branch-loop error
    assert "tran tran stop=tran_stop" in text
    assert "V2 (net2 VSS) vsource dc=vcm mag=1 type=pulse" in text
    assert not any(ln.strip().startswith("V4 ") for ln in text.splitlines())


def test_netlist_params_sizes_the_tran_step_from_cc_and_ibias() -> None:
    """`sr_vstep`/`sr_td`/`sr_width`/`tran_stop`/`sr_maxstep` come from
    `tran_pulse_timing`, keyed off this trial's own `cc`/`ibias` -- not the
    netlist's static placeholder defaults."""
    p = Miller()._netlist_params({
        "w_in": 3.2, "w_mir": 0.4, "w_tail": 8.0, "w_s2": 12.0, "w_l2": 5.0,
        "l_in": 0.1, "cc": 1.0, "rz": 0.4, "ibias": 10.0, "vcm": 0.4,
    })
    tau = (1.0e-12 * 0.15) / 10.0e-6
    assert p["sr_vstep"] == 0.15
    assert p["sr_td"] == pytest.approx(0.2 * tau)
    assert p["sr_width"] == pytest.approx(Miller.sr_margin * tau)
    assert p["tran_stop"] == pytest.approx(p["sr_td"] + 2.0 * p["sr_width"])


def test_pz_tb_renders_without_leftover_tokens() -> None:
    """`aux_netlist_path` -- same rendering path as the main deck (`_size_params`
    -> `_netlist_params`, no separate `_aux_netlist_params` override), so this
    exercises the exact call `evaluate()` makes for the aux run."""
    m = Miller()
    params = m._aux_netlist_params({p.name: p.bounds[0] * 2 for p in m.parameters})
    text = spectre.render_netlist(_PZ_NETLIST, params, env=_ENV)
    assert "$" not in text
    assert "/pdk/models.scs" in text
    # open loop: INn tied straight to Vcm, no feedback, no iprobe instance
    # (the word "iprobe" still appears in the file's own doc comment, hence
    # checking for the instantiation pattern specifically, not a substring)
    assert ") iprobe" not in text and "probe=IPRB0" not in text
    assert "I0 (Vcm net2 vout_ol VDD VSS net4) miller" in text
    assert 'pz1 pz iprobe=V4 oprobe=Vop portv=1' in text
    # same 1pF output load the closed-loop deck's output sees
    assert "C0 (vout_ol VSS) capacitor c=1p" in text
    # the subckt body comes from the same shared file the main deck uses -- the
    # same device instances by construction (matters for exactly the pole/zero
    # this analysis measures)
    assert "subckt miller INn INp OUT VDD VSS ibias" in text
    # CMRR probe: I1 drives both inputs from the same net2 stimulus V4
    # already provides, on its own bias/output so it can't perturb I0/pz
    assert "I1 (net2 net2 vout_cm VDD VSS net4_cm) miller" in text
    assert "C0_cm (vout_cm VSS) capacitor c=1p" in text
    assert "ac ac start=1 stop=10k" in text
    # PSRR probe: I2 holds both inputs quiet at Vcm, ripples its own supply
    # instead (V1_psrr) -- own bias/output, same isolation reasoning as I1
    assert "I2 (Vcm Vcm vout_psrr VDD_psrr VSS net4_psrr) miller" in text
    assert "V1_psrr (VDD_psrr 0) vsource dc=800.0m mag=1 type=sine" in text
    assert "C0_psrr (vout_psrr VSS) capacitor c=1p" in text
    # noise, at the same open-loop output node
    assert "noise1 (vout_ol 0) noise start=1 stop=10k" in text


def _stb_loop(a0: float, poles: list[float]) -> dict:
    freq = [10.0 ** (k / 20) for k in range(200)]
    tf = []
    for f in freq:
        v = complex(a0)
        for p in poles:
            v /= complex(1.0, f / p)
        tf.append(v)
    return {"stb_freq": freq, "stb_loopGain": tf}


def test_extract_metrics_sums_both_supply_currents_for_power() -> None:
    """N0 (tail) and N4 (2nd-stage sink) both draw from VDD -> power is the
    sum. Two-pole loop A0=300 (~49.5 dB), poles 2e5 / 4e7."""
    data = _stb_loop(300.0, [2e5, 4e7])
    for inst in ("I0.N1", "I0.N2", "I0.P0", "I0.P1", "I0.N0", "I0.P2", "I0.N4"):
        s = -1 if inst.startswith("I0.P") else 1
        data[f"dcOpInfo_{inst}:region"] = 2
        data[f"dcOpInfo_{inst}:vds"] = s * 0.30
        data[f"dcOpInfo_{inst}:vdssat"] = s * 0.10
        data[f"dcOpInfo_{inst}:id"] = s * 1e-5
    data["dcOpInfo_I0.N0:id"] = 8e-6     # tail current
    data["dcOpInfo_I0.N4:id"] = 5e-6     # 2nd-stage current
    # a valid pz read -- Miller.pz_abandon_on_bad_read = True abandons the
    # whole trial (metrics is None) without one, and this test is about the
    # power/gain/pm extraction, not pz, so give it one to get past that.
    data["aux_pz1_Pole_1:pole"] = "(-2e5 0)"
    data["aux_pz1_Pole_2:pole"] = "(-7.5e8 0)"
    data["aux_pz1_Zero_1:zero"] = "(-1.5e8 0)"

    metrics = Miller()._extract_metrics(data)
    assert metrics is not None
    assert metrics["gain"] == pytest.approx(49.54, abs=0.2)  # 20*log10(300)
    assert metrics["power"] == pytest.approx((8e-6 + 5e-6) * 0.8)  # both supply devices
    assert metrics["n_saturated"] == 7.0
    assert 0 < metrics["pm"] < 90


def test_extract_metrics_none_without_a_supply_op_point(
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = _stb_loop(100.0, [1e5])
    data["dcOpInfo_I0.N0:id"] = 8e-6           # N4 missing
    assert Miller()._extract_metrics(data) is None
    assert "supply device" in capsys.readouterr().out


def _stb_op_point(data: dict) -> dict:
    """Add a valid dcOpInfo op point for all 7 devices on top of `_stb_loop`'s
    stb trace, so `_extract_metrics` gets far enough to reach the pz step."""
    for inst in ("I0.N1", "I0.N2", "I0.P0", "I0.P1", "I0.N0", "I0.P2", "I0.N4"):
        s = -1 if inst.startswith("I0.P") else 1
        data[f"dcOpInfo_{inst}:region"] = 2
        data[f"dcOpInfo_{inst}:vds"] = s * 0.30
        data[f"dcOpInfo_{inst}:vdssat"] = s * 0.10
        data[f"dcOpInfo_{inst}:id"] = s * 1e-5
    data["dcOpInfo_I0.N0:id"] = 8e-6
    data["dcOpInfo_I0.N4:id"] = 5e-6
    return data


def test_extract_metrics_abandons_the_whole_trial_on_a_bad_pz_read() -> None:
    """`Miller.pz_abandon_on_bad_read = True` -- a pz read that can't find >=
    2 poles / any zero abandons the trial outright (metrics is None), not a
    floored `pz_gap_pct` on an otherwise-complete trial. Only 1 pole here."""
    data = _stb_op_point(_stb_loop(300.0, [2e5, 4e7]))
    data["aux_pz1_Pole_1:pole"] = "(-2e5 0)"
    assert Miller()._extract_metrics(data) is None


def test_extract_metrics_keeps_a_good_pz_read() -> None:
    """A pz read that *does* find >= 2 poles and a zero still completes the
    trial with `pz_gap_pct` folded in, same as before the abandon toggle."""
    data = _stb_op_point(_stb_loop(300.0, [2e5, 4e7]))
    data["aux_pz1_Pole_1:pole"] = "(-2e5 0)"
    data["aux_pz1_Pole_2:pole"] = "(-7.5e8 0)"
    data["aux_pz1_Zero_1:zero"] = "(-1.5e8 0)"
    metrics = Miller()._extract_metrics(data)
    assert metrics is not None
    assert metrics["pz_gap_pct"] == pytest.approx(100.0 * abs(1.5e8 - 7.5e8) / 7.5e8)


def test_extract_metrics_folds_in_cmrr_from_the_aux_ac_sweep() -> None:
    """`cmrr_enabled = True` -- `cmrr_db` comes from the aux deck's `ac`
    sweep (`aux_ac_*` keys), independent of `parameters` (unlike `fMax`)."""
    data = _stb_op_point(_stb_loop(300.0, [2e5, 4e7]))
    data["aux_pz1_Pole_1:pole"] = "(-2e5 0)"
    data["aux_pz1_Pole_2:pole"] = "(-7.5e8 0)"
    data["aux_pz1_Zero_1:zero"] = "(-1.5e8 0)"
    data["aux_ac_freq"] = [1.0, 10.0]
    data["aux_ac_vout_ol"] = [2.0, 1.9]
    data["aux_ac_vout_cm"] = [2e-3, 2.1e-3]
    metrics = Miller()._extract_metrics(data)
    assert metrics is not None
    assert metrics["cmrr_db"] == pytest.approx(20.0 * math.log10(2.0 / 2e-3))


def test_extract_metrics_folds_in_psrr_and_noise_from_the_aux_deck() -> None:
    """`psrr_noise_enabled = True` -- `psrr_db`/`noise_out_v_hz` come from
    the same aux `ac` sweep (`aux_ac_vout_psrr`) plus the aux `noise1` sweep,
    independent of `parameters`, same as `cmrr_db`. `noise_cl_enabled = True`
    too -- `noise_cl_v_hz` comes from the *main* deck's own `noise1` (no
    `aux_` prefix), read independently of the aux one."""
    data = _stb_op_point(_stb_loop(300.0, [2e5, 4e7]))
    data["aux_pz1_Pole_1:pole"] = "(-2e5 0)"
    data["aux_pz1_Pole_2:pole"] = "(-7.5e8 0)"
    data["aux_pz1_Zero_1:zero"] = "(-1.5e8 0)"
    data["aux_ac_freq"] = [1.0, 10.0, 1000.0]
    data["aux_ac_vout_ol"] = [2.0, 1.9, 1.5]
    data["aux_ac_vout_cm"] = [2e-3, 2.1e-3, 3e-3]
    data["aux_ac_vout_psrr"] = [1.0, 1.05, 1.2]
    data["aux_noise1_freq"] = [1.0, 1000.0, 10000.0]
    data["aux_noise1_out"] = [5e-5, 1.6e-6, 5e-7]
    data["noise1_freq"] = [1.0, 1000.0, 10000.0]
    data["noise1_out"] = [9e-5, 3.3e-6, 1e-6]
    metrics = Miller()._extract_metrics(data)
    assert metrics is not None
    assert metrics["psrr_db"] == pytest.approx(20.0 * math.log10(2.0 / 1.0))
    assert metrics["noise_out_v_hz"] == pytest.approx(1.6e-6)
    assert metrics["noise_cl_v_hz"] == pytest.approx(3.3e-6)


def test_extract_metrics_folds_in_fmax_from_a_tran_trace_when_given_parameters() -> None:
    """`fMax`/`sr_rise`/`sr_fall`/`settleRise`/`settleFall` only appear when
    `_extract_metrics` is called *with* `parameters` (the `evaluate`/
    `evaluate_batch` path always does; a bare 1-arg call, like every other
    test in this file, does not -- confirming that path stays a no-op, not
    a crash, for callers that predate the sr_vstep feature)."""
    parameters = {
        "w_in": 3.2, "l_in": 0.1, "w_mir": 0.4, "l_mir": 0.1, "w_tail": 8.0,
        "l_tail": 0.3, "w_s2": 12.0, "l_s2": 0.1, "w_l2": 5.0,
        "cc": 1.0, "rz": 0.4, "ibias": 10.0, "vcm": 0.4,
    }
    t = Miller()._sr_timing(parameters)
    t_edge = t["sr_td"] + t["sr_width"]
    data = _stb_op_point(_stb_loop(300.0, [2e5, 4e7]))
    data["aux_pz1_Pole_1:pole"] = "(-2e5 0)"
    data["aux_pz1_Pole_2:pole"] = "(-7.5e8 0)"
    data["aux_pz1_Zero_1:zero"] = "(-1.5e8 0)"
    vcm, vstep = parameters["vcm"], t["sr_vstep"]
    data["tran_tran_time"] = [0.0, t_edge / 2, t_edge, t_edge * 1.5, t_edge * 2]
    data["tran_tran_OUT"] = [vcm, vcm + vstep, vcm + vstep, vcm, vcm]

    without_parameters = Miller()._extract_metrics(data)
    assert without_parameters is not None
    assert "fMax" not in without_parameters
    assert "settleRise" not in without_parameters

    with_parameters = Miller()._extract_metrics(data, parameters)
    assert with_parameters is not None
    assert with_parameters["fMax"] > 0.0
    assert with_parameters["sr_rise"] > 0.0
    assert with_parameters["sr_fall"] < 0.0
    assert with_parameters["settleRise"] >= 0.0
    assert with_parameters["settleFall"] >= 0.0


def _trapezoid_tran_trace(params: dict, *, true_settle_s: float) -> tuple[list, list]:
    """A rise-then-fall trace that takes `true_settle_s` to actually reach
    the commanded step level, regardless of how wide a window `params`'
    own `sr_td`/`sr_width` asked for -- lets a fake sim stand in for a real
    trial where the initial `tau_slew`-only guess was too short."""
    vcm, vstep = params["vcm"], params["sr_vstep"]
    td, width, stop = params["sr_td"], params["sr_width"], params["tran_stop"]
    t_edge = td + width
    n = 200
    time = [stop * i / (n - 1) for i in range(n)]
    out = []
    for t in time:
        if t < t_edge:
            frac = min(1.0, t / true_settle_s)
            out.append(vcm + frac * vstep)
        else:
            held = vcm + min(1.0, t_edge / true_settle_s) * vstep
            frac = min(1.0, (t - t_edge) / true_settle_s)
            out.append(held - frac * (held - vcm))
    return time, out


def test_evaluate_widens_the_tran_window_from_gbw_then_resimulates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First sim: cc/ibias's own tau_slew guess is far too short for this
    (synthetic) design's real settling time -- fMax floors. Second sim: the
    gbw-informed tau_floor_s widens the window enough to actually resolve
    both edges -- a real fMax, not a third resimulation."""
    calls: list[dict] = []
    true_settle_s = 5e-8  # far bigger than tau_slew alone would ever size for these cc/ibias

    def fake_sim(path, params, *, env=None, work_dir=None, **kw):
        # the aux (pz) netlist call goes through this same monkeypatch too,
        # but _aux_netlist_params strips the sr_* tokens -- only the main
        # deck's call needs (or can build) a tran trace, and only it's what
        # `calls`/the retry-count assertions below are about.
        if "sr_vstep" not in params:
            return SimulationResult(status=ExecutionStatus.SUCCESS, data={
                "pz1_Pole_1:pole": "(-2e5 0)", "pz1_Pole_2:pole": "(-7.5e8 0)",
                "pz1_Zero_1:zero": "(-1.5e8 0)",
            })
        calls.append(dict(params))
        data = _stb_op_point(_stb_loop(300.0, [2e5, 4e7]))
        time, out = _trapezoid_tran_trace(params, true_settle_s=true_settle_s)
        data["tran_tran_time"] = time
        data["tran_tran_OUT"] = out
        return SimulationResult(status=ExecutionStatus.SUCCESS, data=data)

    monkeypatch.setattr(spectre, "simulate_netlist", fake_sim)
    parameters = {
        "w_in": 3.2, "l_in": 0.1, "w_mir": 0.4, "l_mir": 0.1, "w_tail": 8.0,
        "l_tail": 0.3, "w_s2": 12.0, "l_s2": 0.1, "w_l2": 5.0,
        "cc": 0.01, "rz": 0.4, "ibias": 100.0, "vcm": 0.4,
    }
    metrics = Miller().evaluate(parameters)

    assert len(calls) == 2   # exactly one retry, not an open-ended loop
    assert calls[1]["sr_width"] > calls[0]["sr_width"]   # gbw-informed window actually grew
    assert metrics is not None
    assert metrics["fMax"] != 1.0  # not left floored -- the retry actually resolved it
    assert metrics["fMax"] > 0.0


def test_evaluate_gives_up_after_one_sr_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Even the gbw-informed window can be too short (a real trial's own
    linear settling estimate was itself an underestimate) -- one retry, then
    stop retrying. What happens after that is `settle_abandon_on_bad_read`'s
    call: `Miller`'s own default is `True` (see its docstring -- settleTime
    is the objective now, and its floor rate was too high to leave floored),
    so the still-floored point is abandoned outright, not completed with the
    1-second sentinel."""
    calls: list[dict] = []
    true_settle_s = 5.0  # absurdly slow -- no sane window reaches this

    def fake_sim(path, params, *, env=None, work_dir=None, **kw):
        if "sr_vstep" not in params:
            return SimulationResult(status=ExecutionStatus.SUCCESS, data={
                "pz1_Pole_1:pole": "(-2e5 0)", "pz1_Pole_2:pole": "(-7.5e8 0)",
                "pz1_Zero_1:zero": "(-1.5e8 0)",
            })
        calls.append(dict(params))
        data = _stb_op_point(_stb_loop(300.0, [2e5, 4e7]))
        time, out = _trapezoid_tran_trace(params, true_settle_s=true_settle_s)
        data["tran_tran_time"] = time
        data["tran_tran_OUT"] = out
        return SimulationResult(status=ExecutionStatus.SUCCESS, data=data)

    monkeypatch.setattr(spectre, "simulate_netlist", fake_sim)
    parameters = {
        "w_in": 3.2, "l_in": 0.1, "w_mir": 0.4, "l_mir": 0.1, "w_tail": 8.0,
        "l_tail": 0.3, "w_s2": 12.0, "l_s2": 0.1, "w_l2": 5.0,
        "cc": 0.01, "rz": 0.4, "ibias": 100.0, "vcm": 0.4,
    }
    metrics = Miller().evaluate(parameters)

    assert len(calls) == 2   # still just the one retry
    assert metrics is None   # abandoned, not floored -- sr_abandon_on_bad_read = True


def test_evaluate_floors_after_one_sr_retry_when_abandon_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same still-too-slow trace as above, but with `settle_abandon_on_bad_read`
    (the operative gate now that settleTime is the objective) turned back
    off -- the underlying floor-and-complete mechanism (`_SETTLE_BAD_S`,
    `_SR_BAD_FMAX`) is unchanged, only `Miller`'s default toggle differs."""
    calls: list[dict] = []
    true_settle_s = 5.0

    def fake_sim(path, params, *, env=None, work_dir=None, **kw):
        if "sr_vstep" not in params:
            return SimulationResult(status=ExecutionStatus.SUCCESS, data={
                "pz1_Pole_1:pole": "(-2e5 0)", "pz1_Pole_2:pole": "(-7.5e8 0)",
                "pz1_Zero_1:zero": "(-1.5e8 0)",
            })
        calls.append(dict(params))
        data = _stb_op_point(_stb_loop(300.0, [2e5, 4e7]))
        time, out = _trapezoid_tran_trace(params, true_settle_s=true_settle_s)
        data["tran_tran_time"] = time
        data["tran_tran_OUT"] = out
        return SimulationResult(status=ExecutionStatus.SUCCESS, data=data)

    monkeypatch.setattr(spectre, "simulate_netlist", fake_sim)
    parameters = {
        "w_in": 3.2, "l_in": 0.1, "w_mir": 0.4, "l_mir": 0.1, "w_tail": 8.0,
        "l_tail": 0.3, "w_s2": 12.0, "l_s2": 0.1, "w_l2": 5.0,
        "cc": 0.01, "rz": 0.4, "ibias": 100.0, "vcm": 0.4,
    }
    monkeypatch.setattr(Miller, "settle_abandon_on_bad_read", False)
    problem = Miller()
    metrics = problem.evaluate(parameters)

    assert len(calls) == 2   # still just the one retry
    assert metrics is not None
    assert metrics["fMax"] == 1.0  # gave up floored, not stuck looping
    assert metrics["settleTime"] == 1.0


def test_evaluate_batch_retries_floored_points_with_a_gbw_informed_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`evaluate_batch` (the parallel Sobol survey's own path -- it never
    calls `evaluate`, so `evaluate`'s retry doesn't reach it on its own)
    needs the exact same gbw-informed retry, or every survey point whose
    tau_slew guess was too short stays floored -- checked directly against
    a real campaign: an all-floored survey (constant fMax) crashed BoTorch's
    qLogEI input constructor outright ("Currently only block designs are
    supported"), not just optimized badly."""
    true_settle_s = 5e-8  # far bigger than tau_slew alone would ever size for these cc/ibias
    main_calls: list[list[dict]] = []

    def fake_batch(path, overrides_list, *, env=None, max_workers=4, work_dir=None, **kw):
        if path != Miller.netlist_path:   # the aux pz deck's own batch call
            return [SimulationResult(status=ExecutionStatus.SUCCESS, data={
                "pz1_Pole_1:pole": "(-2e5 0)", "pz1_Pole_2:pole": "(-7.5e8 0)",
                "pz1_Zero_1:zero": "(-1.5e8 0)",
            }) for _ in overrides_list]
        main_calls.append([dict(p) for p in overrides_list])
        out = []
        for params in overrides_list:
            data = _stb_op_point(_stb_loop(300.0, [2e5, 4e7]))
            time, tv = _trapezoid_tran_trace(params, true_settle_s=true_settle_s)
            data["tran_tran_time"] = time
            data["tran_tran_OUT"] = tv
            out.append(SimulationResult(status=ExecutionStatus.SUCCESS, data=data))
        return out

    monkeypatch.setattr(spectre, "simulate_netlists", fake_batch)
    points = [
        {
            "w_in": 3.2, "l_in": 0.1, "w_mir": 0.4, "l_mir": 0.1, "w_tail": 8.0,
            "l_tail": 0.3, "w_s2": 12.0, "l_s2": 0.1, "w_l2": 5.0,
            "cc": 0.01, "rz": 0.4, "ibias": 100.0, "vcm": 0.4,
        },
        {
            "w_in": 3.2, "l_in": 0.1, "w_mir": 0.4, "l_mir": 0.1, "w_tail": 8.0,
            "l_tail": 0.3, "w_s2": 12.0, "l_s2": 0.1, "w_l2": 5.0,
            "cc": 0.02, "rz": 0.4, "ibias": 90.0, "vcm": 0.4,
        },
    ]
    out = Miller().evaluate_batch(points)

    assert len(main_calls) == 2   # first pass, one retry pass -- not open-ended
    for i in range(2):
        assert main_calls[1][i]["sr_width"] > main_calls[0][i]["sr_width"]
    assert out[0] is not None and out[0]["fMax"] not in (1.0, None)
    assert out[1] is not None and out[1]["fMax"] not in (1.0, None)
    # the retry only recomputed sr_*/fMax -- everything else from pass 1 survives
    assert out[0]["pz_gap_pct"] == pytest.approx(100.0 * abs(1.5e8 - 7.5e8) / 7.5e8)


def test_evaluate_batch_abandons_points_still_floored_after_the_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same retry as above, but the settling time is absurdly slow (as in
    `test_evaluate_gives_up_after_one_sr_retry`) so the retry can't resolve
    it either -- `Miller.settle_abandon_on_bad_read = True` abandons the
    point (None) instead of leaving it completed with the 1-second sentinel.
    Two points, not one: `SpectreProblem.evaluate_batch` falls back to the
    sequential `evaluate()` path for a single-point batch (nothing to
    parallelize),
    which would silently skip the batch-specific retry/abandon logic this
    test is actually about."""
    true_settle_s = 5.0  # absurdly slow -- no sane window reaches this

    def fake_batch(path, overrides_list, *, env=None, max_workers=4, work_dir=None, **kw):
        if path != Miller.netlist_path:
            return [SimulationResult(status=ExecutionStatus.SUCCESS, data={
                "pz1_Pole_1:pole": "(-2e5 0)", "pz1_Pole_2:pole": "(-7.5e8 0)",
                "pz1_Zero_1:zero": "(-1.5e8 0)",
            }) for _ in overrides_list]
        out = []
        for params in overrides_list:
            data = _stb_op_point(_stb_loop(300.0, [2e5, 4e7]))
            time, tv = _trapezoid_tran_trace(params, true_settle_s=true_settle_s)
            data["tran_tran_time"] = time
            data["tran_tran_OUT"] = tv
            out.append(SimulationResult(status=ExecutionStatus.SUCCESS, data=data))
        return out

    monkeypatch.setattr(spectre, "simulate_netlists", fake_batch)
    points = [
        {
            "w_in": 3.2, "l_in": 0.1, "w_mir": 0.4, "l_mir": 0.1, "w_tail": 8.0,
            "l_tail": 0.3, "w_s2": 12.0, "l_s2": 0.1, "w_l2": 5.0,
            "cc": 0.01, "rz": 0.4, "ibias": 100.0, "vcm": 0.4,
        },
        {
            "w_in": 3.2, "l_in": 0.1, "w_mir": 0.4, "l_mir": 0.1, "w_tail": 8.0,
            "l_tail": 0.3, "w_s2": 12.0, "l_s2": 0.1, "w_l2": 5.0,
            "cc": 0.02, "rz": 0.4, "ibias": 90.0, "vcm": 0.4,
        },
    ]
    out = Miller().evaluate_batch(points)

    assert out == [None, None]

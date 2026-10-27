import math

import pytest

from bopac import measure


def test_ac_response_and_gain_bandwidth() -> None:
    data = {
        "ac_freq": [1.0, 1e5, 1e7],
        "ac_OUT": [100.0 + 0j, 70.710678 + 0j, 0.99 + 0j],
    }
    r = measure.ac_response(data, "ac_freq", "ac_OUT")
    assert r is not None
    assert r.mag[0] == 100.0

    gb = measure.gain_bandwidth(r)
    assert gb is not None
    assert gb.gain_db == pytest.approx(40.0)
    assert gb.f_3db == pytest.approx(1e5, rel=1e-3)  # -3 dB sample sits exactly there
    assert gb.gbw == pytest.approx(100.0 * gb.f_3db)


def test_ac_response_accepts_numpy_arrays_like_bopac_psf_returns() -> None:
    """`bopac_psf` (`spectre_fast_psf_parser=True`) currently returns plain
    `list`s (a numpy-array representation was tried and reverted after
    benchmarking -- see git history), but `ac_response`'s `is_empty()`-based
    checks work identically on a numpy array too: `not <array>`/
    `<array> and ...` raises `ValueError` ("truth value of an array ... is
    ambiguous") for anything but a 0/1-element array, so this exercises the
    exact failure mode a plain truthiness check would hit, keeping the
    `measure` module forward-compatible if numpy is revisited later."""
    np = pytest.importorskip("numpy")
    data = {
        "ac_freq": np.asarray([1.0, 1e5, 1e7]),
        "ac_OUT": np.asarray([100.0 + 0j, 70.710678 + 0j, 0.99 + 0j]),
    }
    r = measure.ac_response(data, "ac_freq", "ac_OUT")
    assert r is not None
    assert r.mag[0] == 100.0
    gb = measure.gain_bandwidth(r)
    assert gb is not None
    assert gb.gain_db == pytest.approx(40.0)

    empty = {"ac_freq": np.asarray([]), "ac_OUT": np.asarray([])}
    assert measure.ac_response(empty, "ac_freq", "ac_OUT") is None


def test_ac_response_missing() -> None:
    assert measure.ac_response({}, "ac_freq", "ac_OUT") is None
    assert measure.ac_response({"ac_freq": [], "ac_OUT": []}, "ac_freq", "ac_OUT") is None


def test_gain_bandwidth_none_when_flat_or_dead() -> None:
    flat = measure.ac_response({"ac_freq": [1.0, 1e6], "ac_OUT": [10.0, 9.9]}, "ac_freq", "ac_OUT")
    assert flat is not None
    assert measure.gain_bandwidth(flat) is None  # never -3 dB
    dead = measure.ac_response({"ac_freq": [1.0, 1e6], "ac_OUT": [0.0, 0.0]}, "ac_freq", "ac_OUT")
    assert dead is not None
    assert measure.gain_bandwidth(dead) is None  # A0 <= 0


def _pole_loop(a0: float, poles: list[float]) -> dict:
    """`stb`-style data for T(f) = a0 / prod(1 + j f / p)."""
    freq = [10.0 ** (k / 20) for k in range(200)]  # 1 Hz .. 10 GHz, log
    tf = []
    for f in freq:
        v = complex(a0)
        for p in poles:
            v /= complex(1.0, f / p)
        tf.append(v)
    return {"stb_freq": freq, "stb_loopGain": tf, "ac_freq": freq[:3]}  # ac_freq is a decoy


def test_stb_response_and_loop_gain_single_pole() -> None:
    r = measure.stb_response(_pole_loop(1000.0, [1e4]))
    assert r is not None
    assert r.mag[0] == pytest.approx(1000.0, rel=1e-3)

    lg = measure.loop_gain(r)
    assert lg is not None
    assert lg.loop_gain_db == pytest.approx(60.0, abs=0.1)
    assert lg.ugf == pytest.approx(1e7, rel=0.02)   # a0 * pole
    assert lg.phase_margin == pytest.approx(90.0, abs=2.0)
    assert lg.gain_margin == math.inf               # 1-pole never hits -180 deg


def test_stb_response_accepts_numpy_arrays_like_bopac_psf_returns() -> None:
    np = pytest.importorskip("numpy")
    plain = _pole_loop(1000.0, [1e4])
    as_arrays = {k: np.asarray(v) for k, v in plain.items()}
    r = measure.stb_response(as_arrays)
    assert r is not None
    assert r.mag[0] == pytest.approx(1000.0, rel=1e-3)
    lg = measure.loop_gain(r)
    assert lg is not None
    assert lg.loop_gain_db == pytest.approx(60.0, abs=0.1)


def test_loop_gain_two_pole_has_reduced_phase_margin() -> None:
    r = measure.stb_response(_pole_loop(1000.0, [1e4, 3e6]))
    assert r is not None
    lg = measure.loop_gain(r)
    assert lg is not None
    assert 20.0 < lg.phase_margin < 45.0            # second pole near the UGF


def test_loop_gain_no_math_domain_error_when_mag_extrapolates_negative() -> None:
    """The -180 deg crossing can land between samples where a linear
    extrapolation of the (steeply rolled-off) |T| goes <= 0. `math.log10`
    would raise; loop_gain must clamp and return a finite gain margin.
    Regression: a Miller survey point crashed the whole batch here."""
    r = measure.StbResponse(
        freq=[1.0, 10.0, 100.0, 1000.0, 1e4],
        mag=[100.0, 50.0, 10.0, 1.0, 0.01],          # steep last decades
        phase_deg=[0.0, -30.0, -90.0, -170.0, -200.0],  # shift crosses -180 near 2 kHz
    )
    lg = measure.loop_gain(r)                          # must not raise
    assert lg is not None
    assert math.isfinite(lg.gain_margin) or lg.gain_margin == math.inf


def test_stb_response_missing_or_no_crossing() -> None:
    assert measure.stb_response({"ac_freq": [1.0], "ac_OUT": [1.0 + 0j]}) is None
    # loop gain that stays below unity everywhere -> no UGF
    flat = measure.stb_response({"stb_freq": [1.0, 1e9], "stb_loopGain": [0.5 + 0j, 0.1 + 0j]})
    assert flat is not None
    assert measure.loop_gain(flat) is None


def _trapezoid_pulse() -> dict:
    """A rise-then-fall step response with an exactly linear ramp on both
    edges (v: 0.4 -> 0.6 over t=[0,50], flat to t=100, 0.6 -> 0.4 over
    t=[100,150], flat to t=200) -- the 10-90% average slope over a linear
    ramp equals the ramp's own constant slope exactly, so the expected
    sr_rise/sr_fall are known to full precision, not just approximately.
    A same-named `OUT` signal from `ac`/`stb` (decoy, wildly different
    values) checks `tran_response` doesn't cross-read another analysis'
    identically-named trace."""
    return {
        "tran_tran_time": [0.0, 50.0, 100.0, 150.0, 200.0],
        "tran_tran_OUT": [0.4, 0.6, 0.6, 0.4, 0.4],
        "ac_OUT": [999.0, 999.0, 999.0],
        "stb_OUT": [-999.0, -999.0],
    }


def test_tran_response_finds_the_tran_prefixed_trace_not_a_decoy() -> None:
    r = measure.tran_response(_trapezoid_pulse(), "OUT")
    assert r is not None
    assert r.time == [0.0, 50.0, 100.0, 150.0, 200.0]
    assert r.out == [0.4, 0.6, 0.6, 0.4, 0.4]


def test_tran_response_accepts_numpy_arrays_like_bopac_psf_returns() -> None:
    np = pytest.importorskip("numpy")
    as_arrays = {k: np.asarray(v) for k, v in _trapezoid_pulse().items()}
    r = measure.tran_response(as_arrays, "OUT")
    assert r is not None
    assert r.time == [0.0, 50.0, 100.0, 150.0, 200.0]
    assert r.out == [0.4, 0.6, 0.6, 0.4, 0.4]


def test_tran_response_missing() -> None:
    assert measure.tran_response({}, "OUT") is None
    assert measure.tran_response({"ac_OUT": [1.0]}, "OUT") is None  # no "tran" in any key


def test_slew_rate_matches_the_linear_ramp_exactly() -> None:
    r = measure.tran_response(_trapezoid_pulse(), "OUT")
    assert r is not None
    sr = measure.slew_rate(r, v_lo=0.4, v_hi=0.6, t_edge=100.0, vstep=0.2)
    assert sr is not None
    assert sr.sr_rise == pytest.approx(0.004)     # (0.6-0.4)/50, the ramp's own slope
    assert sr.sr_fall == pytest.approx(-0.004)
    assert sr.f_max == pytest.approx(0.004 / (2.0 * math.pi * 0.2))


def test_slew_rate_none_when_a_window_is_too_short_to_reach_90_pct() -> None:
    # rising edge never gets past t=20 (v=0.48, short of the 90% level 0.58)
    data = {
        "tran_tran_time": [0.0, 20.0, 100.0, 150.0, 200.0],
        "tran_tran_OUT": [0.4, 0.48, 0.48, 0.4, 0.4],
    }
    r = measure.tran_response(data, "OUT")
    assert r is not None
    assert measure.slew_rate(r, v_lo=0.4, v_hi=0.6, t_edge=100.0, vstep=0.2) is None


def test_settling_time_matches_cadences_own_last_crossing_not_first() -> None:
    """Cadence's `settlingTime` calculator function is documented as finding
    the *last* crossing of the tolerance band, not the first -- this trace
    is crafted to re-exit the 2%-of-0.2 = 0.004 band after first touching
    it (t=16.67, a "first touch" would stop there) before settling for good
    at a hand-computed t=36.0. See `_settle_abs`'s docstring for why this
    must match Cadence's own algorithm rather than a "more robust" rewrite.
    """
    r = measure.TranResponse(
        time=[0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        out=[0.4, 0.61, 0.599, 0.607, 0.598, 0.601, 0.600],
    )
    st = measure.settling_time(
        r, t_rise_start=0.0, t_rise_ref=60.0, t_fall_start=60.0, t_fall_ref=60.0, theta_pct=2.0,
    )
    assert st.t_rise == pytest.approx(36.0)


def test_settling_time_none_when_the_trace_never_settles() -> None:
    """`v_final` sampled at t=10 (0.6), but the trace's own last sample
    (t=20, 0.55) is nowhere near it -- Cadence's own pre-check ("is the last
    sample within tolerance of finalVal") fails, so this must return None
    rather than reporting a crossing from earlier in the trace."""
    r = measure.TranResponse(time=[0.0, 10.0, 20.0], out=[0.4, 0.6, 0.55])
    st = measure.settling_time(
        r, t_rise_start=0.0, t_rise_ref=10.0, t_fall_start=20.0, t_fall_ref=20.0, theta_pct=2.0,
    )
    assert st.t_rise is None


def test_settling_time_subtracts_each_edges_own_onset() -> None:
    """A step that's already flat by the very next sample settles almost
    instantly from its *own* onset, whether that onset is t=0 (rise) or a
    later commanded fall time -- `t_fall_start` must be subtracted the same
    way `t_rise_start` is, not left as an absolute simulation time."""
    r = measure.TranResponse(
        time=[0.0, 10.0, 20.0, 30.0, 40.0],
        out=[0.4, 0.6, 0.6, 0.4, 0.4],
    )
    st = measure.settling_time(
        r, t_rise_start=0.0, t_rise_ref=20.0, t_fall_start=20.0, t_fall_ref=40.0, theta_pct=2.0,
    )
    assert st.t_rise == pytest.approx(9.8)  # crosses just before the flat plateau, from t=0
    assert st.t_fall == pytest.approx(9.8)  # same shape, timed from the fall's own onset (t=20)


def _dev(inst: str, data: dict, region: int, vds: float, vdsat: float) -> None:
    data[f"dcOpInfo_{inst}:region"] = region
    data[f"dcOpInfo_{inst}:vds"] = vds
    data[f"dcOpInfo_{inst}:vdssat"] = vdsat
    data[f"dcOpInfo_{inst}:id"] = 1e-5
    data[f"dcOpInfo_{inst}:gm"] = 1e-4


def test_device_ops_and_saturation() -> None:
    data: dict = {}
    _dev("I0.N0", data, region=1, vds=0.02, vdsat=0.09)   # triode
    _dev("I0.N1", data, region=2, vds=0.30, vdsat=0.09)   # saturation
    _dev("I0.P0", data, region=2, vds=-0.30, vdsat=-0.10)  # saturation, pmos signs

    ops = measure.device_ops(data, ["I0.N0", "I0.N1", "I0.P0", "I0.MISSING"])
    assert [o.inst for o in ops] == ["I0.N0", "I0.N1", "I0.P0"]  # missing one dropped
    n0 = ops[0]
    assert not n0.in_saturation
    assert n0.sat_margin == pytest.approx(0.02 - 0.09)
    assert n0.gm_id == pytest.approx(1e-4 / 1e-5)
    assert ops[2].sat_margin == pytest.approx(0.30 - 0.10)  # polarity-agnostic

    sat = measure.saturation(ops)
    assert sat.n_devices == 3
    assert sat.n_saturated == 2
    assert not sat.all_saturated
    assert sat.min_sat_margin == pytest.approx(0.02 - 0.09)


def test_device_diagnostics_flat_dict() -> None:
    data: dict = {}
    _dev("I0.N0", data, region=1, vds=0.02, vdsat=0.09)  # triode
    _dev("I0.P1", data, region=2, vds=-0.30, vdsat=-0.10)
    ops = measure.device_ops(data, ["I0.N0", "I0.P1"])

    diag = measure.device_diagnostics(ops)
    assert diag["region_I0_N0"] == 1.0  # dots -> underscores for clean TB tags
    assert diag["region_I0_P1"] == 2.0
    assert diag["satmargin_I0_N0"] == pytest.approx(0.02 - 0.09)
    assert diag["gmid_I0_P1"] == pytest.approx(1e-4 / 1e-5)


def test_saturation_empty() -> None:
    s = measure.saturation([])
    assert s.n_devices == 0 and s.n_saturated == 0
    assert math.isnan(s.min_sat_margin)
    assert not s.all_saturated

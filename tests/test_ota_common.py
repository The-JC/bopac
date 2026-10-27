"""Offline tests for `bopac.problems._ota_common.pz_metrics` -- the pole/zero
extraction shared by `miller.py`'s aux `pz` deck -- and
`tran_pulse_timing`/`sr_metrics`, the fMax (full-power bandwidth) readout
from the main deck's `tran` step response. (The gain/GBW/PM half,
`stb_ota_metrics`, is exercised via `test_ota5t.py` / `test_miller.py`'s
real-netlist-shaped fixtures; this file is pz/sr-only.)
"""

from __future__ import annotations

import math

import pytest

from bopac.problems._ota_common import (
    _CMRR_BAD_DB,
    _CMRR_CAP_DB,
    _NOISE_BAD_V_HZ,
    _PSRR_BAD_DB,
    _PSRR_CAP_DB,
    _PZ_GAP_BAD_PCT,
    _SETTLE_BAD_S,
    _SR_BAD_FMAX,
    _pz_complex_list,
    cmrr_metrics,
    noise_metrics,
    psrr_metrics,
    pz_metrics,
    settling_time_metrics,
    sr_metrics,
    tran_pulse_timing,
)


def _pz_val(re: float, im: float = 0.0) -> str:
    """Spectre's own `"(re im)"` PSF string form for a pole/zero value."""
    return f"({re} {im})"


def test_pz_complex_list_parses_and_filters_by_prefix_and_field() -> None:
    data = {
        "aux_pz1_Pole_1:pole": _pz_val(-3.0e7),
        "aux_pz1_Pole_2:pole": _pz_val(-7.5e8, 2.0e8),
        "aux_pz1_Pole_1:qfactor": 0.5,  # wrong field -- must be ignored
        "aux_pz1_Zero_1:zero": _pz_val(-1.5e8),
        "other_prefix_Pole_1:pole": _pz_val(-9.9e9),  # wrong prefix -- ignored
    }
    poles = _pz_complex_list(data, prefix="aux_pz1", field="pole")
    assert poles == [complex(-3.0e7, 0.0), complex(-7.5e8, 2.0e8)]
    zeros = _pz_complex_list(data, prefix="aux_pz1", field="zero")
    assert zeros == [complex(-1.5e8, 0.0)]


def test_pz_complex_list_skips_unparseable_values() -> None:
    data = {"aux_pz1_Pole_1:pole": "garbage", "aux_pz1_Pole_2:pole": _pz_val(-1.0e8)}
    assert _pz_complex_list(data, prefix="aux_pz1", field="pole") == [complex(-1.0e8, 0.0)]


def test_pz_metrics_second_pole_and_smallest_zero() -> None:
    """Second pole = poles sorted by magnitude, index 1 (not index 0, the
    dominant pole). Rz-Cc zero = smallest-magnitude zero, not the first one
    listed or the one nearest the second pole -- both were wrong hypotheses
    ruled out against a real Spectre sweep before landing on this one."""
    data = {
        "aux_pz1_Pole_1:pole": _pz_val(-3.0e7),      # dominant
        "aux_pz1_Pole_2:pole": _pz_val(-7.5e8),      # second pole
        "aux_pz1_Pole_3:pole": _pz_val(-3.1e11),
        "aux_pz1_Zero_1:zero": _pz_val(-1.5e8),      # smallest |.| -> the Rz-Cc zero
        "aux_pz1_Zero_2:zero": _pz_val(-8.2e8),      # closest to p2, but NOT the answer
        "aux_pz1_Zero_3:zero": _pz_val(-5.3e11),
    }
    m = pz_metrics(data, prefix="aux_pz1")
    assert m["p2_hz"] == 7.5e8
    assert m["z_rz_hz"] == 1.5e8
    assert m["pz_gap_hz"] == abs(1.5e8 - 7.5e8)
    assert m["pz_gap_pct"] == 100.0 * abs(1.5e8 - 7.5e8) / 7.5e8


def test_pz_metrics_uses_magnitude_for_complex_pole_zero() -> None:
    data = {
        "aux_pz1_Pole_1:pole": _pz_val(-3.0e7),
        "aux_pz1_Pole_2:pole": _pz_val(-6.0e8, 8.0e8),  # |.| = 1e9
        "aux_pz1_Zero_1:zero": _pz_val(-9.0e8, 1.2e9),  # |.| = 1.5e9
    }
    m = pz_metrics(data, prefix="aux_pz1")
    assert m["p2_hz"] == 1.0e9
    assert m["z_rz_hz"] == 1.5e9


def test_pz_metrics_floors_when_data_is_missing_or_insufficient() -> None:
    for bad_data in (
        {},  # nothing at all
        {"aux_pz1_Pole_1:pole": _pz_val(-3.0e7)},  # only 1 pole
        {  # 2+ poles but no zeros
            "aux_pz1_Pole_1:pole": _pz_val(-3.0e7),
            "aux_pz1_Pole_2:pole": _pz_val(-7.5e8),
        },
    ):
        m = pz_metrics(bad_data, prefix="aux_pz1")
        assert m["pz_gap_pct"] == _PZ_GAP_BAD_PCT
        assert math.isnan(m["p2_hz"]) or math.isnan(m["z_rz_hz"])


def test_pz_metrics_reports_every_pole_and_zero_not_just_the_selected_pair() -> None:
    """The selection (second pole / smallest-|.| zero) is a heuristic, not a
    proof -- every pole/zero must still show up individually so a bad
    selection elsewhere in the search space is auditable (diagnostics.parquet
    / the board's pz plot), not silently hidden behind just p2_hz/z_rz_hz."""
    data = {
        "aux_pz1_Pole_1:pole": _pz_val(-3.0e7),
        "aux_pz1_Pole_2:pole": _pz_val(-7.5e8, 2.0e8),
        "aux_pz1_Pole_3:pole": _pz_val(-7.5e8, -2.0e8),
        "aux_pz1_Zero_1:zero": _pz_val(-1.5e8),
        "aux_pz1_Zero_2:zero": _pz_val(4.0e8, 1.0e8),
    }
    m = pz_metrics(data, prefix="aux_pz1")
    # sorted ascending by magnitude -> pole_1 is dominant (smallest |.|)
    assert (m["pole_1_re_hz"], m["pole_1_im_hz"]) == (-3.0e7, 0.0)
    assert (m["pole_2_re_hz"], m["pole_2_im_hz"]) in {(-7.5e8, 2.0e8), (-7.5e8, -2.0e8)}
    assert (m["pole_3_re_hz"], m["pole_3_im_hz"]) in {(-7.5e8, 2.0e8), (-7.5e8, -2.0e8)}
    assert (m["zero_1_re_hz"], m["zero_1_im_hz"]) == (-1.5e8, 0.0)
    assert (m["zero_2_re_hz"], m["zero_2_im_hz"]) == (4.0e8, 1.0e8)
    # no pole_4 / zero_3 -- only what was actually present
    assert "pole_4_re_hz" not in m and "zero_3_re_hz" not in m
    # the selected summary is still exactly what it was before this change
    assert m["p2_hz"] == pytest.approx((7.5e8**2 + 2.0e8**2) ** 0.5)
    assert m["z_rz_hz"] == 1.5e8


def test_pz_metrics_floor_still_omits_no_per_pole_zero_keys_it_never_found() -> None:
    m = pz_metrics({}, prefix="aux_pz1")
    assert not any(k.startswith(("pole_", "zero_")) for k in m)
    assert m["pz_gap_pct"] == _PZ_GAP_BAD_PCT


def test_pz_metrics_ignores_keys_outside_its_own_prefix() -> None:
    """Two aux decks (or a stray non-pz key) sharing a data dict must not
    cross-contaminate -- prefix matching is exact-prefix, not substring."""
    data = {
        "aux_pz1_Pole_1:pole": _pz_val(-3.0e7),
        "aux_pz1_Pole_2:pole": _pz_val(-7.5e8),
        "aux_pz1_Zero_1:zero": _pz_val(-1.5e8),
        "aux_pz2_Pole_1:pole": _pz_val(-9.9e9),  # a different pz analysis -- ignored
        "aux_pz2_Zero_1:zero": _pz_val(-9.9e9),
    }
    m = pz_metrics(data, prefix="aux_pz1")
    assert m["p2_hz"] == 7.5e8  # not the pz2 pole


# -- tran_pulse_timing / sr_metrics --------------------------------------


def test_tran_pulse_timing_scales_with_cc_over_ibias() -> None:
    """tau = Cc*vstep/Ibias; width/delay/stop/maxstep all follow from it --
    a real number, computed by hand from the same formula, not just a
    smoke check that nothing raises."""
    t = tran_pulse_timing(cc_pf=1.0, ibias_ua=10.0, vstep_v=0.15)
    tau = (1.0e-12 * 0.15) / (10.0e-6)  # 15ns
    assert t["sr_vstep"] == 0.15
    assert t["sr_td"] == pytest.approx(0.2 * tau)
    assert t["sr_width"] == pytest.approx(10.0 * tau)
    assert t["tran_stop"] == pytest.approx(t["sr_td"] + 2.0 * t["sr_width"])
    assert t["sr_maxstep"] == pytest.approx(t["sr_width"] / 200.0)


def test_tran_pulse_timing_spans_the_search_space_by_orders_of_magnitude() -> None:
    """A slow corner (low ibias, high cc) needs a much longer window than a
    fast one (high ibias, low cc) -- the whole point of computing this per
    trial instead of a fixed window."""
    slow = tran_pulse_timing(cc_pf=20.0, ibias_ua=0.1, vstep_v=0.15)
    fast = tran_pulse_timing(cc_pf=0.01, ibias_ua=100.0, vstep_v=0.15)
    assert slow["tran_stop"] > 1000.0 * fast["tran_stop"]


def test_tran_pulse_timing_floors_stay_off_literal_zero_at_the_ibias_edge() -> None:
    t = tran_pulse_timing(cc_pf=0.01, ibias_ua=0.0, vstep_v=0.15)
    assert t["sr_td"] > 0.0
    assert t["sr_width"] > 0.0
    assert math.isfinite(t["tran_stop"])


def _trapezoid_tran_data(*, vcm: float = 0.4, vstep: float = 0.2) -> dict:
    """Mirrors `tests/test_measure.py`'s `_trapezoid_pulse` fixture (an
    exactly-linear rise-then-fall) at `sr_metrics`' own td/width=50 framing
    (t_edge = td + width = 100)."""
    return {
        "tran_tran_time": [0.0, 50.0, 100.0, 150.0, 200.0],
        "tran_tran_OUT": [vcm, vcm + vstep, vcm + vstep, vcm, vcm],
    }


def test_sr_metrics_reports_slew_rate_and_fmax_from_a_good_tran_read() -> None:
    m = sr_metrics(_trapezoid_tran_data(), vcm=0.4, vstep=0.2, td=50.0, width=50.0)
    assert m["sr_rise"] == pytest.approx(0.004)
    assert m["sr_fall"] == pytest.approx(-0.004)
    assert m["fMax"] == pytest.approx(0.004 / (2.0 * math.pi * 0.2))


def test_sr_metrics_floors_to_sr_bad_fmax_without_a_usable_tran_trace() -> None:
    m = sr_metrics({}, vcm=0.4, vstep=0.2, td=50.0, width=50.0)
    assert math.isnan(m["sr_rise"])
    assert math.isnan(m["sr_fall"])
    assert m["fMax"] == _SR_BAD_FMAX


def test_cmrr_metrics_takes_the_lowest_frequency_magnitude_ratio_in_db() -> None:
    data = {
        "aux_ac_freq": [1.0, 10.0, 100.0],
        "aux_ac_vout_ol": [2.0, 1.9, 1.5],
        "aux_ac_vout_cm": [2e-3, 2.1e-3, 3e-3],
    }
    m = cmrr_metrics(data)
    assert m["cmrr_db"] == pytest.approx(20.0 * math.log10(2.0 / 2e-3))


def test_cmrr_metrics_caps_a_near_zero_common_mode_gain() -> None:
    data = {
        "aux_ac_freq": [1.0],
        "aux_ac_vout_ol": [2.0],
        "aux_ac_vout_cm": [1e-30],
    }
    assert cmrr_metrics(data)["cmrr_db"] == _CMRR_CAP_DB


def test_cmrr_metrics_floors_without_a_usable_ac_trace() -> None:
    assert cmrr_metrics({})["cmrr_db"] == _CMRR_BAD_DB
    dead = {"aux_ac_freq": [1.0], "aux_ac_vout_ol": [0.0], "aux_ac_vout_cm": [1e-3]}
    assert cmrr_metrics(dead)["cmrr_db"] == _CMRR_BAD_DB


def test_psrr_metrics_takes_the_lowest_frequency_magnitude_ratio_in_db() -> None:
    data = {
        "aux_ac_freq": [1.0, 10.0, 100.0],
        "aux_ac_vout_ol": [2.0, 1.9, 1.5],
        "aux_ac_vout_psrr": [1.0, 1.1, 1.3],
    }
    m = psrr_metrics(data)
    assert m["psrr_db"] == pytest.approx(20.0 * math.log10(2.0 / 1.0))


def test_psrr_metrics_reports_a_negative_value_when_add_exceeds_adm() -> None:
    """Real for this uncascoded topology (see miller_pz_tb.scs's comment) --
    psrr_db must not be clamped to a "no rejection" floor of 0."""
    data = {
        "aux_ac_freq": [1.0],
        "aux_ac_vout_ol": [0.6],
        "aux_ac_vout_psrr": [1.0],
    }
    m = psrr_metrics(data)
    assert m["psrr_db"] == pytest.approx(20.0 * math.log10(0.6 / 1.0))
    assert m["psrr_db"] < 0


def test_psrr_metrics_caps_and_floors() -> None:
    huge = {"aux_ac_freq": [1.0], "aux_ac_vout_ol": [2.0], "aux_ac_vout_psrr": [1e-30]}
    assert psrr_metrics(huge)["psrr_db"] == _PSRR_CAP_DB
    assert psrr_metrics({})["psrr_db"] == _PSRR_BAD_DB
    dead = {"aux_ac_freq": [1.0], "aux_ac_vout_ol": [0.0], "aux_ac_vout_psrr": [1.0]}
    assert psrr_metrics(dead)["psrr_db"] == _PSRR_BAD_DB


def test_noise_metrics_picks_the_point_nearest_1khz() -> None:
    data = {
        "aux_noise1_freq": [1.0, 100.0, 1000.0, 1584.9, 10000.0],
        "aux_noise1_out": [5e-5, 1e-5, 1.6e-6, 1.3e-6, 5e-7],
    }
    m = noise_metrics(data)
    assert m["noise_out_v_hz"] == pytest.approx(1.6e-6)


def test_noise_metrics_floors_without_a_usable_noise_trace() -> None:
    assert noise_metrics({})["noise_out_v_hz"] == _NOISE_BAD_V_HZ
    empty = {"aux_noise1_freq": [], "aux_noise1_out": []}
    assert noise_metrics(empty)["noise_out_v_hz"] == _NOISE_BAD_V_HZ


def test_noise_metrics_reads_the_closed_loop_main_deck_keys_under_its_own_name() -> None:
    """`freq_key`/`out_key`/`metric_key` let the same function read the main
    deck's own `noise1` (no `aux_` prefix) into a distinct metric --
    `noise_cl_v_hz`, not `noise_out_v_hz` -- so both can be logged side by
    side (see `StbOtaProblem.noise_cl_enabled`)."""
    data = {
        "noise1_freq": [1.0, 1000.0, 10000.0],
        "noise1_out": [3e-5, 2e-6, 4e-7],
        # a same-shaped aux_ trace present too -- must not get picked up
        "aux_noise1_freq": [1.0, 1000.0],
        "aux_noise1_out": [9e-5, 9e-6],
    }
    m = noise_metrics(
        data, freq_key="noise1_freq", out_key="noise1_out", metric_key="noise_cl_v_hz",
    )
    assert m == {"noise_cl_v_hz": pytest.approx(2e-6)}
    assert "noise_out_v_hz" not in m


def test_settling_time_metrics_reports_rise_and_fall_from_the_tran_trace() -> None:
    """td=50, width=50 (same framing as sr_metrics' own fixture), with each
    edge transitioning quickly (t=0->1, t=100->101) then holding flat --
    mirrors the real testbench's near-instant rise/fall=1p on a much wider
    plateau, so `_SETTLE_MARGIN_FRAC`'s reference points (t=98.75, t=148.75)
    land safely inside each flat plateau, not mid-transition."""
    data = {
        "tran_tran_time": [0.0, 1.0, 100.0, 101.0, 200.0],
        "tran_tran_OUT": [0.4, 0.6, 0.6, 0.4, 0.4],
    }
    m = settling_time_metrics(data, td=50.0, width=50.0, theta_pct=2.0)
    # hand-computed: last crossing of the 2%-of-0.2=0.004 band is at t=0.98
    # (interpolating the near-instant edge itself), 0.98s after each edge's
    # own onset (t=0 for rise, t=100 for fall)
    assert m["settleRise"] == pytest.approx(0.98)
    assert m["settleFall"] == pytest.approx(0.98)


def test_settling_time_metrics_floors_without_a_usable_tran_trace() -> None:
    m = settling_time_metrics({}, td=50.0, width=50.0)
    assert m == {
        "settleRise": _SETTLE_BAD_S, "settleFall": _SETTLE_BAD_S, "settleTime": _SETTLE_BAD_S,
    }

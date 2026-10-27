"""Shared plumbing for the 5T-derived OTA problems (`ota5t`, `miller`).

Both read the same closed-loop `stb` testbench -- loop gain -> gain / GBW /
phase margin, plus the per-device operating point -- so that body lives
here and a new OTA variant is just a parameter list + a device-name map.
The BO-param -> netlist-param structural transforms (finger split) are in
`bopac.sizing`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import ClassVar

from bopac import measure, spectre, term
from bopac.measure import DeviceOp
from bopac.problems.base import SpectreProblem

# The netlists include their model library PDK-relative as
# `include "$SPECTRE_MODEL_PATH/$BOPAC_MODEL_LIB"`. The path comes from the
# `spectre_model_path` config key, else `tech/<technology>/tech.yaml`
# (`bopac.tech`); a subclass may also set `default_spectre_model_path`.


# A loop with no unity-gain frequency still completes (with the real DC gain
# + power) so the constraint GP learns the dead region -- but Ax's qLogEI acqf
# only supports "block" designs (every trial reporting the same metric set), so
# `gbw` / `pm` get a worst-case floor rather than being omitted.
_NO_UGF_GBW = 1.0   # Hz
_NO_UGF_PM = 0.0    # degrees

# `pz_gap_pct`'s floor when the pz aux run's data can't yield a usable
# second-pole/zero pair (missing aux_ keys, fewer than 2 poles, no zeros at
# all) -- unmistakably fails any sane `pz_gap_pct <= N` constraint (N is
# never anywhere near 3 digits) without needing a special "no data" sentinel
# Ax would have to treat differently from a real, bad value.
_PZ_GAP_BAD_PCT = 1000.0

# `fMax`'s floor when the step-response `tran` trace can't yield a usable
# 10-90% slew-rate pair (missing OUT trace, transient window too short to
# reach 90%, ...). `fMax` is a *maximized* objective/constraint (unlike
# `pz_gap_pct`, bounded from above), so the floor must be a value BO always
# loses to, not one that fails a `<=` bound -- same 1.0 Hz sentinel
# `stb_ota_metrics` already uses for `_NO_UGF_GBW` (dimensionally sane, but
# unmistakably a degenerate read, not a real full-power bandwidth).
_SR_BAD_FMAX = 1.0  # Hz

# `cmrr_db`'s floor when the aux deck's `ac` sweep can't yield a usable
# Adm/Acm pair (missing aux_ keys, non-positive Adm). 0 dB -- "no rejection
# at all" -- is the worst physically-meaningful value, matching the
# `_NO_UGF_GBW`/`_NO_UGF_PM` best-effort-floor pattern rather than
# `_PZ_GAP_BAD_PCT`'s out-of-range-sentinel one: cmrr_db is logged, not (yet)
# gated by an outcome_constraint, so there's no `<=`/`>=` bound it needs to
# unambiguously fail.
_CMRR_BAD_DB = 0.0

# `cmrr_db`'s ceiling -- guards against a near-perfectly-symmetric Acm
# underflowing to numerical noise (not a real, near-infinite rejection) and
# blowing up 20*log10(Adm/Acm).
_CMRR_CAP_DB = 200.0

# `psrr_db`'s floor when the aux deck's `ac` sweep can't yield a usable
# Adm/Add pair. Unlike `cmrr_db`, 0 dB is NOT a safe "worst-plausible-value"
# floor here -- real psrr_db for this uncascoded topology can genuinely go
# negative (see miller_pz_tb.scs's comment: swept -4 to +25 dB just varying
# w_s2), so a missing-data sentinel needs real headroom below that range,
# not a value real data could plausibly produce.
_PSRR_BAD_DB = -200.0
# Same numerical-underflow guard as `_CMRR_CAP_DB`.
_PSRR_CAP_DB = 200.0

# `noise_out_v_hz`'s floor when the aux `noise1` analysis has no usable
# trace. Noise density is strictly positive and real values here are order
# 1e-6 V/sqrt(Hz), so an obviously-degenerate high floor (never a real
# reading) works the same way `_SR_BAD_FMAX` does for fMax.
_NOISE_BAD_V_HZ = 1.0

# `settleRise`/`settleFall`'s floor when `measure.settling_time` can't
# resolve an edge (missing trace, or the trace never settles within
# `theta_pct` of its own end -- see `_settle_abs`). Settling time is a
# *minimized* quantity and real values here are order 1e-8 s, so an
# obviously-degenerate large floor (1 second -- BO always loses to a real
# reading) is the mirror image of `_SR_BAD_FMAX`'s low floor for a
# maximized fMax.
_SETTLE_BAD_S = 1.0


def _base_diagnostics(ops: list[DeviceOp], bias_ops: list[DeviceOp]) -> dict[str, float]:
    """The per-device operating point + saturation summary (recorded to
    `trials.jsonl` / `diagnostics.parquet`, not handed to Ax) -- shared by the
    healthy and the no-UGF return paths."""
    sat = measure.saturation(ops)
    return {
        "n_saturated": float(sat.n_saturated),
        "min_sat_margin": float(sat.min_sat_margin),
        **measure.device_diagnostics(ops + bias_ops),
    }


def supply_power(ops, supply_devices: list[str], vdd: float) -> float | None:
    """VDD x the summed |id| of the supply devices' DC operating points, or
    None when any of them is missing. The one power computation both
    `stb_ota_metrics` and `StbOtaProblem.dc_metrics` (the pre-screen) use."""
    supply = [o for o in ops if o.inst in supply_devices]
    supply_ok = len(supply) == len(supply_devices) and all(o.id is not None for o in supply)
    return sum(abs(o.id) for o in supply if o.id is not None) * vdd if supply_ok else None


def stb_ota_metrics(
    data: dict,
    *,
    devices: list[str],
    bias_devices: list[str],
    supply_devices: list[str],
    vdd: float,
    gain_key: str = "loopGain",
    widen_cap_hz: float = 5e12,
) -> dict[str, float] | None:
    """gain / GBW / phase margin / power (+ per-device diagnostics) from a
    closed-loop `stb` run's parsed PSF.

    Four return shapes:

    - **healthy** -- the loop gain reached unity; `gbw` is the real UGF.
    - ``{"_widen": True}`` -- ``|T| >= 1`` at DC but no unity crossing below
      the top of the sweep (which is still ``< widen_cap_hz``). The caller
      should re-simulate with a wider `stb` stop and try again.
    - **no-UGF** -- the loop has no usable unity-gain frequency (dead bias
      point, or still no crossing after widening to the cap) but the DC loop
      gain and supply operating point *are* readable. Completed, not
      abandoned: real `gain` (which fails the `gain >=` constraint) + real
      `power` + `gbw` / `pm` floored to worst-case, so the constraint GP
      learns the region while Ax still sees a block design.
    - ``None`` -- nothing solid (no `stb` trace, or no supply operating
      point).

    - `devices`       : the transistors whose saturation is counted
    - `bias_devices`  : diode refs -- diagnostics only, not the count
    - `supply_devices`: whose ``|id|`` sums to the VDD current for `power`
    """
    stb = measure.stb_response(data, gain_key=gain_key)
    if stb is None:
        near = sorted(k for k in data if "loop" in k.lower() or k.startswith("stb"))[:12]
        print(term.dim(f"  no `stb` loop gain ({gain_key!r} trace absent); "
                       f"stb-ish keys: {near or sorted(data)[:12]} -- check "
                       f"spectre_extra_psf / the trace name"))
        return None

    ops = measure.device_ops(data, devices)
    power = supply_power(ops, supply_devices, vdd)
    diag = _base_diagnostics(ops, measure.device_ops(data, bias_devices))

    lg = measure.loop_gain(stb)

    if lg is None and stb.mag[0] >= 1.0 and stb.freq[-1] < widen_cap_hz:
        print(term.dim(f"  loop gain {stb.mag[0]:.3g} at DC but no unity crossing below "
                       f"{stb.freq[-1]:.3g} Hz -- widening the `stb` sweep"))
        return {"_widen": True}

    if power is None:  # no supply operating point -> nothing solid to report
        got = {o.inst for o in ops if o.inst in supply_devices and o.id is not None}
        print(term.dim(f"  missing operating point for supply device(s) "
                       f"{sorted(set(supply_devices) - got)}"))
        return None

    if lg is None:
        dc = stb.mag[0]
        dc_db = 20.0 * math.log10(dc) if dc > 0 else -300.0
        print(term.dim(f"  loop gain never reaches unity (|T| DC = {dc:.3g}, "
                       f"{dc_db:.1f} dB) -- completing infeasible, gbw/pm floored"))
        return {"gain": dc_db, "gbw": _NO_UGF_GBW, "pm": _NO_UGF_PM, "power": power, **diag}

    return {
        "gain": lg.loop_gain_db,
        "gbw": lg.ugf,
        "pm": lg.phase_margin,
        "power": power,
        # diagnostics -- recorded to the run journal, kept out of Ax by run_campaign.
        "gain_margin": lg.gain_margin,
        **diag,
    }


def _pz_complex_list(data: dict, *, prefix: str, field: str) -> list[complex]:
    """Every `<prefix>_<Pole|Zero>_N:<field>` value in a pz-analysis PSF dict,
    parsed from Spectre's `"(re im)"` string form into `complex`. `field` is
    `"pole"` or `"zero"`; N and the total count vary per operating point, so
    this discovers keys rather than assuming how many there are."""
    out: list[complex] = []
    needle = f":{field}"
    for k, v in data.items():
        if not (k.startswith(prefix) and k.endswith(needle)):
            continue
        try:
            re_s, im_s = str(v).strip().strip("()").split()
            out.append(complex(float(re_s), float(im_s)))
        except ValueError:
            continue
    return out


def pz_metrics(data: dict, *, prefix: str) -> dict[str, float]:
    """Every pole/zero from an aux `pz` analysis's parsed PSF (`prefix` is
    e.g. `"aux_pz1"` -- the `aux_` comes from `SpectreProblem._merge_aux`'s
    prefixing, `pz1` from the analysis's own name in the netlist), plus the
    second-pole / compensation-zero pair an `outcome_constraint` bounds.

    Every pole and zero is recorded individually --
    `pole_<i>_re_hz`/`pole_<i>_im_hz` and `zero_<i>_re_hz`/`zero_<i>_im_hz`,
    `i` = 1.. sorted ascending by magnitude -- not just the two this function
    *selects*. That selection is a heuristic, not a proof:

    - the **second (non-dominant) pole** = poles sorted by magnitude,
      index 1 (0 is the dominant pole).
    - the **Rz-Cc compensation zero** = the smallest-magnitude zero.
      Verified empirically (sweeping `rz` against a real Spectre run) that
      this specific zero is the one that moves with `rz` -- it crosses from
      RHP to LHP right where the classic `1/(Cc*(1/gm2-Rz))` formula
      predicts, while every other zero this circuit has barely moves with
      `rz` at all. That was checked at a handful of `rz` values around the
      box's old default, not exhaustively across the whole search space --
      recording every pole/zero (rather than only the two selected) is
      exactly so a bad selection somewhere else in the box shows up in
      `diagnostics.parquet` / the board's pz plot instead of silently
      mis-scoring a trial.

    `pz_gap_pct` (the metric the `outcome_constraint` actually bounds) is
    the gap between the two, normalized by the second pole's own frequency
    -- scale-invariant across design points, unlike a raw Hz gap that can
    span 1e6..1e9. Best-effort: floors to `_PZ_GAP_BAD_PCT` (never raises,
    never omits a key) when there are fewer than 2 poles or no zeros at all
    -- matches every other aux-metric floor pattern in this codebase : a bad pz read should
    complete the trial infeasible against the constraint, not abandon it.
    """
    poles = sorted(_pz_complex_list(data, prefix=prefix, field="pole"), key=abs)
    zeros = sorted(_pz_complex_list(data, prefix=prefix, field="zero"), key=abs)
    out: dict[str, float] = {}
    for i, p in enumerate(poles, start=1):
        out[f"pole_{i}_re_hz"] = p.real
        out[f"pole_{i}_im_hz"] = p.imag
    for i, z in enumerate(zeros, start=1):
        out[f"zero_{i}_re_hz"] = z.real
        out[f"zero_{i}_im_hz"] = z.imag

    if len(poles) < 2 or not zeros:
        out.update(p2_hz=float("nan"), z_rz_hz=float("nan"),
                    pz_gap_hz=float("nan"), pz_gap_pct=_PZ_GAP_BAD_PCT)
        return out
    p2 = abs(poles[1])
    z_rz = abs(zeros[0])
    gap = abs(z_rz - p2)
    out.update(
        p2_hz=p2,
        z_rz_hz=z_rz,
        pz_gap_hz=gap,
        pz_gap_pct=100.0 * gap / p2 if p2 > 0 else _PZ_GAP_BAD_PCT,
    )
    return out


def cmrr_metrics(data: dict) -> dict[str, float]:
    """`cmrr_db` from the aux pz deck's own `ac` sweep -- see
    `miller_pz_tb.scs`'s comment on why Adm and Acm both come from that one
    shared-source analysis rather than pairing this deck against the
    closed-loop `stb` deck's loop gain. Fixed key names (`aux_ac_freq` /
    `aux_ac_vout_ol` / `aux_ac_vout_cm`), not a `prefix=` param like
    `pz_metrics` -- unlike the pz analysis's name (configurable per-problem
    via `pz_aux_prefix`), this deck's single `ac` analysis and its two
    output nodes are fixed by the netlist itself.

    Takes the magnitude ratio at the sweep's first (lowest) frequency --
    `ac_response`/`gain_bandwidth` already use that point as "DC-ish" gain
    elsewhere, and CMRR here only needs to resolve one point, not chase
    either branch's own poles. Best-effort: floors to `_CMRR_BAD_DB` (never
    raises, never omits the key) when the aux run's `ac` trace is missing or
    Adm reads non-positive -- same reasoning as `pz_metrics`'s floor, a bad
    aux read shouldn't cost the pz/gain reading `_extract_metrics` already
    has from elsewhere. Not (yet) an `outcome_constraint` -- logged so a
    real campaign's spread of values informs a threshold first, matching
    `pz_gap_pct`'s own history (tried as a constraint, dropped again for
    exactly that reason).
    """
    dm = measure.ac_response(data, "aux_ac_freq", "aux_ac_vout_ol")
    cm = measure.ac_response(data, "aux_ac_freq", "aux_ac_vout_cm")
    if not dm or not cm or not cm.mag or dm.mag[0] <= 0:
        return {"cmrr_db": _CMRR_BAD_DB}
    cmrr = 20.0 * math.log10(dm.mag[0] / max(cm.mag[0], 1e-15))
    return {"cmrr_db": min(cmrr, _CMRR_CAP_DB)}


# Op-amp output-noise specs are conventionally quoted at 1kHz (the paper
# that prompted this feature does too) -- also the frequency `noise_metrics`
# reads off the aux `noise1` sweep.
_NOISE_REF_HZ = 1000.0


def psrr_metrics(data: dict) -> dict[str, float]:
    """`psrr_db` from the same aux `ac` sweep `cmrr_metrics` reads -- see
    `miller_pz_tb.scs`'s comment on `I2`/`V1_psrr` (open-loop, VDD-referred
    only). Same `mag[0]` (lowest/~1Hz point) convention as `cmrr_metrics`,
    same floor-on-bad-read reasoning -- but `_PSRR_BAD_DB` sits well below
    any physically real value (unlike `_CMRR_BAD_DB`), since real `psrr_db`
    for this topology can itself go negative (see the netlist comment's
    `w_s2` sweep, +25 to -4 dB) and 0 dB is not a safe "obviously missing"
    marker here. Not (yet) an `outcome_constraint` -- logged first, same as
    `cmrr_db` and `pz_gap_pct` were.
    """
    dm = measure.ac_response(data, "aux_ac_freq", "aux_ac_vout_ol")
    add = measure.ac_response(data, "aux_ac_freq", "aux_ac_vout_psrr")
    if not dm or not add or not add.mag or dm.mag[0] <= 0:
        return {"psrr_db": _PSRR_BAD_DB}
    psrr = 20.0 * math.log10(dm.mag[0] / max(add.mag[0], 1e-15))
    return {"psrr_db": max(min(psrr, _PSRR_CAP_DB), _PSRR_BAD_DB)}


def noise_metrics(
    data: dict, *,
    freq_key: str = "aux_noise1_freq", out_key: str = "aux_noise1_out",
    metric_key: str = "noise_out_v_hz",
) -> dict[str, float]:
    """`<metric_key>` -- total output-referred noise density (V/sqrt(Hz))
    at the point in a `noise1` sweep nearest `_NOISE_REF_HZ` (1kHz). Reuses
    `measure.ac_response` (freq + magnitude) even though noise density
    isn't a complex AC response -- the shape matches, and both are already
    real and positive so `ac_response`'s `abs()` is a no-op. Best-effort:
    floors to `_NOISE_BAD_V_HZ` (never raises, never omits the key) when the
    named trace is missing.

    `freq_key`/`out_key` default to the open-loop aux deck's `noise1`
    (`aux_noise1_freq`/`aux_noise1_out`) -- see `miller_pz_tb.scs`'s comment
    on why that's a proxy for, not the same number as, a closed-loop noise
    spec. Pass the main deck's own `noise1_freq`/`noise1_out` (no `aux_`
    prefix -- see `miller_cl_tb.scs`'s `noise1`) for the closed-loop
    reading instead, with a distinct `metric_key` so both can be logged
    side by side (`StbOtaProblem.noise_cl_enabled`).
    """
    n = measure.ac_response(data, freq_key, out_key)
    if not n or not n.mag:
        return {metric_key: _NOISE_BAD_V_HZ}
    idx = min(range(len(n.freq)), key=lambda i: abs(n.freq[i] - _NOISE_REF_HZ))
    return {metric_key: n.mag[idx]}


# Fraction of the commanded pulse width to wait into each plateau before
# sampling its "settled" reference value -- 0.975 leaves a small margin
# before the next edge while giving the loop as much of the plateau as
# possible to actually settle. Matches the margin validated against the
# reference testbench in Virtuoso (delay=10n,
# width=200n, reference sampled at 205n = delay + 0.975*width).
_SETTLE_MARGIN_FRAC = 0.975


def settling_time_metrics(
    data: dict, *, td: float, width: float, theta_pct: float = 2.0,
) -> dict[str, float]:
    """`settleRise`/`settleFall` (seconds, from each edge's own onset to
    when the trace last leaves a `theta_pct`% band around its settled
    value) from the same closed-loop `tran` step response `sr_metrics`
    reads -- no extra simulation. `td`/`width` are `sr_metrics`' own
    `td`/`width`, so the settle reference points land inside the same
    commanded rising ([0, td+width]) and falling ([td+width, stop]) windows
    `tran_pulse_timing` sized. Floors to `_SETTLE_BAD_S` per edge
    (never raises, never omits either key) when the trace is missing or an
    edge never resolves -- same best-effort pattern as `sr_metrics`.

    Also reports `settleTime`, the worse (larger) of the two -- a real
    settling-time spec is quoted as one number, the worst case over both
    edges, not two -- so this is what `StbOtaProblem.objective` minimizes
    on `Miller`.
    """
    resp = measure.tran_response(data, "OUT")
    if resp is None:
        return {
            "settleRise": _SETTLE_BAD_S, "settleFall": _SETTLE_BAD_S, "settleTime": _SETTLE_BAD_S,
        }
    t_rise_ref = td + _SETTLE_MARGIN_FRAC * width
    t_fall_start = td + width
    settle = measure.settling_time(
        resp, t_rise_start=0.0, t_rise_ref=t_rise_ref,
        t_fall_start=t_fall_start, t_fall_ref=t_fall_start + _SETTLE_MARGIN_FRAC * width,
        theta_pct=theta_pct,
    )
    rise = _SETTLE_BAD_S if settle.t_rise is None else settle.t_rise
    fall = _SETTLE_BAD_S if settle.t_fall is None else settle.t_fall
    return {"settleRise": rise, "settleFall": fall, "settleTime": max(rise, fall)}


def tran_pulse_timing(
    *, cc_pf: float, ibias_ua: float, vstep_v: float,
    margin: float = 10.0, td_frac: float = 0.2,
    td_floor_s: float = 1e-15, width_floor_s: float = 1e-12,
    tau_floor_s: float = 0.0,
) -> dict[str, float]:
    """Size a closed-loop large-signal step-response pulse (`sr_*` netlist
    tokens) from `cc`/`ibias`, instead of a fixed window.

    `cc` and `ibias` each span ~3 orders of magnitude in `Miller`'s
    own boxes, so the slew-limited settling time
    `tau_slew = Cc*vstep/Ibias` spans roughly 15ps to 30us across the search
    space -- no single fixed `tran stop`/pulse `width` is short enough to
    stay cheap at the fast end and long enough to actually observe both
    edges at the slow end. This computes `tau_slew` per trial (from the
    same `cc`/`ibias` BO already proposed) and sizes the window as a
    multiple of it: `width = margin*tau` (room for the slew ramp itself,
    ~tau by construction, plus the exponential settling tail after it),
    `delay = td_frac*tau` (let the DC operating point settle before the
    step), `stop = delay + 2*width` (room for one rising edge, one falling
    edge). `maxstep` is tied to `width` too (`width/200`), so the timestep
    stays fine enough to resolve the edge regardless of tau's absolute
    scale -- a fixed maxstep would be far coarser than the whole transition
    at the fast end and force ~1e6 needless steps at the slow end.

    `tau_floor_s` (default 0, i.e. no floor) lets `StbOtaProblem.evaluate`
    pass in a *second*, independently-derived estimate: `tau = max(tau_slew,
    tau_floor_s)`. This turned out to be necessary, not optional -- checked
    directly against real trials from a live campaign (~60-70% of which
    were flooring `fMax`), `tau_slew` alone is frequently ~2 orders of
    magnitude too small, because it only models the large-signal slew ramp
    and has no idea about the closed loop's own *linear* settling time
    (`~1/(2*pi*gbw)`), which for a low-`gbw` design (any of `Miller`'s
    ~35-order-of-magnitude-wide `w`/`l`/`cc`/`ibias` box, not just extreme
    corners) dominates completely -- one real trial (`gbw`=3.1MHz, a
    perfectly well-damped `pm`=83deg design, not a ringing corner case)
    needed a window ~50x wider than `tau_slew*margin` gave it. `gbw` isn't
    known until *after* the same simulation this window sizes runs, so this
    can only be supplied on a widen-and-resimulate retry, mirroring `stb`'s
    own adaptive-widening pattern -- see `StbOtaProblem.evaluate`.

    Floors keep `delay`/`width` off literal zero at `ibias`'s box edges
    (`tau -> 0`) without materially affecting any real trial.

    `margin=10.0` covers the gap between `tau_slew` and the *actual* slew
    ramp's own completion time (overshoot, a settling tail right after
    slewing ends) -- confirmed against a real Spectre run where a smaller
    margin (4.0) measurably under-sized the window and 6.0 converged (and
    stayed converged at 10/16 too). Bumped from the originally-adopted 6.0
    to the already-validated 10.0 after a live campaign showed ~64% of
    trials still needing the `tau_floor_s` retry below even with margin=6.0
    -- this doesn't fix that (a first-pass, gbw-blind margin can't, see
    `tau_floor_s` above), but it does shrink how often the retry is needed
    at near-zero extra simulation cost (`maxstep = width/200` scales with
    the window, so timestep count stays flat). It does not, and was never
    going to (see `tau_floor_s` above), cover a slow *linear* settle on top
    of that.
    """
    tau = max((cc_pf * 1e-12) * vstep_v / max(ibias_ua * 1e-6, 1e-15), tau_floor_s)
    width = max(margin * tau, width_floor_s)
    delay = max(td_frac * tau, td_floor_s)
    return {
        "sr_vstep": vstep_v,
        "sr_td": delay,
        "sr_width": width,
        "tran_stop": delay + 2.0 * width,
        "sr_maxstep": width / 200.0,
    }


def sr_metrics(
        data: dict, *,
        vcm: float,
        vstep: float,
        td: float,
        width: float
               ) -> dict[str, float]:
    """`sr_rise` / `sr_fall` (10-90% slew rate, V/s) and `fMax` (full-power
    bandwidth, Hz) from the closed-loop `tran` step response added to the
    main deck -- `vcm`/`vstep`/`td`/`width` are the same values used to size
    the stimulus in `tran_pulse_timing`, so the measurement searches exactly
    the commanded rising window (``[0, td+width]``) and falling window
    (``[td+width, stop]``), not an auto-detected one. Floors to
    `_SR_BAD_FMAX` (never raises, never omits a key) when the trace is
    missing or too short to resolve both edges -- matches `pz_metrics`'
    best-effort floor pattern.

    That floor fires for real on a severely underdamped operating point
    (checked against Spectre directly at ~20deg phase margin): `tau` only
    models the slew-limited ramp, not the closed-loop ringing/settling time
    of a near-unstable loop, which is governed by the pole locations
    (~`pm`/`gbw`) instead and can run far longer than any slew estimate,
    no matter how generous `tran_pulse_timing`'s margin -- confirmed
    directly (margin 10 and 20 both still missed the same trace). This is
    fine, not a gap to close: `pm >= 60` is already an `outcome_constraint`,
    so a trial that rings this badly is infeasible regardless of what
    `fMax` reads, and the floor keeps BO from chasing a bogus reading on it
    the same way `_NO_UGF_GBW` already does for a dead `stb` loop.
    """
    resp = measure.tran_response(data, "OUT")
    sr = (
        measure.slew_rate(resp, v_lo=vcm, v_hi=vcm + vstep, t_edge=td + width, vstep=vstep)
        if resp is not None else None
    )
    if sr is None:
        return {"sr_rise": float("nan"), "sr_fall": float("nan"), "fMax": _SR_BAD_FMAX}
    return {"sr_rise": sr.sr_rise, "sr_fall": sr.sr_fall, "fMax": sr.f_max}


class StbOtaProblem(SpectreProblem):
    """`SpectreProblem` for a closed-loop `stb` OTA testbench (`ota5t`,
    `miller`). Metrics come from `stb_ota_metrics`; on top of that this owns
    the **adaptive `stb` sweep**: if the loop gain is still ``>= 1`` at DC but
    hasn't reached unity by the top of the sweep, widen `stb_stop` by
    `stb_stop_factor` and re-simulate, up to `stb_stop_max_hz` (one retry
    with the defaults). A genuinely dead loop (``|T| DC < 1``) is *not*
    retried -- widening can't create a crossing that isn't there.

    A subclass supplies the parameter list, `objective` / `outcome_constraints`,
    `netlist_path`, the device-name maps below, and `_size_params()` (the
    BO-param -> netlist-param transform, e.g. the finger split).
    """

    #: netlist `parameters` token holding the `stb` stop frequency
    stb_stop_param: ClassVar[str] = "stb_stop"
    #: first sweep top; widen by ``*= factor`` until ``>= max`` then give up
    stb_stop_hz: ClassVar[float] = 100e9
    stb_stop_max_hz: ClassVar[float] = 5e12
    stb_stop_factor: ClassVar[float] = 100.0
    #: instance paths inside the subckt instance -- filled in by the subclass
    stb_devices: ClassVar[list[str]]
    stb_bias_devices: ClassVar[list[str]]
    stb_supply_devices: ClassVar[list[str]]
    stb_vdd: ClassVar[float]
    stb_gain_key: ClassVar[str] = "loopGain"

    #: When set, `_extract_metrics` also folds in `pz_metrics` from an aux
    #: `pz` analysis whose own netlist name is this string (e.g. `"pz1"` for
    #: a `pz1 pz ...` statement in `aux_netlist_path`, read back as
    #: `aux_pz1_Pole_N:pole` / `aux_pz1_Zero_N:zero` once `_merge_aux`
    #: prefixes it). `None` (default): no pz metrics, unchanged behavior --
    #: `ota5t` has no pz aux deck and never sets this.
    pz_aux_prefix: ClassVar[str | None] = None

    #: `pz_metrics`' own default, when it can't find >= 2 poles / any zero,
    #: is to floor `pz_gap_pct` at `_PZ_GAP_BAD_PCT` and complete the trial
    #: anyway -- documented reasoning: a bad pz read shouldn't throw away an
    #: otherwise-valid gain/power/pm reading from the (separate) closed-loop
    #: analysis. Set this to abandon the whole trial instead whenever that
    #: floor would fire, on the theory that a GP fit to `pz_gap_pct` sees a
    #: mix of real values (0..~100ish) and a few 1000 outliers, which can
    #: distort the constraint's surrogate everywhere, not just locally --
    #: worth an A/B, not a proven win: in the first pz-constrained campaigns
    #: only ~1% of trials actually hit the floor, so the effect may be small.
    #: `False` by default so nothing changes unless a subclass opts in.
    pz_abandon_on_bad_read: ClassVar[bool] = False

    #: `stb_ota_metrics`'s own no-UGF floor (see its docstring) still
    #: completes the trial with real `gain`/`power` + `gbw`/`pm` floored at
    #: `_NO_UGF_GBW`/`_NO_UGF_PM`, specifically so the `gain >=`/`pm >=`
    #: constraint GP learns the dead region. Set this to abandon the whole
    #: trial instead whenever that floor fires -- symmetric with
    #: `pz_abandon_on_bad_read`, but throws away a real `gain`/`power`
    #: reading to do it (unlike the pz case, where the rest of the trial's
    #: data is unaffected), so leave this off unless a real campaign shows
    #: the floored gbw/pm actually distorting the constraint fit. `False`
    #: by default.
    no_ugf_abandon_on_bad_read: ClassVar[bool] = False

    #: When set, `_extract_metrics` also folds in `cmrr_metrics` from the
    #: aux deck's `ac` sweep (see `miller_pz_tb.scs`'s comment on the `I1`
    #: common-mode instance). Only meaningful when `aux_netlist_path` is a
    #: deck that actually has that `ac` analysis + `I1` -- a separate flag
    #: from `pz_aux_prefix` rather than reusing it, since CMRR and pz are
    #: unrelated measurements that only happen to currently share one aux
    #: deck. `False` by default so nothing changes unless a subclass opts
    #: in -- `ota5t` has no aux deck and never sets this.
    cmrr_enabled: ClassVar[bool] = False

    #: `cmrr_metrics`' own floor (`_CMRR_BAD_DB`) is diagnostic-only --
    #: `cmrr_db` never reaches Ax's objective/outcome_constraints (see
    #: `Run.extra_metric_names`), so abandoning here throws away an
    #: otherwise-good gain/gbw/pm/power/fMax reading purely to fix one
    #: logged column. `False` by default, and there's no expected reason to
    #: flip it.
    cmrr_abandon_on_bad_read: ClassVar[bool] = False

    #: When set, `_extract_metrics` also folds in `psrr_metrics` +
    #: `noise_metrics` from the same aux `ac` sweep (`psrr_db`) and a new
    #: `noise1` analysis (`noise_out_v_hz`) -- see `miller_pz_tb.scs`'s
    #: comment on `I2`/`V1_psrr`/`noise1`. One flag for both since they were
    #: added together as one feature; split it later if a subclass ever
    #: wants one without the other. `False` by default -- `ota5t` never
    #: sets this.
    psrr_noise_enabled: ClassVar[bool] = False

    #: Same reasoning as `cmrr_abandon_on_bad_read` -- `psrr_db` /
    #: `noise_out_v_hz` are diagnostic-only, so abandoning on a bad read
    #: trades a real gain/gbw/pm/power/fMax measurement for a cosmetic fix.
    #: Separate flags (not reusing `psrr_noise_enabled`) since a bad psrr
    #: read and a bad noise read are independent events. `False` by default.
    psrr_abandon_on_bad_read: ClassVar[bool] = False
    noise_abandon_on_bad_read: ClassVar[bool] = False

    #: When set, `_extract_metrics` also folds in `noise_metrics` from the
    #: *main* closed-loop deck's own `noise1` analysis (`noise_cl_v_hz`) --
    #: the actual closed-loop configuration a datasheet noise spec is quoted
    #: against, unlike `noise_out_v_hz` (`psrr_noise_enabled`), which reads
    #: the open-loop aux deck. Independent of `psrr_noise_enabled` (reads
    #: the main deck's `data`, not the aux run's) and kept as a separate
    #: metric/flag rather than replacing `noise_out_v_hz` outright, so one
    #: campaign logs both side by side before the open-loop reading is
    #: retired. `False` by default -- `ota5t` never sets this.
    noise_cl_enabled: ClassVar[bool] = False
    #: Same diagnostic-only reasoning as `noise_abandon_on_bad_read`.
    noise_cl_abandon_on_bad_read: ClassVar[bool] = False

    #: When set (the commanded step amplitude in volts), `_netlist_params`
    #: sizes a large-signal step-response pulse (`sr_*` / `tran_stop`
    #: netlist tokens, see `tran_pulse_timing`) from the trial's own
    #: `cc`/`ibias`, and `_extract_metrics` folds in `sr_metrics` (10-90%
    #: slew rate -> `fMax`, the full-power bandwidth) from the `tran`
    #: analysis this adds to the main closed-loop deck. `None` (default):
    #: no tran/fMax, unchanged behavior -- `ota5t` never sets this.
    sr_vstep: ClassVar[float | None] = None
    #: `tran_pulse_timing`'s own knobs -- see its docstring.
    sr_margin: ClassVar[float] = 10.0
    sr_td_frac: ClassVar[float] = 0.2
    #: `evaluate`'s widen-and-resimulate retry (see its docstring / the
    #: `tau_floor_s` note on `tran_pulse_timing`): how many `1/(2*pi*gbw)`
    #: time constants of linear settling to allow for, and a hard ceiling
    #: on that estimate so a dead/near-dead loop's near-zero `gbw` can't
    #: blow the window up to something absurd (an all-but-unmeasurable loop
    #: is going to end up floored either way -- it's also failing
    #: `pm >= 60`/`gbw >= ...`, so an accurate `fMax` on it isn't needed).
    sr_settle_cycles: ClassVar[float] = 5.0
    sr_tau_cap_s: ClassVar[float] = 1e-4

    #: `sr_metrics`' own floor (`_SR_BAD_FMAX`) -- unlike the others above,
    #: `fMax` *is* the objective, so a floored read directly misleads BO's
    #: search rather than just polluting one logged column or one
    #: constraint's GP. Checked only after `evaluate`'s / `evaluate_batch`'s
    #: own gbw-informed retry has already had its shot (see both methods) --
    #: abandoning before the retry would discard exactly the points that
    #: retry exists to rescue. `False` by default; `Miller` sets
    #: this `True`.
    sr_abandon_on_bad_read: ClassVar[bool] = False

    #: `settling_time_metrics`' own tolerance band -- see its docstring and
    #: `measure.settling_time`. Computed automatically whenever `sr_vstep`
    #: is set (same `tran` trace, no extra flag to keep in sync).
    settle_theta_pct: ClassVar[float] = 2.0
    #: Diagnostic-only, same reasoning as `noise_abandon_on_bad_read` --
    #: `settleRise`/`settleFall` are logged, not (yet) the objective.
    settle_abandon_on_bad_read: ClassVar[bool] = False

    #: When set, `vcm` is *not* a BO parameter -- `_netlist_params` injects
    #: this fixed value into the netlist instead, and `_vcm` (below) is what
    #: every other `vcm`-reading call site in this class uses in place of
    #: `parameters["vcm"]`, which would otherwise `KeyError` the moment `vcm`
    #: stops being one of Ax's declared parameters. `None` (default): `vcm`
    #: is still a real BO parameter and `parameters["vcm"]` is read directly
    #: -- `ota5t` never sets this. `Miller` sets this `0.4`.
    vcm_fixed: ClassVar[float | None] = None

    def _vcm(self, parameters: dict[str, float]) -> float:
        """This trial's `vcm` -- Ax's own value when `vcm` is still a real BO
        parameter (`vcm_fixed is None`), `vcm_fixed` otherwise. `.get(...,
        vcm_fixed)` rather than an `if`/`else` on `vcm_fixed` alone so a
        genuinely-present `parameters["vcm"]` always wins if it's ever there
        (e.g. an old cached/replayed trial dict) -- `vcm_fixed` is the
        fallback, not an override."""
        vcm = parameters.get("vcm", self.vcm_fixed)
        if vcm is None:
            raise ValueError("vcm must be provided when vcm_fixed is unset")
        return vcm

    def _size_params(self, parameters: dict[str, float]) -> dict[str, float]:
        """BO parameters -> netlist `parameters` overrides (finger split, tied
        channel lengths, ...). Default: identity; subclasses override."""
        return dict(parameters)

    def _sr_timing(self, parameters: dict[str, float]) -> dict[str, float]:
        """`tran_pulse_timing` from this trial's own `cc`/`ibias`, plus
        `self._sr_extra_tau` (a `gbw`-informed floor from `evaluate`'s
        retry, 0.0 until/unless one fires -- see `tran_pulse_timing`'s
        `tau_floor_s` note). Reads `cc`/`ibias` fresh from `parameters`
        every call rather than caching the *derived* timing on `self`:
        `evaluate_batch` runs many points concurrently without ever calling
        `evaluate`, so instance state keyed to one point's `cc`/`ibias`
        would be wrong (or unset) for every other point in the same batch
        -- unlike `_stb_stop`, which is the same literal value for every
        point regardless of `cc`/`ibias`, this genuinely varies per point
        and can't be stashed on `self` (though `_sr_extra_tau` itself, a
        single retry-loop-scoped float, safely can -- same caveat as
        `_stb_stop`: `evaluate_batch` never retries, so a batch point that
        would have needed the gbw-informed floor just stays floored)."""
        vstep = self.sr_vstep
        if vstep is None:
            raise ValueError("sr_vstep must be set to compute SR timing")
        return tran_pulse_timing(
            cc_pf=parameters["cc"], ibias_ua=parameters["ibias"],
            vstep_v=vstep, margin=self.sr_margin, td_frac=self.sr_td_frac,
            tau_floor_s=getattr(self, "_sr_extra_tau", 0.0),
        )

    def _netlist_params(self, parameters: dict[str, float]) -> dict[str, float]:
        p = self._size_params(parameters)
        p.setdefault(self.stb_stop_param, getattr(self, "_stb_stop", self.stb_stop_hz))
        if self.vcm_fixed is not None:
            p.setdefault("vcm", self.vcm_fixed)
        if self.sr_vstep is not None:
            t = self._sr_timing(parameters)
            p["sr_vstep"] = t["sr_vstep"]
            p["sr_td"] = t["sr_td"]
            p["sr_width"] = t["sr_width"]
            p["tran_stop"] = t["tran_stop"]
            p["sr_maxstep"] = t["sr_maxstep"]
        return p

    #: `sr_*`/`tran_stop` tokens `_netlist_params` adds for the main deck's
    #: `tran` step -- stripped back out for the aux deck (see
    #: `_aux_netlist_params`), which has no `tran` analysis of its own.
    _SR_TOKENS: ClassVar[tuple[str, ...]] = (
        "sr_vstep", "sr_td", "sr_width", "tran_stop", "sr_maxstep",
    )
    #: The adaptive `stb` sweep limit and the `tran` step's timing are
    #: analysis settings (the sweep limit also carries state between
    #: evaluations) -- not part of the circuit the cache keys on.
    key_exclude: ClassVar[frozenset[str]] = frozenset(
        {"stb_stop", "sr_vstep", "sr_td", "sr_width", "tran_stop", "sr_maxstep"}
    )

    def _aux_netlist_params(self, parameters: dict[str, float]) -> dict[str, float]:
        """Same as `_netlist_params`, minus the `sr_*`/`tran_stop` tokens the
        main closed-loop deck's `tran` step needs. The aux deck (`pz`'s
        open-loop analysis, or any other a subclass adds) doesn't declare
        those tokens, and `render_netlist` raises on an override with no
        matching `parameters` entry to rewrite -- passing them through
        unconditionally would break every aux deck the moment `sr_vstep` is
        set, not just miss a feature."""
        p = self._netlist_params(parameters)
        if self.sr_vstep is not None:
            for key in self._SR_TOKENS:
                p.pop(key, None)
        return p

    #: metric -> the sentinel `_extract_metrics` floors it to when the
    #: measurement doesn't exist (see `floored_metrics`).
    _FLOOR_SENTINELS: ClassVar[dict[str, float]] = {
        "fMax": _SR_BAD_FMAX, "settleTime": _SETTLE_BAD_S, "cmrr_db": _CMRR_BAD_DB,
        "psrr_db": _PSRR_BAD_DB, "noise_out_v_hz": _NOISE_BAD_V_HZ,
        "noise_cl_v_hz": _NOISE_BAD_V_HZ, "pz_gap_pct": _PZ_GAP_BAD_PCT,
    }

    def dc_metrics(self, data: dict) -> dict[str, float]:
        """`power` -- VDD x the supply devices' DC currents, computed exactly
        as `stb_ota_metrics` computes it."""
        ops = measure.device_ops(data, self.stb_devices)
        power = supply_power(ops, self.stb_supply_devices, self.stb_vdd)
        return {} if power is None else {"power": power}

    def floored_metrics(self, outputs: dict[str, float]) -> set[str]:
        """A dead `stb` loop's `gbw`/`pm` (both at their no-UGF sentinels --
        `pm` alone at 0 deg could be a real reading), plus every other metric
        sitting exactly on its bad-read sentinel."""
        out = {m for m, v in self._FLOOR_SENTINELS.items() if outputs.get(m) == v}
        if outputs.get("gbw") == _NO_UGF_GBW and outputs.get("pm") == _NO_UGF_PM:
            out |= {"gbw", "pm"}
        return out

    def _extract_metrics(
        self, data: dict, parameters: dict[str, float] | None = None
    ) -> dict[str, float] | None:
        metrics = stb_ota_metrics(
            data,
            devices=self.stb_devices,
            bias_devices=self.stb_bias_devices,
            supply_devices=self.stb_supply_devices,
            vdd=self.stb_vdd,
            gain_key=self.stb_gain_key,
            widen_cap_hz=self.stb_stop_max_hz,
        )
        if (
            metrics is not None and self.no_ugf_abandon_on_bad_read
            and not metrics.get("_widen") and metrics.get("gbw") == _NO_UGF_GBW
        ):
            return None
        if metrics is not None and self.pz_aux_prefix and not metrics.get("_widen"):
            pz = pz_metrics(data, prefix=f"aux_{self.pz_aux_prefix}")
            if self.pz_abandon_on_bad_read and pz.get("pz_gap_pct") == _PZ_GAP_BAD_PCT:
                return None
            metrics.update(pz)
        if metrics is not None and self.cmrr_enabled and not metrics.get("_widen"):
            cmrr = cmrr_metrics(data)
            if self.cmrr_abandon_on_bad_read and cmrr.get("cmrr_db") == _CMRR_BAD_DB:
                return None
            metrics.update(cmrr)
        if metrics is not None and self.psrr_noise_enabled and not metrics.get("_widen"):
            psrr = psrr_metrics(data)
            if self.psrr_abandon_on_bad_read and psrr.get("psrr_db") == _PSRR_BAD_DB:
                return None
            metrics.update(psrr)
            noise = noise_metrics(data)
            if self.noise_abandon_on_bad_read and noise.get("noise_out_v_hz") == _NOISE_BAD_V_HZ:
                return None
            metrics.update(noise)
        if metrics is not None and self.noise_cl_enabled and not metrics.get("_widen"):
            noise_cl = noise_metrics(
                data, freq_key="noise1_freq", out_key="noise1_out", metric_key="noise_cl_v_hz",
            )
            noise_cl_bad = noise_cl.get("noise_cl_v_hz") == _NOISE_BAD_V_HZ
            if self.noise_cl_abandon_on_bad_read and noise_cl_bad:
                return None
            metrics.update(noise_cl)
        if (
            metrics is not None and self.sr_vstep is not None and not metrics.get("_widen")
            and parameters is not None
        ):
            t = self._sr_timing(parameters)
            metrics.update(sr_metrics(
                data, vcm=self._vcm(parameters), vstep=t["sr_vstep"],
                td=t["sr_td"], width=t["sr_width"],
            ))
            # No settle_abandon_on_bad_read check here -- unlike the other
            # abandon flags above, a bad settle read (like a bad fMax read)
            # only means anything once `evaluate`'s/`evaluate_batch`'s own
            # gbw-informed retry has had its shot; checking here, before
            # that retry ever runs, would return None on the very first
            # (too-narrow-window) pass and skip the retry entirely -- see
            # `sr_abandon_on_bad_read`'s own placement in `evaluate` below.
            metrics.update(settling_time_metrics(
                data, td=t["sr_td"], width=t["sr_width"], theta_pct=self.settle_theta_pct,
            ))
        return metrics

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        self._stb_stop = self.stb_stop_hz
        self._sr_extra_tau = 0.0
        sr_retried = False
        while True:
            metrics = super().evaluate(parameters)
            if metrics is None:
                return metrics
            if metrics.pop("_widen", False):
                self._stb_stop *= self.stb_stop_factor
                print(term.dim(f"  re-simulating with `stb` stop = {self._stb_stop:.3g} Hz"))
                continue
            # fMax floored OR settleTime floored -- either one means the
            # window was too narrow to read the step response, and settle
            # can floor even when fMax itself resolved (settling needs more
            # margin past the step than a 10-90% slew crossing does), so
            # checking fMax alone would miss retrying exactly the trials
            # that matter most now that settleTime is the objective.
            sr_bad = (
                metrics.get("fMax") == _SR_BAD_FMAX or metrics.get("settleTime") == _SETTLE_BAD_S
            )
            if (
                not sr_retried and self.sr_vstep is not None
                and sr_bad and metrics.get("gbw", 0.0) > 0.0
            ):
                # tau_slew alone (a large-signal slew estimate) can be ~2
                # orders of magnitude too small whenever the closed loop's
                # own *linear* settling time dominates instead -- see
                # tran_pulse_timing's tau_floor_s docstring. gbw only
                # exists once this same simulation has actually run, so
                # this can only be a retry, one per trial (not an
                # open-ended loop -- diminishing returns past one, and it's
                # not free: a second full Spectre run).
                tau_linear = self._sr_gbw_tau(metrics["gbw"])
                if tau_linear > self._sr_extra_tau:
                    sr_retried = True
                    self._sr_extra_tau = tau_linear
                    print(term.dim(
                        f"  fMax/settleTime floored -- re-simulating the tran step with a "
                        f"gbw-informed window (tau={tau_linear:.3g}s)"
                    ))
                    continue
            if self.sr_abandon_on_bad_read and metrics.get("fMax") == _SR_BAD_FMAX:
                return None
            if self.settle_abandon_on_bad_read and metrics.get("settleTime") == _SETTLE_BAD_S:
                return None
            return metrics

    def _sr_gbw_tau(self, gbw: float) -> float:
        """`sr_settle_cycles` time constants of the closed loop's own linear
        settling (`~1/(2*pi*gbw)`), capped at `sr_tau_cap_s` -- see
        `tran_pulse_timing`'s `tau_floor_s` docstring for why this exists at
        all. Shared by `evaluate`'s single retry and `evaluate_batch`'s
        per-point one below; not meaningful before `gbw` is known, i.e. not
        callable until after a first simulation pass."""
        return min(self.sr_settle_cycles / (2.0 * math.pi * gbw), self.sr_tau_cap_s)

    def evaluate_batch(
        self, parameters_list: Sequence[dict[str, float]]
    ) -> list[dict[str, float] | None]:
        """`evaluate`'s gbw-informed sr retry has no batch equivalent by
        default (`SpectreProblem.evaluate_batch` never calls `evaluate`) --
        without this override, every point in the parallel Sobol survey
        that needed a wider window than `tau_slew` alone predicts stays
        floored, *not* just some of them the way the sequential BO loop's
        points do (checked directly: a real campaign's survey came back
        with zero usable `fMax` readings at all, `qLogEI`'s BoTorch input
        constructor then hard-erroring on the resulting constant-objective
        column -- "Currently only block designs are supported" -- rather
        than just optimizing badly). One retry per point, batched the same
        way the first pass was, reusing `sr_metrics` directly against the
        retry's own trace (not `_extract_metrics` again -- that would also
        need the aux `pz` deck re-run, and would abandon an otherwise-good
        point's gain/pm/power/pz_gap_pct if `pz_abandon_on_bad_read` fires
        on it having no pz data this second time around)."""
        metrics_list = super().evaluate_batch(parameters_list)
        if self.sr_vstep is None:
            return metrics_list

        retry_idx = [
            i for i, (p, m) in enumerate(zip(parameters_list, metrics_list, strict=True))
            if m is not None and m.get("gbw", 0.0) > 0.0
            and (m.get("fMax") == _SR_BAD_FMAX or m.get("settleTime") == _SETTLE_BAD_S)
        ]
        if not retry_idx:
            return metrics_list
        print(term.dim(
            f"  fMax/settleTime floored on {len(retry_idx)}/{len(metrics_list)} points -- "
            f"re-simulating with a gbw-informed window"
        ))

        retry_params: list[dict[str, float]] = []
        retry_timing: list[dict[str, float]] = []
        for i in retry_idx:
            params = parameters_list[i]
            m = metrics_list[i]
            assert m is not None  # retry_idx is built from `m is not None` above
            t = tran_pulse_timing(
                cc_pf=params["cc"], ibias_ua=params["ibias"], vstep_v=self.sr_vstep,
                margin=self.sr_margin, td_frac=self.sr_td_frac,
                tau_floor_s=self._sr_gbw_tau(m["gbw"]),
            )
            retry_timing.append(t)
            p = self._sim_params(params)
            p.update({k: t[k] for k in self._SR_TOKENS})
            retry_params.append(p)

        retry_dir = self.spectre_work_dir / "sr_retry" if self.spectre_work_dir else None
        retry_results = spectre.simulate_netlists(
            self.netlist_path, retry_params, env=self._env,
            max_workers=self.spectre_workers, work_dir=retry_dir,
            extra_psf=self.spectre_extra_psf,
        )
        for i, t, result in zip(retry_idx, retry_timing, retry_results, strict=True):
            if not result.ok:
                continue  # keep the original (floored) metrics for this point
            m = metrics_list[i]
            assert m is not None  # retry_idx is built from `m is not None` above
            sr = sr_metrics(
                result.data, vcm=self._vcm(parameters_list[i]), vstep=t["sr_vstep"],
                td=t["sr_td"], width=t["sr_width"],
            )
            m.update(sr)
            m.update(settling_time_metrics(
                result.data, td=t["sr_td"], width=t["sr_width"], theta_pct=self.settle_theta_pct,
            ))

        if self.sr_abandon_on_bad_read:
            # Catches every still-floored point, not just the ones the retry
            # above touched -- e.g. gbw <= 0 (dead loop) never entered
            # retry_idx at all, and a retried point whose second Spectre run
            # still came back with no usable trace is still floored too.
            metrics_list = [
                None if m is not None and m.get("fMax") == _SR_BAD_FMAX else m
                for m in metrics_list
            ]
        if self.settle_abandon_on_bad_read:
            metrics_list = [
                None if m is not None and m.get("settleTime") == _SETTLE_BAD_S else m
                for m in metrics_list
            ]
        return metrics_list

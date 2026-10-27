"""Reusable measurements from parsed PSF data.

A `SpectreProblem` subclass composes these in `_extract_metrics` instead of
re-implementing PSF-key lookups, interpolation and operating-point parsing.
Everything here is circuit-agnostic -- the caller supplies the signal names
(``ac_freq``) and device instance paths (``I0.N0``) that are specific to
its testbench.

Input `data` is the merged dict from
`virtuoso_bridge.spectre.parsers.parse_psf_ascii_directory` (plus any
`spectre.simulate_netlist(extra_psf=...)` files): ``ac_<signal>`` for an AC
sweep, ``stb_<signal>`` for a stability analysis, ``dcOpInfo_<inst>:<param>``
for the operating point.

Three analysis families, one function pair each:

* ``ac_response`` -> ``gain_bandwidth``   -- an open-loop |H(f)| sweep
* ``stb_response`` -> ``loop_gain``       -- a closed-loop `stb` loop gain
* ``tran_response`` -> ``slew_rate``      -- a large-signal step response
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass

from bopac.util import interp_crossing, is_empty


def _find_trace(data: dict, suffix: str, *, length: int | None = None):
    """First value whose key ends with ``suffix`` (case-insensitive), optionally
    also matching a given length. PSF keys carry an analysis prefix
    (``stb_loopGain``, ``ac_freq``) so a suffix match is enough.

    Returns the value as-is (currently always a `list` -- both the default
    and `bopac_psf`'s fast (`spectre_fast_psf_parser=True`) parser return
    swept traces as plain lists; a numpy-array representation was tried and
    benchmarked, see git history) rather than copying it into a fresh
    `list` here -- a swept trace can be large, and every caller immediately
    derives its own new sequence from this one (see
    `stb_response`/`tran_response`), so an intermediate full copy would be
    pure overhead regardless of the source's exact type. `hasattr(val,
    "__len__")` (rather than the old `list(val)`/`except TypeError`)
    filters out a scalar (non-swept) value the same way -- a plain `float`
    has no `__len__`, a `list`/numpy array/`str` does -- and stays correct
    if a numpy representation is reintroduced later."""
    want = suffix.lower()
    for key, val in data.items():
        if not key.lower().endswith(want):
            continue
        if not hasattr(val, "__len__"):
            continue
        if len(val) and (length is None or len(val) == length):
            return val
    return None

# Spectre BSIM `region` codes: 0 off, 1 triode/linear, 2 saturation,
# 3 subthreshold, 4 breakdown.
REGION_SATURATION = 2


@dataclass(frozen=True)
class AcResponse:
    freq: list[float]
    mag: list[float]  # |H(f)|, linear


def ac_response(data: dict, freq_key: str, out_key: str) -> AcResponse | None:
    """(freq, |H|) from an AC sweep, or None if either signal is absent/empty."""
    freq = data.get(freq_key)
    out = data.get(out_key)
    if freq is None or out is None or is_empty(freq) or is_empty(out):
        return None
    return AcResponse(list(map(float, freq)), [abs(v) for v in out])


@dataclass(frozen=True)
class GainBandwidth:
    gain_db: float  # 20*log10(|H| at the first sample) -- ~DC gain
    f_3db: float  # -3 dB corner (Hz)
    gbw: float  # A0 * f_3db == single-pole unity-gain frequency (Hz)


def gain_bandwidth(response: AcResponse) -> GainBandwidth | None:
    """DC gain and gain-bandwidth product from a magnitude response.

    GBW is ``A0 * f_3dB`` -- the dominant-pole unity-gain frequency by
    extrapolation, not the literal ``|H| = 1`` crossing (which for a real
    open-loop OTA lands past a feedforward doublet at a nonphysical
    frequency). Needs the sweep only to reach f_3dB. None if the DC gain is
    non-positive or the sweep never drops 3 dB.
    """
    a0 = response.mag[0]
    if a0 <= 0:
        return None
    f_3db = interp_crossing(response.freq, response.mag, a0 / math.sqrt(2))
    if f_3db is None:
        return None
    return GainBandwidth(gain_db=20 * math.log10(a0), f_3db=f_3db, gbw=a0 * f_3db)


# ============================ stability (`stb`) ============================


@dataclass(frozen=True)
class StbResponse:
    freq: list[float]
    mag: list[float]         # |T(f)|, linear (loop gain magnitude)
    phase_deg: list[float]   # angle(T(f)) unwrapped, degrees


def stb_response(
    data: dict, *, gain_key: str = "loopGain", freq_key: str = "freq"
) -> StbResponse | None:
    """(freq, |T|, phase) from a Spectre `stb` analysis' complex ``loopGain``
    trace, or None if it's absent. The netlist also runs `ac`, so the freq
    axis is matched to the loop-gain trace by length (an `stb_`-prefixed
    freq wins if present)."""
    gain = _find_trace(data, gain_key)
    if gain is None:
        return None
    freq = _find_trace(data, f"stb_{freq_key}")
    if freq is None:
        freq = _find_trace(data, freq_key, length=len(gain))
    if freq is None or len(freq) != len(gain):
        return None
    mag = [abs(complex(v)) for v in gain]
    ang = [math.degrees(cmath.phase(complex(v))) for v in gain]
    # unwrap so a crossing search sees a monotone phase, not ±180 jumps
    for i in range(1, len(ang)):
        while ang[i] - ang[i - 1] > 180:
            ang[i] -= 360
        while ang[i] - ang[i - 1] < -180:
            ang[i] += 360
    return StbResponse(freq=[float(f) for f in freq], mag=mag, phase_deg=ang)


@dataclass(frozen=True)
class LoopGain:
    loop_gain_db: float    # 20*log10(|T| at the lowest freq) -- DC loop gain
    ugf: float             # loop unity-gain frequency (|T| = 1), Hz
    phase_margin: float    # 180 + (phase(ugf) - phase(dc)), degrees
    gain_margin: float     # -20*log10(|T|) where the phase has fallen 180 deg


def loop_gain(response: StbResponse) -> LoopGain | None:
    """DC loop gain, unity-gain frequency and phase / gain margin from a
    `stb` loop-gain response. Phase is taken relative to the low-frequency
    value, so it works whether Spectre reports the DC loop phase as ~0 or
    ~180 deg. None if the loop gain never crosses unity in the sweep."""
    mag, ph, freq = response.mag, response.phase_deg, response.freq
    if not mag or mag[0] <= 0:
        return None
    ugf = interp_crossing(freq, mag, 1.0)
    if ugf is None:
        return None

    ph0 = ph[0]
    shift = [p - ph0 for p in ph]  # phase lag from DC, <= 0 for a sane loop

    def _at(x: float, ys: list[float]) -> float:
        j = min(range(len(freq)), key=lambda k: abs(freq[k] - x))
        if 0 < j < len(freq) and freq[j] != freq[j - 1]:
            # clamp to [0, 1]: `j` is the *nearest* sample, which need not
            # bracket x -- linear extrapolation of |T| can go negative.
            w = min(1.0, max(0.0, (x - freq[j - 1]) / (freq[j] - freq[j - 1])))
            return ys[j - 1] * (1 - w) + ys[j] * w
        return ys[j]

    pm = 180.0 + _at(ugf, shift)

    f180 = interp_crossing(freq, shift, -180.0)
    m180 = _at(f180, mag) if f180 is not None else 0.0
    # |T| ~ 0 at the -180 deg crossing -> the loop has effectively infinite
    # gain margin there (and log10(<=0) would raise).
    gm = -20 * math.log10(m180) if m180 > 0 else math.inf

    return LoopGain(loop_gain_db=20 * math.log10(mag[0]), ugf=ugf, phase_margin=pm, gain_margin=gm)


# ============================ transient (`tran`) ============================


@dataclass(frozen=True)
class TranResponse:
    time: list[float]
    out: list[float]


def _find_tran_trace(data: dict, suffix: str):
    """Like `_find_trace`, but also requires "tran" to appear in the key.

    The netlist also runs `stb`/`ac`/`dc`, and unlike `stb_response`'s
    frequency axis (disambiguated from `ac`'s by length), a `tran` voltage
    trace has no reliable length to distinguish it from an identically
    *named* signal (e.g. `OUT`) in those other analyses -- a plain suffix
    match risks silently reading the wrong analysis's data. `_merge_extra_psf`
    prefixes by file stem with dots underscored (`tran.tran.tran` ->
    `tran_tran_<signal>`, mirroring `stb.stb` -> `stb_<signal>`), so
    requiring "tran" in the key is enough to pick the right one out.

    Returns the value as-is, same reasoning as `_find_trace`.
    """
    want = suffix.lower()
    for key, val in data.items():
        kl = key.lower()
        if "tran" not in kl or not kl.endswith(want):
            continue
        if not hasattr(val, "__len__"):
            continue
        if len(val):
            return val
    return None


def tran_response(data: dict, out_key: str, *, time_key: str = "time") -> TranResponse | None:
    """(time, v) from a Spectre `tran` sweep, or None if either signal is
    absent/empty."""
    time = _find_tran_trace(data, time_key)
    out = _find_tran_trace(data, out_key)
    if time is None or out is None or is_empty(time) or is_empty(out):
        return None
    return TranResponse([float(t) for t in time], [float(v) for v in out])


@dataclass(frozen=True)
class SlewRate:
    sr_rise: float   # V/s, positive
    sr_fall: float   # V/s, negative
    f_max: float      # Hz -- full-power bandwidth, min(|sr_rise|,|sr_fall|)/(2*pi*vstep)


def slew_rate(
    response: TranResponse, *, v_lo: float, v_hi: float, t_edge: float, vstep: float,
    lo_frac: float = 0.1, hi_frac: float = 0.9,
) -> SlewRate | None:
    """10-90% slew rate (the industry / Cadence-calculator `slewRate`
    convention -- average slope between the 10% and 90% commanded-step
    levels, not the instantaneous peak `dV/dt`) for a single rising-then-
    falling step response.

    `t_edge` (the commanded fall-onset time) splits the trace into a rising
    search before it and a falling search after; `v_lo`/`v_hi` are the
    pulse's own *commanded* levels (e.g. vcm / vcm+vstep), not the trace's
    own min/max, so overshoot or ringing near the rails doesn't distort the
    10%/90% reference. None if either edge can't be found (e.g. the
    transient window was too short to reach 90%, or too long relative to
    the sampled step for `t_edge` to land between two real samples).
    """
    time, out = response.time, response.out
    lo = v_lo + lo_frac * (v_hi - v_lo)
    hi = v_lo + hi_frac * (v_hi - v_lo)

    rise = [(t, v) for t, v in zip(time, out, strict=True) if t <= t_edge]
    fall = [(t, v) for t, v in zip(time, out, strict=True) if t >= t_edge]
    if len(rise) < 2 or len(fall) < 2:
        return None
    rt, rv = [p[0] for p in rise], [p[1] for p in rise]
    ft, fv = [p[0] for p in fall], [p[1] for p in fall]

    t_lo_r = interp_crossing(rt, rv, lo, log_x=False)
    t_hi_r = interp_crossing(rt, rv, hi, log_x=False)
    t_hi_f = interp_crossing(ft, fv, hi, log_x=False)
    t_lo_f = interp_crossing(ft, fv, lo, log_x=False)
    if (
        t_lo_r is None or t_hi_r is None or t_hi_f is None or t_lo_f is None
        or t_hi_r <= t_lo_r or t_lo_f <= t_hi_f
    ):
        return None

    sr_rise = (hi - lo) / (t_hi_r - t_lo_r)
    sr_fall = (lo - hi) / (t_lo_f - t_hi_f)
    f_max = min(abs(sr_rise), abs(sr_fall)) / (2.0 * math.pi * vstep)
    return SlewRate(sr_rise=sr_rise, sr_fall=sr_fall, f_max=f_max)


def _value_at(time: Sequence[float], values: Sequence[float], t: float) -> float | None:
    """Linearly-interpolated `values` at time `t` -- Cadence calculator's own
    `value(wave time)`. None if `t` falls outside the sampled range."""
    if not time or t < time[0] or t > time[-1]:
        return None
    for i in range(len(time) - 1):
        if time[i] <= t <= time[i + 1]:
            if time[i + 1] == time[i]:
                return values[i]
            frac = (t - time[i]) / (time[i + 1] - time[i])
            return values[i] + frac * (values[i + 1] - values[i])
    return values[-1]


@dataclass(frozen=True)
class SettlingTime:
    t_rise: float | None  # s, duration from the rise's own onset; None if it never settles
    t_fall: float | None  # s, duration from the fall's own onset; None if it never settles


def _settle_abs(
    time: Sequence[float], out: Sequence[float], *, t_init: float, t_final: float, theta_pct: float,
) -> float | None:
    """Cadence calculator `settlingTime(wave, t_init, t, t_final, t, theta)`,
    implemented exactly (not a reinterpretation) so a Python reading and a
    Virtuoso/ADE reading of the same waveform stay cross-checkable -- see
    `settling_time`'s own docstring for why that matters here.

    `v_init`/`v_final` are the waveform's own *sampled* values at `t_init`/
    `t_final` (Cadence's ``g_initType=t``/``g_finalType=t``), not commanded
    levels -- robust to a real DC offset between the commanded step and the
    node actually being read (confirmed empirically: this node's baseline
    sits ~130mV off the commanded pulse levels). Returns the *absolute*
    simulation time of the last crossing of ``|wave - v_final|`` through
    ``maxDeltaY = (theta_pct/100)*|v_final - v_init|`` -- Cadence's own
    algorithm searches from the end backward (an Additional-Information
    ``cross(..., -1, -1)`` call, verified against the real function's
    behavior: shifting `t_init`'s own reference time left/right left the
    result unchanged, and the returned value matched where the trace's
    *last* excursion outside the tolerance band ends, not distinct from a
    "first touch" reading). The caller subtracts its own edge's onset time
    to turn this into a duration -- this function never does, matching the
    real function's own semantics one-for-one.
    """
    v_init = _value_at(time, out, t_init)
    v_final = _value_at(time, out, t_final)
    if v_init is None or v_final is None:
        return None
    max_delta = (theta_pct / 100.0) * abs(v_final - v_init)
    if max_delta <= 0.0 or abs(out[-1] - v_final) >= max_delta:
        return None
    diffs = [abs(v - v_final) for v in out]
    crossing = interp_crossing(list(reversed(time)), list(reversed(diffs)), max_delta, log_x=False)
    return 0.0 if crossing is None else crossing


def settling_time(
    response: TranResponse, *,
    t_rise_start: float, t_rise_ref: float, t_fall_start: float, t_fall_ref: float,
    theta_pct: float = 2.0,
) -> SettlingTime:
    """Rise/fall settling duration (from each edge's own onset to the last
    time the trace leaves a ``theta_pct``% band around its settled value)
    for a rising-then-falling step response -- the `tran`-analysis sibling
    of `slew_rate`, sharing the same trace and edge-timing arguments.

    `t_rise_ref`/`t_fall_ref` are reference times deep into each plateau
    (sampling the settled Y value there, not a commanded level -- see
    `_settle_abs`), analogous to `slew_rate`'s `t_edge` but one per edge
    since settling (unlike a 10-90% slew search) needs a *stable* reference
    on both sides of each transition. `t_rise_start=0` and `t_fall_start` a
    commanded edge time are typical; the two `_ref` times are usually the
    same point (the end of the rise plateau doubling as the fall's `v_init`
    reference) but don't have to be.

    Splits the trace at `t_fall_start` the same way `slew_rate` splits at
    `t_edge` before handing each half to `_settle_abs` -- its own "is the
    *last* sample within tolerance" precheck (Cadence's own algorithm) must
    see each edge's own plateau, not the whole rise-then-fall trace's final
    sample, or a perfectly-settled rise would spuriously fail the precheck
    just because the trace falls again later.

    The two halves overlap by one sample at the split (not a clean `<=`/`>=`
    partition): if `t_fall_start` doesn't land exactly on a sample, a plain
    `>=` filter can leave the fall half's own *first* sample later than
    `t_fall_start` itself, and `_value_at(t_fall_start)` -- needed to sample
    `v_init` right at the fall's own onset -- has nothing to interpolate
    against and returns None, flooring the edge even though the trace is
    fine (confirmed: this is what broke `settleFall` before the fix, with a
    perfectly-linear synthetic trace that should have resolved cleanly).
    """
    time, out = response.time, response.out
    split = next((i for i, t in enumerate(time) if t >= t_fall_start), len(time))
    rise = list(zip(time[: split + 1], out[: split + 1], strict=True))
    fall = list(zip(time[max(split - 1, 0) :], out[max(split - 1, 0) :], strict=True))
    t_rise = (
        _settle_abs(
            [p[0] for p in rise], [p[1] for p in rise],
            t_init=t_rise_start, t_final=t_rise_ref, theta_pct=theta_pct,
        )
        if len(rise) >= 2 else None
    )
    t_fall = (
        _settle_abs(
            [p[0] for p in fall], [p[1] for p in fall],
            t_init=t_fall_start, t_final=t_fall_ref, theta_pct=theta_pct,
        )
        if len(fall) >= 2 else None
    )
    return SettlingTime(
        t_rise=None if t_rise is None else t_rise - t_rise_start,
        t_fall=None if t_fall is None else t_fall - t_fall_start,
    )


@dataclass(frozen=True)
class DeviceOp:
    inst: str
    region: int | None
    id: float | None
    vds: float | None
    vdssat: float | None
    vgs: float | None
    vth: float | None
    gm: float | None
    gds: float | None

    @property
    def in_saturation(self) -> bool:
        return self.region == REGION_SATURATION

    @property
    def sat_margin(self) -> float | None:
        """|Vds| - |Vdssat|: how far past pinch-off (polarity-agnostic).
        Positive with the device in saturation, negative in triode."""
        if self.vds is None or self.vdssat is None:
            return None
        return abs(self.vds) - abs(self.vdssat)

    @property
    def gm_id(self) -> float | None:
        if self.gm is None or not self.id:
            return None
        return self.gm / abs(self.id)


def device_ops(data: dict, instances: list[str], *, prefix: str = "dcOpInfo") -> list[DeviceOp]:
    """Operating point for each instance path (e.g. ``"I0.N0"``). Instances
    with no data at all are skipped; individual missing params stay None."""
    ops: list[DeviceOp] = []
    for inst in instances:
        def key(param: str, inst: str = inst) -> float | str | None:
            return data.get(f"{prefix}_{inst}:{param}")

        raw = {p: key(p) for p in ("region", "id", "vds", "vdssat", "vgs", "vth", "gm", "gds")}
        if all(v is None for v in raw.values()):
            continue
        region = raw.pop("region")
        ops.append(
            DeviceOp(
                inst=inst,
                region=int(region) if region is not None else None,
                **{p: (float(v) if v is not None else None) for p, v in raw.items()},
            )
        )
    return ops


@dataclass(frozen=True)
class Saturation:
    n_devices: int
    n_saturated: int
    min_sat_margin: float  # min over devices of |Vds|-|Vdssat|; <0 => some device not pinched off

    @property
    def all_saturated(self) -> bool:
        return self.n_devices > 0 and self.n_saturated == self.n_devices


def saturation(ops: list[DeviceOp]) -> Saturation:
    margins = [o.sat_margin for o in ops if o.sat_margin is not None]
    return Saturation(
        n_devices=len(ops),
        n_saturated=sum(o.in_saturation for o in ops),
        min_sat_margin=min(margins) if margins else math.nan,
    )


def device_diagnostics(ops: list[DeviceOp]) -> dict[str, float]:
    """Flat per-device operating-point dict for logging (one scalar per key):
    ``region_<inst>`` (BSIM region code -- 2 is saturation), ``satmargin_<inst>``
    (|Vds|-|Vdssat|; <0 means not pinched off), ``gmid_<inst>``. Instance dots
    become underscores so the keys are clean column / tag names."""
    out: dict[str, float] = {}
    for o in ops:
        tag = o.inst.replace(".", "_")
        if o.region is not None:
            out[f"region_{tag}"] = float(o.region)
        if o.sat_margin is not None:
            out[f"satmargin_{tag}"] = o.sat_margin
        if o.gm_id is not None:
            out[f"gmid_{tag}"] = o.gm_id
    return out

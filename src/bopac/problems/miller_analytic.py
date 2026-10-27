"""Closed-form stand-in for the real `miller` two-stage OTA problem.

Same 12 parameters, bounds and log scaling as `bopac.problems.miller.Miller`,
same measurements (`gain` dB, `gbw` Hz, `pm` deg, `power` W, `settleTime` s),
same objective (`-1 * settleTime`) and outcome constraints, but evaluated from
hand-analysis equations in microseconds -- no Spectre. For testing GP
lengthscale priors / dropout BO on something structurally like a circuit
(box-wide dynamic range, a few percent feasible volume, floored measurements
off a cliff) at zero simulation cost. Registered through
`bopac.problems.synthetic.PROBLEMS` as `miller_analytic` (modest roughness)
and `miller_analytic_rough` (more roughness + 3 small hard-fail patches).

Model (VDD 0.8 V, vcm 0.4 V and CL 1 pF as in `miller_cl_tb.scs`, unity
feedback, 150 mV step, 2 % settling band):

- Device: EKV-style inversion coefficient `IC = I / (I0 * W/L)`, `gm/ID =
  1/(n*Ut) * 2 / (1 + sqrt(1 + 4 IC))` with a velocity-saturation factor
  `1 / (1 + 0.6 * (Lv/L) * sqrt(IC)/(1 + sqrt(IC)))` (gm/ID drops at short L),
  `gds = lambda(L) * I`, `lambda(L) = 0.04 / (L + 0.015)` per volt (L in um),
  `vdsat = n Ut (1.5 sqrt(IC + 1/4) + 3/4)`, `Vgs = Vth + n Ut * 2 ln(e^sqrt(IC) - 1)`.
- Currents (fit to ~10k real survey points: `power/VDD/ibias ~ 1.09
  (w_l2/w_tail)^0.62`): total `I = 1.09 ibias (w_l2/w_tail)^0.62`,
  `I_tail = 0.14 I`, `I2 = 0.86 I` (split fitted with the pole constants);
  `power = VDD I`.
- Stage 1 (pair + mirror): `A1 = gm1 / (gds_N2 + gds_P1)`; stage 2 (P2 with
  N4 sink): `A2 = gm2 / (gds_P2 + gds_N4)`; `gain = 20 log10(A1 A2)`.
- Poles/zeros (Miller + nulling resistor): `p1 = 1/(Cc gm2 R1 R2)`,
  `p2 = gm2 Cc / (C1 CL + Cc (C1 + CL))`, `z = 1/(Cc (1/gm2 - Rz))` (RHP for
  `Rz < 1/gm2`), `p3 = 3/(Rz C1)`, mirror pole `gm_mir/Cm` + zero at twice it.
  `gbw`/`pm` from the exact magnitude/phase of that loop gain.
- Settling: second-order closed-loop equivalent from `pm` (exact zeta<->PM map)
  and `gbw`, plus a slew phase with `SR = min(I_tail/Cc, I2/(CL + Cc))`.
- Saturation: per device `margin = Vds - vdsat` (7 core devices, as the real
  `n_saturated`); a device in triode (`margin < 0`) multiplies its `gds`
  (gain collapses smoothly); `margin < -0.6 V`, or a hard-fail patch, is the
  "simulation failed" region.
- Floors, as in `_ota_common`: no unity-gain crossing (or hard fail) gives
  `gbw = 1`, `pm = 0`, `settleTime = 2.02e-5` (what the real runs report there); hard
  fail also `gain = -60`. Those three are reported via `unreliable_metrics`.
- Roughness: low-amplitude seeded sums of sines on the normalised log
  parameters multiply/offset each metric (`roughness` constructor argument;
  0 gives the smooth analytic model).
"""

from __future__ import annotations

import math
from functools import cached_property

import numpy as np

from bopac.problems.base import Problem
from bopac.problems.miller import Miller
from bopac.problems.synthetic import _mc_variance_importance, _normalize_importance

_VDD = 0.8
_VCM = 0.4
_CL0 = 1e-12
_VSTEP = 0.15
_THETA = 0.02
_NUT = 1.3 * 0.0259  # n * kT/q
_N_SLOPE = 1.3
_LV = 0.05  # um, velocity-saturation length
_VTH = {"n": 0.17, "p": 0.221}
_MUCOX = {"n": 300e-6, "p": 150e-6}  # A/V^2
_COX = 2e-14  # F/um^2 (20 fF/um^2)
_C_OV = 0.25e-15  # F/um of width
_C_J = 0.6e-15  # F/um of width

_SETTLE_CAP = 2.4e-5  # s: upper end of the real tran window (real max ~2.4e-5)
# dead loop (gain < 0 dB): real runs report 2.02e-5 s, ~19% of them 2.41e-5 s
_SETTLE_FLOOR = 2.02e-5
_SETTLE_FLOOR_HI = 2.41e-5
_FAIL_GAIN = -60.0
_FAIL_MARGIN = -0.6  # V of triode depth beyond which the sim "fails"

#: calibration constants (fitted against real miller survey data, see module docstring)
_K = {
    "p3": 1.23, "cm": 0.38, "c1": 0.77, "cl": 3.17, "lam": 0.91,
    "gm": 1.23, "set": 1.54, "sr": 0.67, "ft": 0.14,
}

_NAMES = (
    "w_in", "l_in", "w_mir", "l_mir", "w_tail", "l_tail",
    "w_s2", "l_s2", "w_l2", "cc", "rz", "ibias",
)

# zeta -> PM table for the exact 2-pole unity-feedback relation
_ZETA = np.logspace(-2.5, 1.0, 400)
_X = np.sqrt(np.sqrt(1 + 4 * _ZETA**4) - 2 * _ZETA**2)  # wu / wn
_PM_OF_ZETA = np.degrees(np.arctan(2 * _ZETA / _X))
_HASH = np.random.default_rng(77).uniform(1.0, 9.0, 12)
_W_GRID = 2 * np.pi * np.logspace(2.0, 12.5, 700)


class _Dev:
    """Small-signal bundle of one MOS at (W, L, I) -- um, um, A."""

    __slots__ = ("c_d", "c_gs", "gds", "gm", "vdsat", "vgs")

    def __init__(self, kind: str, w: float, length: float, i: float) -> None:
        i0 = 2 * _N_SLOPE * _MUCOX[kind] * 0.0259**2
        ic = max(i / (i0 * w / length), 1e-6)
        sq = math.sqrt(ic)
        gmid = (1 / _NUT) * 2 / (1 + math.sqrt(1 + 4 * ic))
        gmid *= _K["gm"]
        gmid /= 1 + 0.6 * (_LV / length) * sq / (1 + sq)
        self.gm = gmid * i
        lam = _K["lam"] * 0.04 / (length + 0.015)
        self.gds = lam * i
        self.vdsat = _NUT * (1.5 * math.sqrt(ic + 0.25) + 0.75)
        self.vgs = _VTH[kind] + 2 * _NUT * math.log(math.expm1(min(sq, 60.0)) + 1e-12)
        self.c_gs = (2 / 3) * _COX * w * length + _C_OV * w
        self.c_d = _C_J * w + 0.5 * _C_OV * w


def _smooth_field(seed: int, n_terms: int, d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`n_terms` sines, each on a random sparse subset of normalised dims."""
    rng = np.random.default_rng(seed)
    freqs = np.zeros((n_terms, d))
    for k in range(n_terms):
        idx = rng.choice(d, size=3, replace=False)
        freqs[k, idx] = rng.integers(1, 4, size=3) * rng.choice([-1, 1], size=3)
    phases = rng.uniform(0, 2 * np.pi, n_terms)
    amps = rng.normal(size=n_terms)
    amps /= math.sqrt(float((amps**2).sum()) / 2.0)  # unit std over the box
    return freqs, phases, amps


def _eval_field(f: tuple[np.ndarray, np.ndarray, np.ndarray], u: np.ndarray) -> float:
    freqs, phases, amps = f
    return float((amps * np.sin(2 * np.pi * (freqs @ u) + phases)).sum())


def _settle_time(gbw: float, pm: float, sr: float) -> float:
    """Slew + linear settling to `_THETA` of a `_VSTEP` step."""
    zeta = float(np.interp(min(max(pm, 1.0), 89.9), _PM_OF_ZETA, _ZETA))
    wu = 2 * math.pi * gbw
    x = math.sqrt(math.sqrt(1 + 4 * zeta**4) - 2 * zeta**2)
    wn = wu / x
    v_lin = min(_VSTEP, sr / wu)  # amplitude where the linear slope falls below SR
    t_slew = (_VSTEP - v_lin) / sr
    if v_lin <= _THETA * _VSTEP:
        return t_slew
    if zeta < 1:
        t_lin = math.log(v_lin / (_THETA * _VSTEP * math.sqrt(1 - zeta**2))) / (zeta * wn)
    else:
        t_lin = math.log(v_lin / (_THETA * _VSTEP)) / (wn * (zeta - math.sqrt(zeta**2 - 1)))
    return t_slew + max(t_lin, 0.0)


class MillerAnalytic(Problem):
    """See the module docstring. `roughness` scales the sine terms (log-metric
    units: gain +-3r dB, gbw/settle/power*exp(+-r), pm +-15r deg);
    `hard_fail_patches` adds that many small seeded failing patches."""

    name = "miller_analytic"
    parameters = Miller.parameters
    objective = Miller.objective
    outcome_constraints = Miller.outcome_constraints
    #: best feasible `settleTime` found by differential evolution (3 seeds) on the smooth
    #: model; the rough variant is within a few percent of it.
    optimum: float = 3.19e-8
    _ROUGH = 0.05
    _PATCHES = 0

    def __init__(self, roughness: float | None = None, hard_fail_patches: int | None = None,
                 seed: int = 6100) -> None:
        self.roughness = self._ROUGH if roughness is None else roughness
        n_patch = self._PATCHES if hard_fail_patches is None else hard_fail_patches
        self.active_dims: tuple[str, ...] = _NAMES
        self.relevant_dims: dict[str, tuple[str, ...]] = {
            "settleTime": _NAMES, "gbw": _NAMES, "gain": (*_NAMES[:9], "ibias"),
            "power": ("ibias", "w_tail", "w_l2"),
        }
        self._lo = np.array([p.bounds[0] for p in self.parameters])
        self._hi = np.array([p.bounds[1] for p in self.parameters])
        self._fields = [_smooth_field(seed + k, 6, len(_NAMES)) for k in range(4)]
        rng = np.random.default_rng(seed + 99)
        self._patches = [
            (rng.choice(len(_NAMES), size=2, replace=False), rng.uniform(0.1, 0.75, size=2))
            for _ in range(n_patch)
        ]

    def _unit(self, x: np.ndarray) -> np.ndarray:
        """Normalised coordinates: log for all but `ibias` (linear), as scaled."""
        xl = x.copy()
        xl[:-1] = np.log(xl[:-1])
        lo, hi = self._lo.copy(), self._hi.copy()
        lo[:-1], hi[:-1] = np.log(lo[:-1]), np.log(hi[:-1])
        return (xl - lo) / (hi - lo)

    def _in_patch(self, u: np.ndarray) -> bool:
        return any(bool(np.all(np.abs(u[idx] - c) < 0.075)) for idx, c in self._patches)

    def _core(self, x: np.ndarray) -> dict[str, float] | None:
        """Smooth model. `None` = simulation-failure region."""
        w_in, l_in, w_mir, l_mir, w_tail, l_tail, w_s2, l_s2, w_l2, cc_pf, rz_k, ib_ua = x
        cc, rz = cc_pf * 1e-12, rz_k * 1e3
        i_tot = 1.09 * ib_ua * 1e-6 * (w_l2 / w_tail) ** 0.62
        i_tail = _K["ft"] * i_tot
        i2 = (1 - _K["ft"]) * i_tot
        power = _VDD * i_tot
        pair = _Dev("n", w_in, l_in, i_tail / 2)
        mir = _Dev("p", w_mir, l_mir, i_tail / 2)
        tail = _Dev("n", w_tail, l_tail, i_tail)
        s2 = _Dev("p", w_s2, l_s2, i2)
        sink = _Dev("n", w_l2, l_tail, i2)
        # operating point / saturation margins (Vds - vdsat)
        v_tail = _VCM - pair.vgs
        v_o1 = _VDD - s2.vgs
        margins = [
            v_tail - tail.vdsat,
            (v_o1 - v_tail) - pair.vdsat,          # N2
            (_VDD - v_o1) - mir.vdsat,             # P1
            mir.vgs - mir.vdsat,                   # P0 (diode, vsd = vsg)
            (_VDD - _VCM) - s2.vdsat,
            _VCM - sink.vdsat,
            (_VDD - mir.vgs - v_tail) - pair.vdsat,  # N1 (drain on the diode node)
        ]
        min_margin = min(margins)
        if min_margin < _FAIL_MARGIN:
            return None

        def triode(dev: _Dev, m: float) -> float:
            if m >= 0:
                return dev.gds
            d = -m
            return dev.gds * (1 + (d / 0.03) ** 2) + (dev.gm / 10) * math.tanh(d / 0.15)

        g_o1 = triode(pair, margins[1]) + triode(mir, margins[2])
        g_o2 = triode(s2, margins[4]) + triode(sink, margins[5])
        gm1, gm2 = pair.gm, s2.gm
        a0 = (gm1 / g_o1) * (gm2 / g_o2)
        gain_db = 20 * math.log10(a0)

        c1 = _K["c1"] * (pair.c_d + mir.c_d + s2.c_gs + _C_OV * w_s2)
        cl = _CL0 + _K["cl"] * (s2.c_d + sink.c_d)
        cm = mir.c_gs * _K["cm"] + mir.c_d + pair.c_d
        p1 = g_o1 * g_o2 / (cc * gm2 * 1.0)
        p2 = gm2 * cc / (c1 * cl + cc * (c1 + cl))
        z_inv = 1 / gm2 - rz
        zz = 1 / (cc * max(abs(z_inv), 1e-12))
        p3 = _K["p3"] / (max(rz, 1.0) * c1)
        pmir = mir.gm / cm
        w = _W_GRID
        poles = (p1, p2, p3, pmir)
        zeros = (zz, 2 * pmir)
        mag = a0 * np.ones_like(w)
        for pk in poles:
            mag = mag / np.sqrt(1 + (w / pk) ** 2)
        for zk in zeros:
            mag = mag * np.sqrt(1 + (w / zk) ** 2)
        phase = -sum(np.arctan(w / pk) for pk in poles)
        phase = phase + np.arctan(w / (2 * pmir)) + (-1 if z_inv > 0 else 1) * np.arctan(w / zz)
        sr = _K["sr"] * min(i_tail / cc, i2 / (cl + cc))
        out = {"gain": gain_db, "power": power, "sr": sr, "min_margin": min_margin}
        below = np.nonzero(mag < 1.0)[0]
        if a0 <= 1.0 or len(below) == 0 or below[0] == 0:
            out |= {"gbw": 1.0, "pm": 0.0, "settleTime": _SETTLE_FLOOR, "floored": 1.0}
            return out
        j = int(below[0])
        t = (0 - math.log(mag[j - 1])) / (math.log(mag[j]) - math.log(mag[j - 1]))
        wu = math.exp(math.log(w[j - 1]) + t * (math.log(w[j]) - math.log(w[j - 1])))
        ph = float(np.interp(math.log(wu), np.log(w), phase))
        pm = 180.0 + math.degrees(ph)
        gbw = wu / (2 * math.pi)
        pm_c = float(np.clip(pm, 1.0, 150.0))
        settle = min(_K["set"] * _settle_time(gbw, pm, sr), _SETTLE_CAP)
        out |= {"gbw": gbw, "pm": pm_c, "settleTime": settle, "floored": 0.0}
        return out

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        x = np.array([parameters[n] for n in _NAMES], dtype=float)
        u = self._unit(x)
        core = self._core(x)
        floor_t = _SETTLE_FLOOR_HI if (u @ _HASH) % 1.0 < 0.19 else _SETTLE_FLOOR
        if core is not None and core["floored"]:
            core["settleTime"] = floor_t
        if core is None or self._in_patch(u):
            ib = x[-1] * 1e-6
            power = _VDD * 1.09 * ib * (x[8] / x[4]) ** 0.62
            return {"gain": _FAIL_GAIN, "gbw": 1.0, "pm": 0.0, "power": power,
                    "settleTime": floor_t}
        r = self.roughness
        gain, power = core["gain"], core["power"]
        gbw, pm, settle = core["gbw"], core["pm"], core["settleTime"]
        if r > 0:
            f = [_eval_field(fl, u) for fl in self._fields]
            gain += 3 * r * f[0]
            power *= math.exp(0.3 * r * f[3])
            if not core["floored"]:
                gbw *= math.exp(r * f[1])
                pm = float(np.clip(pm + 15 * r * f[2], 1.0, 150.0))
                settle = min(settle * math.exp(r * f[1] - r * f[2]), _SETTLE_CAP)
        return {"gain": gain, "gbw": gbw, "pm": pm, "power": power, "settleTime": settle}

    def unreliable_metrics(self, outputs: dict[str, float]) -> set[str]:
        if outputs.get("gbw", 0.0) <= 1.0:
            return {"gbw", "pm", "settleTime"}
        return set()

    @cached_property
    def importance(self) -> dict[str, float]:
        """MC first-order index of `settleTime` over the normalised box."""
        lo, hi = self._lo.copy(), self._hi.copy()
        lo[:-1], hi[:-1] = np.log(lo[:-1]), np.log(hi[:-1])

        def raw_f(u: np.ndarray) -> float:
            xl = lo + u * (hi - lo)
            xl[:-1] = np.exp(xl[:-1])
            out = self.evaluate(dict(zip(_NAMES, xl.tolist(), strict=True)))
            assert out is not None
            return math.log10(out["settleTime"])

        raw = _mc_variance_importance(raw_f, len(_NAMES), range(len(_NAMES)), seed=5034, n=4000)
        return _normalize_importance(raw, list(_NAMES))


class MillerAnalyticRough(MillerAnalytic):
    """Rougher variant: 3x the sine amplitude plus 3 small hard-fail patches."""

    name = "miller_analytic_rough"
    _ROUGH = 0.15
    _PATCHES = 3


class MillerAnalyticLog(MillerAnalytic):
    """Same circuit model, but the objective is `-1 * log_settleTime` (natural log):
    the raw seconds span 1e-8..2e-5 (failures), which standardising squeezes into a
    near-constant target and leaves the GP at its prior."""

    name = "miller_analytic_log"
    objective = "-1 * log_settleTime"

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        out = super().evaluate(parameters)
        if out is not None:
            out["log_settleTime"] = math.log(out["settleTime"])
        return out

    def unreliable_metrics(self, outputs: dict[str, float]) -> set[str]:
        bad = super().unreliable_metrics(outputs)
        return bad | {"log_settleTime"} if "settleTime" in bad else bad


class MillerAnalyticLogC(MillerAnalytic):
    """Raw `settleTime` objective, but the heavy-tailed constraint metrics are modelled
    on a log scale (`log_power`, `log_gbw`): on raw power the GP is overconfident about
    feasibility, since power spans decades with its limit at the bottom of the range."""

    name = "miller_analytic_logc"
    outcome_constraints = [
        f"log_power <= {math.log(10e-6):.6f}", "gain >= 30", f"log_gbw >= {math.log(10e6):.6f}",
    ]

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        out = super().evaluate(parameters)
        if out is not None:
            out["log_power"] = math.log(out["power"])
            out["log_gbw"] = math.log(max(out["gbw"], 1.0))
        return out

    def unreliable_metrics(self, outputs: dict[str, float]) -> set[str]:
        bad = super().unreliable_metrics(outputs)
        return bad | {"log_gbw"} if "gbw" in bad else bad

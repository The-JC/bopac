"""Miller-compensated two-stage OTA: raw W/L (+ RC compensation) BO.

The plan's headline target circuit (docs/agents/gmid-ae-bo-plan.md S1): a 5T first
stage feeding a PMOS common-source second stage, RC Miller compensation
(Cc + nulling resistor Rz) from OUT back to the stage-1 output. W/L is tied
by role to keep the search tractable:

  - input pair   (N1, N2)   -> (w_in,   l_in)
  - mirror load  (P0, P1)   -> (w_mir,  l_mir)
  - tail         (N0, N3)   -> (w_tail, l_tail)
  - 2nd stage    (P2)       -> (w_s2,   l_s2)
  - 2nd-stg sink (N4)       -> (w_l2,   l_tail)

N4's gate sits on the same `ibias` node as N3 and N0 -- it is the third
leg of that current mirror, so it shares the mirror channel length
`l_tail` (only `w_l2` is free, setting the stage-2 bias current as a
multiple of `ibias`). plus `cc` (pF) / `rz` (kOhm) -- the compensation
knobs, what makes this circuit interesting -- and the tail bias current
`ibias` (uA, mirrored from MNB). 12 parameters, bigger than `ota5t`: the
pole-splitting trade-off is the thing BO / gm/ID / the AE have to get
right. Every knob is O(0.01..50) in its stated unit so the GP stays well
conditioned; the netlist does the rescale (`w=w_in*1e-6`, `c=cc*1e-12`, ...).
The input common mode `vcm` is fixed (`vcm_fixed`, see the class body), not
searched -- see `_ota_common.StbOtaProblem.vcm_fixed`'s docstring.

Same machinery as `Ota5T`: `bopac.sizing.split_fingers` turns the BO total
widths into per-finger width + count, `bopac.problems._ota_common` reads
the closed-loop `stb` testbench (netlists/miller_cl_tb.scs -- unity-gain
feedback through an iprobe) for loop gain -> gain / GBW / phase margin plus
the per-device operating point. `cl` (the load) is a fixed spec in the
netlist, not a BO variable.

An aux deck (netlists/miller_pz_tb.scs -- open-loop, same subckt/sizing)
runs a `pz` analysis alongside every point: `_ota_common.pz_metrics` finds
the second (non-dominant) pole and the Rz-Cc compensation zero and reports
`pz_gap_pct`, the gap between them normalized by the pole's own frequency.
It's logged for every trial (diagnostics.parquet / the board's pz plots)
but not, at the moment, gated on via `outcome_constraints` -- a
`pz_gap_pct <= 30` bound was tried and dropped again; without it BO is free
to satisfy `pm` some other way (e.g. a large `rz` damping the loop
generally, without the zero anywhere near the pole it's nominally there to
cancel), so pz_gap_pct among feasible trials is worth checking as a
diagnostic even though it's no longer enforced.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from ax.api.configs import RangeParameterConfig

from bopac.problems._ota_common import StbOtaProblem
from bopac.sizing import FINGER_UM, split_fingers

_DEFAULT_NETLIST = Path(__file__).parent / "netlists" / "miller_cl_tb.scs"
_PZ_NETLIST = Path(__file__).parent / "netlists" / "miller_pz_tb.scs"

# VDD from the testbench's V1 source (`V1 (VDD 0) vsource dc=800.0m`).
_VDD = 0.8

# The pz analysis's own name in miller_pz_tb.scs (`pz1 pz ...`) --
# StbOtaProblem._extract_metrics reads it back as `aux_pz1_Pole_N:pole` /
# `aux_pz1_Zero_N:zero`.
_PZ_AUX_PREFIX = "pz1"

_FINGER_OF = {
    "w_in": "n_in", "w_mir": "n_mir", "w_tail": "n_tail",
    "w_s2": "n_s2", "w_l2": "n_l2",
}

# Instances inside subckt instance I0 (names from the Virtuoso export --
# N1/N2 input pair, P0/P1 mirror, N0 tail, P2 stage 2, N4 stage-2 sink).
# Core (saturation-counted): the pair, the mirror, the tail, and the second
# stage + its load. N3 is the diode bias ref (diagnostics only). N0 (tail) +
# N4 (2nd-stage sink) carry the whole VDD current.
_STB_GAIN_KEY = "loopGain"
_DEVICES = [
    "I0.N1", "I0.N2", "I0.P0", "I0.P1", "I0.N0", "I0.P2", "I0.N4",
]
_BIAS_DEVICES = ["I0.N3"]
_SUPPLY_DEVICES = ["I0.N0", "I0.N4"]


class Miller(StbOtaProblem):
    name = "miller"
    netlist_path = _DEFAULT_NETLIST
    # "*.noise" -- the main deck's own closed-loop `noise1` (see
    # miller_cl_tb.scs's comment and StbOtaProblem.noise_cl_enabled below).
    spectre_extra_psf = ("*.stb", "*.tran", "*.noise")
    aux_netlist_path = _PZ_NETLIST
    aux_extra_psf = ("*.pz", "*.ac", "*.noise")
    # Bumped for the settleTime/settleRise/settleFall/noise_cl_v_hz addition
    # -- see Problem.cache_version's docstring for why an unbumped version
    # here silently breaks any campaign that re-hits an old cached point.
    cache_version = 2

    stb_devices: ClassVar = _DEVICES
    stb_bias_devices: ClassVar = _BIAS_DEVICES
    stb_supply_devices: ClassVar = _SUPPLY_DEVICES
    stb_vdd: ClassVar = _VDD
    stb_gain_key: ClassVar = _STB_GAIN_KEY
    pz_aux_prefix: ClassVar = _PZ_AUX_PREFIX
    # See _ota_common.cmrr_metrics / miller_pz_tb.scs's `I1` instance --
    # logged as `cmrr_db`, not (yet) an outcome_constraint.
    cmrr_enabled: ClassVar = True
    # See _ota_common.psrr_metrics/noise_metrics / miller_pz_tb.scs's `I2`/
    # `noise1` -- logged as `psrr_db`/`noise_out_v_hz`, not (yet) constraints.
    # `noise_out_v_hz` is open-loop (a proxy); `noise_cl_v_hz` below is the
    # closed-loop reading -- both logged side by side for now, see
    # StbOtaProblem.noise_cl_enabled.
    psrr_noise_enabled: ClassVar = True
    # See _ota_common.noise_metrics / miller_cl_tb.scs's own `noise1` --
    # logged as `noise_cl_v_hz`, not (yet) a constraint.
    noise_cl_enabled: ClassVar = True
    # A/B against the floor-and-complete default -- see StbOtaProblem's
    # docstring on this flag. Abandon (not floor) whenever the aux pz
    # analysis can't find >= 2 poles / any zero.
    pz_abandon_on_bad_read: ClassVar = True
    # `vcm` fixed rather than searched -- see StbOtaProblem's docstring on
    # this flag. 0.4V: mid-rail-ish for the 0.8V supply, comfortable headroom
    # under the sr_vstep step (0.4+0.15 = 0.55V, well clear of VDD).
    vcm_fixed: ClassVar = 0.4
    # Turns on the closed-loop `tran` step response (+ fMax) -- see
    # StbOtaProblem's docstring on this flag. 150mV: large enough to force
    # real slewing without the step's high end (vcm+0.15 = 0.55V) crowding
    # VDD (0.8V), and it's the amplitude the output itself sees too, through
    # the closed loop's unity feedback.
    sr_vstep: ClassVar = 0.15
    # fMax is diagnostic-only now (settleTime is the objective -- see
    # `objective` below), so abandoning on a bad fMax read alone is no
    # longer justified the way it was when fMax was the target; leave it
    # floored-and-completed like the other diagnostic-only metrics instead.
    sr_abandon_on_bad_read: ClassVar = False
    # settleTime *is* the objective now, so a floored read directly
    # misleads BO's search the same way a floored fMax used to -- same
    # reasoning `sr_abandon_on_bad_read` had before the objective switched,
    # moved onto the metric that actually matters now. Checked post-retry,
    # same as fMax was (see StbOtaProblem.evaluate/evaluate_batch).
    settle_abandon_on_bad_read: ClassVar = True

    # Geometry / cc / rz span decades -> log space. Widths in um, cc in pF,
    # rz in kOhm, ibias in uA -- the netlist rescales (`w=w_in*1e-6`,
    # `c=cc*1e-12`, `r=rz*1e3`, `dc=ibias*1e-6`). `rz`'s upper bound was
    # raised from 20 to 100 kOhm -- BO kept saturating the incumbent's `rz`
    # at the old 20 kOhm ceiling, a sign the box itself was capping the
    # search rather than a real optimum sitting there.
    parameters = [
        RangeParameterConfig(name="w_in", bounds=(0.2, 25.0),
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="l_in", bounds=(0.02, 25.0),
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="w_mir", bounds=(0.2, 25.0),
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="l_mir", bounds=(0.02, 25.0),
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="w_tail", bounds=(0.5, 25.0),
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="l_tail", bounds=(0.18, 2.0),
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="w_s2", bounds=(0.2, 25.0),
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="l_s2", bounds=(0.02, 1.0),
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="w_l2", bounds=(0.5, 25.0),
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="cc", bounds=(0.01, 20.0),   # pF
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="rz", bounds=(0.02, 1000.0),   # kOhm
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="ibias", bounds=(0.1, 100.0), parameter_type="float"),  # uA
    ]
    # Minimize settleTime (the worse of settleRise/settleFall, from the
    # closed-loop `tran` step response -- see settling_time_metrics) rather
    # than maximizing fMax: settling time is what a real datasheet spec
    # quotes, and unlike fMax it's also sensitive to ringing/overshoot from
    # a low phase margin, not just slew/bandwidth -- so pm is no longer a
    # separate outcome_constraint below (a low-pm design gets penalized
    # directly through a bad/floored settleTime instead of a hard cutoff).
    # gain/gbw/power stay as floors so BO can't buy a fast settle by
    # collapsing gain or overdriving power. All numeric targets are
    # placeholders -- refine once real runs show what's achievable.
    objective = "-1 * settleTime"
    outcome_constraints = ["power <= 10e-6", "gain >= 30", "gbw >= 10e6"]

    w_finger_um: ClassVar = FINGER_UM

    # bopac names -> the `miller_cl_tb` cellview's design variables (the pcell
    # uses the 5T-OTA labels for the input pair / mirror). Adjust to match
    # your schematic if it differs. Used only by `bopac-maestro`. Bare
    # assignment (no `: ClassVar`) so it overrides the base's plain annotation
    # -- same pattern as `outcome_constraints`.
    maestro_var_names = {
        "w_in": "w_dp", "l_in": "l_dp", "n_in": "n_dp",
        "w_mir": "w_mirror", "l_mir": "l_mirror", "n_mir": "n_mirror",
    }

    def _size_params(self, parameters: dict[str, float]) -> dict[str, float]:
        return split_fingers(parameters, _FINGER_OF, finger_um=self.w_finger_um)

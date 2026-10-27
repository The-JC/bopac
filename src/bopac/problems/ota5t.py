"""Single-stage 5-transistor OTA: Stage 1 of the gm/ID AE+BO plan (raw W/L BO).

W/L is tied by role rather than sized per device, to keep the search space
small for the first working loop:
  - diff pair (M1, M2)           -> (w_dp, l_dp)
  - current-mirror load (M3, M4) -> (w_mirror, l_mirror)
  - tail current source (M5)     -> (w_tail, l_tail)
plus the tail bias current `ibias` (mirrored onto the tail from a
diode-connected reference in the testbench) and the input common mode `vcm`.

BO searches over *total* width. The testbench parameterises each device as
per-finger width `w_*` and finger count `n_*` (device width = `w_* * n_*`),
so `_netlist_params` splits the BO total-width variable into
`n_* = round(W_total / FINGER_UM)` fingers of `w_* = W_total / n_*` each.
Finger count is not a discrete BO variable -- the search space stays
continuous (the gm/ID stages reparametrise total width anyway). The only
cost is small kinks in the objective where the count steps, and those move
S/D parasitics, not gm.

Parameters are in micrometers, not meters: Ax rejects raw-meter bounds
(e.g. 1.8e-7) as numerically too small for a well-conditioned GP. Confirmed
against a real exported point netlist (netlists/ota5t_cl_tb.scs) -- the
parameter names and micrometer convention here match it exactly.

Simulation is via `SpectreProblem` (render netlists/ota5t_cl_tb.scs, run it
through Spectre directly, no live Virtuoso session). The testbench closes
the OTA in unity-gain feedback (OUT -> INn through an `iprobe`) and runs a
`stb` stability analysis; `_extract_metrics` composes `bopac.measure`
helpers over the `stb` loop gain + the dcOpInfo operating point. Because
beta = 1 the loop gain is the open-loop gain directly, and the same
analysis yields the unity-gain frequency and phase margin. The unity-gain
feedback also pins the output DC point (OUT ~ Vcm), which the old
open-loop deck did not -- so `dcOp` converges to a real bias.

`n_saturated` / `min_sat_margin` and the per-device diagnostics ride along
with the real metrics; `run_campaign` records them to `trials.jsonl` /
`diagnostics.parquet` without handing them to Ax. `gain_margin` is a
diagnostic too. Promote any of them to a real constraint via
`outcome_constraints`.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from ax.api.configs import RangeParameterConfig

from bopac.problems._ota_common import StbOtaProblem
from bopac.sizing import FINGER_UM, split_fingers

_DEFAULT_NETLIST = Path(__file__).parent / "netlists" / "ota5t_cl_tb.scs"

# VDD from the testbench's V1 source (`V1 (VDD 0) vsource dc=800.0m`).
_VDD = 0.8

# Netlist finger-count parameter for each width parameter BO searches over.
_FINGER_OF = {"w_dp": "n_dp", "w_mirror": "n_mirror", "w_tail": "n_tail"}

# Devices are instances inside subckt instance I0 (hence `I0.N0`): N0 tail,
# N1/N2 input pair, P0/P1 mirror load. N3 is the diode-connected tail-current
# reference (bias branch) -- watched for the diagnostics only, not the
# `n_saturated` count. The tail carries the whole VDD current.
#
# The `stb` loop-gain trace lands in `data` as `stb_loopGain` (complex) via
# SpectreProblem.spectre_extra_psf -> spectre._merge_extra_psf parsing
# `stb.stb`. Confirmed against a real Spectre run (tests/test_spectre_e2e.py);
# `stb_ota_metrics` prints the keys it *did* see on a miss.
_STB_GAIN_KEY = "loopGain"
_DEVICES = ["I0.N0", "I0.N1", "I0.N2", "I0.P0", "I0.P1"]
_BIAS_DEVICES = ["I0.N3"]
_SUPPLY_DEVICES = ["I0.N0"]


class Ota5T(StbOtaProblem):
    name = "ota5t"
    netlist_path = _DEFAULT_NETLIST
    spectre_extra_psf = ("*.stb",)  # the `stb` loop-gain trace

    stb_devices: ClassVar = _DEVICES
    stb_bias_devices: ClassVar = _BIAS_DEVICES
    stb_supply_devices: ClassVar = _SUPPLY_DEVICES
    stb_vdd: ClassVar = _VDD
    stb_gain_key: ClassVar = _STB_GAIN_KEY
    # Geometry spans decades (0.08 -> 200 um), so search it in log space:
    # the GP sees ~uniform sensitivity per octave instead of a near-flat
    # acquisition surface over most of the box. ibias / vcm stay linear.
    parameters = [
        RangeParameterConfig(name="w_dp", bounds=(0.2, 25.0),
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="l_dp", bounds=(0.02, 1.0),
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="w_mirror", bounds=(0.2, 25.0),
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="l_mirror", bounds=(0.02, 1.0),
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="w_tail", bounds=(0.5, 25.0),
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="l_tail", bounds=(0.18, 2.0),
                             parameter_type="float", scaling="log"),
        RangeParameterConfig(name="ibias", bounds=(0.001, 15), parameter_type="float"),
        RangeParameterConfig(name="vcm", bounds=(0.2, 0.6), parameter_type="float"),
    ]
    # Maximize the loop unity-gain frequency, subject to a power budget, a
    # minimum DC (loop == open-loop) gain and a phase-margin floor. Numeric
    # targets are placeholders -- refine once real runs show what's
    # achievable for this sizing range.
    objective = "gbw"
    outcome_constraints = ["power <= 10e-6", "gain >= 30", "pm >= 55"]

    w_finger_um: ClassVar = FINGER_UM

    def _size_params(self, parameters: dict[str, float]) -> dict[str, float]:
        return split_fingers(parameters, _FINGER_OF, finger_um=self.w_finger_um)

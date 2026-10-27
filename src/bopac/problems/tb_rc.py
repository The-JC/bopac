"""tb_rc testbench: maximize `cost` by sweeping design variables x, y.

Migrated from VirtuosoKit/ax_opt.py. Open the tb_rc Maestro session in
Virtuoso before running a campaign against this problem.
"""

from __future__ import annotations

from ax.api.configs import RangeParameterConfig

from bopac.problems.base import VirtuosoProblem


class TbRc(VirtuosoProblem):
    name = "tb_rc"
    parameters = [
        RangeParameterConfig(name="x", bounds=(-10.0, 10.0), parameter_type="float"),
        RangeParameterConfig(name="y", bounds=(-10.0, 10.0), parameter_type="float"),
    ]
    objective = "cost"  # maximize

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        outputs = self.simulate(parameters)
        if outputs is None or "cost" not in outputs:
            return None
        return outputs

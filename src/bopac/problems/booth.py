"""Synthetic offline problem (Booth function) — no Virtuoso required.

Exercises the full campaign pipeline (Ax loop, run-journal artifacts,
dashboard export, result persistence) without needing a live simulator, and
doubles as a template for new circuit `Problem` implementations.
"""

from __future__ import annotations

from ax.api.configs import RangeParameterConfig

from bopac.problems.base import Problem


class Booth(Problem):
    name = "booth"
    cheap_truth = True  # evaluate() is pure/instant -- safe for conv_rmse_true
    parameters = [
        RangeParameterConfig(name="x1", bounds=(-10.0, 10.0), parameter_type="float"),
        RangeParameterConfig(name="x2", bounds=(-10.0, 10.0), parameter_type="float"),
    ]
    objective = "-1 * booth"

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        x1, x2 = parameters["x1"], parameters["x2"]
        booth = (x1 + 2 * x2 - 7) ** 2 + (2 * x1 + x2 - 5) ** 2
        return {"booth": booth}

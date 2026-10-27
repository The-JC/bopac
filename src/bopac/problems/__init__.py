"""Registry of available optimization problems, keyed by config `problem:` name."""

from __future__ import annotations

from bopac.problems.base import Problem, SpectreProblem, VirtuosoProblem
from bopac.problems.booth import Booth
from bopac.problems.cache import CachedProblem
from bopac.problems.fixed import FixedProblem
from bopac.problems.miller import Miller
from bopac.problems.miller_analytic import (
    MillerAnalytic,
    MillerAnalyticLog,
    MillerAnalyticLogC,
    MillerAnalyticRough,
)
from bopac.problems.ota5t import Ota5T
from bopac.problems.spec import SpecProblem
from bopac.problems.synthetic import PROBLEMS as _SYNTHETIC_PROBLEMS
from bopac.problems.tb_rc import TbRc

PROBLEMS: dict[str, type[Problem]] = {
    "booth": Booth,
    **_SYNTHETIC_PROBLEMS,
    "tb_rc": TbRc,
    "ota5t": Ota5T,
    "miller": Miller,
    "miller_analytic": MillerAnalytic,
    "miller_analytic_rough": MillerAnalyticRough,
    "miller_analytic_log": MillerAnalyticLog,
    "miller_analytic_logc": MillerAnalyticLogC,
    "spec": SpecProblem,
}

__all__ = [
    "PROBLEMS", "CachedProblem", "FixedProblem", "Problem", "SpectreProblem", "VirtuosoProblem",
]

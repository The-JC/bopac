"""Space-filling sampling of a Problem's parameter box.

Used by `run_campaign`'s ``--survey`` step to pick the points that seed the
BO campaign before the ask/tell loop starts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from ax.api.configs import RangeParameterConfig
from torch.quasirandom import SobolEngine


def sobol_points(
    parameters: Sequence[RangeParameterConfig],
    n: int,
    *,
    seed: int | None = None,
    skip: int = 0,
) -> list[dict[str, float]]:
    """Draw ``n`` points from the box spanned by ``parameters`` using a
    scrambled Sobol sequence -- far more even coverage of the space than an
    independent uniform draw at the small ``n`` a simulator survey affords.

    A ``scaling="log"`` parameter is interpolated in log-space (matching how
    Ax itself places the BO acquisition grid there) -- unit-interval draws
    mapped straight onto a linear box would bunch most points in the top
    decade of a parameter meant to span several, defeating the point of a
    space-filling survey for exactly the parameters that need one most.

    Returns a list of ``{param_name: value}`` dicts, each value clamped to
    its declared bounds. Deterministic for a given ``seed``.

    ``skip`` continues the same scrambled sequence: ``sobol_points(p, k,
    seed=s, skip=n)`` is exactly ``sobol_points(p, n + k, seed=s)[n:]``, so an
    adaptive survey that extends itself in batches stays one space-filling
    sequence (and its first ``n`` points match a fixed ``n``-point survey).
    """
    if n <= 0:
        return []
    engine = SobolEngine(dimension=len(parameters), scramble=True, seed=seed)
    if skip > 0:
        engine.fast_forward(skip)
    unit = engine.draw(n).tolist()
    points: list[dict[str, float]] = []
    for row in unit:
        point: dict[str, float] = {}
        for param, u in zip(parameters, row, strict=True):
            lo, hi = param.bounds
            if param.scaling == "log":
                value = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
            else:
                value = lo + u * (hi - lo)
            point[param.name] = min(max(value, lo), hi)
        points.append(point)
    return points

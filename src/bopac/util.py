"""Small dependency-free numeric helpers shared across the codebase."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


def is_empty(x: Any) -> bool:
    """``x is None`` or has no elements -- a numpy-safe stand-in for a bare
    ``not x`` truthiness check. `bopac_psf`'s fast parser
    (`spectre_fast_psf_parser=True`) currently returns a swept PSF trace as
    a plain `list`, same as the default parser -- but a numpy-array
    representation was tried and benchmarked (see git history), and may be
    revisited. `bool(some_array)` raises `ValueError` for any array with
    more than one element ("the truth value of an array ... is
    ambiguous"), so `not x`/`x and ...`/`x if x else ...` would *crash*,
    not just misbehave, the moment `x` can be an array -- using this
    instead costs nothing today and keeps every caller forward-compatible.
    Works identically to a bare truthiness check for `None`, `list`,
    `tuple`, and `str` -- only the array case actually changes behavior."""
    return x is None or len(x) == 0


def interp_crossing(
    x: Sequence[float], y: Sequence[float], target: float, *, log_x: bool = True
) -> float | None:
    """Interpolate the x value where ``y`` first crosses ``target``.

    ``log_x=True`` interpolates in log10(x) -- the right choice when x is a
    decade-spaced frequency axis. Returns None if y never crosses target
    over the sampled range.
    """
    for i in range(len(y) - 1):
        y0, y1 = y[i], y[i + 1]
        if y0 == target:
            return x[i]
        if (y0 - target) * (y1 - target) < 0:
            frac = (target - y0) / (y1 - y0)
            if log_x and x[i] > 0 and x[i + 1] > 0:
                lx = math.log10(x[i]) + frac * (math.log10(x[i + 1]) - math.log10(x[i]))
                return 10**lx
            return x[i] + frac * (x[i + 1] - x[i])
    # An exact hit on the very last sample is only ever seen as `y1` above,
    # where the sign-product test is 0 (not < 0) -- check it separately, or
    # a response that lands exactly on target at the top of the sweep reads
    # as "never crosses" instead of "crosses right at the edge".
    if not is_empty(y) and y[-1] == target:
        return x[-1]
    return None


def value_at(
    x: Sequence[float], y: Sequence[float], target_x: float, *, log_x: bool = True
) -> float | None:
    """Interpolate ``y`` at ``x == target_x`` -- the "read the spec off the
    sweep at one specific frequency" counterpart to `interp_crossing`'s "find
    where it crosses a value". Same `log_x=True` convention (right for a
    decade-spaced AC sweep). `None` if `x` is empty or `target_x` falls
    outside `[x[0], x[-1]]` (extrapolation isn't a sound stand-in for a
    reading the sweep was never asked to cover -- widen the sweep instead).
    """
    if is_empty(x):
        return None
    if target_x <= x[0]:
        return y[0] if target_x == x[0] else None
    if target_x >= x[-1]:
        return y[-1] if target_x == x[-1] else None
    for i in range(len(x) - 1):
        if x[i] <= target_x <= x[i + 1]:
            if x[i] == x[i + 1]:
                return y[i]
            if log_x and x[i] > 0 and x[i + 1] > 0 and target_x > 0:
                lx0, lx1, lxt = math.log10(x[i]), math.log10(x[i + 1]), math.log10(target_x)
                frac = (lxt - lx0) / (lx1 - lx0)
            else:
                frac = (target_x - x[i]) / (x[i + 1] - x[i])
            return y[i] + frac * (y[i + 1] - y[i])
    return None

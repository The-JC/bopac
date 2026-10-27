"""Synthetic offline problems with KNOWN ground truth, for the dropout-BO
MI-selection study (see `docs/agents/dropout-mi-study.md` if present, else
the task that created this module).

Each problem embeds a standard test function of `k` active dimensions into
`D` total dimensions named ``x00..x{D-1}``, each a plain ``[0, 1]`` range
parameter. The *positions* of the active dims among the D are a fixed,
seeded permutation (`_positions`), not simply the first k -- nothing here
(or in any selection/MI code under test) can accidentally favour low
parameter indices. The other D - k dims are read but never used by
`evaluate` -- "no effect", exactly, not "small effect".

Every problem exposes the ground truth the real circuits don't have:

- ``active_dims: tuple[str, ...]`` -- the parameter names the *objective*
  depends on.
- ``relevant_dims: dict[str, tuple[str, ...]]`` -- per metric (objective and
  each constraint), the parameter names that metric actually depends on.
  The dropout node's `spec: uniform` ranks MI against the objective OR a
  constraint, picked at random each step -- precision@k against
  `active_dims` is only meaningful for the objective-ranked steps; the
  constraint-ranked ones need their own (usually much smaller) relevant set.
- ``optimum: float`` -- the known global minimum of the objective metric
  (`evaluate`'s raw value; ``objective = "-1 * f"`` minimizes it, matching
  `Booth`'s convention), for computing simple regret.

All four registered problems are pure numpy, deterministic, and cheap
(microseconds per `evaluate` call) -- no Spectre, no Virtuoso.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import cached_property

import numpy as np
from ax.api.configs import RangeParameterConfig

from bopac.problems.base import Problem

# -- shared machinery ---------------------------------------------------------


def _positions(seed: int, d_total: int, k: int) -> tuple[int, ...]:
    """`k` distinct positions out of `range(d_total)`, from a seeded
    permutation -- not `range(k)`: nothing downstream can assume the active
    dims are the first `k` parameters."""
    rng = np.random.default_rng(seed)
    return tuple(int(i) for i in rng.permutation(d_total)[:k])


def _names(d_total: int) -> list[str]:
    width = len(str(d_total - 1))
    return [f"x{i:0{width}d}" for i in range(d_total)]


def _parameters(d_total: int) -> list[RangeParameterConfig]:
    return [
        RangeParameterConfig(name=n, bounds=(0.0, 1.0), parameter_type="float")
        for n in _names(d_total)
    ]


def _as_vector(parameters: dict[str, float], names: list[str]) -> np.ndarray:
    return np.array([parameters[n] for n in names], dtype=float)


# -- ground-truth importance ---------------------------------------------------
#
# Every problem exposes `importance: dict[str, float]`, normalized to sum 1 --
# the per-dim share of the *objective*'s variance. For the flat-recall sparse
# problems (`Hartmann6D30`, `Hartmann6D12`, `Ackley4D25`) this is exact and
# analytic: `1/k` on each of the k active dims, 0 elsewhere -- by
# construction every active dim there plays an interchangeable role (a
# symmetric sum/embedding of the same base function), so there's no finer
# structure to report. The pinned and dense problems don't have that
# symmetry (one dim dominates, or all 30 differ by a geometric factor), so
# their `importance` is instead a Monte Carlo estimate of each dim's
# first-order Sobol' index (`_mc_variance_importance`, below) -- deterministic
# for a fixed seed, computed once per instance (`functools.cached_property`).


def _mc_variance_importance(
    raw_f: Callable[[np.ndarray], float],
    d_total: int,
    dims: Iterable[int],
    seed: int,
    n: int = 8000,
    bins: int = 20,
) -> dict[int, float]:
    """Rank-binned Monte Carlo estimate of `Var(E[f | x_i])` for each `i` in
    `dims` (a standard, cheap approximation to the first-order Sobol' index
    that avoids a full nearest-neighbor conditional-variance estimator):
    draw `n` uniform points over `[0, 1]^d_total`, evaluate `raw_f` on each,
    then for each queried dim sort the `n` points by that dim's value, split
    the sorted outputs into `bins` equal-size chunks, and take the variance
    of the chunk means. Not normalized -- `_normalize_importance` does that,
    over whichever dims were actually queried (so a problem that only passes
    its active dims doesn't have to also prove the rest are exactly 0 by MC
    noise; `test_inactive_dims_have_no_effect` already proves that
    deterministically for the problems that have inactive dims at all)."""
    rng = np.random.default_rng(seed)
    x = rng.random((n, d_total))
    y = np.array([raw_f(x[j]) for j in range(n)])
    raw: dict[int, float] = {}
    for i in dims:
        order = np.argsort(x[:, i])
        chunks = np.array_split(y[order], bins)
        means = np.array([chunk.mean() for chunk in chunks])
        raw[i] = float(means.var())
    return raw


def _normalize_importance(raw: dict[int, float], names: list[str]) -> dict[str, float]:
    """`{dim index: raw contribution}` -> `{param name: normalized share}`,
    summing to 1 over `raw`'s keys; every other name in `names` gets 0.0."""
    total = sum(raw.values()) or 1.0
    out = dict.fromkeys(names, 0.0)
    for i, v in raw.items():
        out[names[i]] = v / total
    return out


# -- Hartmann-6 (canonical domain already [0, 1]^6) ---------------------------
#
# Same constants as `tests/test_dropout.py`'s `Hartmann30` (Dixon-Szego/
# Surjanovic & Bingham's standard parameterization). Global minimum -3.32237
# at x* = (0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.657300) --
# verified below with a 200-restart L-BFGS-B multistart
# (`scipy.optimize.minimize`, seed 0): best found -3.3223680114454895 at
# [0.20168952, 0.15001067, 0.47687401, 0.27533244, 0.31165162, 0.65730055],
# matching the textbook value to 1e-7.

_H_A = np.array([
    [10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14],
    [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14],
])
_H_P = 1e-4 * np.array([
    [1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
    [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381],
])
_H_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])

#: the known global minimum, to the precision confirmed by the multistart above.
HARTMANN6_MIN = -3.3223680114454895
#: ... and the minimizer, same source.
HARTMANN6_ARGMIN = (0.20168952, 0.15001067, 0.47687401, 0.27533244, 0.31165162, 0.65730055)


def hartmann6(x: np.ndarray) -> float:
    inner = (_H_A * (x[None, :] - _H_P) ** 2).sum(axis=1)
    return float(-(_H_ALPHA * np.exp(-inner)).sum())


# -- Ackley (canonical domain [-32.768, 32.768]^k, global min 0 at the origin) -

_ACKLEY_LO, _ACKLEY_HI = -32.768, 32.768
_ACKLEY_A, _ACKLEY_B, _ACKLEY_C = 20.0, 0.2, 2 * np.pi


def ackley(x: np.ndarray) -> float:
    """Standard Ackley (Surjanovic & Bingham): min 0 at the all-zeros point."""
    n = len(x)
    term1 = -_ACKLEY_A * np.exp(-_ACKLEY_B * np.sqrt(np.sum(x**2) / n))
    term2 = -np.exp(np.sum(np.cos(_ACKLEY_C * x)) / n)
    return float(term1 + term2 + _ACKLEY_A + np.e)


def _unit_to_ackley(u: np.ndarray) -> np.ndarray:
    """[0, 1] -> Ackley's own domain, linearly; u = 0.5 -> x = 0 (the optimum)."""
    return _ACKLEY_LO + u * (_ACKLEY_HI - _ACKLEY_LO)


# -- registered problems ------------------------------------------------------


class Hartmann6D30(Problem):
    """Hartmann-6 (k=6) embedded in D=30 -- D=30, so
    `dropout.resolve_d(30) == 10`.

    Active dims: a fixed seeded permutation of 30 positions, first 6 kept
    (seed 2030, see `_positions`); the other 24 have no effect on either
    metric. Objective `f` = `hartmann6` evaluated at the 6 active dims (raw
    [0, 1] values -- Hartmann-6's canonical domain already matches). Known
    global minimum: `HARTMANN6_MIN` (see above for how it was verified),
    attained at `HARTMANN6_ARGMIN` on the active dims (any value on the
    inactive ones).

    Constraint `c <= 1.5` = the sum of the first two active dims' raw [0, 1]
    values (`relevant_dims["c"]`) -- mild: Monte-Carlo feasible fraction over
    the whole box ~87.5% (`P(U1 + U2 <= 1.5)` for independent uniforms, exact
    `1 - (2 - 1.5)**2 / 2 = 0.875`, confirmed by a 2e6-sample Monte Carlo).
    At `HARTMANN6_ARGMIN` the sum is `0.20169 + 0.15001 = 0.3517`, well
    inside the bound -- the constraint is not binding at the optimum, so the
    constrained optimum equals the unconstrained one.
    """

    name = "hartmann6_d30"
    _D = 30
    _active_idx = _positions(2030, _D, 6)
    parameters = _parameters(_D)
    objective = "-1 * f"
    outcome_constraints = ("c <= 1.5",)
    optimum: float = HARTMANN6_MIN

    def __init__(self) -> None:
        self._names = _names(self._D)
        self.active_dims: tuple[str, ...] = tuple(self._names[i] for i in self._active_idx)
        self.relevant_dims: dict[str, tuple[str, ...]] = {
            "f": self.active_dims,
            "c": self.active_dims[:2],
        }

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        x = _as_vector(parameters, self._names)
        xa = x[list(self._active_idx)]
        return {"f": hartmann6(xa), "c": float(xa[0] + xa[1])}

    @property
    def importance(self) -> dict[str, float]:
        """Flat `1/k` on each active dim, 0 elsewhere -- `hartmann6`'s 6
        active dims are symmetric arguments of one base function (no one of
        them is analytically privileged over the others), so there's no
        finer per-dim structure to report than "equally important, together
        accounting for all of the objective's variance"."""
        k = len(self.active_dims)
        return {n: (1.0 / k if n in self.active_dims else 0.0) for n in self._names}


class Hartmann6D12(Hartmann6D30):
    """Hartmann-6 in D=12 -- same D as `miller`, so `resolve_d(12) == 4 < k`:
    the default dropout budget can never keep every active dim at once, a
    sharper regime than `hartmann6_d30` (d = 10 > k = 6 there). Active-dim
    positions: seed 2012 (independent permutation from `hartmann6_d30`, not
    a sub-selection of it)."""

    name = "hartmann6_d12"
    _D = 12
    _active_idx = _positions(2012, _D, 6)
    parameters = _parameters(_D)


class Ackley4D25(Problem):
    """Ackley (k=4) embedded in D=25. Active dims: seed 2025, 4 of 25
    positions. Each active raw [0, 1] value `u` is mapped linearly to
    Ackley's own domain `[-32.768, 32.768]` (`_unit_to_ackley`); `u = 0.5`
    (the box centre) maps to 0, Ackley's global minimizer, so `optimum = 0`
    is attained at the active dims' midpoint (any value on the 21 inactive
    ones).

    Constraint `c <= 1.5` = sum of the first two active dims' *raw* [0, 1]
    values (not Ackley-rescaled) -- same construction and the same ~87.5%
    feasible fraction as `hartmann6_d30`'s; at the optimum (each active
    `u = 0.5`) the sum is 1.0, comfortably inside the bound.
    """

    name = "ackley4_d25"
    _D = 25
    _active_idx = _positions(2025, _D, 4)
    parameters = _parameters(_D)
    objective = "-1 * f"
    outcome_constraints = ("c <= 1.5",)
    optimum: float = 0.0

    def __init__(self) -> None:
        self._names = _names(self._D)
        self.active_dims: tuple[str, ...] = tuple(self._names[i] for i in self._active_idx)
        self.relevant_dims: dict[str, tuple[str, ...]] = {
            "f": self.active_dims,
            "c": self.active_dims[:2],
        }

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        x = _as_vector(parameters, self._names)
        ua = x[list(self._active_idx)]
        return {"f": ackley(_unit_to_ackley(ua)), "c": float(ua[0] + ua[1])}

    @property
    def importance(self) -> dict[str, float]:
        """Flat `1/k` on each active dim, 0 elsewhere -- same reasoning as
        `Hartmann6D30.importance`: Ackley's 4 active dims are symmetric
        arguments of one base function."""
        k = len(self.active_dims)
        return {n: (1.0 / k if n in self.active_dims else 0.0) for n in self._names}


#: pin strength (see `Hartmann6D30Pinned`) -- ~2-3x hartmann6's own spread
#: over the box (sample std ~0.39 at 50k uniform draws, seed 1; range to its
#: minimum ~3.32) so the pinned dim dominates the objective's variance (its
#: own term contributes std = `_PIN_A * sqrt(1/12)` ~= 2.31, ~6x hartmann6's),
#: without being so large hartmann6's structure vanishes under standardization.
_PIN_A = 8.0
#: the pinned dim's constraint bound -- deliberately binding (not "mild"):
#: the whole point of this problem is a constraint that pins the dim at this
#: boundary. Feasible fraction on this dim alone = exactly 0.5.
_PIN_BOUND = 0.5


class Hartmann6D30Pinned(Problem):
    """The "pinned parameter" scenario: a dim with a strong, monotone effect
    on the objective whose optimal value sits exactly on a constraint
    boundary, so near the optimum its *useful* range is zero width -- yet a
    naive MI-against-the-objective ranking still ranks it top, because MI is
    computed over the *whole* box, not the locally useful range. We suspect
    this is what happens to e.g. `miller`'s `ibias` against its power limit
    constraint (see `docs/configs.md`'s `select: mi_feasible` note).

    Construction: 7 active dims out of D=30 (seed 2031 permutation; the
    first 6 feed `hartmann6`, the 7th -- call it `x_p` -- enters the
    objective *separably and linearly*:

        f(x) = hartmann6(x_hartmann) - _PIN_A * x_p

    `f` strictly decreases in `x_p` (minimizing f -> maximize x_p), so
    without a constraint the "optimal" x_p would run to the box edge (1.0).
    The single outcome constraint `c <= 0.5` is `c := x_p` itself -- so (a)
    it pins x_p at exactly 0.5 (any higher is infeasible; any lower leaves
    `f` strictly worse, since decreasing x_p only ever hurts); and (b) MI
    against this constraint spec is maximal for x_p by construction (c IS
    x_p), satisfying the task's "MI against the constraint spec also picks
    it" requirement for free -- no second constraint needed.

    Because the hartmann and pin terms are additive over disjoint
    coordinates, the constrained optimum factors exactly:

        optimum = hartmann6_min - _PIN_A * _PIN_BOUND
                = -3.3223680114454895 - 8.0 * 0.5 = -7.3223680114454895

    attained at (hartmann6's own argmin on the 6 hartmann dims, x_p = 0.5,
    any value on the 23 inactive dims) -- checked in
    `tests/test_synthetic.py::test_pinned_optimum_on_constraint_boundary`:
    f at that point equals `optimum`; nudging x_p down (more slack) strictly
    raises f; nudging it up by any amount violates `c <= 0.5`.
    """

    name = "hartmann6_d30_pinned"
    _D = 30
    _active_idx = _positions(2031, _D, 7)  # first 6 -> hartmann, 7th -> pinned dim
    parameters = _parameters(_D)
    objective = "-1 * f"
    outcome_constraints = (f"c <= {_PIN_BOUND}",)
    optimum: float = HARTMANN6_MIN - _PIN_A * _PIN_BOUND

    def __init__(self) -> None:
        self._names = _names(self._D)
        self.active_dims: tuple[str, ...] = tuple(self._names[i] for i in self._active_idx)
        self.pinned_dim: str = self.active_dims[-1]
        self.relevant_dims: dict[str, tuple[str, ...]] = {
            "f": self.active_dims,
            "c": (self.pinned_dim,),
        }

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        x = _as_vector(parameters, self._names)
        idx = list(self._active_idx)
        xa, xp = x[idx[:6]], float(x[idx[6]])
        f = hartmann6(xa) - _PIN_A * xp
        return {"f": f, "c": xp}

    @cached_property
    def importance(self) -> dict[str, float]:
        """NOT flat `1/7` -- unlike the other sparse problems, this one's 7
        active dims are deliberately *not* interchangeable: `x_p` enters `f`
        separably and linearly with coefficient `_PIN_A = 8.0`, picked (see
        the class docstring) to be several times `hartmann6`'s own spread,
        specifically so the pin dim dominates the objective's variance. A
        flat `1/7` would hide exactly the asymmetry this problem exists to
        demonstrate, so `importance` instead reuses the same Monte Carlo
        first-order-Sobol' estimator the dense problems use
        (`_mc_variance_importance`, seed 5031, the 7 active dims only -- the
        23 inactive ones are already proven to have literally zero effect by
        `test_inactive_dims_have_no_effect`, so there's no need to spend MC
        budget confirming that statistically too). Measured result: the pin
        dim gets ~97-98% of the normalized share, the 6 hartmann dims split
        the remainder roughly evenly (~0.3-1% each) -- consistent with the
        docstring's own variance estimate (pin std ~2.31 vs. hartmann6's own
        ~0.38, i.e. pin variance ~37x hartmann6's *total*, let alone any one
        of its 6 dims)."""
        idx = list(self._active_idx)

        def raw_f(x: np.ndarray) -> float:
            xa, xp = x[idx[:6]], float(x[idx[6]])
            return hartmann6(xa) - _PIN_A * xp

        raw = _mc_variance_importance(raw_f, self._D, idx, seed=5031)
        return _normalize_importance(raw, self._names)


# -- dense problems: every dim matters -----------------------------------------
#
# Calibration on `hartmann6_d30` (6 of 30 dims active) showed MI dimension
# selection finds the active dims well and slightly beats random. The two
# problems below instead spread importance over all 30 dims -- geometrically
# (`DenseGeoD30`) or flat (`DenseFlatD30`) -- to test whether that alone (not
# a real circuit's other complications) is enough to flip the comparison.
#
# Shared construction for both: a per-dim quadratic bowl centered at a
# seeded point `c`, mildly coupled across adjacent dims by a small 2-D
# rotation (`_ROT_THETA`) -- so this is not a separable sum of independent
# 1-D minimizations -- plus a small cosine ripple that vanishes exactly at
# the center but adds local structure elsewhere (`_RIPPLE`):
#
#     d = x - c
#     y = (d rotated `_ROT_THETA` radians within each of 15 adjacent pairs)
#     f(x) = _SCALE * sum_i w_i * (y_i^2 + _RIPPLE * (1 - cos(2*pi*y_i)))
#
# Both terms of `y_i^2 + _RIPPLE * (1 - cos(2*pi*y_i))` are 0 only at `y_i =
# 0`, i.e. (since the rotation is an invertible 2x2 orthogonal map per pair)
# only at `x = c` -- so `f`'s minimum is 0, attained there, regardless of the
# weights `w_i` (all positive) or which dims are rotated together. Verified
# below (not just argued): an 80-restart `scipy.optimize.minimize`
# (L-BFGS-B, seed per class) multistart over the box finds no point better
# than `f(c) = 0` for either problem, converging to a best value within
# 1e-8 of 0 at a point within 1e-4 of `c` on every dim
# (`test_dense_optimum_matches_multistart`).
#
# A mild constraint `c <= 1.5` = `x00 + x01` (same construction and ~87.5%
# feasible fraction as the other problems' `c`) -- not binding at either
# optimum (`c[0] + c[1]` is comfortably under 1.5 for both seeded center
# vectors, confirmed in the class docstrings below).

_ROT_THETA_GEO = 0.35
_ROT_THETA_FLAT = 0.30
_RIPPLE = 0.15


def _pairs_from_order(order: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Consecutive pairs `(order[0], order[1]), (order[2], order[3]), ...`
    -- a plain function (not a class-body comprehension) because a
    comprehension's body can't see other class-level names in Python 3's
    class scoping."""
    return tuple((int(order[2 * k]), int(order[2 * k + 1])) for k in range(len(order) // 2))


def _rotate_pairs(
    d: np.ndarray, pairs: Iterable[tuple[int, int]], theta: float
) -> np.ndarray:
    """`d`, with each `(a, b)` pair in `pairs` replaced by its image under a
    `theta`-radian 2-D rotation -- the cross-dim coupling both dense
    problems use. An orthogonal map, so `y = 0` iff `d = 0`."""
    y = d.copy()
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    for a, b in pairs:
        da, db = d[a], d[b]
        y[a] = cos_t * da - sin_t * db
        y[b] = sin_t * da + cos_t * db
    return y


class DenseGeoD30(Problem):
    """All 30 dims matter, with geometrically decaying importance -- the
    "spread but skewed" dense counterpart to `hartmann6_d30`'s sparsity.

    Construction: importance ranks `rank_of[i]` (0 = most important) come
    from a seeded permutation of `range(30)` (seed 4030, `_positions`-style
    but over all 30, not a k-subset). Each dim's weight is a geometric decay
    in its own rank: `w_i = r ** rank_of[i]`, `r = 0.82` -- chosen so the
    weights' participation ratio (effective dimension)
    `(sum w)^2 / sum(w^2) ~= 10.06` (computed directly from `r` and the
    rank sequence; not a MC estimate), i.e. "about 10 dims carry most of the
    variance" as the task calibration asked for, on the same D=30 as
    `hartmann6_d30`. Centers `c` (where each dim's bowl is minimized): seeded
    uniform(0.3, 0.7) per dim, seed 4031 (kept off [0, 1]'s edges so the
    ripple's `1 - cos(2*pi*y_i)` has no second zero inside the box -- see
    below). Coupling pairs adjacent *importance ranks* together (rank 0 with
    rank 1, rank 2 with rank 3, ...), so the rotation mixes dims of similar
    importance rather than an arbitrary/index-based pairing.
    `_ROT_THETA_GEO = 0.35` rad, `_RIPPLE = 0.15`, overall scale
    `_SCALE = 1.5` (chosen so `f`'s range over 20000 random points,
    [0.48, 3.73], mean 1.96, std 0.46, is the same order as `hartmann6`'s own
    range over random points, [-2.98, 0], std 0.38 -- regret numbers land on
    comparable scales).

    Optimum: `f(c) = 0` (every `y_i = 0` there). Verified by an 80-restart
    L-BFGS-B multistart (seed 1): best found `3.0e-9` at a point within
    `9.2e-5` of `c` on every dim -- see
    `tests/test_synthetic.py::test_dense_optimum_matches_multistart`.

    `importance`: NOT the construction weights `w_i` themselves (those are
    an input to the formula, not a measurement) -- a Monte Carlo first-order
    Sobol' estimate (`_mc_variance_importance`, seed 5032, all 30 dims),
    normalized to sum 1. Spot-checked against `w_i`: the two rank orderings
    agree on the top 4 dims and correlate at ~0.95 Pearson overall (the
    estimator's bin noise, plus the coupling/ripple terms it also picks up
    that `w_i` alone doesn't predict) -- close enough to confirm the
    construction behaves as intended, while still being an independent
    measurement rather than restating the input by hand.

    Constraint `c <= 1.5` = `x00 + x01`: at the optimum, `c[0] + c[1] ~=
    1.148` (this seed's two centers), comfortably feasible.
    """

    name = "dense_geo_d30"
    _D = 30
    _DECAY = 0.82
    parameters = _parameters(_D)
    objective = "-1 * f"
    outcome_constraints = ("c <= 1.5",)
    optimum: float = 0.0
    _SCALE = 1.5

    _rank_of = np.random.default_rng(4030).permutation(_D)
    _centers = np.random.default_rng(4031).uniform(0.3, 0.7, size=_D)
    _weights = _DECAY ** _rank_of.astype(float)
    _idx_by_rank = np.argsort(_rank_of)
    _pairs: tuple[tuple[int, int], ...] = _pairs_from_order(_idx_by_rank)

    def __init__(self) -> None:
        self._names = _names(self._D)
        # Every dim is active -- see the class docstring.
        self.active_dims: tuple[str, ...] = tuple(self._names)
        self.relevant_dims: dict[str, tuple[str, ...]] = {
            "f": self.active_dims,
            "c": self.active_dims[:2],
        }

    def _raw_f(self, x: np.ndarray) -> float:
        y = _rotate_pairs(x - self._centers, self._pairs, _ROT_THETA_GEO)
        g = y**2 + _RIPPLE * (1 - np.cos(2 * np.pi * y))
        return self._SCALE * float((self._weights * g).sum())

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        x = _as_vector(parameters, self._names)
        return {"f": self._raw_f(x), "c": float(x[0] + x[1])}

    @cached_property
    def importance(self) -> dict[str, float]:
        raw = _mc_variance_importance(self._raw_f, self._D, range(self._D), seed=5032)
        return _normalize_importance(raw, self._names)


class DenseFlatD30(Problem):
    """All 30 dims matter about equally -- the "spread and flat" dense
    counterpart to `hartmann6_d30`'s sparsity, and the sharpest contrast to
    it: no dim is more important than any other, so a perfect MI ranking has
    nothing to exploit that random selection doesn't already get on average.

    Same construction as `DenseGeoD30` (centered rotated bowl + ripple) but
    with every weight equal (`w_i = 1`, i.e. flat): centers `c` seeded
    uniform(0.3, 0.7), seed 4041; coupling pairs a seeded permutation of
    `range(30)` (seed 4042 -- there is no importance rank to pair by here,
    so pairing is over a plain shuffled order instead); `_ROT_THETA_FLAT =
    0.30` rad; `_RIPPLE = 0.15` (same ripple as `DenseGeoD30`); overall
    scale `_SCALE = 0.28` (the flat weights' sum, 30, is ~5.4x
    `DenseGeoD30`'s weight sum of ~5.55 -- `_SCALE` is divided down by
    roughly that ratio from `DenseGeoD30`'s 1.5, so the two dense problems'
    `f` land on comparable scales too: range over 20000 random points
    [0.88, 3.28], mean 2.02, std 0.29).

    Optimum: `f(c) = 0`. Verified the same way as `DenseGeoD30`: an
    80-restart L-BFGS-B multistart (seed 2) finds no point better than
    `4.8e-15` at a point within `1.0e-8` of `c` on every dim.

    `importance`: Monte Carlo first-order Sobol' estimate (seed 5033, same
    estimator as `DenseGeoD30`), normalized to sum 1. Measured: mean exactly
    `1/30` (normalization), std ~0.0078, min/max ~[0.023, 0.052] -- i.e.
    every dim's estimated share is within ~1.5x of `1/30` either way, the
    flat-importance construction behaving as intended (the residual spread
    is the estimator's own bin noise plus the small rotation/ripple
    coupling, not a real difference in importance).

    Constraint `c <= 1.5` = `x00 + x01`: at the optimum, `c[0] + c[1] ~=
    0.870` (this seed's two centers), comfortably feasible.
    """

    name = "dense_flat_d30"
    _D = 30
    parameters = _parameters(_D)
    objective = "-1 * f"
    outcome_constraints = ("c <= 1.5",)
    optimum: float = 0.0
    _SCALE = 0.28

    _centers = np.random.default_rng(4041).uniform(0.3, 0.7, size=_D)
    _pair_order = np.random.default_rng(4042).permutation(_D)
    _pairs: tuple[tuple[int, int], ...] = _pairs_from_order(_pair_order)

    def __init__(self) -> None:
        self._names = _names(self._D)
        self.active_dims: tuple[str, ...] = tuple(self._names)
        self.relevant_dims: dict[str, tuple[str, ...]] = {
            "f": self.active_dims,
            "c": self.active_dims[:2],
        }

    def _raw_f(self, x: np.ndarray) -> float:
        y = _rotate_pairs(x - self._centers, self._pairs, _ROT_THETA_FLAT)
        g = y**2 + _RIPPLE * (1 - np.cos(2 * np.pi * y))
        return self._SCALE * float(g.sum())

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        x = _as_vector(parameters, self._names)
        return {"f": self._raw_f(x), "c": float(x[0] + x[1])}

    @cached_property
    def importance(self) -> dict[str, float]:
        raw = _mc_variance_importance(self._raw_f, self._D, range(self._D), seed=5033)
        return _normalize_importance(raw, self._names)


PROBLEMS: dict[str, type[Problem]] = {
    "hartmann6_d30": Hartmann6D30,
    "hartmann6_d12": Hartmann6D12,
    "ackley4_d25": Ackley4D25,
    "hartmann6_d30_pinned": Hartmann6D30Pinned,
    "dense_geo_d30": DenseGeoD30,
    "dense_flat_d30": DenseFlatD30,
}

__all__ = [
    "HARTMANN6_ARGMIN",
    "HARTMANN6_MIN",
    "PROBLEMS",
    "Ackley4D25",
    "DenseFlatD30",
    "DenseGeoD30",
    "Hartmann6D12",
    "Hartmann6D30",
    "Hartmann6D30Pinned",
    "ackley",
    "hartmann6",
]

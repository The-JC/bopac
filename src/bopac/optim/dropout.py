"""Dropout high-dimensional BO (cBO-style), selected with ``bo: {strategy: dropout}``.

Chen et al., "High-Dimensional Bayesian Optimization for Analog IC Sizing
Based on Dropout and gm/ID Methodology", IEEE TCAD 41(11), 2022, Sec. III-C
(building on Li et al., arXiv:1802.05400). Only the *dropout* half is
implemented here, in the problem's own parameter space; see
`docs/agents/dropout-bo-plan.md` for scope and the deliberate deviations.

Per candidate:

1. pick one spec *c* uniformly from {objective, each outcome constraint};
2. rank all D parameters by the KSG mutual information between x_i and the
   raw measured value of *c* over the completed trials, keep the top d;
3. fit one `SingleTaskGP` per metric (a `ModelListGP`) on those d dims only
   and maximise constrained `qLogExpectedImprovement` over them -- the same
   acqf / constraint handling / output transforms (Winsorize -> BilogY ->
   StandardizeY) as the baseline's Ax MBM node, so the only difference
   between the arms is the dropout itself;
4. copy the other D-d dims from a fill-in source (`pareto`: a random member
   of the non-dominated set over per-spec satisfaction scores; `best`: the
   incumbent; `random`: uniform), plus N(0, fill_noise) in the normalised
   space, clipped to [0, 1].

`d >= D` short-circuits to "fit on every dimension, no fill-in" -- plain
constrained-qLogEI BO through this code path, the control arm.

Wiring: `DropoutNode` is an Ax `ExternalGenerationNode`, so the runner's
`client.get_next_trials()`, batching, survey seeding, `generation_node`
label and journal all work unchanged. Each generated arm's provenance (spec,
selected dims, MI scores, fill source) rides on its `GeneratorRun`'s
`gen_metadata["dropout"]`; `trial_provenance()` turns it into the flat
`dropout_*` columns `RunJournal.trial` writes into `trials.jsonl`.

The numerics below (`normalize`, `rank_by_mi`, `satisfaction_scores`,
`pareto_front`, ...) are pure numpy so they're unit-testable without Ax;
torch / botorch / sklearn are imported lazily inside the functions that need
them.
"""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bopac.optim.convergence import CONV_COLS, pred_columns
from bopac.optim.rng import TORCH_RNG_LOCK, derive_seed

#: Default d = min(_D_MAX, round(_D_FRACTION * D)) -- the paper's d/D ratios
#: (9/25, 7/20, 10/45) sit around 0.35. D=12 -> 4, D=30 -> 10.
_D_FRACTION = 0.35
_D_MAX = 10
#: `select: mi_feasible` ranks on all trials until this many are feasible
_MI_MIN_ROWS = 20
#: below this many trials with every metric measured the objective / constraint GPs have too little
#: to fit; the node then only looks for where a trial can be measured at all (`_explore`)
_EXPLORE_MIN_ROWS = 3

FILLS = ("pareto", "best", "random")
SPECS = ("uniform", "objective")
SELECTS = ("mi", "random", "mi_local", "mi_weighted", "mi_feasible", "mi_paper")
WHEN_INFEASIBLE = ("ei", "pof")
VALIDITIES = ("none", "gp")

#: `trials.jsonl` columns a dropout trial carries (see `trial_provenance`).
#: Strings / ints only -- a list-valued column would break
#: `analysis._read_trials_jsonl`'s numeric coercion. `analysis._META_COLS`
#: lists these so they never leak into the param / metric fallbacks.
PROVENANCE_COLS = (
    "dropout_spec", "dropout_d", "dropout_dims", "dropout_mi", "dropout_fill",
    "dropout_fill_src", "dropout_select", "dropout_acqf",
)

#: Node name -- shows up as `generation_node` in `trials.jsonl` / the board.
NODE_NAME = "Dropout"


@dataclass(frozen=True)
class DropoutConfig:
    """Knobs from the campaign YAML's ``bo: {dropout: {...}}`` block.

    ``d``: dimensions kept per step -- an int, or ``"all"`` (= D, the
    no-dropout control arm). ``None`` (default) resolves to
    ``min(10, round(0.35 * D))``; an int above D is clamped to D.
    ``fill``: ``pareto`` | ``best`` | ``random`` -- where the D-d dropped
    dims come from. ``fill_noise``: sigma of the Gaussian added to copied
    dims, in the [0, 1]-normalised (log-aware) space. ``mi_neighbors``: k of
    the KSG estimator. ``spec``: ``uniform`` (the paper: one spec at random
    from objective + constraints per step) or ``objective`` (always rank
    against the objective). ``select``: ``mi`` (default: top-d by mutual
    information with the chosen spec) or ``random`` (d dims uniformly at
    random from the seeded RNG, no MI computed -- the ablation that asks
    whether MI selection matters or only the fill-in does), or one of the MI
    variants that ask *why* global top-d MI loses to random: ``mi_local``
    (top-d by MI on only the ``mi_local_k`` trials nearest the incumbent),
    ``mi_weighted`` (d dims drawn without replacement with probability
    ``(1 - mi_floor) * MI / sum(MI) + mi_floor / D``, so every dim keeps a
    chance) and ``mi_feasible`` (top-d by MI on the raw-feasible trials only,
    so a dim pinned against a constraint stops scoring high; all trials while
    fewer than ``_MI_MIN_ROWS`` are feasible) and ``mi_paper`` (Chen et al.,
    TCAD 2022: top-d by MI with one scalar FoM, see ``paper_fom``, instead
    of one randomly chosen spec). ``validity``:
    ``none`` (default) or ``gp`` -- also model *whether a trial produces a
    usable result* (a GP on a 0/1 label over every attempted trial:
    abandoned, or completed but missing any objective/constraint metric =
    0) and add "valid >= 0.5" as one more constraint, so constrained qLogEI
    weights each candidate by its predicted chance of not failing. The only
    part of the model that learns from abandoned trials. ``when_infeasible``:
    what to maximise while no complete trial satisfies every constraint --
    ``ei`` (default, as before: constrained qLogEI with a lower-bound stand-in
    for the missing incumbent) or ``pof`` (the log probability of feasibility
    alone, BoTorch's own recommendation for that case; constrained qLogEI
    takes over as soon as one trial is feasible)."""

    d: int | str | None = None
    fill: str = "pareto"
    fill_noise: float = 0.01
    mi_neighbors: int = 3
    spec: str = "uniform"
    select: str = "mi"
    mi_local_k: int = 100
    mi_floor: float = 0.25
    validity: str = "none"
    when_infeasible: str = "ei"

    def __post_init__(self) -> None:
        d = self.d
        if d is not None and not (
            (isinstance(d, int) and not isinstance(d, bool) and d >= 1) or d == "all"
        ):
            raise ValueError(f"dropout.d must be a positive int, 'all' or omitted, not {d!r}")
        if self.fill not in FILLS:
            raise ValueError(f"dropout.fill must be one of {list(FILLS)}, not {self.fill!r}")
        if not (isinstance(self.fill_noise, (int, float)) and self.fill_noise >= 0):
            raise ValueError(f"dropout.fill_noise must be >= 0, not {self.fill_noise!r}")
        if not (isinstance(self.mi_neighbors, int) and self.mi_neighbors >= 1):
            raise ValueError(f"dropout.mi_neighbors must be an int >= 1, not {self.mi_neighbors!r}")
        if self.spec not in SPECS:
            raise ValueError(f"dropout.spec must be one of {list(SPECS)}, not {self.spec!r}")
        if self.select not in SELECTS:
            raise ValueError(
                f"dropout.select must be one of {list(SELECTS)}, not {self.select!r}"
            )
        if not (isinstance(self.mi_local_k, int) and self.mi_local_k > self.mi_neighbors + 1):
            raise ValueError(
                f"dropout.mi_local_k must be an int > mi_neighbors + 1, not {self.mi_local_k!r}"
            )
        if not (isinstance(self.mi_floor, (int, float)) and 0 <= self.mi_floor <= 1):
            raise ValueError(f"dropout.mi_floor must be in [0, 1], not {self.mi_floor!r}")
        if self.when_infeasible not in WHEN_INFEASIBLE:
            raise ValueError(
                f"dropout.when_infeasible must be one of {list(WHEN_INFEASIBLE)}, "
                f"not {self.when_infeasible!r}"
            )
        if self.validity not in VALIDITIES:
            raise ValueError(
                f"dropout.validity must be one of {list(VALIDITIES)}, not {self.validity!r}"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> DropoutConfig:
        if not data:
            return cls()
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        unknown = set(data) - known
        if unknown:
            raise ValueError(
                f"unknown bo.dropout config keys {sorted(unknown)}; expected {sorted(known)}"
            )
        return cls(**data)

    def resolve_d(self, n_dims: int) -> int:
        if self.d is None:
            return max(1, min(_D_MAX, round(_D_FRACTION * n_dims), n_dims))
        if self.d == "all":
            return n_dims
        return min(int(self.d), n_dims)

    @property
    def label(self) -> str:
        """Short tag for the strategy name, e.g. ``d4:pareto`` / ``dauto:best``."""
        d = "auto" if self.d is None else str(self.d)
        tag = f"d{d}:{self.fill}"
        if self.select != "mi":
            tag = f"{tag}:{self.select}"
        return tag if self.validity == "none" else f"{tag}:valid"


# -- pure numerics ------------------------------------------------------------


@dataclass(frozen=True)
class Space:
    """Search-space box, in the order the columns of every `U` matrix use."""

    names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    log: np.ndarray  # bool per dim

    def _lohi(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.where(self.log, np.log(np.maximum(self.lower, 1e-300)), self.lower)
        hi = np.where(self.log, np.log(np.maximum(self.upper, 1e-300)), self.upper)
        return lo, hi

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Raw parameter values -> [0, 1] (log-space for log-scaled dims)."""
        x = np.asarray(x, dtype=float)
        lo, hi = self._lohi()
        z = np.where(self.log, np.log(np.maximum(x, 1e-300)), x)
        span = np.where(hi > lo, hi - lo, 1.0)
        return np.clip((z - lo) / span, 0.0, 1.0)

    def denormalize(self, u: np.ndarray) -> np.ndarray:
        """[0, 1] -> raw values, clipped into the box (float error at the
        edge of a log dim otherwise trips Ax's out-of-bounds check)."""
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        lo, hi = self._lohi()
        z = lo + u * (hi - lo)
        x = np.where(self.log, np.exp(z), z)
        return np.clip(x, self.lower, self.upper)


@dataclass(frozen=True)
class Constraint:
    metric: str
    geq: bool      # True: metric >= bound; False: metric <= bound
    bound: float

    def violation(self, y: np.ndarray) -> np.ndarray:
        """>= 0; 0 where satisfied."""
        y = np.asarray(y, dtype=float)
        v = (self.bound - y) if self.geq else (y - self.bound)
        return np.maximum(v, 0.0)


def rank_by_mi(
    u: np.ndarray,
    y: np.ndarray,
    d: int,
    *,
    n_neighbors: int = 3,
    rng: np.random.Generator,
) -> tuple[list[int], np.ndarray]:
    """Top-``d`` dims of ``U`` (N x D) by KSG mutual information with ``y``,
    most informative first, plus the per-dim MI scores (length D). Ties
    (e.g. all-zero MI for a constant ``y``) break randomly, not by column
    order. With too few points for the estimator, every score is 0 and the
    pick is uniformly random."""
    u = np.asarray(u, dtype=float)
    y = np.asarray(y, dtype=float)
    n, n_dims = u.shape
    d = max(1, min(d, n_dims))
    if n > n_neighbors + 1 and np.ptp(y) > 0:
        from sklearn.feature_selection import mutual_info_regression

        scores = mutual_info_regression(
            u, y, n_neighbors=n_neighbors,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        scores = np.maximum(np.asarray(scores, dtype=float), 0.0)
    else:
        scores = np.zeros(n_dims)
    tiebreak = rng.random(n_dims)
    order = np.lexsort((tiebreak, -scores))  # primary key last: -scores
    return [int(i) for i in order[:d]], scores


def satisfaction_scores(
    ys: dict[str, np.ndarray], obj_metric: str, obj_sign: float, constraints: Sequence[Constraint],
) -> np.ndarray:
    """The paper's per-spec q_c (eq. 8), all oriented "higher is better":
    the objective as-is (times its sign), each constraint as its slack
    clipped at the threshold (``-violation``, so 0 once satisfied). N x (1+k)."""
    cols = [obj_sign * np.asarray(ys[obj_metric], dtype=float)]
    cols += [-c.violation(ys[c.metric]) for c in constraints]
    return np.column_stack(cols)


def paper_fom(
    ys: dict[str, np.ndarray], obj_metric: str, obj_sign: float, constraints: Sequence[Constraint],
) -> np.ndarray:
    """Scalar figure of merit for ``mi_paper``: the z-scored objective
    (times its sign, higher is better) plus, per constraint, the violation
    clipped at the bound (0 once satisfied, so a saturated constraint carries
    no information) scaled by the metric's std and negated."""
    obj = obj_sign * np.asarray(ys[obj_metric], dtype=float)
    sd = float(np.std(obj))
    fom = (obj - float(np.mean(obj))) / (sd if sd > 0 else 1.0)
    for c in constraints:
        y = np.asarray(ys[c.metric], dtype=float)
        s = float(np.std(y))
        fom = fom - c.violation(y) / (s if s > 0 else 1.0)
    return fom


def pareto_front(scores: np.ndarray) -> np.ndarray:
    """Indices of the non-dominated rows of ``scores`` (maximise every column)."""
    s = np.asarray(scores, dtype=float)
    n = len(s)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        row = s[i]
        dominated = np.all(s >= row, axis=1) & np.any(s > row, axis=1)
        if dominated.any():
            keep[i] = False
    return np.flatnonzero(keep)


def feasible_mask(ys: dict[str, np.ndarray], constraints: Sequence[Constraint]) -> np.ndarray:
    """Rows satisfying every constraint at its raw threshold."""
    n = len(next(iter(ys.values()))) if ys else 0
    ok = np.ones(n, dtype=bool)
    for c in constraints:
        ok &= c.violation(ys[c.metric]) <= 0
    return ok


def nearest_rows(u: np.ndarray, center: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` rows of ``u`` nearest ``center`` (Euclidean, in
    the normalised space), nearest first; all rows when there are <= k."""
    dist = np.sum((np.asarray(u, dtype=float) - np.asarray(center, dtype=float)) ** 2, axis=1)
    return np.argsort(dist, kind="stable")[:k]


def sample_by_scores(scores: np.ndarray, d: int, floor: float,
                     rng: np.random.Generator) -> list[int]:
    """``d`` distinct dims drawn with probability
    ``(1 - floor) * s / sum(s) + floor / D`` (uniform when every score is 0)."""
    s = np.maximum(np.asarray(scores, dtype=float), 0.0)
    n = len(s)
    p = np.full(n, 1.0 / n) if s.sum() <= 0 else (1 - floor) * s / s.sum() + floor / n
    return [int(i) for i in rng.choice(n, size=min(d, n), replace=False, p=p / p.sum())]


def best_index(
    ys: dict[str, np.ndarray], obj_metric: str, obj_sign: float, constraints: Sequence[Constraint],
) -> int:
    """The incumbent: best objective among raw-threshold-feasible rows; with
    none feasible, the row with the smallest total violation (each metric's
    violation scaled by that metric's spread)."""
    obj = obj_sign * np.asarray(ys[obj_metric], dtype=float)
    viol = np.zeros(len(obj))
    for c in constraints:
        y = np.asarray(ys[c.metric], dtype=float)
        scale = float(np.std(y)) or 1.0
        viol += c.violation(y) / scale
    feasible = viol <= 0
    if feasible.any():
        return int(np.flatnonzero(feasible)[np.argmax(obj[feasible])])
    return int(np.argmin(viol))


def fill_point(
    u_sel: np.ndarray,
    dims: Sequence[int],
    n_dims: int,
    source: np.ndarray | None,
    *,
    noise: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Assemble a full [0, 1]^D point: ``u_sel`` at ``dims``, the rest copied
    from ``source`` plus N(0, noise) (or uniform when ``source`` is None),
    clipped to [0, 1]."""
    rest = np.setdiff1d(np.arange(n_dims), np.asarray(dims, dtype=int))
    if source is None:
        u = rng.random(n_dims)
    else:
        u = np.array(source, dtype=float, copy=True)
        if noise > 0 and len(rest):
            u[rest] = u[rest] + rng.normal(0.0, noise, size=len(rest))
    u[np.asarray(dims, dtype=int)] = np.asarray(u_sel, dtype=float)
    return np.clip(u, 0.0, 1.0)


# -- Ax-equivalent output transforms (Winsorize -> BilogY -> StandardizeY) ---


def _tukey(y: np.ndarray) -> tuple[float, float]:
    q1 = float(np.percentile(y, 25, method="lower"))
    q3 = float(np.percentile(y, 75, method="higher"))
    return q1, q3


def _objective_std_stats(y_obj: np.ndarray, obj_sign: float) -> tuple[float, float, float, float]:
    """``(lo, hi, mu, sd)`` -- the objective column's winsorize-clip bounds
    and standardization mean/sd `model_targets` computes internally,
    recomputed standalone (`model_targets` only returns the *transformed*
    training targets, not these intermediates) so a *new* raw value --
    `conv_rmse_true`'s ground truth -- can be mapped into that exact same
    standardized space. Mirrors `model_targets`'s objective-only branch
    exactly (no bilog: that only applies when the objective metric is also
    a constraint, a case this one-metric helper doesn't special-case --
    `conv_rmse_true` is an approximation in that edge case)."""
    seen = y_obj[np.isfinite(y_obj)]
    q1, q3 = _tukey(seen)
    lo, hi = -math.inf, math.inf
    if obj_sign < 0:
        hi = q3 + 1.5 * (q3 - q1)
    else:
        lo = q1 - 1.5 * (q3 - q1)
    clipped = np.clip(y_obj, lo, hi)
    seen2 = clipped[np.isfinite(clipped)]
    mu, sd = float(np.mean(seen2)), float(np.std(seen2))
    sd = sd if sd > 0 else 1.0
    return lo, hi, mu, sd


def model_targets(
    ys: dict[str, np.ndarray], obj_metric: str, obj_sign: float, constraints: Sequence[Constraint],
) -> tuple[list[str], np.ndarray, dict[str, float]]:
    """`_model_targets` without the inverse maps (see there)."""
    metrics, T, bounds_std, _inv = _model_targets(ys, obj_metric, obj_sign, constraints)
    return metrics, T, bounds_std


def _model_targets(
    ys: dict[str, np.ndarray], obj_metric: str, obj_sign: float, constraints: Sequence[Constraint],
) -> tuple[list[str], np.ndarray, dict[str, float], dict[str, Callable[[np.ndarray], np.ndarray]]]:
    """Transform the raw metrics the way the baseline's Ax MBM adapter does
    (`ax.adapter.registry.Y_trans` minus Derelativize): auto-Winsorize (the
    objective's bad tail Tukey-style, a constraint's infeasible side),
    BilogY on constraint metrics (bound-centred, bound itself unchanged),
    then standardise. Returns (metric order, N x m targets, standardised
    constraint bounds keyed by metric).

    NaN (a metric not measured on that trial) stays NaN: every statistic is
    taken over the metric's measured values only, so a column's transform
    doesn't depend on which other trials happen to be missing it."""
    # one column per metric -- a two-sided constraint (m >= a, m <= b) is two
    # constraints on the same metric
    metrics = list(dict.fromkeys([obj_metric] + [c.metric for c in constraints]))
    cons_by_metric: dict[str, list[Constraint]] = {}
    for c in constraints:
        cons_by_metric.setdefault(c.metric, []).append(c)
    cols = []
    bounds_std: dict[str, float] = {}
    inverse: dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    for m in metrics:
        y = np.asarray(ys[m], dtype=float).copy()
        seen = y[np.isfinite(y)]
        if seen.size == 0:
            raise ValueError(f"metric {m!r} was never measured -- nothing to model")
        q1, q3 = _tukey(seen)
        lo, hi = -math.inf, math.inf
        if m == obj_metric:
            if obj_sign < 0:   # minimise: winsorise the large tail
                hi = q3 + 1.5 * (q3 - q1)
            else:
                lo = q1 - 1.5 * (q3 - q1)
        for c in cons_by_metric.get(m, []):
            if c.geq:
                lo = min(q1, c.bound) - 1.5 * (q3 - min(q1, c.bound))
            else:
                hi = max(q3, c.bound) + 1.5 * (max(q3, c.bound) - q1)
        y = np.clip(y, lo, hi)
        bilog_at: float | None = None
        if m in cons_by_metric and m != obj_metric:
            bilog_at = cons_by_metric[m][0].bound
            y = bilog_at + np.sign(y - bilog_at) * np.log1p(np.abs(y - bilog_at))
        seen = y[np.isfinite(y)]
        mu, sd = float(np.mean(seen)), float(np.std(seen))
        sd = sd if sd > 0 else 1.0
        cols.append((y - mu) / sd)

        def undo(t: np.ndarray, mu=mu, sd=sd, at=bilog_at) -> np.ndarray:
            """Standardised model scale -> the metric's own units (the winsorising clip is
            not invertible and is left as it is)."""
            z = np.asarray(t, dtype=float) * sd + mu
            return z if at is None else at + np.sign(z - at) * np.expm1(np.abs(z - at))

        inverse[m] = undo
        for c in cons_by_metric.get(m, []):
            bounds_std[f"{c.metric}|{'>=' if c.geq else '<='}|{c.bound}"] = (c.bound - mu) / sd
    return metrics, np.column_stack(cols), bounds_std, inverse


# -- the generator ---------------------------------------------------------


@dataclass
class _State:
    """`U`/`Y`/`trial_indices`: completed trials with *every* objective and
    constraint metric (the incumbent, fill-in and MI ranking use these).
    `U_obs`/`Y_obs`: every completed trial, NaN where a metric is missing
    (each metric's GP trains on its own non-NaN rows). `U_all`/`valid`:
    every attempted trial and whether it produced all metrics (the validity
    model). With no missing data and no failures, `U_obs == U`."""

    space: Space
    U: np.ndarray                      # N x D, normalised
    Y: dict[str, np.ndarray]           # raw metric values, N each
    trial_indices: np.ndarray          # N
    obj_metric: str
    obj_sign: float
    constraints: list[Constraint] = field(default_factory=list)
    U_obs: np.ndarray | None = None    # M x D (M >= N), completed trials
    Y_obs: dict[str, np.ndarray] | None = None  # M each, NaN = not measured
    U_all: np.ndarray | None = None    # K x D (K >= M), every attempted trial
    valid: np.ndarray | None = None    # K bools

    def __post_init__(self) -> None:
        if self.U_obs is None:
            self.U_obs, self.Y_obs = self.U, self.Y
        if self.U_all is None:
            self.U_all, self.valid = self.U_obs, np.ones(len(self.U_obs), dtype=bool)


@dataclass(frozen=True)
class AcqfBudget:
    num_restarts: int = 4
    raw_samples: int = 128
    max_acqf_iter: int = 200


#: two proposals closer than this (max-norm, unit cube) count as the same point
_DUP_TOL = 1e-6


class DropoutGenerator:
    """Stateless-per-call candidate generator over an `_State` snapshot.
    Separate from the Ax node so it can be driven directly in tests."""

    def __init__(
        self, cfg: DropoutConfig, budget: AcqfBudget, seed: int | None = None,
        kernel: str | None = None,
        truth_fn: Callable[[dict[str, float]], float | None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.budget = budget
        self.kernel = kernel  # BoConfig.kernel (see `_covar_module`)
        self.rng = np.random.default_rng(seed)
        self._seed = seed
        self.state: _State | None = None
        self.last_acqf: str | None = None  # `ei` | `pof`: what the last proposal maximised
        # `bopac.optim.convergence` plumbing: a fixed quasi-random point set
        # (built lazily, once the full problem dimension is known, off its
        # own seed derivation -- never `self.rng`), the last `_optimize_on`
        # call's objective-GP posterior sd, and (cheap_truth problems only)
        # that same call's fitted objective model + standardization stats,
        # read back by `candidate()`. Reset to None at the top of every
        # `candidate()` call, so a monkeypatched `_optimize_on` (tests) or
        # the `_explore` path (no objective GP) leave these columns absent
        # rather than stale from a previous step. `truth_fn` is `None`
        # unless the `Problem` opted into `cheap_truth` (`convergence.
        # make_truth_fn`) -- this generator has no `Problem` reference of
        # its own, so the caller (`strategy.py`) hands over just the one
        # function it needs.
        self._conv_points: np.ndarray | None = None
        self._conv_seed = seed
        self.truth_fn = truth_fn
        self.last_pred: dict[str, tuple[float, float]] | None = None
        self.last_conv_sd_cand: float | None = None
        self.last_conv_sd_mean: float | None = None
        self.last_lengthscales: dict[str, float] | None = None
        self.last_obj_model: Any = None
        self._last_obj_stats: tuple[float, float, float, float] | None = None
        self.box: tuple[np.ndarray, np.ndarray] | None = None  # optional (lo, hi) acqf bounds
        # Fitted GPs of the current round, by the dimensions they were trained on: the candidates
        # of one round share the training data (only X_pending differs), so a second candidate on
        # the same dims reuses the fit. See `_optimize_on`.
        self.cache_fits = True
        self._fit_cache: dict[tuple[int, ...], tuple[Any, Any]] = {}
        self.fits_done = 0   # GP fits actually run (tests / profiling)

    def update(self, state: _State) -> None:
        self.state = state
        self._fit_cache = {}   # new round, new training data

    # one candidate ----------------------------------------------------------
    def candidate(self, pending_u: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """The next point. A proposal that repeats one already tried (or pending) is replaced by
        a uniform random point: the acquisition can have a flat optimum (e.g. P(feasible)
        saturated at 1) and then returns the same point every time, which Ax's de-duplication
        rejects until it gives up with `GenerationStrategyRepeatedPoints`."""
        u, meta = self._candidate(pending_u)
        st = self.state
        known = [x for x in (None if st is None else st.U_all, pending_u) if x is not None]
        if not known:
            return u, meta
        seen = np.vstack([np.atleast_2d(x) for x in known])
        for _ in range(10):
            if not (np.abs(seen - u).max(axis=1) < _DUP_TOL).any():
                break
            u = self.rng.random(len(u))
            meta = {**meta, "acqf": "random", "acq": None, "fill": "none",
                    "conv_pred": None, "note": "repeated an earlier point: random instead"}
            self.last_acqf = "random"
        return u, meta

    def _candidate(
        self, pending_u: np.ndarray | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        st = self.state
        if st is None:
            raise RuntimeError("dropout generator has no state: call update() first")
        if len(st.U) < _EXPLORE_MIN_ROWS:
            return self._explore(st, pending_u)
        self.last_conv_sd_cand = self.last_conv_sd_mean = None
        self.last_pred = None
        self.last_lengthscales = None
        self.last_obj_model = None
        self._last_obj_stats = None
        n_dims = st.U.shape[1]
        d = self.cfg.resolve_d(n_dims)
        specs = list(dict.fromkeys([st.obj_metric] + [c.metric for c in st.constraints]))
        spec = st.obj_metric if self.cfg.spec == "objective" else specs[
            int(self.rng.integers(len(specs)))
        ]
        if d >= n_dims:
            dims = list(range(n_dims))
            scores = np.full(n_dims, np.nan)
        elif self.cfg.select == "random":
            dims = [int(i) for i in self.rng.choice(n_dims, size=d, replace=False)]
            scores = np.full(n_dims, np.nan)
        else:
            rows = self._mi_rows()
            target = (
                paper_fom(st.Y, st.obj_metric, st.obj_sign, st.constraints)
                if self.cfg.select == "mi_paper" else st.Y[spec]
            )
            dims, scores = rank_by_mi(
                st.U[rows], target[rows], d, n_neighbors=self.cfg.mi_neighbors, rng=self.rng,
            )
            if self.cfg.select == "mi_weighted":
                dims = sample_by_scores(scores, d, self.cfg.mi_floor, self.rng)
        u_sel, acq = self._optimize_on(dims, pending_u)

        fill_src: int | None = None
        source: np.ndarray | None
        if len(dims) >= n_dims:
            source, fill = st.U[0], "none"   # every dim is set by u_sel
        elif self.cfg.fill == "random":
            source, fill = None, "random"
        else:
            if self.cfg.fill == "best":
                row = best_index(st.Y, st.obj_metric, st.obj_sign, st.constraints)
            else:
                S = satisfaction_scores(st.Y, st.obj_metric, st.obj_sign, st.constraints)
                front = pareto_front(S)
                row = int(front[int(self.rng.integers(len(front)))])
            source, fill = st.U[row], self.cfg.fill
            fill_src = int(st.trial_indices[row])
        u = fill_point(
            u_sel, dims, n_dims, source,
            noise=self.cfg.fill_noise if fill not in ("none", "random") else 0.0,
            rng=self.rng,
        )
        conv_truth = self._conv_truth(dims, n_dims, source)
        from bopac.optim.convergence import lengthscale_columns

        ls_cols = lengthscale_columns(self.last_lengthscales or {})
        meta = {
            "spec": spec,
            "d": len(dims),
            "dims": [st.space.names[i] for i in dims],
            "mi": {
                st.space.names[i]: (None if np.isnan(scores[i]) else round(float(scores[i]), 4))
                for i in range(n_dims)
            },
            "fill": fill,
            "fill_src": fill_src,
            "select": self.cfg.select,
            "acqf": self.last_acqf or "ei",
            "acq": None if acq is None else float(acq),
            # bopac.optim.convergence columns: the chosen acqf value IS
            # conv_acq (whatever that acqf is -- ei/pof/validity-weighted,
            # see `acqf` above); the sd's come from `_optimize_on`'s own
            # objective-GP posterior, None when it didn't run (a
            # monkeypatched `_optimize_on` in a test) or failed.
            "conv_acq": None if acq is None else float(acq),
            "conv_sd_cand": self.last_conv_sd_cand,
            "conv_pred": pred_columns(self.last_pred).get("conv_pred"),
            "conv_sd_mean": self.last_conv_sd_mean,
            "conv_space": "full" if len(dims) >= n_dims else "subspace",
            **conv_truth,
            **ls_cols,
        }
        return u, meta

    def _conv_truth(
        self, dims: list[int], n_dims: int, source: np.ndarray | None,
    ) -> dict[str, float]:
        """``conv_rmse_true``/``conv_cover95`` (+ ``_near``) for this step,
        or ``{}`` -- no `truth_fn` (not a `cheap_truth` problem), no fitted
        objective model this step (`_explore`, or a monkeypatched
        `_optimize_on`), or no fixed fill `source` (``fill: random`` has no
        single point to hold the non-selected dims at, so there is no one
        well-defined full point to evaluate truth on that step).

        The model only ever sees the `dims` projection, so the points
        handed to BOTH the model and the true objective are the fixed
        point set's `dims` columns, with every *other* column held at
        `source` -- "the full point this step's model is effectively
        predicting at". `truth_fn` must be cheap: this is `N_POINTS`
        `problem.evaluate` calls, every BO step."""
        if self.truth_fn is None or self.last_obj_model is None or source is None:
            return {}
        st = self.state
        assert st is not None
        try:
            import torch

            from bopac.optim.convergence import rmse_coverage

            pts = self._conv_point_set(n_dims)
            full_u = np.tile(np.asarray(source, dtype=float), (len(pts), 1))
            full_u[:, dims] = pts[:, dims]
            raw = st.space.denormalize(full_u)
            truth = np.array([
                (float("nan") if v is None else v)
                for v in (self.truth_fn(dict(zip(st.space.names, row, strict=True))) for row in raw)
            ])
            lo, hi, mu, sd = self._last_obj_stats  # type: ignore[misc]
            truth_std = (np.clip(truth, lo, hi) - mu) / sd
            with torch.no_grad():
                post = self.last_obj_model.posterior(
                    torch.as_tensor(full_u[:, dims], dtype=torch.double)
                )
                mean_std = post.mean.detach().numpy().reshape(-1)
                sd_std = post.variance.clamp_min(0).sqrt().detach().numpy().reshape(-1)
            err_std = mean_std - truth_std
            return rmse_coverage(err_std, sd_std, st.obj_sign * truth)
        except Exception:  # noqa: BLE001 -- a diagnostic must never cost a trial
            return {}

    def _conv_point_set(self, n_dims: int) -> np.ndarray:
        """Lazily-built, cached fixed quasi-random point set in the full
        D-dim normalised unit box (`bopac.optim.convergence.conv_points`),
        off this generator's own `seed` -- never `self.rng`, so reading it
        can never perturb the candidate stream. Rebuilt if `n_dims` ever
        changes (it shouldn't, within one campaign)."""
        if self._conv_points is None or self._conv_points.shape[1] != n_dims:
            from bopac.optim.convergence import conv_points

            self._conv_points = conv_points(n_dims, self._conv_seed)
        return self._conv_points

    def _explore(
        self, st: _State, pending_u: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Too few trials with every metric measured to model the objective: look for where a trial
        *can* be measured. With a validity model and both outcomes seen, maximise P(valid) (the
        validity GP over every attempt, dead ones included); otherwise a uniform random point.
        Hands over to the normal path as soon as `_EXPLORE_MIN_ROWS` trials are fully measured."""
        n_dims = st.U_all.shape[1] if st.U_all is not None else st.U.shape[1]
        names = list(st.space.names)
        acq: float | None = None
        kind = "random"
        usable = (
            self.cfg.validity == "gp" and st.U_all is not None and st.valid is not None
            and 0 < int(st.valid.sum()) < len(st.valid)
        )
        if usable:
            import torch
            from botorch.acquisition.analytic import LogProbabilityOfFeasibility
            from botorch.fit import fit_gpytorch_mll
            from botorch.models import SingleTaskGP
            from botorch.optim import optimize_acqf
            from gpytorch.mlls import ExactMarginalLogLikelihood

            assert st.U_all is not None and st.valid is not None
            dtype = torch.double
            with TORCH_RNG_LOCK, torch.random.fork_rng():
                torch.manual_seed(int(self.rng.integers(0, 2**31 - 1)))
                model = SingleTaskGP(
                    torch.as_tensor(st.U_all, dtype=dtype),
                    torch.as_tensor(st.valid.astype(float).reshape(-1, 1), dtype=dtype),
                    covar_module=self._covar_module(n_dims),
                )
                fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
                acqf = LogProbabilityOfFeasibility(model, {0: (0.5, None)})
                bounds = torch.stack([torch.zeros(n_dims), torch.ones(n_dims)]).to(dtype)
                cand, val = optimize_acqf(
                    acqf, bounds=bounds, q=1, num_restarts=self.budget.num_restarts,
                    raw_samples=self.budget.raw_samples,
                    options={"maxiter": self.budget.max_acqf_iter},
                )
            u = cand.detach().numpy().reshape(-1)
            acq = None if val is None else float(val.reshape(-1)[0])
            kind = "valid"
        else:
            u = self.rng.random(n_dims)
        meta = {
            "spec": "explore", "d": n_dims, "dims": names, "mi": {}, "fill": "none",
            "fill_src": None, "select": self.cfg.select, "acqf": kind, "acq": acq,
        }
        self.last_acqf = kind
        return u, meta

    def snapshot_adapter(self, state: _State | None = None) -> DropoutAdapter | None:
        """The whole-space surrogate for the Acqf tab (`DropoutAdapter`), from `state` (default:
        the one the last `update` saw); None while there is too little to model: fewer than
        `_EXPLORE_MIN_ROWS` fully measured trials, or a metric that was never measured.

        Its fit is seeded from the generator's seed and the number of finished trials, never from
        `self.rng`: a snapshot must not move the candidate stream (it did until 2026-10-15, so a
        campaign with acqf recording on proposed other points than the same one without)."""
        st = state or self.state
        if st is None or len(st.U) < _EXPLORE_MIN_ROWS:
            return None
        ys = st.Y_obs if st.Y_obs is not None else st.Y
        if any(not np.isfinite(np.asarray(v, dtype=float)).any() for v in ys.values()):
            return None
        n_finished = len(st.U_all) if st.U_all is not None else len(st.U)
        seed = derive_seed(self._seed or 0, "acqf-snapshot", n_finished)
        return DropoutAdapter(st, self._covar_module, seed=seed)

    def _mi_rows(self) -> np.ndarray:
        """Which completed trials the MI ranking sees: all of them, except
        ``mi_local`` (the ``mi_local_k`` nearest the incumbent) and
        ``mi_feasible`` (the raw-feasible ones, once there are enough)."""
        st = self.state
        assert st is not None
        n = len(st.U)
        if self.cfg.select == "mi_local" and n > self.cfg.mi_local_k:
            inc = best_index(st.Y, st.obj_metric, st.obj_sign, st.constraints)
            return nearest_rows(st.U, st.U[inc], self.cfg.mi_local_k)
        if self.cfg.select == "mi_feasible":
            ok = feasible_mask(st.Y, st.constraints)
            if ok.sum() >= _MI_MIN_ROWS:
                return np.flatnonzero(ok)
        return np.arange(n)

    def _covar_module(self, d: int):
        """None / "rbf" -> SingleTaskGP's own default (ARD RBF, dimension-scaled
        LogNormal prior). "matern52" -> Matern-5/2 with that same prior, so
        the kernel family is the only thing that changes. "old_prior" / "mle"
        -> `bopac.optim.kernels.prior_kernel` (see `bopac.optim.strategy._KERNELS`)."""
        if self.kernel in ("old_prior", "mle"):
            from bopac.optim.kernels import prior_kernel

            return prior_kernel(self.kernel, d)
        if self.kernel != "matern52":
            return None
        from botorch.models.utils.gpytorch_modules import (
            get_covar_module_with_dim_scaled_prior,
        )

        return get_covar_module_with_dim_scaled_prior(ard_num_dims=d, use_rbf_kernel=False)

    def _optimize_on(
        self, dims: list[int], pending_u: np.ndarray | None,
    ) -> tuple[np.ndarray, float | None]:
        """Fit a `ModelListGP` (one `SingleTaskGP` per metric) on ``dims``
        and maximise constrained qLogEI over [0, 1]^d.

        Each metric's GP trains on the completed trials that measured it
        (`_State.Y_obs`, NaN = not measured); with no missing data that is
        every completed trial, as before. With ``validity: gp`` and at least
        one failed attempt, a separate GP on the 0/1 validity label over every
        finished trial multiplies the acquisition by P(valid) =
        Phi((mu - 0.5) / sigma) -- EI x PoF, added in log space. (Not as one
        more qLogEI constraint: its fat-tailed feasibility sigmoid only costs
        a known-failing region ~-12 in log-acquisition, so an objective model
        extrapolating into that region still wins -- measured in
        `test_validity_model_steers_away_from_failures`.)"""
        import torch
        from botorch.acquisition.logei import (
            qLogExpectedImprovement,
            qLogProbabilityOfFeasibility,
        )
        from botorch.acquisition.objective import GenericMCObjective
        from botorch.acquisition.utils import compute_best_feasible_objective
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import ModelListGP, SingleTaskGP
        from botorch.optim import optimize_acqf
        from botorch.utils.objective import compute_feasibility_indicator
        from gpytorch.mlls import SumMarginalLogLikelihood

        st = self.state
        assert st is not None
        assert st.U_obs is not None and st.Y_obs is not None
        assert st.U_all is not None and st.valid is not None
        metrics, T, bounds_std, inverse = _model_targets(
            st.Y_obs, st.obj_metric, st.obj_sign, st.constraints,
        )
        dtype = torch.double
        X_obs = st.U_obs[:, dims]
        key = tuple(dims)
        cached = self._fit_cache.get(key) if self.cache_fits else None
        if cached is not None:
            models, validity_model = cached
            model = ModelListGP(*models)
        else:
            models = []
            for j in range(T.shape[1]):
                rows = np.isfinite(T[:, j])
                models.append(SingleTaskGP(
                    torch.as_tensor(X_obs[rows], dtype=dtype),
                    torch.as_tensor(T[rows, j : j + 1], dtype=dtype),
                    covar_module=self._covar_module(len(dims)),
                ))
            use_validity = self.cfg.validity == "gp" and 0 < int(st.valid.sum()) < len(st.valid)
            validity_model = None
            if use_validity:
                # GP regression on the 0/1 label: SingleTaskGP's default
                # Standardize outcome transform is undone in its posterior, so
                # the 0.5 threshold stays in label units.
                validity_model = SingleTaskGP(
                    torch.as_tensor(st.U_all[:, dims], dtype=dtype),
                    torch.as_tensor(st.valid.astype(float).reshape(-1, 1), dtype=dtype),
                    covar_module=self._covar_module(len(dims)),
                )
            model = ModelListGP(*models)
        seed = int(self.rng.integers(0, 2**31 - 1))   # drawn on every call, cache hit or not
        # the lock: torch's generator is process-global, and the acqf recorder fits on its own
        # thread (`DropoutAdapter._fit`); see `bopac.optim.rng`
        with TORCH_RNG_LOCK, torch.random.fork_rng():
            torch.manual_seed(seed)
            if cached is None:
                rng_before = torch.get_rng_state()
                fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))
                if validity_model is not None:
                    from gpytorch.mlls import ExactMarginalLogLikelihood

                    fit_gpytorch_mll(
                        ExactMarginalLogLikelihood(validity_model.likelihood, validity_model)
                    )
                self.fits_done += 1
                # Only a fit that drew no random numbers (no prior-sampling retry) is reusable:
                # then a repeat on the same data is the same fit and leaves the torch stream where
                # this one did, so the candidate is bit-identical to refitting.
                if self.cache_fits and torch.equal(rng_before, torch.get_rng_state()):
                    self._fit_cache[key] = (models, validity_model)

            sign = float(st.obj_sign)
            obj_idx = metrics.index(st.obj_metric)
            objective = GenericMCObjective(lambda z, X=None: sign * z[..., obj_idx])  # noqa: N803 -- botorch calls it with X=
            cons = []
            for c in st.constraints:
                j = metrics.index(c.metric)
                b = bounds_std[f"{c.metric}|{'>=' if c.geq else '<='}|{c.bound}"]
                # botorch convention: feasible where callable(Z) <= 0
                if c.geq:
                    cons.append(lambda z, j=j, b=b: b - z[..., j])
                else:
                    cons.append(lambda z, j=j, b=b: z[..., j] - b)
            # incumbent from trials with every metric measured
            complete = np.all(np.isfinite(T), axis=1)
            Yt = torch.as_tensor(T[complete], dtype=dtype)
            X = torch.as_tensor(X_obs[complete], dtype=dtype)
            with warnings.catch_warnings():
                # expected while nothing is feasible yet; the runner mutes the
                # same warning for the MBM path (module=botorch.*), but here it
                # is attributed to this module and would tear the live display
                warnings.filterwarnings("ignore", message="When all training points are infeasible")
                best_f = compute_best_feasible_objective(
                    samples=Yt, obj=objective(Yt), constraints=cons or None,
                    model=model, objective=objective, X_baseline=X,
                )
            X_pending = None
            if pending_u is not None and len(pending_u):
                X_pending = torch.as_tensor(np.asarray(pending_u)[:, dims], dtype=dtype)
            feasible_seen = bool(len(Yt)) and bool(
                compute_feasibility_indicator(constraints=cons, samples=Yt).any()
            ) if cons else True
            if self.cfg.when_infeasible == "pof" and cons and not feasible_seen:
                # nothing satisfies the constraints yet: find where they can be satisfied
                # first (BoTorch: "it is better to use q(Log)ProbabilityOfFeasibility")
                acqf = qLogProbabilityOfFeasibility(
                    model=model, constraints=cons, X_pending=X_pending,
                )
                self.last_acqf = "pof"
            else:
                acqf = qLogExpectedImprovement(
                    model=model, best_f=best_f, objective=objective,
                    constraints=cons or None, X_pending=X_pending,
                )
                self.last_acqf = "ei"
            if validity_model is not None:
                acqf = _with_log_pof(acqf, validity_model)
            if self.box is None:
                bounds = torch.stack([torch.zeros(len(dims)), torch.ones(len(dims))]).to(dtype)
            else:   # a trust region (bopac.optim.turbo): [lo, hi] over the full [0, 1]^D
                bounds = torch.as_tensor(
                    np.stack([self.box[0][dims], self.box[1][dims]]), dtype=dtype,
                )
            cand, val = optimize_acqf(
                acqf, bounds=bounds, q=1,
                num_restarts=self.budget.num_restarts,
                raw_samples=self.budget.raw_samples,
                options={"maxiter": self.budget.max_acqf_iter},
            )
        # bopac.optim.convergence: this step's objective-GP posterior sd at
        # the chosen candidate, and its mean over the fixed point set
        # projected onto `dims` (the only columns this GP was ever trained
        # on) -- `candidate()` reads these back into its `meta`. Pure
        # inference (no sampling), so it's fine outside the fork above;
        # best-effort -- `self.last_conv_sd_*` was already reset to None by
        # `candidate()`, so any failure here just leaves the columns absent.
        try:
            with torch.no_grad():
                obj_model = models[obj_idx]
                sd_cand = float(
                    obj_model.posterior(cand).variance.clamp_min(0).sqrt().reshape(-1)[0]
                )
                pts = self._conv_point_set(len(st.space.names))[:, dims]
                sd_mean = float(
                    obj_model.posterior(torch.as_tensor(pts, dtype=dtype))
                    .variance.clamp_min(0).sqrt().mean()
                )
            self.last_conv_sd_cand, self.last_conv_sd_mean = sd_cand, sd_mean
            pred: dict[str, tuple[float, float]] = {}
            with torch.no_grad():
                for j, m in enumerate(metrics):
                    post = models[j].posterior(cand)
                    mu = float(post.mean.reshape(-1)[0])
                    sd = float(post.variance.clamp_min(0).sqrt().reshape(-1)[0])
                    undo = inverse[m]
                    pred[m] = (
                        float(undo(np.array(mu))),
                        float(abs(undo(np.array(mu + sd)) - undo(np.array(mu - sd))) / 2.0),
                    )
            self.last_pred = pred
            if self.truth_fn is not None:
                self.last_obj_model = obj_model
                self._last_obj_stats = _objective_std_stats(st.Y_obs[st.obj_metric], st.obj_sign)
        except Exception:  # noqa: BLE001 -- a diagnostic must never cost a trial
            self.last_conv_sd_cand = self.last_conv_sd_mean = None
            self.last_pred = None
        try:
            from bopac.optim.convergence import _lengthscale_array

            ls_arr = _lengthscale_array(models[obj_idx].covar_module, None, 1)
            names = [st.space.names[i] for i in dims]
            if ls_arr is not None and len(ls_arr) == len(names):
                self.last_lengthscales = {n: float(v) for n, v in zip(names, ls_arr, strict=True)}
        except Exception:  # noqa: BLE001 -- a diagnostic must never cost a trial
            self.last_lengthscales = None
        acq = None if val is None else float(val.reshape(-1)[0])
        return cand.detach().numpy().reshape(-1), acq


def _with_log_pof(acqf, validity_model):
    """``log acqf(X) + log P(valid | X)`` for q=1, with P(valid) =
    Phi((mu - 0.5) / sigma) from a GP on the 0/1 validity label -- EI x PoF
    in log space. Differentiable, so `optimize_acqf` works unchanged."""
    import torch
    from botorch.acquisition import AcquisitionFunction

    class _LogPoFWeighted(AcquisitionFunction):
        def __init__(self) -> None:
            super().__init__(model=acqf.model)
            self.inner = acqf
            self.validity = validity_model

        def forward(self, X):  # noqa: N803 -- botorch's signature
            post = self.validity.posterior(X)
            mu = post.mean.squeeze(-1).squeeze(-1)
            sd = post.variance.clamp_min(1e-12).sqrt().squeeze(-1).squeeze(-1)
            return self.inner(X) + torch.special.log_ndtr((mu - 0.5) / sd)

    return _LogPoFWeighted()


# -- Ax glue -------------------------------------------------------------------


def _space_from_experiment(experiment) -> Space:
    from ax.core.parameter import ParameterType, RangeParameter

    names, lo, hi, log = [], [], [], []
    for name, p in experiment.search_space.parameters.items():
        if not isinstance(p, RangeParameter) or p.parameter_type != ParameterType.FLOAT:
            raise ValueError(
                f"strategy: dropout supports float range parameters only; {name!r} is {p!r}"
            )
        names.append(name)
        lo.append(float(p.lower))
        hi.append(float(p.upper))
        log.append(bool(p.log_scale))
    return Space(tuple(names), np.array(lo), np.array(hi), np.array(log, dtype=bool))


def _objective_and_constraints(experiment) -> tuple[str, float, list[Constraint]]:
    from ax.core.types import ComparisonOp

    oc = experiment.optimization_config
    if oc is None:
        raise ValueError("strategy: dropout needs an optimization config")
    weights = oc.objective.metric_weights
    if len(weights) != 1:
        raise ValueError(
            f"strategy: dropout supports a single-metric objective only, got {weights}"
        )
    obj_metric, w = weights[0]
    constraints: list[Constraint] = []
    for c in oc.outcome_constraints:
        cw = c.metric_weights
        if len(cw) != 1 or c.relative:
            raise ValueError(f"strategy: dropout supports plain single-metric constraints, got {c}")
        (metric, cwt), = cw
        bound = float(c.bound)
        geq = c.op == ComparisonOp.GEQ
        if cwt != 1:  # w * m >= b  <=>  m >= b/w (flips for w < 0)
            bound = bound / cwt
            geq = geq if cwt > 0 else not geq
        constraints.append(Constraint(metric=metric, geq=geq, bound=bound))
    return obj_metric, (1.0 if w > 0 else -1.0), constraints


def build_state(experiment, data) -> _State:
    """Snapshot the experiment off Ax: complete rows (every objective and
    constraint metric present), every completed row (NaN where a metric is
    missing -- e.g. dropped by ``bo: {floored: drop}``), and every finished
    attempt with a validity label (abandoned / failed, or completed but
    missing a metric = invalid). Trials still pending are left out."""
    space = _space_from_experiment(experiment)
    obj_metric, obj_sign, constraints = _objective_and_constraints(experiment)
    needed = list(dict.fromkeys([obj_metric] + [c.metric for c in constraints]))
    df = data.df
    completed = sorted(i for i, t in experiment.trials.items() if t.status.is_completed)
    df = df[df["trial_index"].isin(completed) & df["metric_name"].isin(needed)]

    def params_of(idx) -> np.ndarray:
        return np.array([
            [float(experiment.trials[int(i)].arm.parameters[n]) for n in space.names]
            for i in idx
        ]).reshape(len(idx), len(space.names))

    if df.empty:
        wide_obs = None
    else:
        wide_obs = df.pivot_table(
            index="trial_index", columns="metric_name", values="mean", aggfunc="last",
        ).reindex(columns=needed)
    if wide_obs is None or wide_obs.empty:
        U = np.zeros((0, len(space.names)))
        return _State(space, U, {m: np.zeros(0) for m in needed}, np.zeros(0, dtype=int),
                      obj_metric, obj_sign, constraints)
    wide = wide_obs.dropna()
    idx = wide.index.to_numpy(dtype=int)
    Y = {m: wide[m].to_numpy(dtype=float) for m in needed}
    U = space.normalize(params_of(idx))

    idx_obs = wide_obs.index.to_numpy(dtype=int)
    Y_obs = {m: wide_obs[m].to_numpy(dtype=float) for m in needed}
    U_obs = space.normalize(params_of(idx_obs))

    complete = {int(i) for i in idx}
    finished = sorted(
        i for i, t in experiment.trials.items()
        if (t.status.is_completed or t.status.is_abandoned or t.status.is_failed)
        and t.arm is not None
    )
    U_all = space.normalize(params_of(finished))
    valid = np.array([int(i) in complete for i in finished], dtype=bool)
    return _State(space, U, Y, idx, obj_metric, obj_sign, constraints,
                  U_obs=U_obs, Y_obs=Y_obs, U_all=U_all, valid=valid)


def _as_float(value: Any) -> float:
    """An Ax parameter value as a float. The node only supports float range
    parameters (see `_space_from_experiment`), so anything else -- Ax's
    `TParamValue` also allows None / str / bool -- is a bug upstream."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"expected a float parameter value, got {value!r}")
    return float(value)


class DropoutAdapter:
    """What the Acqf tab reads for a `dropout` campaign: the generator's own surrogate, over the
    *whole* search space (one `SingleTaskGP` per objective / constraint metric, trained on the
    same winsorised / bilog / standardised targets `_optimize_on` uses), behind the
    `predict` / `outcomes` interface of Ax's fitted adapter that `bopac.optim.viz` expects.

    A dropout step with `d` smaller than the dimension only models a few dimensions at a time;
    this is the model it would build with all of them, i.e. the surface the campaign is
    effectively exploring. Predictions are mapped back to the metrics' own units.

    Built on the campaign thread from a `_State` snapshot (cheap: arrays are copied); the GPs
    are fitted lazily on the first `predict`, i.e. on the recorder's worker thread, so the
    ask / tell loop never waits for them."""

    def __init__(self, state: _State, covar_module: Callable[[int], Any], seed: int = 0) -> None:
        import threading

        assert state.U_obs is not None and state.Y_obs is not None
        self._space = state.space
        self._U = np.array(state.U_obs, dtype=float)
        self._Y = {m: np.array(v, dtype=float) for m, v in state.Y_obs.items()}
        self._obj, self._sign = state.obj_metric, state.obj_sign
        self._cons = list(state.constraints)
        self._covar = covar_module
        self._seed = int(seed)
        self.outcomes = list(dict.fromkeys([state.obj_metric, *(c.metric for c in self._cons)]))
        self._models: dict[str, Any] | None = None
        self._inverse: dict[str, Callable[[np.ndarray], np.ndarray]] = {}
        self._lock = threading.Lock()

    def _fit(self) -> dict[str, Any]:
        import torch
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskGP
        from gpytorch.mlls import ExactMarginalLogLikelihood

        metrics, T, _bounds, self._inverse = _model_targets(
            self._Y, self._obj, self._sign, self._cons,
        )
        dtype = torch.double
        models: dict[str, Any] = {}
        # runs on the recorder thread: the lock keeps it from interleaving with the campaign
        # thread's own seeded sections (`DropoutGenerator._optimize_on`), see `bopac.optim.rng`
        with TORCH_RNG_LOCK, torch.random.fork_rng():
            torch.manual_seed(self._seed)
            for j, m in enumerate(metrics):
                rows = np.isfinite(T[:, j])
                gp = SingleTaskGP(
                    torch.as_tensor(self._U[rows], dtype=dtype),
                    torch.as_tensor(T[rows, j : j + 1], dtype=dtype),
                    covar_module=self._covar(self._U.shape[1]),
                )
                fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
                models[m] = gp
        return models

    def predict(self, observation_features) -> tuple[dict[str, np.ndarray], dict]:
        """`(mean, cov)` like `ax.adapter.TorchAdapter.predict`: `mean[metric]` per point and
        `cov[metric][metric]` the variance per point (both in the metric's own units)."""
        import torch

        with self._lock:
            if self._models is None:
                self._models = self._fit()
        names = self._space.names
        X = self._space.normalize(np.array([
            [float(of.parameters[n]) for n in names] for of in observation_features
        ]).reshape(len(observation_features), len(names)))
        mean: dict[str, np.ndarray] = {}
        cov: dict[str, dict[str, np.ndarray]] = {}
        with torch.no_grad():
            for m, gp in self._models.items():
                post = gp.posterior(torch.as_tensor(X, dtype=torch.double))
                mu = post.mean.reshape(-1).numpy()
                sd = np.sqrt(np.clip(post.variance.reshape(-1).numpy(), 0.0, None))
                undo = self._inverse[m]
                lo, hi = undo(mu - sd), undo(mu + sd)
                mean[m] = undo(mu)
                cov[m] = {m: (np.abs(hi - lo) / 2.0) ** 2}
        return mean, cov


def _make_node_class():
    from ax.core.types import TParameterization
    from ax.generation_strategy.external_generation_node import ExternalGenerationNode

    class DropoutNode(ExternalGenerationNode):
        """Ax glue around `DropoutGenerator` (see the module docstring)."""

        def __init__(
            self, cfg: DropoutConfig, budget: AcqfBudget, seed: int | None = None,
            name: str = NODE_NAME, kernel: str | None = None,
            truth_fn: Callable[[dict[str, float]], float | None] | None = None,
        ) -> None:
            t0 = time.monotonic()
            super().__init__(name=name, should_deduplicate=True)
            # No silent Sobol: Ax's default fallback would quietly swap in a
            # quasi-random point on GenerationStrategyRepeatedPoints and still
            # stamp it with this node's name.
            self.fallback_specs = {}
            self.generator = DropoutGenerator(
                cfg, budget, seed=seed, kernel=kernel, truth_fn=truth_fn,
            )
            self._space: Space | None = None
            self._meta: list[dict[str, Any]] = []
            self.fit_time_since_gen += time.monotonic() - t0

        def update_generator_state(self, experiment, data) -> None:
            state = build_state(experiment, data)
            self._space = state.space
            self.generator.update(state)

        def get_next_candidate(
            self, pending_parameters: list[TParameterization]
        ) -> TParameterization:
            assert self._space is not None
            space = self._space
            pending_u = None
            if pending_parameters:
                pending_u = space.normalize(np.array([
                    [_as_float(p[n]) for n in space.names] for p in pending_parameters
                ]))
            u, meta = self.generator.candidate(pending_u)
            x = space.denormalize(u)
            self._meta.append(meta)
            out: TParameterization = {n: float(v) for n, v in zip(space.names, x, strict=True)}
            return out

        def _gen(self, experiment, data=None, n=None, pending_observations=None,
                 **generator_gen_kwargs):
            self._meta = []
            gr = super()._gen(
                experiment=experiment, data=data, n=n,
                pending_observations=pending_observations, **generator_gen_kwargs,
            )
            md = dict(gr.gen_metadata or {})
            md["dropout"] = list(self._meta)
            gr._gen_metadata = md
            return gr

    return DropoutNode


_NODE_CLASS: list = []   # lazily-built DropoutNode class (ax import deferred)


def make_dropout_node(
    cfg: DropoutConfig, budget: AcqfBudget, seed: int | None = None,
    kernel: str | None = None, name: str = NODE_NAME,
    truth_fn: Callable[[dict[str, float]], float | None] | None = None,
):
    if not _NODE_CLASS:
        _NODE_CLASS.append(_make_node_class())
    return _NODE_CLASS[0](cfg, budget, seed=seed, kernel=kernel, truth_fn=truth_fn, name=name)


def trial_provenance(client, trial_index: int) -> dict[str, Any] | None:
    """Flat ``dropout_*`` journal columns for a trial a `DropoutNode`
    generated, else None. Best-effort: never raises."""
    try:
        trial = client._experiment.trials[trial_index]
        arm = trial.arm
        for gr in trial.generator_runs:
            metas = (gr.gen_metadata or {}).get("dropout")
            if not metas:
                continue
            pos = next(
                (k for k, a in enumerate(gr.arms) if a.signature == arm.signature), 0,
            )
            m = metas[min(pos, len(metas) - 1)]
            mi = m.get("mi") or {}
            out = {
                "dropout_spec": m["spec"],
                "dropout_d": int(m["d"]),
                "dropout_dims": ",".join(m["dims"]),
                "dropout_mi": ",".join(
                    f"{k}={v:.4g}" for k, v in mi.items() if v is not None
                ),
                "dropout_fill": m["fill"],
                "dropout_fill_src": -1 if m.get("fill_src") is None else int(m["fill_src"]),
                "dropout_select": m.get("select", "mi"),
                "dropout_acqf": m.get("acqf", "ei"),
            }
            # bopac.optim.convergence columns -- absent (not written at all,
            # never NaN) whenever `candidate()` didn't have them, e.g. an
            # `_explore` step or a monkeypatched `_optimize_on` in a test.
            for k in CONV_COLS:
                if m.get(k) is not None:
                    out[k] = m[k]
            return out
    except Exception:  # noqa: BLE001 -- provenance is cosmetic, never break a run
        return None
    return None

"""TuRBO-1 baseline (Eriksson et al. 2019): one trust region, constrained qLogEI.

The region is a box of side ``length`` (in the [0, 1]-normalised space) around
the incumbent -- the best *feasible* trial, or with none feasible the least
violating one (`dropout.best_index`). ``length`` doubles after ``succ_tol``
consecutive successes and halves after ``fail_tol`` consecutive failures
(BoTorch's `TurboState` rule); when it falls below ``length_min`` the region
restarts at ``length_init``. A trial is a success when it improves the incumbent
by more than 1e-3 * |best| (feasible, better objective) or, while nothing is
feasible, when it lowers the total constraint violation. The box is isotropic
(no lengthscale weighting). The GPs and acquisition reuse
`DropoutGenerator._optimize_on` with d = D and the box as acqf bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from botorch.exceptions.errors import ModelFittingError

from bopac.optim.convergence import pred_columns
from bopac.optim.dropout import (
    _DUP_TOL,
    AcqfBudget,
    DropoutConfig,
    DropoutGenerator,
    _State,
    best_index,
    make_dropout_node,
)

NODE_NAME = "TuRBO"
FIT_RETRIES = 3


@dataclass(frozen=True)
class TurboConfig:
    length_init: float = 0.8
    length_min: float = 0.5**7
    length_max: float = 1.6
    succ_tol: int = 3
    fail_tol: int | None = None    # None -> max(4, D), as in the paper (q = 1)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TurboConfig:
        data = dict(data or {})
        known = set(cls.__dataclass_fields__)
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown bo.turbo keys {sorted(unknown)}; expected {sorted(known)}")
        cfg = cls(**data)
        if not 0 < cfg.length_min < cfg.length_init <= cfg.length_max:
            raise ValueError("bo.turbo needs 0 < length_min < length_init <= length_max")
        if cfg.succ_tol < 1 or (cfg.fail_tol is not None and cfg.fail_tol < 1):
            raise ValueError("bo.turbo.succ_tol / fail_tol must be >= 1")
        return cfg


@dataclass
class TurboState:
    """Trust-region size and success/failure counters (BoTorch `TurboState`)."""

    length: float
    succ_tol: int
    fail_tol: int
    length_min: float
    length_max: float
    length_init: float
    succ: int = 0
    fail: int = 0
    restarts: int = 0

    def update(self, success: bool) -> None:
        if success:
            self.succ, self.fail = self.succ + 1, 0
        else:
            self.succ, self.fail = 0, self.fail + 1
        if self.succ == self.succ_tol:
            self.length = min(2.0 * self.length, self.length_max)
            self.succ = 0
        elif self.fail == self.fail_tol:
            self.length /= 2.0
            self.fail = 0
        if self.length < self.length_min:   # collapsed: restart the region
            self.length = self.length_init
            self.succ = self.fail = 0
            self.restarts += 1


def trust_box(center: np.ndarray, length: float) -> tuple[np.ndarray, np.ndarray]:
    """[c - L/2, c + L/2] clipped to the unit cube."""
    half = 0.5 * length
    return np.clip(center - half, 0.0, 1.0), np.clip(center + half, 0.0, 1.0)


def _score(st: _State, row: int) -> tuple[bool, float]:
    """(feasible, value): the sign-adjusted objective (larger better) if
    feasible, else the negated total spread-scaled violation."""
    viol = 0.0
    for c in st.constraints:
        y = np.asarray(st.Y[c.metric], dtype=float)
        viol += float(c.violation(y[row : row + 1])[0]) / (float(np.std(y)) or 1.0)
    if viol <= 0:
        return True, float(st.obj_sign * st.Y[st.obj_metric][row])
    return False, -viol


class TurboGenerator(DropoutGenerator):
    def __init__(
        self, cfg: TurboConfig, budget: AcqfBudget, seed: int | None = None,
        kernel: str | None = None,
    ) -> None:
        super().__init__(DropoutConfig(d="all"), budget, seed=seed, kernel=kernel)
        self.turbo_cfg = cfg
        self.tr: TurboState | None = None
        self._seen: set[int] = set()
        self._best: tuple[bool, float] | None = None
        self.fit_failures = 0

    def update(self, state: _State) -> None:
        super().update(state)
        if self.tr is None:
            c = self.turbo_cfg
            n_dims = len(state.space.names)
            fail_tol = c.fail_tol if c.fail_tol is not None else max(4, n_dims)
            self.tr = TurboState(c.length_init, c.succ_tol, fail_tol, c.length_min,
                                 c.length_max, c.length_init)
        for row in np.argsort(state.trial_indices, kind="stable"):
            t = int(state.trial_indices[row])
            if t in self._seen:
                continue
            self._seen.add(t)
            feas, val = _score(state, int(row))
            prev = self._best
            if prev is None:
                success = True
            elif feas and prev[0]:
                success = val > prev[1] + 1e-3 * abs(prev[1])
            elif feas:
                success = True
            elif prev[0]:
                success = False
            else:
                success = val > prev[1] + 1e-3 * abs(prev[1])
            if prev is None or success:
                self._best = (feas, val)
            if prev is not None:   # the first point only seeds the incumbent
                self.tr.update(success)

    def _fit_and_optimize(
        self, n_dims: int, pending_u: np.ndarray | None,
    ) -> tuple[np.ndarray, float | None]:
        # Each attempt reseeds the fit, so a retry can succeed where the first failed; if all
        # fail, sample uniformly in the box rather than abort the campaign.
        for _ in range(FIT_RETRIES):
            try:
                return self._optimize_on(list(range(n_dims)), pending_u)
            except ModelFittingError:
                continue
        assert self.box is not None
        self.fit_failures += 1
        return self.rng.uniform(self.box[0], self.box[1]), None

    def candidate(self, pending_u: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        st = self.state
        if st is None or self.tr is None:
            raise RuntimeError("turbo generator has no state: call update() first")
        if len(st.U) < 3:
            return self._explore(st, pending_u)
        n_dims = st.U.shape[1]
        row = best_index(st.Y, st.obj_metric, st.obj_sign, st.constraints)
        self.box = trust_box(st.U[row], self.tr.length)
        self.last_pred = None
        u, acq = self._fit_and_optimize(n_dims, pending_u)
        u = np.clip(u, self.box[0], self.box[1])
        meta = {
            "spec": st.obj_metric, "d": n_dims, "dims": list(st.space.names), "mi": {},
            "fill": "none", "fill_src": int(st.trial_indices[row]), "select": "turbo",
            "acqf": self.last_acqf or "ei", "acq": None if acq is None else float(acq),
            "turbo_length": float(self.tr.length),
            "conv_pred": pred_columns(self.last_pred).get("conv_pred"),
        }
        known = [x for x in (st.U_all, pending_u) if x is not None]
        if known:
            # A collapsed box or a flat acqf repeats an earlier point, which Ax's
            # de-duplication rejects until GenerationStrategyRepeatedPoints kills the run.
            seen = np.vstack([np.atleast_2d(x) for x in known])
            lo, hi = self.box
            for _ in range(10):
                if not (np.abs(seen - u).max(axis=1) < _DUP_TOL).any():
                    break
                u = lo + (hi - lo) * self.rng.random(n_dims)
                meta = {**meta, "acqf": "random", "acq": None, "conv_pred": None,
                        "note": "repeated an earlier point: random in the trust box"}
                self.last_acqf = "random"
        return u, meta


def make_turbo_node(
    cfg: TurboConfig, budget: AcqfBudget, seed: int | None = None, kernel: str | None = None,
):
    node = make_dropout_node(
        DropoutConfig(d="all"), budget, seed=seed, kernel=kernel, name=NODE_NAME,
    )
    node.generator = TurboGenerator(cfg, budget, seed=seed, kernel=kernel)
    return node

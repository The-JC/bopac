"""Wraps a Problem to pin some of its BO parameters to a constant value.

Handy for a quick/cheap test campaign that only actually searches a subset
of the full space -- e.g. holding the tank geometry constant while iterating
on device sizing -- without editing the problem's own `parameters` list.
"""

from __future__ import annotations

from collections.abc import Sequence

from bopac.problems.base import Problem


class FixedProblem(Problem):
    """`inner` with `fixed` pinned: those names are dropped from `.parameters`
    entirely (Ax never sees them as a search dimension -- no GP dimension,
    no Sobol sampling, nothing to model) and merged back into every point
    just before it reaches `inner`.

    `inner._netlist_params` / `inner._size_params` (whichever it defines) is
    re-exposed here, pre-merged the same way, so `run_campaign`'s
    `best.yaml` sizing and any `--push-maestro` still see the *complete*
    netlist-ready point -- fixed values included -- even though the raw Ax
    parameterization doesn't carry them.

    Deliberately named `_wrapped`, not `_inner` -- `run_campaign`'s finalize
    step does a *one-level* `getattr(problem, "_inner", problem)` to reach
    past `CachedProblem` specifically (its own docstring says so) when
    looking for a sizer method. Reusing `_inner` here would make that same
    unwrap skip straight past this class to the raw problem underneath
    whenever `FixedProblem` sits outermost (no `CachedProblem`), losing the
    fixed-value merge and `KeyError`-ing on the raw problem's own sizer.
    """

    def __init__(self, inner: Problem, fixed: dict[str, float]) -> None:
        self._wrapped = inner
        self.name = inner.name
        self.parameters = [p for p in inner.parameters if p.name not in fixed]
        self.objective = inner.objective
        self.outcome_constraints = inner.outcome_constraints
        self.cache_version = getattr(inner, "cache_version", 1)
        self.cheap_truth = getattr(inner, "cheap_truth", False)
        self.maestro_var_names = inner.maestro_var_names
        self._fixed = dict(fixed)

        # Expose whichever sizer `inner` actually defines (never both --
        # `run_campaign` picks `_size_params` over `_netlist_params` if both
        # are present, so defining an unused one here would shadow the real
        # one on a problem that only implements the other).
        if hasattr(inner, "_size_params"):
            self._size_params = self._merged(inner._size_params)  # type: ignore[attr-defined]
        elif hasattr(inner, "_netlist_params"):
            self._netlist_params = self._merged(inner._netlist_params)  # type: ignore[attr-defined]

    def _merge(self, parameters: dict[str, float]) -> dict[str, float]:
        return {**self._fixed, **parameters}

    def _merged(self, fn):
        return lambda parameters: fn(self._merge(parameters))

    def setup(self) -> None:
        self._wrapped.setup()

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        return self._wrapped.evaluate(self._merge(parameters))

    def evaluate_batch(
        self, parameters_list: Sequence[dict[str, float]]
    ) -> list[dict[str, float] | None]:
        return self._wrapped.evaluate_batch([self._merge(p) for p in parameters_list])

    @property
    def last_batch_timings(self) -> list[dict[str, float]]:
        """The wrapped problem's per-point stage timings (see
        `SpectreProblem.last_batch_timings`), for run_campaign's journal."""
        return list(getattr(self._wrapped, "last_batch_timings", None) or [])

    def simulation_key(self, parameters: dict[str, float]) -> dict[str, float]:
        return self._wrapped.simulation_key(self._merge(parameters))

    def unreliable_metrics(self, outputs: dict[str, float]) -> set[str]:
        return self._wrapped.unreliable_metrics(outputs)

    def floored_metrics(self, outputs: dict[str, float]) -> set[str]:
        return self._wrapped.floored_metrics(outputs)

    def teardown(self) -> None:
        self._wrapped.teardown()

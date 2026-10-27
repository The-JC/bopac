"""DC operating-point pre-screen: skip the full simulation of a point whose
DC operating point already decides it is infeasible.

`PrescreenedProblem` wraps a `SpectreProblem` (the same way `CachedProblem`
does, so retries and aux decks inside the problem are untouched). For every
batch it first runs a DC-only copy of the problem's deck -- the same netlist
with the expensive analyses (`stb`, `tran`, `ac`, `noise`, `pz`, `pss`, ...)
removed, the `dcOp` analysis and operating-point `info` lines kept -- then:

- DC did not converge -> the point is skipped (a full run would fail too);
- a constraint on a metric the DC point fully determines
  (`SpectreProblem.dc_metrics`, e.g. an OTA's `power`) is violated by more than `MARGIN`
  -> skipped. Not a heuristic:
  the full run computes that metric from the same DC quantities (checked on
  real Spectre: identical on an LDO, within 1.2e-5 relative on miller), so
  a skipped point is infeasible no matter what the other analyses show;
- otherwise the point goes through the wrapped problem's normal evaluate.

A skipped point comes back abandoned (``on_skip="abandon"``, safe with any
generation strategy) or as its DC metrics alone (``"partial"``, for the
missing-data-aware `strategy: dropout` node, which fits each metric on the
trials that measured it -- e.g. an LDO's quiescent current is a DC
quantity, so a skipped point still teaches the objective model). Every
result carries a ``prescreen_skip`` diagnostic (1 / 0); diagnostics never
reach Ax.
"""

from __future__ import annotations

import re
import shutil
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from bopac import spectre, term
from bopac.optim.viz import constraint_list
from bopac.problems.base import Problem, SpectreProblem

#: Analyses dropped from the DC-only deck. `dc` and `info` stay.
_EXPENSIVE = ("stb", "tran", "ac", "noise", "pz", "pss", "pnoise", "pac", "pxf",
              "xf", "sp", "hb", "hbac", "hbnoise", "sweep", "montecarlo")
#: `name [(nodes)] analysis ...` -- an analysis statement whose type is expensive.
_ANALYSIS_RE = re.compile(
    rf"^\s*[A-Za-z_][\w.]*\s+(\([^)]*\)\s+)?({'|'.join(_EXPENSIVE)})\b"
)

ON_SKIP = ("abandon", "partial")

#: A DC-only run's operating point can differ from the full deck's in the
#: last digits (the solver converges slightly differently with other analyses
#: present: measured up to 1.2e-5 relative on miller's `power`), so a point is
#: skipped only when it misses a bound by more than this fraction of the bound.
MARGIN = 1e-4


def dc_only_text(text: str) -> str:
    """The deck with every expensive analysis statement (and its ``+`` or trailing-backslash
    continuation lines) commented out."""
    out, dropping, cont = [], False, False
    for line in text.splitlines():
        if dropping and (cont or line.lstrip().startswith("+")):
            out.append("// [prescreen] " + line)
            cont = line.rstrip().endswith("\\")
            continue
        dropping = bool(_ANALYSIS_RE.match(line))
        cont = dropping and line.rstrip().endswith("\\")
        out.append("// [prescreen] " + line if dropping else line)
    return "\n".join(out) + "\n"


def violated(
    metrics: dict[str, float], constraints: Sequence[str], *, margin: float = MARGIN,
) -> list[str]:
    """Constraints (as written) that `metrics` violates by more than
    ``margin`` x |bound|, checking only constraints whose metric is present."""
    bad = []
    for spec in constraints:
        for c in constraint_list([spec]):  # unparsable -> not screened
            v = metrics.get(c.metric)
            if v is None:
                continue
            tol = margin * abs(c.bound)
            if (c.op == "<=" and v > c.bound + tol) or (c.op == ">=" and v < c.bound - tol):
                bad.append(spec)
    return bad


class PrescreenedProblem(Problem):
    """See the module docstring. ``inner`` must be a `SpectreProblem` whose
    `dc_metrics` returns something (otherwise there is nothing to screen on)."""

    def __init__(self, inner: Problem, *, on_skip: str = "abandon") -> None:
        if on_skip not in ON_SKIP:
            raise ValueError(f"prescreen on_skip must be one of {list(ON_SKIP)}, not {on_skip!r}")
        if not isinstance(inner, SpectreProblem):
            raise TypeError(f"prescreen needs a SpectreProblem, got {type(inner).__name__}")
        self._inner: SpectreProblem = inner
        self.cache_version = getattr(inner, "cache_version", 1)
        self.name = inner.name
        self.parameters = inner.parameters
        self.objective = inner.objective
        self.outcome_constraints = inner.outcome_constraints
        self.on_skip = on_skip
        self.last_batch_timings: list[dict[str, float]] = []
        self.skipped = 0
        self.screened = 0
        self._deck_dir = Path(tempfile.mkdtemp(prefix=f"bopac_prescreen_{inner.name}_"))
        self._deck = self._deck_dir / f"{Path(inner.netlist_path).stem}_dconly.scs"
        self._deck.write_text(dc_only_text(Path(inner.netlist_path).read_text()))

    def setup(self) -> None:
        self._inner.setup()

    def _env(self) -> dict[str, str]:
        # the DC deck lives in a temp dir; `$BOPAC_NETLIST_DIR` includes must
        # still resolve against the original deck's directory
        base = self._inner._env or {}
        return {**base, "BOPAC_NETLIST_DIR": str(Path(self._inner.netlist_path).resolve().parent)}

    def _screen(self, parameters_list: Sequence[dict[str, float]]):
        """Run the DC deck for every point. Returns per point
        (skip, dc_metrics_or_None, reason, seconds)."""
        inner: Any = self._inner   # raw-based DC hooks live on the spec problem, not SpectreProblem
        raw_based = hasattr(inner, "dc_metrics_from_raw")   # spec: OCEAN on the raw directory
        work = Path(tempfile.mkdtemp(dir=self._deck_dir)) if raw_based else None
        t0 = time.perf_counter()
        results = spectre.simulate_netlists(
            self._deck,
            [inner._sim_params(p) for p in parameters_list],
            env=self._env(),
            max_workers=inner.spectre_workers,
            work_dir=work,
            spectre_args=inner.spectre_args,
            fast_psf_parser=inner.spectre_fast_psf_parser,
            psf_format=inner.spectre_psf_format,
            parse_psf=not raw_based,
        ) if raw_based or len(parameters_list) > 1 else [spectre.simulate_netlist(
            self._deck, inner._sim_params(parameters_list[0]), env=self._env(),
            spectre_args=inner.spectre_args,
            fast_psf_parser=inner.spectre_fast_psf_parser,
            psf_format=inner.spectre_psf_format,
        )]
        per_point = (time.perf_counter() - t0) / max(1, len(parameters_list))

        def dc_of(i: int, res):
            if raw_based:
                assert work is not None
                raw = inner._raw_dir(res, work / f"point_{i:04d}")
                if raw is None:
                    raise ValueError("no raw directory")
                return inner.dc_metrics_from_raw(raw)
            return inner.dc_metrics(res.data)

        def one(i: int):
            res = results[i]
            spectre.raise_for_environment_error(res, self._deck)
            if not res.ok or (not raw_based and not res.data):
                return (True, None, "DC did not converge", per_point)
            try:
                dc = dc_of(i, res)
            except (RuntimeError, ValueError, KeyError, TypeError) as exc:
                return (False, None, f"dc_metrics raised {exc!r}; not screened", per_point)
            bad = violated(dc, self.outcome_constraints)
            return (bool(bad), dc, ", ".join(bad), per_point)

        try:
            if raw_based:
                with ThreadPoolExecutor(max_workers=max(1, inner._pool_kwargs["size"])) as ex:
                    return list(ex.map(one, range(len(results))))
            return [one(i) for i in range(len(results))]
        finally:
            if work is not None:
                shutil.rmtree(work, ignore_errors=True)

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        return self.evaluate_batch([parameters])[0]

    def evaluate_batch(
        self, parameters_list: Sequence[dict[str, float]]
    ) -> list[dict[str, float] | None]:
        n = len(parameters_list)
        screen = self._screen(parameters_list)
        results: list[dict[str, float] | None] = [None] * n
        timings: list[dict[str, float]] = [{"prescreen": s[3]} for s in screen]
        run = [i for i, s in enumerate(screen) if not s[0]]
        self.screened += n
        for i, (skip, dc, reason, _) in enumerate(screen):
            if not skip:
                continue
            self.skipped += 1
            print(term.dim(f"  prescreen: skipped full simulation ({reason})"))
            if self.on_skip == "partial" and dc is not None:
                results[i] = {**dc, "prescreen_skip": 1.0}
        if run:
            fresh = self._inner.evaluate_batch([parameters_list[i] for i in run])
            inner_t = list(getattr(self._inner, "last_batch_timings", None) or [])
            for k, (i, outputs) in enumerate(zip(run, fresh, strict=True)):
                if outputs is not None:
                    outputs = {**outputs, "prescreen_skip": 0.0}
                results[i] = outputs
                if k < len(inner_t):
                    timings[i] = {**inner_t[k], **timings[i]}
        self.last_batch_timings = timings
        return results

    def simulation_key(self, parameters: dict[str, float]) -> dict[str, float]:
        return self._inner.simulation_key(parameters)

    def unreliable_metrics(self, outputs: dict[str, float]) -> set[str]:
        return self._inner.unreliable_metrics(outputs)

    def floored_metrics(self, outputs: dict[str, float]) -> set[str]:
        return self._inner.floored_metrics(outputs)

    def teardown(self) -> None:
        self._inner.teardown()
        if self.screened:
            print(term.dim(
                f"prescreen[{self.name}]: skipped {self.skipped}/{self.screened} full "
                f"simulations ({self.skipped / self.screened:.0%})"
            ))

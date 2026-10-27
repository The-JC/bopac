"""BO acquisition-function surface extraction for the campaign journal.

`extract_acqf_setup` snapshots the fitted surrogate (Ax's MBM adapter, or the
dropout node's whole-space `DropoutAdapter`) and the incumbent off the live
client; `record_slices_from` then walks a 1-D grid through the incumbent for each
searched parameter, evaluates the GP posterior (mean / sigma) for every metric
plus a constrained-expected-improvement proxy, and returns tidy rows;
`record_contour_from` does the analogous 2-D pair. `run_campaign` flushes these
to `acqf/*.parquet` (the grid predictions run on a recorder thread); the figures
are built later in `bopac.analysis` (plotly, animated over the recorded snapshots).

Everything Ax-internal is reached defensively: `extract_acqf_setup` returns
`None` rather than raising when there is no fitted model yet (e.g. still in the
Sobol phase), so recording naturally starts when BO does.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

from bopac.optim.rng import isolated_torch_rng

_CONSTRAINT_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*(<=|>=)\s*([-+0-9.eE]+)\s*$")


def _contour_pairs(spec) -> tuple[tuple[str, str], ...]:
    """Normalise ``viz.contour`` to an ordered, de-duplicated tuple of
    ``(x, y)`` pairs. Accepts:

    * ``[x, y]``                       -- a single pair
    * ``[a, b, c, ...]`` (3+ names)    -- every unordered pair among them
    * ``[[x, y], [a, b], ...]``        -- an explicit list of pairs
    """
    if not spec:
        return ()

    def _add(pairs: list[tuple[str, str]], a: str, b: str) -> None:
        p = (a, b)
        if a != b and p not in pairs and p[::-1] not in pairs:
            pairs.append(p)

    pairs: list[tuple[str, str]] = []
    if all(isinstance(e, str) for e in spec):
        names: list[str] = []
        for s in spec:  # de-dupe, keep order
            if str(s) not in names:
                names.append(str(s))
        if len(names) < 2:
            raise ValueError("viz: contour needs at least two distinct parameter names")
        if len(names) == 2:
            return ((names[0], names[1]),)
        from itertools import combinations
        for a, b in combinations(names, 2):
            _add(pairs, a, b)
        return tuple(pairs)
    for e in spec:
        if not (isinstance(e, (list, tuple)) and len(e) == 2):
            raise ValueError("viz: contour entries must be [x, y] parameter-name pairs")
        _add(pairs, str(e[0]), str(e[1]))
    return tuple(pairs)


@dataclass(frozen=True)
class VizConfig:
    """Campaign YAML ``viz:`` block. Present (and ``enabled``) => record a
    per-parameter GP-slice snapshot to ``acqf/`` every ``record_every`` BO
    trials while the MBM node is active. ``n_grid`` sets the slice resolution,
    ``params`` restricts the slices to the named parameters.

    ``contour`` drives the 2-D snapshots -- a single ``[x, y]`` pair, a flat
    list of 3+ names (every pair among them), or an explicit list of pairs.
    ``contour_every`` throttles them independently of the slices (defaults to
    ``record_every``); ``contour_n_grid`` is their (coarser) grid.
    """

    enabled: bool = False
    record_every: int = 1
    n_grid: int = 41
    params: tuple[str, ...] | None = None  # slices; None = all
    contour: tuple[tuple[str, str], ...] = ()  # normalised (x, y) pairs
    contour_every: int | None = None          # None -> record_every
    contour_n_grid: int = 25

    @property
    def contour_stride(self) -> int:
        return self.contour_every or self.record_every

    def strides(self, batch_size: int) -> tuple[int, int]:
        """``(record_every, contour_every)`` in BO trials as recorded at ``batch_size``: each
        rounded up to whole rounds. A snapshot is only taken between rounds (right after a
        round's ask), so an interval that is not a multiple of the batch would drift against
        the round grid: 5 at batch size 4 becomes 8 (every 2nd round)."""
        b = max(1, int(batch_size))

        def up(n: int) -> int:
            return -(-max(1, int(n)) // b) * b

        return up(self.record_every), up(self.contour_stride)

    @classmethod
    def from_dict(cls, data) -> VizConfig:
        """Build a `VizConfig` from the campaign YAML's ``viz:`` value.
        Accepts the bare booleans ``viz: false`` / ``viz: true`` (disabled /
        enabled with every default) as shortcuts for the common cases, on
        top of the full mapping form; rejects an unknown key so a typo'd
        option doesn't silently no-op."""
        if data is None or data is False:
            return cls(enabled=False)
        if data is True:
            return cls(enabled=True)
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        unknown = set(data) - known
        if unknown:
            raise ValueError(
                f"unknown viz: config keys {sorted(unknown)}; expected {sorted(known)}"
            )
        params = data.get("params")
        return cls(
            enabled=data.get("enabled", True),
            record_every=data.get("record_every", 1),
            n_grid=data.get("n_grid", 41),
            params=tuple(params) if params else None,
            contour=_contour_pairs(data.get("contour")),
            contour_every=data.get("contour_every"),
            contour_n_grid=data.get("contour_n_grid", 25),
        )


@dataclass(frozen=True)
class Constraint:
    metric: str
    op: str  # "<=" or ">="
    bound: float

    def satisfied_by(self, value: float) -> bool:
        return value <= self.bound if self.op == "<=" else value >= self.bound


def parse_constraints(specs) -> dict[str, list[Constraint]]:
    """Parse each `outcome_constraints` string ('metric <= bound' / 'metric
    >= bound') into a `Constraint`, grouped by metric name in spec order --
    a list, since a metric can carry two (a two-sided band like an oscillator's
    `log_f_osc >= a` / `log_f_osc <= b`). A spec that doesn't
    match the simple pattern is silently dropped -- Ax itself is the source
    of truth for enforcing constraints during optimization; this local
    re-parse only backs the visualization / progress-display feasibility
    approximation, so a constraint syntax it can't parse just doesn't show
    up there."""
    out: dict[str, list[Constraint]] = {}
    for spec in specs or ():
        m = _CONSTRAINT_RE.match(spec)
        if m:
            out.setdefault(m.group(1), []).append(
                Constraint(m.group(1), m.group(2), float(m.group(3)))
            )
    return out


def constraint_list(specs) -> list[Constraint]:
    """Every parsed constraint, flat, in spec order (both sides of a band)."""
    return [c for cs in parse_constraints(specs).values() for c in cs]


def is_feasible(outcomes: dict[str, float], constraint_specs) -> bool:
    """True if every parsed outcome constraint is satisfied by *outcomes*
    (a plain threshold check -- deterministic simulator, no noise CI)."""
    return all(
        c.metric in outcomes and c.satisfied_by(outcomes[c.metric])
        for c in constraint_list(constraint_specs)
    )


def objective_metric(objective: str) -> tuple[str, bool]:
    """(metric_name, maximize) for the *first* objective in the string
    ('gain', '-1 * booth', or a multi-objective 'gbw, -1 * power')."""
    return objective_metrics(objective)[0]


def objective_metrics(objective: str) -> list[tuple[str, bool]]:
    """[(metric_name, maximize), ...] -- one entry per comma-separated
    objective. 'gbw' -> [('gbw', True)]; 'gbw, -1 * power' ->
    [('gbw', True), ('power', False)]. A length > 1 is a multi-objective
    (Pareto) campaign."""
    return [
        (part.rsplit("*", maxsplit=1)[-1].strip(), not part.strip().startswith("-"))
        for part in objective.split(",")
        if part.strip()
    ]


def _mbm_adapter(client):
    """The fitted TorchAdapter of the MBM node, or None if not available."""
    try:
        gs = client._generation_strategy
        for node in gs._nodes:
            if node.name != "MBM":
                continue
            for spec in node.generator_specs:
                adapter = getattr(spec, "_fitted_adapter", None)
                if adapter is not None and hasattr(adapter, "predict"):
                    return adapter
    except Exception:  # noqa: BLE001 - never break the campaign over a plot
        return None
    return None


def _dropout_adapter(client):
    """The `dropout` strategy's whole-space surrogate (`bopac.optim.dropout.DropoutAdapter`),
    rebuilt from the experiment as it is now; None for another strategy or too little data."""
    try:
        from bopac.optim.dropout import build_state

        gs = client._generation_strategy
        for node in gs._nodes:
            gen = getattr(node, "generator", None)
            if gen is None or not hasattr(gen, "snapshot_adapter"):
                continue
            exp = client._experiment
            return gen.snapshot_adapter(build_state(exp, exp.lookup_data()))
    except Exception:  # noqa: BLE001 - never break the campaign over a plot
        return None
    return None


def _feasible_mask(df, constraints: dict[str, list[Constraint]]):
    """Boolean array over df rows using a plain threshold on the observed
    metric columns -- consistent with `is_feasible` / the `best/` scalar,
    rather than Ax's CI-aware `is_feasible` column."""
    import numpy as np

    ok = np.ones(len(df), dtype=bool)
    for c in (c for cs in constraints.values() for c in cs):
        if c.metric in df.columns:
            vals = df[c.metric].to_numpy(dtype=float)
            ok &= (vals <= c.bound) if c.op == "<=" else (vals >= c.bound)
    return ok


def _feasibility_prob(mean: float, sd: float, c: Constraint) -> float:
    """P(constraint satisfied) under a Gaussian posterior `N(mean, sd^2)` for
    the constrained metric -- the standard Gaussian-CDF feasibility term used
    to gate the EI proxy in `record_slices_from`/`record_contour_from`. A
    zero-variance posterior (`sd <= 0`) degenerates to a hard 0/1 check."""
    if sd <= 0:
        return 1.0 if (mean <= c.bound if c.op == "<=" else mean >= c.bound) else 0.0
    z = (c.bound - mean) / sd
    cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return cdf if c.op == "<=" else 1.0 - cdf


def _incumbent_and_grids(client, obj_metric: str, maximize: bool, constraints):
    """Shared setup for the two recorders: the experiment dataframe (with a
    plain-threshold `_feas` column), the search-space parameter configs, the
    incumbent parameterization (best feasible observed objective, else best
    observed, else the search-space centre), and the incumbent's objective
    value. Returns `None` when the objective metric has no observed values."""
    from ax.service.utils.report_utils import exp_to_df

    df = exp_to_df(client._experiment)
    if obj_metric not in df.columns:
        return None
    df["_feas"] = _feasible_mask(df, constraints)
    param_cfgs = {p.name: p for p in client._experiment.search_space.parameters.values()}

    # An MBM adapter only exists after >=1 completed scored trial, so a caller
    # that got past `_mbm_adapter(...) is not None` will never hit this guard --
    # it just keeps the two recorders total.
    scored = df[df[obj_metric].notna()]
    if scored.empty:
        return None
    if scored["_feas"].any():
        scored = scored[scored["_feas"]]
    best_idx = scored[obj_metric].idxmax() if maximize else scored[obj_metric].idxmin()
    best_row = scored.loc[best_idx]
    incumbent = {name: float(best_row[name]) for name in param_cfgs}
    best_f = float(best_row[obj_metric])
    return df, param_cfgs, incumbent, best_f


def _param_grid(cfg, n_grid: int):
    """1-D grid across a RangeParameterConfig's bounds -- geometric for a
    positive log-scaled parameter, linear otherwise. Returns `(grid, log)`."""
    import numpy as np

    lo, hi = float(cfg.lower), float(cfg.upper)
    log = bool(getattr(cfg, "log_scale", False))
    grid = np.geomspace(lo, hi, n_grid) if log and lo > 0 else np.linspace(lo, hi, n_grid)
    return grid, log


@dataclass(frozen=True)
class AcqfSetup:
    """Everything the surface recorders need that touches the live Ax `client`,
    extracted once so `record_*_from` can run off-thread while the campaign
    keeps asking / telling. Cheap to hold: the fitted adapter (read-only for
    `predict`), the incumbent parameterisation, and the search-space configs."""

    adapter: Any  # a fitted TorchAdapter -- only `.predict` / `.outcomes` are used
    obj_metric: str
    maximize: bool
    constraints: dict
    param_cfgs: dict
    incumbent: dict
    best_f: float
    metrics: list[str]
    #: `bopac.optim.convergence.make_truth_fn`'s function, or `None` -- a
    #: `cheap_truth` problem's true objective, evaluated along each 1-D
    #: slice (see `record_slices_from`'s `true` column) so the board's Acqf
    #: tab can draw it without importing the problem.
    truth_fn: Any = None


def extract_acqf_setup(
    client, objective: str, outcome_constraints, truth_fn: Any = None,
) -> AcqfSetup | None:
    """Snapshot the fitted MBM model + incumbent from `client`. `None` while
    still in the Sobol phase (no adapter) or before any scored trial. Run this
    on the campaign thread; hand the result to `record_slices_from` /
    `record_contour_from`, which never touch `client`."""
    adapter = _mbm_adapter(client) or _dropout_adapter(client)
    if adapter is None:
        return None
    obj_metric, maximize = objective_metric(objective)
    constraints = parse_constraints(outcome_constraints)
    setup = _incumbent_and_grids(client, obj_metric, maximize, constraints)
    if setup is None:
        return None
    _df, param_cfgs, incumbent, best_f = setup
    return AcqfSetup(
        adapter=adapter, obj_metric=obj_metric, maximize=maximize,
        constraints=constraints, param_cfgs=param_cfgs, incumbent=incumbent,
        best_f=best_f, metrics=list(adapter.outcomes), truth_fn=truth_fn,
    )


def record_slices_from(
    setup: AcqfSetup, *, n_grid: int = 41, only: list[str] | None = None,
) -> pd.DataFrame | None:
    """For each searched parameter (optionally restricted to `only`), a 1-D
    grid through the incumbent: GP posterior mean / sigma per metric + the
    constrained-EI proxy, plus -- for a `cheap_truth` problem (`setup.
    truth_fn` not `None`) -- the true objective at each grid point, in a
    ``true`` column (`NaN` on every non-objective-metric row: there's only
    one true value per grid point, not one per metric). Rows: ``param,
    metric, grid_i, x, mean, sigma, acqf, true``.
    """
    import numpy as np
    from ax.core.observation import ObservationFeatures

    adapter = setup.adapter
    obj_metric, maximize, constraints = setup.obj_metric, setup.maximize, setup.constraints
    param_cfgs, incumbent, best_f, metrics = (
        setup.param_cfgs, setup.incumbent, setup.best_f, setup.metrics,
    )

    names = [n for n in param_cfgs if (only is None or n in only)]
    if not names:
        return None  # `only` matched no searched parameter -- nothing to record
    rows: list[dict] = []
    for pname in names:
        grid, _log = _param_grid(param_cfgs[pname], n_grid)
        points = [{**incumbent, pname: float(g)} for g in grid]
        obsf = [ObservationFeatures(parameters=p) for p in points]
        with isolated_torch_rng():   # another thread may use torch / this model (rng.py)
            mean, cov = adapter.predict(obsf)
        sd = {k: np.sqrt(np.clip(cov[k][k], 0, None)) for k in metrics}
        true_vals = None
        if setup.truth_fn is not None:
            true_vals = [setup.truth_fn(p) for p in points]

        mu_o = np.asarray(mean[obj_metric])
        sd_o = np.clip(np.asarray(sd[obj_metric]), 1e-12, None)
        z = (mu_o - best_f) / sd_o if maximize else (best_f - mu_o) / sd_o
        norm_cdf = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
        norm_pdf = np.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
        ei = sd_o * (z * norm_cdf + norm_pdf)
        for cm, cs in constraints.items():
            if cm not in mean:
                continue
            for c in cs:
                pf = np.array([
                    _feasibility_prob(m_, s_, c)
                    for m_, s_ in zip(mean[cm], sd[cm], strict=True)
                ])
                ei = ei * pf

        rows.extend(
            {
                "param": pname,
                "metric": metric,
                "grid_i": i,
                "x": float(gx),
                "mean": float(mean[metric][i]),
                "sigma": float(sd[metric][i]),
                "acqf": float(ei[i]),
                "true": (
                    float("nan") if true_vals is None or metric != obj_metric
                    or true_vals[i] is None else float(true_vals[i])
                ),
            }
            for i, gx in enumerate(grid)
            for metric in metrics
        )
    df = pd.DataFrame(
        rows, columns=["param", "metric", "grid_i", "x", "mean", "sigma", "acqf", "true"]
    )
    return df.astype(dict.fromkeys(("x", "mean", "sigma", "acqf", "true"), "float32"))


def record_contour_from(
    setup: AcqfSetup, x: str, y: str, *, n_grid: int = 25,
) -> pd.DataFrame | None:
    """The objective GP posterior mean + model P(feasible) over the ``(x, y)``
    grid, other parameters pinned at the incumbent. Rows:
    ``cell, x, y, mean, feas_prob``; `None` when either axis is not a searched
    parameter."""
    import numpy as np
    from ax.core.observation import ObservationFeatures

    adapter, obj_metric, constraints = setup.adapter, setup.obj_metric, setup.constraints
    param_cfgs, incumbent = setup.param_cfgs, setup.incumbent
    if x not in param_cfgs or y not in param_cfgs:
        return None

    gx, _ = _param_grid(param_cfgs[x], n_grid)
    gy, _ = _param_grid(param_cfgs[y], n_grid)
    xx, yy = np.meshgrid(gx, gy)
    obsf = [
        ObservationFeatures(parameters={**incumbent, x: float(a), y: float(b)})
        for a, b in zip(xx.ravel(), yy.ravel(), strict=True)
    ]
    with isolated_torch_rng():   # another thread may use torch / this model (rng.py)
        mean, cov = adapter.predict(obsf)
    zz = np.asarray(mean[obj_metric], dtype=float)
    feas = np.ones_like(zz)
    for cm, cs in constraints.items():
        if cm not in mean:
            continue
        sd_c = np.sqrt(np.clip(cov[cm][cm], 0, None))
        for c in cs:
            feas = feas * np.asarray([
                _feasibility_prob(m_, s_, c)
                for m_, s_ in zip(mean[cm], sd_c, strict=True)
            ])
    # `cell` is an explicit row ordinal (`meshgrid(gx, gy).ravel()` order: x
    # fastest) -- the reader reshapes on it rather than trusting parquet to
    # preserve insertion order.
    return pd.DataFrame({
        "cell": np.arange(xx.size, dtype="int32"),
        "x": xx.ravel().astype("float32"),
        "y": yy.ravel().astype("float32"),
        "mean": zz.astype("float32"),
        "feas_prob": feas.astype("float32"),
    })

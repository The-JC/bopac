"""Surrogate-model uncertainty, journaled per BO trial as a convergence read.

Three numbers, written into `trials.jsonl` by `run_campaign` (MBM path, here)
and `bopac.optim.dropout` (dropout path, via its own `meta`/`trial_provenance`):

* ``conv_acq`` -- the acquisition value at the chosen candidate (for qLogEI /
  qLogNEI, the log-EI value; for the dropout node it can also be a log-PoF or
  a logEI + log-P(valid) value -- see `dropout.DropoutGenerator._optimize_on`).
  Units: whatever that acqf returns (a log-acquisition, not a probability or
  a raw EI in the objective's own units).
* ``conv_sd_cand`` -- the objective GP's posterior standard deviation at the
  chosen candidate, in the model's *standardized* units (post-`StandardizeY`
  for MBM; the dropout node's own hand-rolled Winsorize->BilogY->Standardize
  target space for dropout) -- comparable across problems whose raw
  objective scale differs wildly.
* ``conv_sd_mean`` -- the mean of that same posterior sd over a fixed set of
  quasi-random points (`conv_points`), the "total model uncertainty". MBM
  evaluates it over the full D-dim parameter box; the dropout node evaluates
  it over the *selected* d-dim subspace of that same box (see `conv_space`).

For a ``Problem`` that opts in with ``cheap_truth = True`` (its `evaluate()`
is a pure, instant function -- the synthetic benchmarks, never a circuit: a
real sim is never "cheap"), four more columns compare the objective GP
against the *true* objective over that same fixed point set, both overall
and restricted to its best 10% (where it matters for the search):
``conv_rmse_true``, ``conv_cover95`` (fraction within mean +/- 1.96 sd --
~0.95 means well calibrated), ``conv_rmse_true_near``, ``conv_cover95_near``.
Both the model and the truth are read in the *same* standardized units (see
`rmse_coverage`'s callers) and at the *same* points, or the comparison is
meaningless.

Two more columns read the objective GP's kernel directly: ``conv_lengthscales``
(a JSON object ``{param: lengthscale}``, in the model's own input units --
Ax's `[0, 1]`-normalized, log-scaled-where-the-parameter-is for MBM; the
dropout node's own `[0, 1]` log-aware `Space` for dropout -- the two are
*not* the same scale) and ``conv_eff_dim`` (the participation ratio of the
per-dimension relevances ``1/lengthscale**2``: ``(sum r)**2 / sum r**2``,
"how many dimensions the model currently thinks matter"). MBM reports every
parameter; the dropout node only the ``d`` it selected that step.

Every entry point here is best-effort: it returns `{}` / `None` rather than
raising, and the first failure prints one warning (not one per trial) --
nothing in this module may ever cost a campaign a trial. Nothing here may
touch any RNG that feeds a BO node's own candidate generation: `conv_points`
is deterministic given the campaign seed, and the MBM path forks torch's RNG
around its one `adapter.predict` call defensively (`predict` doesn't sample,
but a BoTorch-internal change doing so unnoticed must not get to shift the
next round's MBM proposals).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

#: Every `conv_*` journal column this module defines, in journal order -- the dropout node's
#: `trial_provenance` copies them in this order, `bopac.analysis` merges them back from
#: `trials.jsonl` (Ax's `trials.parquet` drops them).
CONV_COLS = (
    "conv_acq", "conv_sd_cand", "conv_sd_mean", "conv_space",
    "conv_rmse_true", "conv_cover95", "conv_rmse_true_near", "conv_cover95_near",
    "conv_lengthscales", "conv_eff_dim", "conv_pred",
)

#: z for a 95% two-sided Gaussian interval -- `conv_cover95`'s threshold.
_Z95 = 1.96
#: fraction of the fixed point set that counts as "near" the optimum for
#: `conv_rmse_true_near` / `conv_cover95_near`.
_NEAR_FRAC = 0.1

#: points in the fixed quasi-random set used for `conv_sd_mean` -- "the"
#: total-uncertainty yardstick for a run, held constant across every BO step.
N_POINTS = 1024

#: XOR'd onto the campaign seed so this point set is independent of the
#: Sobol survey / Sobol-phase draws (those start at sd ~ 0 right at the
#: point itself, which would bias conv_sd_mean low if reused) and of the
#: MBM/dropout node's own RNG stream. Arbitrary, fixed -- never changes once
#: in use, or old runs' point sets would silently stop matching new ones.
_SEED_SALT = 7919

_warned = False


def _warn_once(msg: str) -> None:
    global _warned  # noqa: PLW0603 -- a tiny print-once latch, not shared mutable state
    if _warned:
        return
    _warned = True
    from bopac import term

    print(term.dim(f"  (convergence logging: {msg} -- skipping for the rest of this run)"))


def conv_points(n_dims: int, seed: int | None, n: int = N_POINTS) -> np.ndarray:
    """``n`` x ``n_dims`` scrambled-Sobol points in the unit box, deterministic
    given ``seed`` -- built once per campaign (`run_campaign` / the dropout
    node each cache their own call), then reused at every BO step so
    ``conv_sd_mean`` is read against a constant yardstick. ``seed=None`` (no
    ``--seed``/``seed:`` given) still returns a fixed, reproducible set, not
    real randomness -- only the salt is used."""
    from scipy.stats import qmc

    derived = (int(seed) if seed is not None else 0) + _SEED_SALT
    return qmc.Sobol(d=n_dims, scramble=True, seed=derived).random(n)


def _denormalize(unit: np.ndarray, names: list[str], param_cfgs: dict) -> list[dict[str, Any]]:
    """``unit`` (unit box) -> raw parameter dicts, geometric for a positive
    log-scaled parameter -- the same convention as `viz._param_grid` /
    `dropout.Space.denormalize`, just vectorised over every named column."""
    cols: dict[str, np.ndarray] = {}
    for j, name in enumerate(names):
        cfg = param_cfgs[name]
        lo, hi = float(cfg.lower), float(cfg.upper)
        log = bool(getattr(cfg, "log_scale", False))
        col = unit[:, j]
        if log and lo > 0:
            cols[name] = np.exp(np.log(lo) + col * (np.log(hi) - np.log(lo)))
        else:
            cols[name] = lo + col * (hi - lo)
    return [{name: float(cols[name][i]) for name in names} for i in range(unit.shape[0])]


def make_truth_fn(
    problem: Any, obj_metric: str,
) -> Callable[[dict[str, float]], float | None] | None:
    """``None`` unless ``problem.cheap_truth`` -- else a ``params -> true
    objective value`` function, for `conv_rmse_true` / `conv_cover95`.
    Calls `problem.evaluate` directly (bypassing `evaluate_batch`/caching --
    pointless overhead for a pure, instant function), `None` on a failed or
    abandoned-style evaluation. `problem.cheap_truth` is a promise that this
    is safe to call many times, off-trial, with no side effects -- see its
    docstring on `Problem`."""
    if not getattr(problem, "cheap_truth", False):
        return None

    def fn(params: dict[str, float]) -> float | None:
        try:
            out = problem.evaluate(dict(params))
        except Exception:  # noqa: BLE001 -- one bad point must not stop the comparison
            return None
        if out is None or obj_metric not in out:
            return None
        return float(out[obj_metric])

    return fn


def rmse_coverage(
    err_std: np.ndarray, sd_std: np.ndarray, rank_key: np.ndarray,
) -> dict[str, float]:
    """``conv_rmse_true`` / ``conv_cover95`` (+ their ``_near`` siblings, the
    best `_NEAR_FRAC` of the set by `rank_key`, descending) from the model's
    standardized error (``mean - truth``, already in the model's own
    standardized units) and standardized posterior sd, both arrays over the
    same fixed point set in the same order. ``rank_key`` is the true
    objective value oriented "higher is better" (``obj_sign * truth``), so
    "near" always means "near the optimization goal", whichever direction
    that is. Non-finite entries (a failed truth evaluation) are dropped from
    every statistic; `{}` when nothing finite is left."""
    err = np.asarray(err_std, dtype=float)
    sd = np.clip(np.asarray(sd_std, dtype=float), 1e-12, None)
    key = np.asarray(rank_key, dtype=float)
    finite = np.isfinite(err) & np.isfinite(sd) & np.isfinite(key)
    if not finite.any():
        return {}
    err, sd, key = err[finite], sd[finite], key[finite]
    out = {
        "conv_rmse_true": float(np.sqrt(np.mean(err**2))),
        "conv_cover95": float(np.mean(np.abs(err) <= _Z95 * sd)),
    }
    k = max(1, round(_NEAR_FRAC * len(err)))
    near = np.argsort(-key)[:k]
    out["conv_rmse_true_near"] = float(np.sqrt(np.mean(err[near] ** 2)))
    out["conv_cover95_near"] = float(np.mean(np.abs(err[near]) <= _Z95 * sd[near]))
    return out


def pred_columns(pred: Mapping[str, tuple[float, float]] | None) -> dict[str, str]:
    """``{conv_pred: <json>}`` -- ``{metric: [mean, sd]}``, the model's
    posterior at the point that was proposed, in each metric's own units
    (``log_*`` metrics in log units). The dashboard compares it with what was
    then measured (see `analysis.prediction_error_frame`). ``{}`` when empty
    or non-finite, so a replaced / unmodelled proposal logs nothing."""
    if not pred:
        return {}
    clean = {
        m: [mu, sd] for m, (mu, sd) in pred.items()
        if np.isfinite(mu) and np.isfinite(sd)
    }
    return {"conv_pred": json.dumps(clean)} if clean else {}


def mbm_conv_extra(
    client: Any,
    trial_index: int,
    obj_metric: str,
    params: Mapping[str, Any],
    conv_u: np.ndarray,
    param_names: list[str],
    *,
    maximize: bool = True,
    conv_truth_raw: np.ndarray | None = None,
) -> dict[str, float | str]:
    """``{conv_acq, conv_sd_cand, conv_sd_mean, conv_space: "full"}`` (plus
    the ``conv_rmse_true``/``conv_cover95`` family when `conv_truth_raw` is
    given -- the true objective at each of `conv_u`'s points, cached once
    per campaign by the caller) for a trial the Ax MBM node generated, else
    ``{}`` -- a Sobol/Center trial, a trial from a fallback node, or any
    failure along the way (Ax-internal attribute names that moved, an
    adapter with no `StandardizeY` transform, ...). Gated on the trial's own
    generator run naming the node ``"MBM"`` (not on whether an MBM adapter
    exists at all): after the first MBM fit, `_mbm_adapter` keeps returning
    the *last* one even while a later round's trial came from a different
    node, which would otherwise mislabel it.
    """
    try:
        trial = client._experiment.trials[trial_index]
        gr = trial.generator_runs[-1]
        if getattr(gr, "_generation_node_name", None) != "MBM":
            return {}
        from bopac.optim.viz import _mbm_adapter

        adapter = _mbm_adapter(client)
        if adapter is None:
            return {}
        param_cfgs = client._experiment.search_space.parameters
        pred = _mbm_predict(adapter, obj_metric, params, conv_u, param_names, param_cfgs)
        if pred is None:
            return {}
        mean_raw, sd_std, ystd, cand_pred = pred
        out: dict[str, float | str] = {
            "conv_sd_cand": sd_std[0], "conv_sd_mean": float(np.mean(sd_std[1:])),
            "conv_space": "full",
        }
        out.update(pred_columns(cand_pred))
        md = gr.gen_metadata or {}
        acq = md.get("expected_acquisition_value")
        if acq is not None:
            out["conv_acq"] = float(acq)
        if conv_truth_raw is not None:
            # (mean - truth) / Ystd: the Ymean shift StandardizeY also
            # applies cancels in this difference, so only Ystd is needed.
            err_std = (mean_raw[1:] - conv_truth_raw) / ystd
            sign = 1.0 if maximize else -1.0
            out.update(rmse_coverage(err_std, sd_std[1:], sign * conv_truth_raw))
        ls = mbm_lengthscales(adapter, obj_metric)
        if ls:
            out.update(lengthscale_columns(ls))
        return out
    except Exception as exc:  # noqa: BLE001 -- never break a campaign over a diagnostic
        _warn_once(f"MBM path failed ({exc})")
        return {}


def mbm_truth_values(
    conv_u: np.ndarray, param_names: list[str], param_cfgs: dict,
    truth_fn: Callable[[dict[str, float]], float | None],
) -> np.ndarray:
    """The true objective at every `conv_u` point (NaN where `truth_fn`
    failed) -- computed once per campaign by the caller, since `conv_u`'s
    raw mapping never changes within one run."""
    points = _denormalize(conv_u, param_names, param_cfgs)
    return np.array([
        (float("nan") if v is None else v) for v in (truth_fn(p) for p in points)
    ])


def _mbm_predict(
    adapter: Any, obj_metric: str, params: Mapping[str, Any],
    conv_u: np.ndarray, param_names: list[str], param_cfgs: dict,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, tuple[float, float]]] | None:
    """``(mean_raw, sd_std, ystd, cand_pred)`` at ``[candidate] + conv_u``'s denormalized
    points (length ``1 + len(conv_u)``, candidate first): `mean_raw` is
    `adapter.predict`'s raw (untransformed) posterior mean; `sd_std` is that
    same posterior's sd divided by `StandardizeY`'s `Ystd[obj_metric]`
    (standardized units). `None` when the adapter carries no `StandardizeY`
    for this metric (an Ax internals change, or a model skipping that
    transform) -- rather than silently reporting a raw-unit sd as if it were
    standardized. `cand_pred` is ``{metric: (mean, sd)}`` at the candidate,
    in each metric's own units, for every metric the adapter models."""
    from ax.core.observation import ObservationFeatures

    from bopac.optim.rng import isolated_torch_rng

    std = adapter.transforms.get("StandardizeY")
    ystd_map = getattr(std, "Ystd", None) if std is not None else None
    if not ystd_map or obj_metric not in ystd_map:
        return None
    ystd = float(ystd_map[obj_metric]) or 1.0
    points = _denormalize(conv_u, param_names, param_cfgs)
    obsf = [ObservationFeatures(parameters=dict(params))] + [
        ObservationFeatures(parameters=p) for p in points
    ]
    # `predict` shouldn't sample, but fork defensively -- this must never be
    # able to shift the next round's MBM proposals (see module docstring) --
    # and hold the RNG lock: the acqf recorder may be predicting on this same
    # adapter from its own thread (`bopac.optim.rng`).
    with isolated_torch_rng():
        mean, cov = adapter.predict(obsf)
    if obj_metric not in cov or obj_metric not in cov[obj_metric]:
        return None
    var = np.clip(np.asarray(cov[obj_metric][obj_metric], dtype=float), 0.0, None)
    sd_std = np.sqrt(var) / ystd
    mean_raw = np.asarray(mean[obj_metric], dtype=float)
    cand_pred: dict[str, tuple[float, float]] = {}
    # sorted: Ax's dicts come in set order, which follows the per-process string hash
    # (PYTHONHASHSEED), so `conv_pred`'s JSON differed from run to run
    for m in sorted(mean):
        mu = mean[m]
        v = cov.get(m, {}).get(m)
        if v is not None and len(mu) and len(v):
            cand_pred[m] = (float(mu[0]), float(np.sqrt(max(float(v[0]), 0.0))))
    return mean_raw, sd_std, ystd, cand_pred


# ---------------------------------------------------------------- lengthscales


def eff_dim(relevances: Any) -> float | None:
    """Participation ratio ``(sum r)**2 / sum r**2`` of the per-dimension
    relevances ``r_i = 1/lengthscale_i**2`` -- 1 when one dimension
    dominates, D (the length of `relevances`) when every dimension matters
    equally. `None` for an empty/degenerate input (every lengthscale
    infinite/zero relevance)."""
    r = np.asarray(list(relevances), dtype=float)
    r = r[np.isfinite(r) & (r >= 0)]
    if r.size == 0:
        return None
    s1, s2 = float(r.sum()), float((r**2).sum())
    if s2 <= 0:
        return None
    return (s1**2) / s2


def lengthscale_columns(lengthscales: dict[str, float]) -> dict[str, str | float]:
    """``{conv_lengthscales: <json>, conv_eff_dim: <float>}`` from a
    ``{param: lengthscale}`` mapping, or ``{}`` when it's empty. Shared by
    both BO paths so the journal column is built identically either way."""
    if not lengthscales:
        return {}
    relevances = [1.0 / v**2 for v in lengthscales.values() if v > 0]
    d = eff_dim(relevances)
    out: dict[str, str | float] = {"conv_lengthscales": json.dumps(lengthscales)}
    if d is not None:
        out["conv_eff_dim"] = d
    return out


def _lengthscale_array(covar_module: Any, obj_idx: int | None, n_outputs: int) -> Any:
    """1-D array of ARD lengthscales read off `covar_module` -- a bare
    RBF/Matern kernel (``.lengthscale``) or one wrapped in a `ScaleKernel`
    (``.base_kernel.lengthscale``); for a *batched* multi-output kernel
    (lead batch dim == `n_outputs` > 1, Ax's own layout when one `SingleTaskGP`
    models every metric at once) picks `obj_idx`'s row first. `None` when
    there's no `.lengthscale` to find (a kernel family this doesn't know, a
    fixed/non-ARD lengthscale, ...)."""
    base = getattr(covar_module, "base_kernel", covar_module)
    ls = getattr(base, "lengthscale", None)
    if ls is None:
        return None
    arr = np.asarray(ls.detach().cpu().numpy(), dtype=float)
    if arr.ndim >= 3 and n_outputs > 1 and obj_idx is not None and arr.shape[0] == n_outputs:
        arr = arr[obj_idx]
    return arr.reshape(-1)


def _objective_covar_module(model: Any, obj_idx: int | None) -> Any:
    """The BoTorch model's kernel for the objective output: a `ModelListGP`
    (one sub-model per metric) -> `.models[obj_idx].covar_module`; anything
    else (a single, possibly batched multi-output model) -> its own
    `.covar_module` directly (`_lengthscale_array` handles the batch dim)."""
    sub = getattr(model, "models", None)
    if sub is not None and obj_idx is not None and 0 <= obj_idx < len(sub):
        return getattr(sub[obj_idx], "covar_module", None)
    return getattr(model, "covar_module", None)


def mbm_lengthscales(adapter: Any, obj_metric: str) -> dict[str, float] | None:
    """``{param: lengthscale}`` for the MBM node's objective model, in Ax's
    own normalized input units (`model.input_transform` is a `Normalize()`
    the model applies internally -- the kernel operates post-normalization,
    so no extra conversion is needed here). `None` on anything unexpected
    (an Ax-internal attribute that moved, a kernel family with no
    `.lengthscale`, a parameter-count mismatch, ...)."""
    try:
        names = list(getattr(adapter, "parameters", None) or [])
        if not names:
            return None
        model = adapter.generator.surrogate.model
        outcomes = list(getattr(adapter, "outcomes", None) or [])
        obj_idx = outcomes.index(obj_metric) if obj_metric in outcomes else None
        covar = _objective_covar_module(model, obj_idx)
        if covar is None:
            return None
        arr = _lengthscale_array(covar, obj_idx, len(outcomes) or 1)
        if arr is None or len(arr) != len(names):
            return None
        return {n: float(v) for n, v in zip(names, arr, strict=True)}
    except Exception:  # noqa: BLE001 -- a diagnostic must never cost a trial
        return None

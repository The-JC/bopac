"""Let Ax's modular BoTorch node run on non-block data (``bo.floored: drop``).

With ``floored: drop`` a trial reaches Ax without the metrics its problem
only floored to a placeholder (a dead loop's ``gbw``/``pm``), so the metrics
no longer share one set of trials. Ax handles that on the model side -- each
metric's GP trains on the trials that measured it -- but BoTorch's EI input
constructors refuse such data: ``get_best_f_mc`` (the incumbent value EI
improves on) and the NEI baseline ``X_baseline`` both require every dataset to
share the same ``X`` ("Currently only block designs are supported").

`register()` wraps those input constructors, only for non-block data (block
data goes through untouched):

- EI (``qLogExpectedImprovement`` / ``qExpectedImprovement``): ``best_f`` is
  computed by BoTorch's own ``get_best_f_mc`` on the trials that measured
  *every* metric -- the same "incumbent from complete trials" rule the
  dropout node uses. With no such trial it falls back to the model's
  posterior mean at every observed point.
- NEI (``qLogNoisyExpectedImprovement`` / ``qNoisyExpectedImprovement``):
  ``X_baseline`` is every observed point (the union of the datasets' ``X``);
  NEI evaluates the model there, so it needs no shared measurements.
"""

from __future__ import annotations

from typing import Any

import torch
from botorch.acquisition import input_constructors as ic
from botorch.acquisition.logei import qLogExpectedImprovement, qLogNoisyExpectedImprovement
from botorch.acquisition.monte_carlo import qExpectedImprovement, qNoisyExpectedImprovement
from botorch.utils.datasets import SupervisedDataset

_EI = (qLogExpectedImprovement, qExpectedImprovement)
_NEI = (qLogNoisyExpectedImprovement, qNoisyExpectedImprovement)
_MARK = "_bopac_non_block"


def is_block(training_data: Any) -> bool:
    """True unless ``training_data`` is a dict of datasets with different X."""
    return not isinstance(training_data, dict) or ic._field_is_shared(training_data, "X")


def union_x(training_data: dict[Any, SupervisedDataset]) -> torch.Tensor:
    """Every distinct observed point across the datasets (first-seen order)."""
    xs = torch.cat([d.X for d in training_data.values()], dim=-2)
    return torch.unique(xs, dim=-2, sorted=False) if len(xs) else xs


def block_subset(training_data: dict[Any, SupervisedDataset]) -> dict | None:
    """The datasets restricted to the points *every* dataset has, in one
    shared order; None when no point is in all of them."""
    datasets = list(training_data.values())
    keys = [{tuple(row.tolist()): i for i, row in enumerate(d.X)} for d in datasets]
    common = [k for k in keys[0] if all(k in other for other in keys[1:])]
    if not common:
        return None
    out = {}
    for name, d, idx in zip(training_data, datasets, keys, strict=True):
        rows = torch.tensor([idx[k] for k in common], dtype=torch.long)
        out[name] = SupervisedDataset(
            X=d.X[rows], Y=d.Y[rows], Yvar=None if d.Yvar is None else d.Yvar[rows],
            feature_names=d.feature_names, outcome_names=d.outcome_names,
        )
    return out


def _model_block(training_data: dict, model) -> dict:
    """A block dataset of the model's posterior mean at every observed point
    -- the fallback when no trial measured every metric."""
    x = union_x(training_data)
    with torch.no_grad():
        mean = model.posterior(x).mean
    out = {}
    for j, (name, d) in enumerate(training_data.items()):
        out[name] = SupervisedDataset(X=x, Y=mean[..., j : j + 1], feature_names=d.feature_names,
                                      outcome_names=d.outcome_names)
    return out


def _wrap(acqf_cls, original):
    def constructor(*args, **kwargs):
        td = kwargs.get("training_data")
        if td is not None and not is_block(td):
            if acqf_cls in _EI and kwargs.get("best_f") is None:
                block = block_subset(td) or _model_block(td, kwargs["model"])
                kwargs["best_f"] = ic.get_best_f_mc(
                    training_data=block,
                    objective=kwargs.get("objective"),
                    posterior_transform=kwargs.get("posterior_transform"),
                    constraints=kwargs.get("constraints"),
                    model=kwargs.get("model"),
                )
            if acqf_cls in _NEI and kwargs.get("X_baseline") is None:
                kwargs["X_baseline"] = union_x(td)
        return original(*args, **kwargs)

    setattr(constructor, _MARK, True)
    return constructor


def register() -> None:
    """Wrap the EI / NEI input constructors (idempotent)."""
    for acqf_cls in (*_EI, *_NEI):
        original = ic.get_acqf_input_constructor(acqf_cls)
        if not getattr(original, _MARK, False):
            ic._register_acqf_input_constructor(acqf_cls, _wrap(acqf_cls, original))

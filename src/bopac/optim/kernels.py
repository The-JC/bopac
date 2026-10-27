"""Covariance modules for the `bo.kernel` knob that BoTorch doesn't ship."""

from __future__ import annotations

from typing import Any

from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.priors import GammaPrior


def kernel_options(kind: str) -> dict[str, Any]:
    """`ScaleMaternKernel` options. ``old_prior``: the pre-2024 BoTorch
    default (Gamma(3, 6) lengthscale, Gamma(2, 0.15) outputscale, no dimension
    scaling). ``mle``: no lengthscale / outputscale prior (plain ML-II)."""
    if kind == "mle":
        return {"lengthscale_prior": None, "outputscale_prior": None}
    return {
        "lengthscale_prior": GammaPrior(3.0, 6.0),
        "outputscale_prior": GammaPrior(2.0, 0.15),
    }


def prior_kernel(kind: str, ard_num_dims: int) -> ScaleKernel:
    opts = kernel_options(kind)
    base = MaternKernel(
        nu=2.5, ard_num_dims=ard_num_dims, lengthscale_prior=opts["lengthscale_prior"],
    )
    return ScaleKernel(base, outputscale_prior=opts["outputscale_prior"])

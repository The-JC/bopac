"""Config-driven BoTorch generation strategy, shared by every problem.

The campaign YAML's optional ``bo:`` block selects the acquisition function
and its optimiser budget; `run_campaign` hands the built strategy to
``client.set_generation_strategy()``. Omit ``bo:`` (or set ``acqf: default``)
to let Ax pick its own ``Center+Sobol+MBM`` strategy.

Why this exists: Ax's default acquisition function is
``qLogNoisyExpectedImprovement`` -- it MC-integrates while fantasising over
every observed point on *every* evaluation. For a deterministic simulator
(Spectre) that is wasted work; profiling a single ``get_next_trials()`` at
~24 points showed ~7,600 acquisition evaluations and >100 s, essentially
all of it in ``optimize_acqf``. Swapping to ``qLogExpectedImprovement`` and
capping the optimiser iterations cut that to ~5 s with no loss of quality
on a noise-free objective.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bopac.optim.dropout import AcqfBudget, DropoutConfig
from bopac.optim.turbo import TurboConfig

# acqf key -> botorch class path (imported lazily to keep this module cheap).
# `*hvi` are the multi-objective (hypervolume) EI variants -- for a
# comma-separated `objective:` -- and are rejected for a single objective and
# vice versa.
_ACQF_CLASSES = {
    "logei": ("botorch.acquisition.logei", "qLogExpectedImprovement"),
    "lognei": ("botorch.acquisition.logei", "qLogNoisyExpectedImprovement"),
    "ehvi": ("botorch.acquisition.multi_objective.logei",
             "qLogExpectedHypervolumeImprovement"),
    "nehvi": ("botorch.acquisition.multi_objective.logei",
              "qLogNoisyExpectedHypervolumeImprovement"),
}
_MOO_ACQFS = {"ehvi", "nehvi"}

# model key -> Ax `Generators` enum member. "botorch" (default) is a MAP-fit
# `SingleTaskGP` (Normal/RBF, one point estimate of every hyperparameter --
# what every problem here has always used). "saas" is Ax's fully-Bayesian
# `SaasFullyBayesianSingleTaskGP` (NUTS over the whole hyperparameter
# posterior, not just a point estimate) -- tried on an oscillator circuit
# as a black-box alternative to hand-reparameterizing a suspected L-C
# correlation ridge: cross-validated on two real 480-trial campaigns, a
# plain SingleTaskGP got RMSE(log f_osc)=0.080 on the raw parameters and
# 0.079 on a hand-rotated feature set (the "oracle" reparameterization);
# SAAS matched/slightly beat *both* (0.078) using only the raw parameters --
# i.e. it recovers most of what hand-engineering the ridge would have
# bought, without needing the reparameterization at all. The gap between all
# three is within one CV fold's own noise (std ~0.007) though, so don't
# expect a dramatic change -- it costs real wall-clock (NUTS is much slower
# per round than the MAP fit) for a modest, unproven-at-campaign-scale gain.
_MODEL_GENERATORS = {"botorch": "BOTORCH_MODULAR", "saas": "SAASBO"}

# strategy key: "mbm" (default) is Ax's own modular BoTorch node (the whole
# history of this project); "dropout" swaps it for `bopac.optim.dropout`'s
# cBO-style node (MI-ranked subspace GP + fill-in, see
# docs/agents/dropout-bo-plan.md) -- constrained qLogEI only.
_STRATEGIES = ("mbm", "dropout", "turbo")

# kernel key for the MAP GP (`model: botorch`, and the dropout node's own
# GPs). Unset (None) keeps the library default -- BoTorch 0.18's
# SingleTaskGP is an ARD RBF kernel with the dimension-scaled LogNormal
# lengthscale prior (Hvarfner et al. 2024), what every run before this key
# existed used. "matern52" swaps in a Matern-5/2 kernel with the *same*
# prior (Ax's `DefaultMaternKernel` / BoTorch's
# `get_covar_module_with_dim_scaled_prior(use_rbf_kernel=False)`), so an
# rbf-vs-matern52 comparison changes the kernel family and nothing else.
# `model: saas` has its own fixed Matern-5/2 kernel, so it only accepts
# unset or "matern52".
#
# "old_prior" is the pre-2024 BoTorch default -- Matern-5/2 ARD with a fixed
# Gamma(3, 6) lengthscale prior and Gamma(2, 0.15) outputscale prior, no
# dimension scaling -- a deliberately *weaker* prior in high dimension, to
# test how much of a dropout-vs-plain gap is the baseline's prior.
# "mle" has no lengthscale or outputscale prior at all (plain ML-II on a
# Matern-5/2 ARD kernel, as the dropout paper describes its GP); BoTorch's
# default noise prior stays.
_KERNELS = ("rbf", "matern52", "old_prior", "mle")


def _acqf_options(bo: BoConfig) -> dict[str, Any]:
    """`optimize_acqf` options of the MBM node. `sample_around_best` seeds part
    of the restarts with Gaussian perturbations of the incumbent (Hvarfner et
    al. 2024 use sigma 0.1 on high-dimensional problems)."""
    opts: dict[str, Any] = {"maxiter": bo.max_acqf_iter}
    if bo.sample_around_best:
        opts["sample_around_best"] = True
        opts["sample_around_best_sigma"] = bo.sample_around_best
    return opts


@dataclass(frozen=True)
class BoConfig:
    """Knobs from the campaign YAML's ``bo:`` block.

    ``acqf='default'`` means "don't build a strategy, let Ax choose"; any
    other value builds a ``Sobol -> MBM`` strategy with that acquisition
    function and the optimiser budget below.
    """

    acqf: str = "default"          # default | logei | lognei | ehvi | nehvi
    model: str = "botorch"         # botorch (MAP SingleTaskGP) | saas (fully-Bayesian, NUTS)
    sobol_trials: int = 5          # random points before MBM takes over
    num_restarts: int = 4          # optimize_acqf restarts
    raw_samples: int = 128         # optimize_acqf initialisation samples
    max_acqf_iter: int = 200       # L-BFGS-B iteration cap per restart
    sample_around_best: float = 0.0  # sigma of local restart seeds around the incumbent (0 = off)
    obs_noise: float = 0.0         # per-metric relative SEM (0 = exact); ~0.005 = 0.5%
    strategy: str = "mbm"          # mbm (Ax modular BoTorch) | dropout (bopac.optim.dropout)
    dropout: DropoutConfig | None = None  # `bo: {dropout: {...}}`, strategy: dropout only
    turbo: TurboConfig | None = None  # `bo: {turbo: {...}}`, strategy: turbo only
    kernel: str | None = None      # None (library default: RBF) | rbf | matern52 | old_prior | mle
    floored: str = "keep"          # keep: placeholder floors go to the model | drop: left out
                                   # (mbm: see bopac.optim.non_block; dropout: its own GPs)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> BoConfig:
        """Build a `BoConfig` from the campaign YAML's ``bo:`` mapping
        (`None`/empty -> all defaults, i.e. Ax picks its own strategy).
        Rejects an unknown key outright rather than silently ignoring a
        typo'd option name."""
        if not data:
            return cls()
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown bo: config keys {sorted(unknown)}; expected {sorted(known)}")
        data = dict(data)
        for sub in ("dropout", "turbo"):   # `dropout: null` in an arm config resets a base's block
            if data.get(sub) is None:
                data.pop(sub, None)
        strategy = data.get("strategy", "mbm")
        if strategy not in _STRATEGIES:
            raise ValueError(
                f"unknown bo.strategy {strategy!r}; expected one of {list(_STRATEGIES)}"
            )
        if "dropout" in data and strategy != "dropout":
            raise ValueError("bo.dropout: is only meaningful with bo.strategy: dropout")
        if "turbo" in data and strategy != "turbo":
            raise ValueError("bo.turbo: is only meaningful with bo.strategy: turbo")
        if strategy == "turbo":
            data["turbo"] = TurboConfig.from_dict(data.get("turbo"))
        if strategy == "dropout":
            data["dropout"] = DropoutConfig.from_dict(data.get("dropout"))
        sab = data.get("sample_around_best", 0.0)
        if sab < 0:
            raise ValueError(f"bo.sample_around_best must be >= 0, not {sab!r}")
        if sab and strategy != "mbm":
            raise ValueError("bo.sample_around_best: is only supported with bo.strategy: mbm")
        floored = data.get("floored", "keep")
        if floored not in ("keep", "drop"):
            raise ValueError(f"bo.floored must be 'keep' or 'drop', not {floored!r}")
        kernel = data.get("kernel")
        if kernel is not None and kernel not in _KERNELS:
            raise ValueError(f"unknown bo.kernel {kernel!r}; expected one of {list(_KERNELS)}")
        if kernel in ("old_prior", "mle") and data.get("model", "botorch") == "saas":
            raise ValueError(f"model: saas has a fixed kernel; kernel: {kernel} isn't supported")
        if kernel == "rbf" and data.get("model", "botorch") == "saas":
            raise ValueError(
                "model: saas has a fixed Matern-5/2 kernel; kernel: rbf isn't supported"
            )
        return cls(**data)

    @property
    def kernel_label(self) -> str:
        """Strategy-name suffix: empty for the library default, so every
        pre-existing run's strategy name is unchanged."""
        return f":{self.kernel}" if self.kernel is not None else ""

    @property
    def customises_strategy(self) -> bool:
        return self.acqf != "default" or self.strategy != "mbm"


def build_generation_strategy(
    bo: BoConfig, *, seed: int | None = None, n_objectives: int = 1,
    truth_fn: Any = None,
):
    """Return an Ax ``GenerationStrategy`` for *bo*, or ``None`` when
    ``bo.acqf == 'default'`` (caller should leave Ax to auto-choose).

    ``n_objectives`` (from a comma-separated ``objective:``) is validated
    against the acqf: a hypervolume acqf needs >= 2 objectives, a scalar EI
    acqf exactly 1. ``truth_fn`` (``params -> true objective value | None``,
    see `bopac.optim.convergence.make_truth_fn`) is only used by
    ``strategy: dropout`` -- the MBM path computes its own `conv_rmse_true`
    directly in `runner.run_campaign`, which already holds the `Problem`."""
    if not bo.customises_strategy:
        return None
    if bo.strategy in ("dropout", "turbo"):
        return _build_dropout_strategy(bo, seed=seed, n_objectives=n_objectives, truth_fn=truth_fn)
    if bo.acqf not in _ACQF_CLASSES:
        allowed = [*sorted(_ACQF_CLASSES), "default"]
        raise ValueError(f"unknown acqf {bo.acqf!r}; expected one of {allowed}")
    if bo.model not in _MODEL_GENERATORS:
        raise ValueError(f"unknown model {bo.model!r}; expected one of {sorted(_MODEL_GENERATORS)}")
    moo_acqf = bo.acqf in _MOO_ACQFS
    if n_objectives > 1 and not moo_acqf:
        raise ValueError(
            f"{n_objectives} objectives need a hypervolume acqf (ehvi / nehvi), "
            f"not {bo.acqf!r} -- or omit the bo: block for Ax's default (nehvi)"
        )
    if n_objectives <= 1 and moo_acqf:
        raise ValueError(f"acqf {bo.acqf!r} is multi-objective only; use logei / lognei")

    import importlib

    from ax.adapter.registry import Generators
    from ax.generation_strategy.generation_node import GenerationNode
    from ax.generation_strategy.generation_strategy import GenerationStrategy
    from ax.generation_strategy.generator_spec import GeneratorSpec
    from ax.generation_strategy.transition_criterion import MinTrials

    module_name, class_name = _ACQF_CLASSES[bo.acqf]
    acqf_class = getattr(importlib.import_module(module_name), class_name)

    sobol = GenerationNode(
        name="Sobol",
        generator_specs=[
            GeneratorSpec(generator_enum=Generators.SOBOL, generator_kwargs={"seed": seed})
        ],
        transition_criteria=[
            MinTrials(
                threshold=bo.sobol_trials,
                transition_to="MBM",
                use_all_trials_in_exp=True,   # survey-attached trials count
                count_only_trials_with_data=True,  # ...but only if they have data
            )
        ],
    )
    model_generator = getattr(Generators, _MODEL_GENERATORS[bo.model])
    generator_kwargs: dict[str, Any] = {"botorch_acqf_class": acqf_class}
    if bo.kernel == "matern52" and bo.model == "botorch":
        # Only the covariance module changes: every other ModelConfig field
        # keeps Ax's default (model class, transforms, likelihood), and
        # DefaultMaternKernel's argparse fills ard_num_dims from the data.
        from ax.generators.torch.botorch_modular.kernels import DefaultMaternKernel
        from ax.generators.torch.botorch_modular.surrogate import SurrogateSpec
        from ax.generators.torch.botorch_modular.utils import ModelConfig

        generator_kwargs["surrogate_spec"] = SurrogateSpec(
            model_configs=[ModelConfig(covar_module_class=DefaultMaternKernel)]
        )
    elif bo.kernel in ("old_prior", "mle") and bo.model == "botorch":
        from ax.generators.torch.botorch_modular.kernels import ScaleMaternKernel
        from ax.generators.torch.botorch_modular.surrogate import SurrogateSpec
        from ax.generators.torch.botorch_modular.utils import ModelConfig

        from bopac.optim.kernels import kernel_options

        generator_kwargs["surrogate_spec"] = SurrogateSpec(
            model_configs=[ModelConfig(
                covar_module_class=ScaleMaternKernel,
                covar_module_options=kernel_options(bo.kernel),
            )]
        )
    mbm = GenerationNode(
        name="MBM",
        previous_node_name="Sobol",
        generator_specs=[
            GeneratorSpec(
                generator_enum=model_generator,
                generator_kwargs=generator_kwargs,
                generator_gen_kwargs={
                    "model_gen_options": {
                        "optimizer_kwargs": {
                            "num_restarts": bo.num_restarts,
                            "raw_samples": bo.raw_samples,
                            "options": _acqf_options(bo),
                        }
                    }
                },
            )
        ],
    )
    name = f"Sobol+MBM:{bo.acqf}" if bo.model == "botorch" else f"Sobol+MBM:{bo.acqf}:{bo.model}"
    if bo.floored == "drop":
        name += ":drop"
    return GenerationStrategy(name=name + bo.kernel_label, nodes=[sobol, mbm])


def _build_dropout_strategy(
    bo: BoConfig, *, seed: int | None, n_objectives: int, truth_fn: Any = None,
):
    """``Sobol -> Dropout``: the same Sobol head (and survey hand-off) as the
    MBM strategy, then `bopac.optim.dropout`'s node in place of Ax's MBM."""
    if bo.acqf not in ("logei", "default"):
        raise ValueError(
            "strategy: dropout/turbo use constrained qLogEI only; "
            f"set acqf: logei (got {bo.acqf!r})"
        )
    if n_objectives > 1:
        raise ValueError("strategy: dropout/turbo are single-objective only")
    if bo.model != "botorch":
        raise ValueError(
            f"strategy: dropout fits its own SingleTaskGPs; model: {bo.model!r} is not supported"
        )
    if bo.obs_noise:
        raise ValueError("strategy: dropout does not model obs_noise; leave it at 0")

    from ax.adapter.registry import Generators
    from ax.generation_strategy.generation_node import GenerationNode
    from ax.generation_strategy.generation_strategy import GenerationStrategy
    from ax.generation_strategy.generator_spec import GeneratorSpec
    from ax.generation_strategy.transition_criterion import MinTrials

    from bopac.optim.dropout import NODE_NAME, make_dropout_node

    turbo = bo.strategy == "turbo"
    cfg = bo.dropout or DropoutConfig()
    node_name = "TuRBO" if turbo else NODE_NAME
    sobol = GenerationNode(
        name="Sobol",
        generator_specs=[
            GeneratorSpec(generator_enum=Generators.SOBOL, generator_kwargs={"seed": seed})
        ],
        transition_criteria=[
            MinTrials(
                threshold=bo.sobol_trials,
                transition_to=node_name,
                use_all_trials_in_exp=True,   # survey-attached trials count
                # with `floored: drop` a point whose every metric is floored reaches Ax as an
                # abandoned trial (no data): it still counts here, or a hard-to-measure circuit
                # (few points oscillate) would stay on random Sobol points for the whole budget
                # -- the node itself explores with the validity model while data is scarce
                count_only_trials_with_data=bo.floored != "drop",
            )
        ],
    )
    if turbo:
        from bopac.optim.turbo import make_turbo_node

        node = make_turbo_node(
            bo.turbo or TurboConfig(),
            AcqfBudget(
                num_restarts=bo.num_restarts, raw_samples=bo.raw_samples,
                max_acqf_iter=bo.max_acqf_iter,
            ),
            seed=seed, kernel=bo.kernel,
        )
        return GenerationStrategy(
            name=f"Sobol+TuRBO:logei{bo.kernel_label}", nodes=[sobol, node]
        )
    node = make_dropout_node(
        cfg,
        AcqfBudget(
            num_restarts=bo.num_restarts, raw_samples=bo.raw_samples,
            max_acqf_iter=bo.max_acqf_iter,
        ),
        seed=seed,
        kernel=bo.kernel,
        truth_fn=truth_fn,
    )
    return GenerationStrategy(
        name=f"Sobol+Dropout:logei:{cfg.label}{bo.kernel_label}", nodes=[sobol, node]
    )

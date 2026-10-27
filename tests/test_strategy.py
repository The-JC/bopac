import pytest

from bopac.optim.strategy import BoConfig, build_generation_strategy


def test_bo_config_from_dict_defaults() -> None:
    assert BoConfig.from_dict(None) == BoConfig()
    assert BoConfig.from_dict({}) == BoConfig()
    assert BoConfig.from_dict(None).acqf == "default"
    assert BoConfig.from_dict(None).model == "botorch"


def test_bo_config_from_dict_overrides() -> None:
    bo = BoConfig.from_dict({"acqf": "logei", "max_acqf_iter": 50, "obs_noise": 0.005})
    assert bo.acqf == "logei"
    assert bo.max_acqf_iter == 50
    assert bo.obs_noise == 0.005
    assert bo.num_restarts == BoConfig().num_restarts  # untouched
    assert BoConfig().obs_noise == 0.0                 # default: exact observations


def test_bo_config_from_dict_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="unknown bo: config keys"):
        BoConfig.from_dict({"acqf": "logei", "acqusition": "typo"})


def test_build_generation_strategy_default_is_none() -> None:
    assert build_generation_strategy(BoConfig()) is None
    assert build_generation_strategy(BoConfig(acqf="default")) is None


def test_build_generation_strategy_rejects_unknown_acqf() -> None:
    with pytest.raises(ValueError, match="unknown acqf"):
        build_generation_strategy(BoConfig(acqf="ucb"))


@pytest.mark.parametrize("acqf", ["logei", "lognei"])
def test_build_generation_strategy_shapes(acqf: str) -> None:
    gs = build_generation_strategy(BoConfig(acqf=acqf, sobol_trials=7), seed=1)
    assert gs is not None
    assert gs.name == f"Sobol+MBM:{acqf}"
    assert [n.name for n in gs._nodes] == ["Sobol", "MBM"]


@pytest.mark.parametrize("acqf", ["ehvi", "nehvi"])
def test_hypervolume_acqf_needs_multiple_objectives(acqf: str) -> None:
    gs = build_generation_strategy(BoConfig(acqf=acqf), seed=1, n_objectives=2)
    assert gs is not None and gs.name == f"Sobol+MBM:{acqf}"

    with pytest.raises(ValueError, match="multi-objective only"):
        build_generation_strategy(BoConfig(acqf=acqf), n_objectives=1)


def test_scalar_acqf_rejected_for_a_multi_objective_run() -> None:
    with pytest.raises(ValueError, match="need a hypervolume acqf"):
        build_generation_strategy(BoConfig(acqf="logei"), n_objectives=2)


def test_build_generation_strategy_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        build_generation_strategy(BoConfig(acqf="logei", model="mystery"))


def test_saas_model_wires_the_saasbo_generator() -> None:
    from ax.adapter.registry import Generators

    gs = build_generation_strategy(BoConfig(acqf="logei", model="saas"), seed=1)
    assert gs is not None
    assert gs.name == "Sobol+MBM:logei:saas"
    mbm = next(n for n in gs._nodes if n.name == "MBM")
    assert mbm.generator_specs[0].generator_enum == Generators.SAASBO


def test_botorch_model_is_the_unchanged_default_name() -> None:
    """model='botorch' (the default) must reproduce the pre-`model=` name
    exactly -- existing runs/dashboards key off this string."""
    gs = build_generation_strategy(BoConfig(acqf="logei", model="botorch"), seed=1)
    assert gs is not None
    assert gs.name == "Sobol+MBM:logei"


def test_sobol_to_mbm_transition_ignores_dataless_trials() -> None:
    """A survey that abandons every point (e.g. the ADE session hiccuped)
    must not push the GS into MBM with nothing to fit -- the Sobol->MBM
    `MinTrials` only counts trials that carry data."""
    gs = build_generation_strategy(BoConfig(acqf="logei", sobol_trials=5), seed=1)
    assert gs is not None
    (crit,) = gs._nodes[0].transition_criteria
    assert getattr(crit, "count_only_trials_with_data", None) is True


# -- kernel: -------------------------------------------------------------


def test_kernel_defaults_to_unset_and_keeps_existing_names() -> None:
    """Unset kernel = library default (RBF); strategy names of every run made
    before `kernel:` existed must not change."""
    bo = BoConfig.from_dict({"acqf": "logei"})
    assert bo.kernel is None
    gs = build_generation_strategy(bo, seed=1)
    assert gs is not None
    assert gs.name == "Sobol+MBM:logei"


def test_kernel_matern52_is_labelled() -> None:
    gs = build_generation_strategy(BoConfig.from_dict({"acqf": "logei", "kernel": "matern52"}))
    assert gs is not None
    assert gs.name == "Sobol+MBM:logei:matern52"


def test_kernel_rejects_unknown_value() -> None:
    with pytest.raises(ValueError, match=r"unknown bo\.kernel"):
        BoConfig.from_dict({"acqf": "logei", "kernel": "periodic"})


def test_kernel_rbf_rejected_for_saas_but_matern52_accepted() -> None:
    with pytest.raises(ValueError, match="saas"):
        BoConfig.from_dict({"acqf": "logei", "model": "saas", "kernel": "rbf"})
    bo = BoConfig.from_dict({"acqf": "logei", "model": "saas", "kernel": "matern52"})
    assert bo.kernel == "matern52"


def _fitted_covar(kernel: str | None):
    """Run a tiny real Ax loop (6 data points, 1 MBM step) with *kernel* and
    return the fitted surrogate's covariance module."""
    from ax.api.client import Client
    from ax.api.configs import RangeParameterConfig

    from bopac.optim.viz import _mbm_adapter

    client = Client(random_seed=0)
    client.configure_experiment(
        parameters=[
            RangeParameterConfig(name="x1", bounds=(0.0, 1.0), parameter_type="float"),
            RangeParameterConfig(name="x2", bounds=(0.0, 1.0), parameter_type="float"),
        ],
    )
    client.configure_optimization(objective="-y")
    gs = build_generation_strategy(
        BoConfig(acqf="logei", sobol_trials=6, num_restarts=2, raw_samples=16,
                 max_acqf_iter=20, kernel=kernel),
        seed=0,
    )
    assert gs is not None
    client.set_generation_strategy(generation_strategy=gs)
    for _ in range(7):
        for idx, p in client.get_next_trials(max_trials=1).items():
            x1, x2 = float(p["x1"]), float(p["x2"])  # type: ignore[arg-type]  # float params
            client.complete_trial(idx, raw_data={"y": (x1 - 0.3) ** 2 + x2})
    adapter = _mbm_adapter(client)
    assert adapter is not None, "MBM never fitted"
    return adapter.generator.surrogate.model.covar_module


def test_kernel_matern52_fits_a_matern_with_the_default_prior() -> None:
    """kernel: matern52 must change the kernel family and nothing else: same
    ARD shape and same dimension-scaled LogNormal lengthscale prior as the
    default RBF."""
    from gpytorch.kernels import MaternKernel, RBFKernel

    rbf = _fitted_covar(None)
    matern = _fitted_covar("matern52")
    assert isinstance(rbf, RBFKernel)
    assert isinstance(matern, MaternKernel)
    assert matern.nu == 2.5
    assert matern.lengthscale.shape[-1] == rbf.lengthscale.shape[-1] == 2
    assert float(matern.lengthscale_prior.loc) == pytest.approx(float(rbf.lengthscale_prior.loc))
    assert float(matern.lengthscale_prior.scale) == pytest.approx(
        float(rbf.lengthscale_prior.scale)
    )


def test_kernel_old_prior_fits_matern_with_gamma_priors() -> None:
    from gpytorch.kernels import MaternKernel, ScaleKernel
    from gpytorch.priors import GammaPrior

    k = _fitted_covar("old_prior")
    assert isinstance(k, ScaleKernel) and isinstance(k.base_kernel, MaternKernel)
    assert k.base_kernel.lengthscale.shape[-1] == 2
    assert isinstance(k.base_kernel.lengthscale_prior, GammaPrior)
    assert float(k.base_kernel.lengthscale_prior.concentration) == 3.0
    assert float(k.base_kernel.lengthscale_prior.rate) == 6.0


def test_kernel_old_prior_for_dropout_and_saas_rejection() -> None:
    from bopac.optim.dropout import AcqfBudget, DropoutConfig, DropoutGenerator

    k = DropoutGenerator(DropoutConfig(), AcqfBudget(), kernel="old_prior")._covar_module(4)
    assert k is not None
    assert k.base_kernel.lengthscale.shape[-1] == 4
    with pytest.raises(ValueError, match="saas"):
        BoConfig.from_dict({"acqf": "logei", "model": "saas", "kernel": "old_prior"})


def test_kernel_mle_has_no_lengthscale_prior() -> None:
    from gpytorch.kernels import MaternKernel, ScaleKernel

    k = _fitted_covar("mle")
    assert isinstance(k, ScaleKernel) and isinstance(k.base_kernel, MaternKernel)
    assert k.base_kernel.lengthscale.shape[-1] == 2
    assert not list(k.named_priors())   # no lengthscale / outputscale prior
    assert k.base_kernel.nu == 2.5


def test_sample_around_best_reaches_the_acqf_options_and_is_mbm_only() -> None:
    from bopac.optim.strategy import _acqf_options

    bo = BoConfig.from_dict({"acqf": "logei", "sample_around_best": 0.1})
    opts = _acqf_options(bo)
    assert opts["sample_around_best"] is True and opts["sample_around_best_sigma"] == 0.1
    assert "sample_around_best" not in _acqf_options(BoConfig.from_dict({"acqf": "logei"}))
    with pytest.raises(ValueError, match="mbm"):
        BoConfig.from_dict({"acqf": "logei", "strategy": "turbo", "sample_around_best": 0.1})


def test_null_dropout_and_turbo_blocks_mean_absent() -> None:
    """A frozen arm config resets the block of the base it extends with `dropout: null`."""
    cfg = BoConfig.from_dict({"strategy": "mbm", "dropout": None, "turbo": None})
    assert cfg.strategy == "mbm" and cfg.dropout is None and cfg.turbo is None
    assert BoConfig.from_dict({"strategy": "turbo", "dropout": None}).turbo is not None

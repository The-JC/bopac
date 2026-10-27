from pathlib import Path

import pytest
import yaml

from bopac.optim.viz import (
    Constraint,
    VizConfig,
    _feasibility_prob,
    extract_acqf_setup,
    is_feasible,
    objective_metric,
    objective_metrics,
    parse_constraints,
)

_CONFIGS = sorted((Path(__file__).parent.parent / "configs").glob("*.yaml"))


@pytest.mark.parametrize("cfg_path", _CONFIGS, ids=lambda p: p.name)
def test_shipped_configs_have_a_valid_viz_block(cfg_path: Path) -> None:
    """Every `configs/*.yaml` `viz:` block round-trips through `VizConfig`
    (catches a stale `every:` / typo'd key at test time, not run time)."""
    viz = yaml.safe_load(cfg_path.read_text()).get("viz")
    if viz is None:
        pytest.skip("no viz block")
    VizConfig.from_dict(viz)  # must not raise


def test_viz_config_from_dict() -> None:
    assert VizConfig.from_dict(None) == VizConfig(enabled=False)
    assert VizConfig.from_dict(False).enabled is False
    assert VizConfig.from_dict(True).enabled is True
    assert VizConfig.from_dict({}).enabled is True
    assert VizConfig.from_dict({}).record_every == 1
    v = VizConfig.from_dict(
        {"record_every": 3, "params": ["w_dp", "w_tail"], "contour": ["a", "b"]}
    )
    assert v.record_every == 3
    assert v.params == ("w_dp", "w_tail")
    assert v.contour == (("a", "b"),)
    assert v.contour_stride == 3          # falls back to record_every


def test_viz_config_contour_forms() -> None:
    # single pair
    assert VizConfig.from_dict({"contour": ["a", "b"]}).contour == (("a", "b"),)
    # 3+ flat names -> every pair
    assert VizConfig.from_dict({"contour": ["a", "b", "c"]}).contour == (
        ("a", "b"), ("a", "c"), ("b", "c"),
    )
    # explicit list of pairs, de-duped (b,a == a,b)
    v = VizConfig.from_dict(
        {"contour": [["a", "b"], ["c", "d"], ["b", "a"]],
         "contour_every": 5, "contour_n_grid": 21}
    )
    assert v.contour == (("a", "b"), ("c", "d"))
    assert v.contour_stride == 5 and v.contour_n_grid == 21

    # flat list: repeated names de-duped, no self-pairs
    assert VizConfig.from_dict({"contour": ["a", "b", "a", "c"]}).contour == (
        ("a", "b"), ("a", "c"), ("b", "c"),
    )
    with pytest.raises(ValueError, match="two distinct"):
        VizConfig.from_dict({"contour": ["a", "a"]})


def test_viz_config_rejects_unknown_keys_and_bad_contour() -> None:
    with pytest.raises(ValueError, match="unknown viz: config keys"):
        VizConfig.from_dict({"evrey": 5})
    with pytest.raises(ValueError, match="at least two"):
        VizConfig.from_dict({"contour": ["only_one"]})


def test_parse_constraints() -> None:
    c = parse_constraints(["gbw >= 10e6", "power <= 1e-3", "  garbage  "])
    assert c["gbw"] == [Constraint("gbw", ">=", 1e7)]
    assert c["power"] == [Constraint("power", "<=", 1e-3)]
    assert "garbage" not in c


def test_two_sided_constraint_keeps_both_bounds() -> None:
    """an oscillator's `log_f_osc >= a` / `log_f_osc <= b`: grouping by metric
    used to keep only the last one."""
    from bopac.optim.viz import constraint_list, is_feasible

    specs = ["f >= 1", "f <= 2", "p <= 5"]
    assert parse_constraints(specs)["f"] == [Constraint("f", ">=", 1.0), Constraint("f", "<=", 2.0)]
    assert [c.metric for c in constraint_list(specs)] == ["f", "f", "p"]
    assert is_feasible({"f": 1.5, "p": 1}, specs)
    assert not is_feasible({"f": 0.5, "p": 1}, specs)   # below the band
    assert not is_feasible({"f": 2.5, "p": 1}, specs)   # above the band


def test_is_feasible() -> None:
    cons = ["gbw >= 10e6", "power <= 1e-3"]
    assert is_feasible({"gain": 40, "gbw": 5e7, "power": 1e-4}, cons)
    assert not is_feasible({"gain": 40, "gbw": 5e6, "power": 1e-4}, cons)  # gbw too low
    assert not is_feasible({"gain": 40, "gbw": 5e7}, cons)  # power missing
    assert is_feasible({"anything": 1}, [])  # unconstrained


def test_objective_metric() -> None:
    assert objective_metric("gain") == ("gain", True)
    assert objective_metric("-1 * booth") == ("booth", False)
    # multi-objective string -> objective_metric returns the first
    assert objective_metric("gbw, -1 * power") == ("gbw", True)


def test_objective_metrics_splits_multi_objective() -> None:
    assert objective_metrics("gain") == [("gain", True)]
    assert objective_metrics("gbw, -1 * power") == [("gbw", True), ("power", False)]
    assert objective_metrics("-1 * iq_uA , -1 * psrr_db") == \
        [("iq_uA", False), ("psrr_db", False)]


def test_feasibility_prob() -> None:
    lower = Constraint("gbw", ">=", 1e7)
    assert _feasibility_prob(5e7, 1e6, lower) > 0.99
    assert _feasibility_prob(1e6, 1e6, lower) < 0.01
    assert _feasibility_prob(1e7, 1e6, lower) == pytest.approx(0.5, abs=0.02)
    assert _feasibility_prob(1e-5, 1e-5, Constraint("power", "<=", 1e-3)) > 0.99


def test_acqf_setup_without_model() -> None:
    from ax.api.client import Client
    from ax.api.configs import RangeParameterConfig

    c = Client()
    c.configure_experiment(
        name="x",
        parameters=[
            RangeParameterConfig(name="a", bounds=(0.0, 1.0), parameter_type="float"),
            RangeParameterConfig(name="b", bounds=(0.0, 1.0), parameter_type="float"),
        ],
    )
    c.configure_optimization(objective="y")
    assert extract_acqf_setup(c, "y", []) is None  # no fitted model: nothing to record yet

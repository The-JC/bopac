import json

from ax.api.configs import RangeParameterConfig

from bopac.optim.runner import run_campaign
from bopac.problems.base import Problem
from bopac.problems.booth import Booth
from bopac.problems.fixed import FixedProblem


def test_fixed_problem_drops_fixed_names_from_parameters() -> None:
    p = FixedProblem(Booth(), {"x2": 3.5})
    assert [c.name for c in p.parameters] == ["x1"]


def test_fixed_problem_merges_fixed_value_into_evaluate() -> None:
    p = FixedProblem(Booth(), {"x2": 1.0})
    out = p.evaluate({"x1": 1.0})
    assert out == Booth().evaluate({"x1": 1.0, "x2": 1.0})


def test_fixed_problem_merges_fixed_value_into_evaluate_batch() -> None:
    p = FixedProblem(Booth(), {"x2": 1.0})
    out = p.evaluate_batch([{"x1": 0.0}, {"x1": 5.0}])
    assert out == [
        Booth().evaluate({"x1": 0.0, "x2": 1.0}),
        Booth().evaluate({"x1": 5.0, "x2": 1.0}),
    ]


def test_fixed_problem_forwards_name_objective_constraints() -> None:
    inner = Booth()
    p = FixedProblem(inner, {"x2": 1.0})
    assert p.name == inner.name
    assert p.objective == inner.objective
    assert p.outcome_constraints == inner.outcome_constraints


class _Sized(Problem):
    """A problem exposing `_netlist_params` -- the kind `run_campaign`'s
    best.yaml sizer lookup cares about."""

    name = "sized"
    parameters = [
        RangeParameterConfig(name="a", bounds=(0.0, 1.0), parameter_type="float"),
        RangeParameterConfig(name="b", bounds=(0.0, 1.0), parameter_type="float"),
    ]
    objective = "a"

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        return {"a": parameters["a"] + parameters["b"]}

    def _netlist_params(self, parameters: dict[str, float]) -> dict[str, float]:
        return {"a_times_b": parameters["a"] * parameters["b"]}


def test_fixed_problem_sizer_sees_the_merged_point() -> None:
    """The whole reason FixedProblem exposes its own `_netlist_params`: a
    caller with only the free (Ax-searched) params still gets a sizing that
    includes the fixed value -- `_netlist_params` would KeyError otherwise."""
    p = FixedProblem(_Sized(), {"b": 4.0})
    assert p._netlist_params({"a": 2.0}) == {"a_times_b": 8.0}
    assert not hasattr(p, "_size_params")


class _MaestroSized(Problem):
    """A VirtuosoProblem-style problem: `_size_params`, no `_netlist_params`."""

    name = "maestro_sized"
    parameters = [
        RangeParameterConfig(name="a", bounds=(0.0, 1.0), parameter_type="float"),
        RangeParameterConfig(name="b", bounds=(0.0, 1.0), parameter_type="float"),
    ]
    objective = "a"

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        return {"a": parameters["a"] + parameters["b"]}

    def _size_params(self, parameters: dict[str, float]) -> dict[str, float]:
        return {"sized": parameters["a"] - parameters["b"]}


def test_fixed_problem_leaves_a_size_params_only_problem_alone() -> None:
    p = FixedProblem(_MaestroSized(), {"b": 1.0})
    assert p._size_params({"a": 5.0}) == {"sized": 4.0}
    assert not hasattr(p, "_netlist_params")


def test_run_campaign_with_fixed_parameter(tmp_path) -> None:
    """End-to-end: a fixed dim is never in the Ax search space (a
    single-parameter campaign here), and the run still completes normally."""
    run_campaign(FixedProblem(Booth(), {"x2": 1.0}), trials=3, out_dir=tmp_path)

    run_dir = next(tmp_path.glob("booth_*"))
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert [p["name"] for p in manifest["parameters"]] == ["x1"]
    assert manifest["fixed_parameters"] == {"x2": 1.0}

    status = json.loads((run_dir / "status.json").read_text())
    assert status["counts"] == {"completed": 3, "abandoned": 0}


def test_run_campaign_without_fixed_parameter_has_empty_fixed_parameters(tmp_path) -> None:
    run_campaign(Booth(), trials=1, out_dir=tmp_path)
    run_dir = next(tmp_path.glob("booth_*"))
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["fixed_parameters"] == {}

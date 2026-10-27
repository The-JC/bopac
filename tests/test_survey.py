"""Adaptive survey (`survey_target_feasible`) and expert seed designs
(`seed_points`) -- see `bopac.optim.runner._seed_from_survey`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from bopac.optim.runner import load_seed_points, resolve_survey_target, run_campaign
from bopac.optim.sampling import sobol_points
from bopac.problems.booth import Booth


class RareFeasible(Booth):
    """Booth with a constraint only a corner of the box satisfies
    (x1 >= 6: ~20% of uniform points), so the survey's feasible count is
    controllable and a fixed small survey usually falls short."""

    outcome_constraints = ["margin >= 0"]

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        out = super().evaluate(parameters)
        assert out is not None
        return {**out, "margin": parameters["x1"] - 6.0}


class NeverFeasible(RareFeasible):
    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        out = super().evaluate(parameters)
        assert out is not None
        return {**out, "margin": -1.0}


def _rows(tmp_path: Path) -> tuple[list[dict], dict]:
    run_dir = next(tmp_path.glob("booth_*"))
    rows = [json.loads(line) for line in (run_dir / "trials.jsonl").read_text().splitlines()]
    status = json.loads((run_dir / "status.json").read_text())
    return rows, status


def _survey(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["generation_node"] == "survey"]


# -- sampling ---------------------------------------------------------------------


def test_sobol_skip_continues_the_same_sequence() -> None:
    params = Booth.parameters
    full = sobol_points(params, 24, seed=3)
    assert sobol_points(params, 8, seed=3) == full[:8]
    assert sobol_points(params, 16, seed=3, skip=8) == full[8:]


# -- config helpers ---------------------------------------------------------------


def test_resolve_survey_target() -> None:
    assert resolve_survey_target(None, 12) is None
    assert resolve_survey_target("auto", 12) == 24
    assert resolve_survey_target("auto", 3) == 10          # floor of 10
    assert resolve_survey_target(7, 12) == 7
    assert resolve_survey_target("1", 12) == 1             # quoted in a saved config
    with pytest.raises(ValueError, match="int or 'auto'"):
        resolve_survey_target("lots", 12)
    with pytest.raises(ValueError, match=">= 1"):
        resolve_survey_target(0, 12)


def test_load_seed_points_forms(tmp_path: Path) -> None:
    params = Booth.parameters
    assert load_seed_points(None, params) == []
    assert load_seed_points({"x1": 1, "x2": 3}, params) == [{"x1": 1.0, "x2": 3.0}]
    listed = [{"x1": 1, "x2": 3}, {"x1": -2, "x2": 0.5}]
    assert len(load_seed_points(listed, params)) == 2
    # a run's best.yaml: its `parameters:` block is the design
    best = tmp_path / "best.yaml"
    best.write_text(yaml.safe_dump({"measured": {"booth": 0.0},
                                    "parameters": {"x1": 1.0, "x2": 3.0}}))
    assert load_seed_points(best, params) == [{"x1": 1.0, "x2": 3.0}]
    # a YAML list file
    lst = tmp_path / "seeds.yaml"
    lst.write_text(yaml.safe_dump(listed))
    assert load_seed_points(str(lst), params)[1] == {"x1": -2.0, "x2": 0.5}
    # pinned (--fix) parameters are dropped before validation
    one = [p for p in params if p.name == "x1"]
    assert load_seed_points({"x1": 1, "x2": 3}, one, ignore={"x2"}) == [{"x1": 1.0}]


def test_load_seed_points_rejects_bad_designs() -> None:
    params = Booth.parameters
    with pytest.raises(ValueError, match="missing"):
        load_seed_points({"x1": 1}, params)
    with pytest.raises(ValueError, match="unknown"):
        load_seed_points({"x1": 1, "x2": 2, "x3": 0}, params)
    with pytest.raises(ValueError, match="outside its bounds"):
        load_seed_points({"x1": 11, "x2": 2}, params)
    with pytest.raises(TypeError, match="mapping"):
        load_seed_points([[1, 2]], params)


# -- run_campaign -----------------------------------------------------------------


def test_fixed_survey_unchanged_without_target(tmp_path: Path) -> None:
    """No target -> exactly survey_n Sobol points, the same ones as before."""
    run_campaign(RareFeasible(), trials=1, out_dir=tmp_path, survey_n=6, seed=2)
    rows, status = _rows(tmp_path)
    survey = _survey(rows)
    assert len(survey) == 6 and status["survey_n"] == 6
    expected = sobol_points(Booth.parameters, 6, seed=2)
    assert [{"x1": r["x1"], "x2": r["x2"]} for r in survey] == pytest.approx(expected)


def test_adaptive_survey_extends_until_target(tmp_path: Path) -> None:
    run_campaign(RareFeasible(), trials=1, out_dir=tmp_path, survey_n=4, seed=2,
                 survey_target_feasible=5, survey_step=4, survey_max=200)
    rows, status = _rows(tmp_path)
    survey = _survey(rows)
    feasible = [r for r in survey if r["margin"] >= 0]
    assert len(feasible) >= 5
    # it stopped at the first batch boundary that reached the target
    assert len(survey) % 4 == 0 and len(survey) > 4
    assert sum(r["margin"] >= 0 for r in survey[:-4]) < 5
    # one continuous Sobol sequence, and the journal records the actual size
    expected = sobol_points(Booth.parameters, len(survey), seed=2)
    assert [{"x1": r["x1"], "x2": r["x2"]} for r in survey] == pytest.approx(expected)
    assert status["survey_n"] == len(survey)
    manifest = json.loads(next(tmp_path.glob("booth_*/manifest.json")).read_text())
    assert manifest["survey_n"] == len(survey)


def test_adaptive_survey_respects_cap(tmp_path: Path) -> None:
    run_campaign(NeverFeasible(), trials=1, out_dir=tmp_path, survey_n=4, seed=0,
                 survey_target_feasible=3, survey_step=4, survey_max=12)
    rows, status = _rows(tmp_path)
    assert len(_survey(rows)) == 12 and status["survey_n"] == 12


def test_seed_points_run_first_and_are_flagged(tmp_path: Path) -> None:
    seeds = [{"x1": 1.0, "x2": 3.0}, {"x1": 8.0, "x2": -1.0}]
    run_campaign(RareFeasible(), trials=1, out_dir=tmp_path, survey_n=3, seed=1,
                 seed_points=seeds)
    rows, status = _rows(tmp_path)
    survey = _survey(rows)
    assert len(survey) == 5 and status["survey_n"] == 5
    assert [r.get("seed_point") for r in survey[:2]] == [True, True]
    assert all(not r.get("seed_point") for r in survey[2:])
    assert (survey[0]["x1"], survey[0]["x2"]) == (1.0, 3.0)


def test_target_without_survey_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs a survey"):
        run_campaign(RareFeasible(), trials=1, out_dir=tmp_path, survey_n=0,
                     survey_target_feasible=3)

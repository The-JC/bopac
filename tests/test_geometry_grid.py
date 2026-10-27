"""1 nm geometry grid (`bopac.sizing.quantize_geometry`) and the cache keyed
on what is actually simulated (`Problem.simulation_key`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bopac import spectre
from bopac.problems.base import Problem
from bopac.problems.cache import _KEY_FORMAT, _KEY_FORMAT_KEY, _VERSION_KEY, CachedProblem
from bopac.problems.miller import Miller
from bopac.sizing import GRID_UM, is_geometry, quantize_geometry


def test_is_geometry_follows_the_naming_convention() -> None:
    for name in ("w_in", "wf_cs", "l_tail", "l_n_um", "w_l2"):
        assert is_geometry(name), name
    for name in ("l_tank_pH", "l_gate_pH", "n_in", "cc", "rz", "ibias", "c_cc", "IBIAS_ua"):
        assert not is_geometry(name), name


def test_quantize_geometry_snaps_only_geometry() -> None:
    p = {"w_in": 0.1234567, "l_in": 0.0204999, "n_in": 3, "cc": 1.23456789,
         "l_tank_pH": 123.4567, "w_tiny": 1e-7}
    q = quantize_geometry(p)
    assert q["w_in"] == 0.123 and q["l_in"] == 0.02
    assert q["w_tiny"] == GRID_UM                       # never below one grid step
    assert q["n_in"] == 3 and q["cc"] == 1.23456789     # untouched
    assert q["l_tank_pH"] == 123.4567                   # an inductance, not a length
    assert quantize_geometry(p, None) == p              # disabled


def _miller() -> Miller:
    return Miller(spectre_model_path="/pdk")


def _point(**over: float) -> dict[str, float]:
    base = {"w_in": 1.2, "l_in": 0.1, "w_mir": 2.0, "l_mir": 0.1, "w_tail": 1.5,
            "l_tail": 0.3, "w_s2": 3.0, "l_s2": 0.05, "w_l2": 1.0, "cc": 1.0,
            "rz": 10.0, "ibias": 5.0}
    return {**base, **over}


def test_sub_nm_differences_share_one_simulation_key() -> None:
    m = _miller()
    a = m.simulation_key(_point(l_in=0.1000002))
    b = m.simulation_key(_point(l_in=0.0999998))
    c = m.simulation_key(_point(l_in=0.1012))
    assert a == b and a != c
    assert a["l_in"] == 0.1


def test_ota_key_ignores_analysis_state() -> None:
    """The adaptive stb sweep limit carries state between evaluations; it
    must not split one circuit into several cache entries."""
    m = _miller()
    before = m.simulation_key(_point())
    m._stb_stop = 5 * m.stb_stop_hz          # as a widened previous evaluation leaves it
    assert m.simulation_key(_point()) == before
    assert not ({"stb_stop", "tran_stop", "sr_td"} & before.keys())


def test_rendered_netlist_uses_grid_values() -> None:
    m = _miller()
    params = m._sim_params(_point(l_in=0.10004, w_s2=3.0004))
    text = spectre.render_netlist(m.netlist_path, params, env={"SPECTRE_MODEL_PATH": "/pdk"})
    assert "l_in=0.1 " in text or "l_in=0.1\n" in text
    assert "l_in=0.10004" not in text


class _Counting(Problem):
    """Evaluates by counting; its simulation key snaps x to 0.01."""

    name = "counting_grid"
    parameters = []
    objective = "y"

    def __init__(self) -> None:
        self.calls = 0

    def simulation_key(self, parameters: dict[str, float]) -> dict[str, float]:
        return {"x": round(parameters["x"], 2)}

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        self.calls += 1
        return {"y": parameters["x"]}


def test_cache_hits_across_points_with_the_same_circuit(tmp_path: Path) -> None:
    inner = _Counting()
    cache = CachedProblem(inner, cache_dir=tmp_path)
    cache.evaluate({"x": 0.1234})
    cache.evaluate({"x": 0.1231})            # same circuit -> served from disk
    cache.evaluate({"x": 0.2})
    assert inner.calls == 2
    saved = json.loads((tmp_path / "counting_grid.json").read_text())
    assert saved[_KEY_FORMAT_KEY] == _KEY_FORMAT


def test_cache_discards_an_old_key_format(tmp_path: Path) -> None:
    (tmp_path / "counting_grid.json").write_text(json.dumps(
        {_VERSION_KEY: 1, "entries": {json.dumps({"x": 0.1}): {"y": 99.0}}}
    ))
    inner = _Counting()
    cache = CachedProblem(inner, cache_dir=tmp_path)
    assert cache.evaluate({"x": 0.1}) == {"y": pytest.approx(0.1)}
    assert inner.calls == 1

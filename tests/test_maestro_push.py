"""`bopac-maestro` -- pushing a run's best sizing into Maestro."""

import json
from pathlib import Path

import pytest
import yaml

from bopac import maestro_push, virtuoso


def _run(dir_: Path, best: dict, *, problem: str = "miller") -> Path:
    d = dir_ / f"{problem}_gbw_20260101-000000"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"problem": problem}))
    (d / "best.yaml").write_text(yaml.safe_dump(best))
    return d


_BEST = {
    "parameters": {"w_in": 7.8, "l_in": 0.11, "cc": 0.07},
    "netlist_parameters": {
        "w_in": 0.975, "n_in": 8, "l_in": 0.11,
        "w_mir": 1.05, "n_mir": 6, "l_mir": 0.022,
        "w_tail": 0.88, "n_tail": 4, "l_tail": 0.56,
        "cc": 0.07, "rz": 20.0, "ibias": 35.35, "vcm": 0.44,
        "stb_stop": 1e11,
    },
    "measured": {"gbw": 4.77e8, "gain": 54.15, "pm": 63.0, "power": 4.83e-5},
}


def test_variables_use_netlist_params_renamed_and_drop_analysis_knobs() -> None:
    v = maestro_push._variables(_BEST, "miller")
    # renamed to the cellview's names, stb_stop dropped, plain-number strings
    assert v["w_dp"] == "0.975" and v["n_dp"] == "8" and v["l_dp"] == "0.11"
    assert v["w_mirror"] == "1.05" and v["n_mirror"] == "6"
    assert "w_in" not in v and "stb_stop" not in v
    assert v["w_tail"] == "0.88" and v["cc"] == "0.07" and v["ibias"] == "35.35"


def test_unknown_problem_falls_back_to_identity_names() -> None:
    v = maestro_push._variables(_BEST, "nope")
    assert "w_in" in v and "w_dp" not in v


def test_missing_best_yaml_is_a_clean_error(tmp_path: Path) -> None:
    (tmp_path / "miller_gbw_x").mkdir()
    with pytest.raises(SystemExit, match="no feasible best"):
        maestro_push._resolve(tmp_path / "miller_gbw_x")


def test_dry_run_prints_vars_and_never_connects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    d = _run(tmp_path, _BEST)
    monkeypatch.setattr(virtuoso, "connect",
                        lambda *a, **k: pytest.fail("--dry-run must not connect"))
    monkeypatch.setattr("sys.argv", ["bopac-maestro", str(d), "--dry-run"])

    assert maestro_push.main() == 0
    out = capsys.readouterr().out
    assert "w_dp" in out and "0.975" in out
    assert "bopac measured here: gbw=4.77e+08" in out


def test_push_sets_the_renamed_vars_in_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = _run(tmp_path, _BEST)
    pushed: dict[str, str] = {}
    monkeypatch.setattr(virtuoso, "connect", lambda *a, **k: (object(), "session:1"))
    monkeypatch.setattr(virtuoso, "set_design_variables",
                        lambda _client, variables: pushed.update(variables))
    monkeypatch.setattr("sys.argv", ["bopac-maestro", str(d)])

    assert maestro_push.main() == 0
    assert pushed["w_dp"] == "0.975" and pushed["n_dp"] == "8"
    assert pushed["ibias"] == "35.35" and "stb_stop" not in pushed


def test_run_flag_simulates_and_prints_outputs_against_bopac(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    d = _run(tmp_path, _BEST)
    monkeypatch.setattr(virtuoso, "connect", lambda *a, **k: (object(), "session:1"))
    monkeypatch.setattr(virtuoso, "simulate",
                        lambda *a, **k: {"gbw": 5.0e8, "pm": 58.5})
    monkeypatch.setattr("sys.argv", ["bopac-maestro", str(d), "--run"])

    assert maestro_push.main() == 0
    out = capsys.readouterr().out
    assert "gbw" in out and "5e+08" in out and "bopac 4.77e+08" in out
    assert "+4.8%" in out          # (5.0e8 - 4.77e8) / 4.77e8
    assert "-7.1%" in out          # pm 58.5 vs 63.0

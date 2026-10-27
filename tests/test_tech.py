"""Technology data lookup: tech dir, technology name, LUT resolution, env file value."""

from __future__ import annotations

from pathlib import Path

import pytest

from bopac import _envfile, tech


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "tech" / "nodeA" / "lut").mkdir(parents=True)
    (tmp_path / "tech" / "nodeA" / "lut" / "n.h5").write_text("x")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BOPAC_TECH", raising=False)
    monkeypatch.delenv("BOPAC_TECH_DIR", raising=False)
    return tmp_path


def test_single_technology_is_found_without_configuration(tree: Path) -> None:
    assert tech.tech_name() == "nodeA"
    assert tech.resolve_lut("lut/n.h5") == tree / "tech" / "nodeA" / "lut" / "n.h5"


def test_a_path_that_exists_wins_and_a_missing_one_is_unchanged(tree: Path) -> None:
    (tree / "lut").mkdir()
    (tree / "lut" / "n.h5").write_text("local")
    assert tech.resolve_lut("lut/n.h5") == Path("lut/n.h5")
    assert tech.resolve_lut("lut/missing.h5") == Path("lut/missing.h5")


def test_env_selects_the_technology_and_the_dir(
    tree: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tree / "tech" / "nodeB" / "lut").mkdir(parents=True)
    (tree / "tech" / "nodeB" / "lut" / "n.h5").write_text("b")
    assert tech.tech_name() is None   # two technologies: ambiguous
    monkeypatch.setenv("BOPAC_TECH", "nodeB")
    assert tech.resolve_lut("lut/n.h5").read_text() == "b"
    monkeypatch.setenv("BOPAC_TECH_DIR", str(tree / "elsewhere"))
    assert tech.lut_dir() == tree / "elsewhere" / "nodeB" / "lut"


def test_match_tech_needs_a_unique_name_match(tree: Path) -> None:
    assert tech.match_tech("nodeA_tech") == "nodeA"
    assert tech.match_tech("unrelated") is None
    (tree / "tech" / "nodeAB").mkdir()
    assert tech.match_tech("nodeAB_tech") == "nodeAB"   # the longer name wins over nodeA


def test_set_value_replaces_or_appends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "env"
    f.write_text("# c\nBOPAC_TECH=old\nOTHER=1\n")
    monkeypatch.setenv("BOPAC_ENV_FILE", str(f))
    _envfile.set_value("BOPAC_TECH", "new")
    _envfile.set_value("NEWKEY", "v")
    assert _envfile.parse(f.read_text()) == {"BOPAC_TECH": "new", "OTHER": "1", "NEWKEY": "v"}


def test_tech_yaml_feeds_the_netlist_placeholders_and_the_model_path(
    tree: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert tech.tech_config() == {}
    assert tech.spectre_model_path() is None
    assert tech.netlist_env() == tech.NETLIST_PLACEHOLDERS   # stand-ins without a tech.yaml
    (tree / "tech" / "nodeA" / "tech.yaml").write_text(
        "spectre_model_path: /pdk/models\nnmos: nch\npmos: pch\nmodel_section: ss\n"
        "mos_params: 'm=1 nf=2'\n"
    )
    assert tech.spectre_model_path() == "/pdk/models"
    assert tech.netlist_env() == {
        **tech.NETLIST_PLACEHOLDERS, "BOPAC_NMOS": "nch", "BOPAC_PMOS": "pch",
        "BOPAC_MODEL_SECTION": "ss", "BOPAC_MOS_PARAMS": "m=1 nf=2",
    }


def test_an_empty_or_malformed_tech_yaml(tree: Path) -> None:
    f = tree / "tech" / "nodeA" / "tech.yaml"
    f.write_text("")
    assert tech.tech_config() == {}
    f.write_text("- not\n- a mapping\n")
    with pytest.raises(TypeError, match="mapping"):
        tech.tech_config()

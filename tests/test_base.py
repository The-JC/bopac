"""SpectreProblem's own behavior, independent of any specific circuit."""

from __future__ import annotations

from pathlib import Path

import pytest
from ax.api.configs import RangeParameterConfig

from bopac.problems.base import SpectreProblem

_FAKE_NETLIST = Path(__file__).parent / "does_not_need_to_exist.scs"


class _WithExtraPsf(SpectreProblem):
    name = "with_extra_psf"
    netlist_path = _FAKE_NETLIST
    spectre_extra_psf = ("*.pss",)
    parameters = [RangeParameterConfig(name="x", bounds=(0.0, 1.0), parameter_type="float")]
    objective = "x"

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        return {"x": parameters["x"]}


class _WithAuxExtraPsf(_WithExtraPsf):
    name = "with_aux_extra_psf"
    spectre_extra_psf = ()
    aux_extra_psf = ("*.pnoise",)


class _WithoutExtraPsf(_WithExtraPsf):
    name = "without_extra_psf"
    spectre_extra_psf = ()


def _bopac_psf_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    real_find_spec = importlib.util.find_spec

    def fake(name: str, *a, **k):
        return None if name == "bopac_psf" else real_find_spec(name, *a, **k)

    monkeypatch.setattr(importlib.util, "find_spec", fake)


def _bopac_psf_present(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    real_find_spec = importlib.util.find_spec

    def fake(name: str, *a, **k):
        return object() if name == "bopac_psf" else real_find_spec(name, *a, **k)

    monkeypatch.setattr(importlib.util, "find_spec", fake)


def test_no_warning_when_problem_has_no_extra_psf(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _bopac_psf_missing(monkeypatch)
    _WithoutExtraPsf()
    assert capsys.readouterr().out == ""


def test_no_warning_when_fast_parser_already_opted_in(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _bopac_psf_missing(monkeypatch)
    _WithExtraPsf(spectre_fast_psf_parser=True)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("cls", [_WithExtraPsf, _WithAuxExtraPsf])
def test_red_box_warning_when_bopac_psf_missing(
    cls: type[SpectreProblem], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _bopac_psf_missing(monkeypatch)
    cls()
    out = capsys.readouterr().out
    assert "WARNING" in out and "bopac_psf" in out and "not installed" in out
    assert "./install.sh" in out
    assert "119GB" in out  # the real incident, not a generic "might be slow"


def test_dim_note_when_bopac_psf_present_but_not_opted_in(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _bopac_psf_present(monkeypatch)
    _WithExtraPsf()
    out = capsys.readouterr().out
    assert "WARNING" not in out  # not the loud box
    assert "bopac_psf is installed" in out and "spectre_fast_psf_parser" in out

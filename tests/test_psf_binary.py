"""Spectre PSF *binary* (`-format psfbin`) support: `bopac_psf`'s Rust
reader (`rust/bopac_psf/src/binary.rs`, a port of libpsf) and the
`psf_format="psfbin"` plumbing in `bopac.spectre`.

Fixtures in `tests/data/psfbin/` are libpsf's own example files
(https://github.com/henjo/libpsf, LGPL-3.0-or-later): a simple sweep
(`srcSweep`), windowed transient (`timeSweep`) and AC (`frequencySweep`)
sweeps, a complex pss harmonic sweep (`pss0.fd.pss`), non-swept values
(`dcOp.dc`) and struct-typed operating points (`opBegin`, `dcOpInfo.info`),
plus one ASCII file (`designParamVals.info`). Each binary file's
`*.libpsf.json.gz` is libpsf's own reading of it (C++ `PSFDataSet`, dumped
at %.17g) -- the reference every value must match exactly.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import pytest
from virtuoso_bridge.models import ExecutionStatus, SimulationResult

from bopac import spectre as spectre_mod

bopac_psf = pytest.importorskip("bopac_psf")

DATA = Path(__file__).parent / "data" / "psfbin"
OTA5T_NETLIST = (
    Path(__file__).parent.parent / "src" / "bopac" / "problems" / "netlists" / "ota5t_cl_tb.scs"
)
BINARY_FIXTURES = sorted(
    p.name.removesuffix(".libpsf.json.gz") for p in DATA.glob("*.libpsf.json.gz")
)


def _reference(name: str) -> dict:
    return json.loads(gzip.decompress((DATA / f"{name}.libpsf.json.gz").read_bytes()))


def _num(x) -> float:
    return float(x)  # also maps the dump's "nan"/"inf" strings


def _same(got, ref) -> bool:
    if isinstance(ref, list):  # [re, im]
        return isinstance(got, complex) and got == complex(_num(ref[0]), _num(ref[1]))
    if isinstance(ref, str) and not isinstance(got, float):
        return got == ref
    r = _num(ref)
    return (math.isnan(r) and math.isnan(got)) if math.isnan(r) else got == r


def _expected(ref: dict) -> dict:
    out: dict = {}
    if ref["swept"]:
        out[ref["sweep_name"]] = ref["sweep"]
    for k, v in ref["signals"].items():
        if isinstance(v, dict):  # struct: flattened like the ASCII parser
            out.update({f"{k}:{f}": fv for f, fv in v.items()})
        else:
            out[k] = v
    return out


def test_fixtures_present() -> None:
    assert len(BINARY_FIXTURES) == 7


@pytest.mark.parametrize("name", BINARY_FIXTURES)
def test_binary_reader_matches_libpsf_exactly(name: str) -> None:
    ref = _reference(name)
    data, header, is_binary = bopac_psf.parse_psf_file(DATA / name)
    assert is_binary
    assert header == {k: (_num(v) if isinstance(v, float) else v)
                      for k, v in ref["header"].items()}
    expected = _expected(ref)
    # libpsf orders struct fields alphabetically (std::map); bopac_psf keeps
    # the on-disk declaration order, like the ASCII parser -- compare as sets.
    assert set(data) == set(expected)
    if ref["swept"]:
        assert next(iter(data)) == ref["sweep_name"]  # sweep variable first
    for key, want in expected.items():
        got = data[key]
        if ref["swept"]:
            assert len(got) == len(want), key
            bad = [i for i, (g, w) in enumerate(zip(got, want, strict=True)) if not _same(g, w)]
            assert not bad, f"{key}[{bad[0]}]: {got[bad[0]]!r} != {want[bad[0]]!r}"
        else:
            assert _same(got, want), f"{key}: {got!r} != {want!r}"


def test_parse_psf_binary_on_bytes_matches_file_reader() -> None:
    raw = (DATA / "pss0.fd.pss").read_bytes()
    data, header = bopac_psf.parse_psf_binary(raw)
    assert (data, header) == bopac_psf.parse_psf_file(DATA / "pss0.fd.pss")[:2]
    assert header["analysis type"] == "fd.pss"
    assert data["freq"] == [0.0, header["fundamental"]]


def test_parse_psf_file_autodetects_ascii() -> None:
    path = DATA / "designParamVals.info"
    data, header, is_binary = bopac_psf.parse_psf_file(path)
    assert not is_binary
    text = path.read_text()
    assert data == bopac_psf.parse_psf_ascii_content(text)
    assert header == bopac_psf.parse_psf_ascii_header(text)


@pytest.mark.parametrize("name", ["timeSweep", "srcSweep", "opBegin"])
def test_signal_filter_keeps_only_requested_plus_sweep(name: str) -> None:
    full, _, _ = bopac_psf.parse_psf_file(DATA / name)
    ref = _reference(name)
    pick = list(ref["signals"])[:2]
    sub, _, _ = bopac_psf.parse_psf_file(DATA / name, pick)
    want = {k for k in full if k.split(":")[0] in pick}
    if ref["swept"]:
        want.add(ref["sweep_name"])
    assert set(sub) == want
    assert all(sub[k] == full[k] or (k in sub and _nan_eq(sub[k], full[k])) for k in sub)


def _nan_eq(a, b) -> bool:
    pairs = zip(a, b, strict=True)
    return len(a) == len(b) and all(x == y or (x != x and y != y) for x, y in pairs)


def test_truncated_or_corrupt_binary_is_a_clean_error(tmp_path: Path) -> None:
    raw = (DATA / "pss0.fd.pss").read_bytes()
    for cut in range(0, len(raw), 97):
        f = tmp_path / "cut.pss"
        f.write_bytes(raw[:cut] + raw[-12:])  # keep the trailer -> read as binary
        result = spectre_mod._parse_spectre_psf_fast(f)
        assert isinstance(result, SimulationResult)
        assert result.status in (ExecutionStatus.ERROR, ExecutionStatus.FAILURE,
                                 ExecutionStatus.SUCCESS)
    bad = bytearray(raw)
    bad[40:80] = b"\xff" * 40
    (tmp_path / "bad.pss").write_bytes(bytes(bad))
    result = spectre_mod._parse_spectre_psf_fast(tmp_path / "bad.pss")
    assert result.status == ExecutionStatus.ERROR
    assert "bopac_psf failed" in result.errors[0]


def test_parse_psf_directory_fast_uses_virtuoso_bridge_key_conventions(tmp_path: Path) -> None:
    raw = tmp_path / "point.raw"
    raw.mkdir()
    (raw / "dcOp.dc").write_bytes((DATA / "dcOp.dc").read_bytes())
    (raw / "tran.tran.tran").write_bytes((DATA / "timeSweep").read_bytes())
    (raw / "ac.ac").write_bytes((DATA / "frequencySweep").read_bytes())
    (raw / "designParamVals.info").write_text((DATA / "designParamVals.info").read_text())
    data = spectre_mod._parse_psf_directory_fast(raw)
    assert data["dc_vin"] == 5.0 and data["dc_vout"] == 2.5
    assert len(data["time"]) == 323 and data["PSUP"][0] == 1.2
    assert "ac_frequency" in data and "ac_ANT_CM" in data
    assert any(k.startswith("designParamVals_") for k in data)


def test_simulate_netlist_psfbin_passes_format_and_parses_binary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list = []

    class FakeSimulator:
        @classmethod
        def local(cls, *, work_dir, output_format, **kw):
            seen.append(output_format)
            raw = Path(work_dir) / "point.raw"
            raw.mkdir(parents=True, exist_ok=True)
            (raw / "dcOp.dc").write_bytes((DATA / "dcOp.dc").read_bytes())
            (raw / "pss.fd.pss").write_bytes((DATA / "pss0.fd.pss").read_bytes())
            return cls()

        def run_simulation(self, netlist):
            # virtuoso_bridge skips its own directory parse for non-ASCII
            return SimulationResult(status=ExecutionStatus.SUCCESS, data={})

    monkeypatch.setattr(spectre_mod, "SpectreSimulator", FakeSimulator)
    result = spectre_mod.simulate_netlist(
        OTA5T_NETLIST, {"w_dp": 1.0}, work_dir=tmp_path / "run",
        extra_psf=("*.pss",), psf_format="psfbin",
    )
    assert seen == ["psfbin"]
    assert result.data["dc_vin"] == 5.0
    assert len(result.data["pss_fd_freq"]) == 2
    assert isinstance(result.data["pss_fd_v2:p"][1], complex)


def test_psf_format_is_validated() -> None:
    with pytest.raises(ValueError, match="psf_format"):
        spectre_mod.simulate_netlist(OTA5T_NETLIST, {}, psf_format="nutbin")


def test_spectre_problem_psfbin_implies_fast_parser() -> None:
    from bopac.problems.miller import Miller

    p = Miller(spectre_psf_format="psfbin")
    assert p.spectre_fast_psf_parser and p.spectre_psf_format == "psfbin"
    with pytest.raises(ValueError, match="spectre_psf_format"):
        Miller(spectre_psf_format="psfxl")


def test_outdated_extension_is_reported_not_silent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An editable `bopac_psf` built before binary support has no
    `parse_psf_file` -- say so and how to rebuild, don't return empty data."""
    monkeypatch.delattr(bopac_psf, "parse_psf_file")
    result = spectre_mod._parse_spectre_psf_fast(DATA / "srcSweep")
    assert result.status == ExecutionStatus.ERROR
    assert "out of date" in result.errors[0] and "reinstall-package" in result.errors[0]


def test_psf_parse_failures_surface_as_warnings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class FakeSimulator:
        @classmethod
        def local(cls, *, work_dir, **kw):
            raw = Path(work_dir) / "point.raw"
            raw.mkdir(parents=True, exist_ok=True)
            bad = bytearray((DATA / "pss0.fd.pss").read_bytes())
            bad[40:80] = b"\xff" * 40
            (raw / "pss.fd.pss").write_bytes(bytes(bad))
            (raw / "dcOp.dc").write_bytes(bytes(bad))
            return cls()

        def run_simulation(self, netlist):
            return SimulationResult(status=ExecutionStatus.SUCCESS, data={})

    monkeypatch.setattr(spectre_mod, "SpectreSimulator", FakeSimulator)
    result = spectre_mod.simulate_netlist(
        OTA5T_NETLIST, {"w_dp": 1.0}, work_dir=tmp_path / "run",
        extra_psf=("*.pss",), psf_format="psfbin",
    )
    assert not result.data
    assert any("pss.fd.pss" in w and "bopac_psf failed" in w for w in result.warnings)
    assert any("dcOp.dc" in w for w in result.warnings)

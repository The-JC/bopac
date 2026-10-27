import math
import re
from pathlib import Path

import pytest
from virtuoso_bridge.models import ExecutionStatus, SimulationResult

from bopac.spectre import (
    SpectreEnvironmentError,
    _parameters_statement_end,
    _parse_spectre_psf_ascii_fast,
    raise_for_environment_error,
    render_netlist,
    simulate_netlists,
    spectre_log,
)

OTA5T_NETLIST = (
    Path(__file__).parent.parent / "src" / "bopac" / "problems" / "netlists" / "ota5t_cl_tb.scs"
)

# PSF ASCII text used in test_simulate_netlist_merges_extra_psf below, plus
# the fast-parser differential tests further down -- a real (small) sample
# of Spectre's delta-compressed swept format with a complex-valued trace.
STB_PSF = (
    'HEADER\n"title" "stb"\nSWEEP\n"freq" "sweep"\nTRACE\n"loopGain" "V"\n'
    'VALUE\n"freq" 1\n"loopGain" (100 0)\n"freq" 1e6\n"loopGain" (1 -1)\nEND\n'
)


def test_render_netlist_substitutes_only_named_tokens() -> None:
    """Assertions are kept loose on purpose -- the device-body syntax
    (`w=w_tail*1e-6` vs `w=(w_tail*1e-6)*n_tail` ...) may change. What must hold: every
    override lands in the `parameters` statement, non-overridden params keep
    their value, and the body still references the names symbolically."""
    overrides = {"w_dp": 3.2, "l_dp": 0.05, "w_mirror": 4.0, "l_mirror": 0.1}
    rendered = render_netlist(OTA5T_NETLIST, overrides)
    params = rendered[: _parameters_statement_end(rendered)]
    body = rendered[_parameters_statement_end(rendered) :]

    for name, value in overrides.items():
        assert f"{name}={value}" in params
        assert re.search(rf"\b{name}\b", body)  # still used symbolically

    assert re.search(r"\bl_tail=[\d.]", params)  # untouched, keeps its default
    assert 'include "$SPECTRE_MODEL_PATH/$BOPAC_MODEL_LIB" section=$BOPAC_MODEL_SECTION' in rendered
    assert re.search(r"^\s*ac ac start=1 stop=", rendered, re.MULTILINE)
    assert "dcOpInfo info what=oppoint where=rawfile" in rendered


def test_render_netlist_assigns_valueless_parameter_in_place(tmp_path: Path) -> None:
    """A parameter the netlist declares without a value gets one, in place
    inside the `parameters` statement, leaving symbolic body uses alone."""
    nl = tmp_path / "t.scs"
    nl.write_text(
        "simulator lang=spectre\n"
        "parameters n_dp n_tail w_dp=1 \\\n"
        "    l_dp=0.02\n"
        "N0 (d g s b) nfet w=(w_dp*1e-6)*n_dp l=l_dp*1e-6 nf=n_dp\n"
    )
    rendered = render_netlist(nl, {"w_dp": 2.0, "n_dp": 3, "n_tail": 8})
    params = rendered[: _parameters_statement_end(rendered)]
    assert "n_dp=3" in params and "n_tail=8" in params and "w_dp=2.0" in params
    assert "n_dp=3=" not in rendered  # not double-assigned
    assert "w=(w_dp*1e-6)*n_dp l=l_dp*1e-6 nf=n_dp" in rendered  # body untouched


def test_render_netlist_raises_on_unknown_parameter() -> None:
    with pytest.raises(ValueError, match="not found"):
        render_netlist(OTA5T_NETLIST, {"does_not_exist": 1.0})


def test_render_netlist_expands_env_vars_into_text() -> None:
    overrides = {
        "w_dp": 1.0, "l_dp": 0.1, "w_mirror": 1.0,
        "l_mirror": 0.1, "w_tail": 1.0, "l_tail": 0.2,
    }
    rendered = render_netlist(
        OTA5T_NETLIST, overrides,
        env={"SPECTRE_MODEL_PATH": "/pdk/models", "BOPAC_MODEL_LIB": "m.lib.scs",
             "BOPAC_MODEL_SECTION": "ss", "BOPAC_NMOS": "nch", "BOPAC_PMOS": "pch"},
    )
    # $SPECTRE_MODEL_PATH resolved to an absolute include path in the text
    # itself -- no dependence on the launcher forwarding the environment.
    assert 'include "/pdk/models/m.lib.scs" section=ss' in rendered
    assert "$SPECTRE_MODEL_PATH" not in rendered
    assert " nch w=" in rendered and " pch w=" in rendered   # the device-model placeholders

    # without env, the reference is left symbolic
    assert "$SPECTRE_MODEL_PATH" in render_netlist(OTA5T_NETLIST, overrides)


def test_render_netlist_inlines_a_sibling_include_and_expands_its_vars(
    tmp_path: Path,
) -> None:
    """`$BOPAC_NETLIST_DIR` needs no caller opt-in -- `simulate_netlist`
    writes the rendered text into a fresh temp work directory per trial, so
    a sibling `include "some_shared_file.scs"` would resolve against that
    temp dir, not the template's own directory, and silently fail to find
    the file. A sibling include is therefore inlined (this is what lets
    `miller_cl_tb.scs`/`miller_pz_tb.scs` share the `miller_ota.scs` subckt),
    and the `$VAR`s of the shared file are expanded like the main deck's."""
    (tmp_path / "sub").mkdir()
    nl = tmp_path / "sub" / "t.scs"
    (tmp_path / "sub" / "sibling.scs").write_text("subckt s a\nR0 (a 0) resistor r=$RES\nends s\n")
    nl.write_text(
        "simulator lang=spectre\n"
        'include "$BOPAC_NETLIST_DIR/sibling.scs"\n'
        "parameters w_dp=1\n"
    )
    rendered = render_netlist(nl, {"w_dp": 2.0}, env={"RES": "50"})
    assert "subckt s a\nR0 (a 0) resistor r=50\nends s\n" in rendered
    assert "include" not in rendered and "$BOPAC_NETLIST_DIR" not in rendered
    assert "w_dp=2.0" in rendered

    # a sibling that does not exist stays an include line, with the directory resolved
    # (a caller-supplied env can still override the directory: last write wins)
    rendered = render_netlist(nl, {"w_dp": 2.0}, env={"BOPAC_NETLIST_DIR": "/elsewhere"})
    assert 'include "/elsewhere/sibling.scs"' in rendered


@pytest.mark.parametrize(
    "error",
    [
        "file not found",
        "Spectre executable not found: spectre",
        "netlist read error (missing include or syntax)",
        "license error",
    ],
)
def test_raise_for_environment_error_raises_on_setup_failures(error: str) -> None:
    result = SimulationResult(status=ExecutionStatus.FAILURE, errors=[error])
    with pytest.raises(SpectreEnvironmentError, match="every trial"):
        raise_for_environment_error(result, OTA5T_NETLIST)


@pytest.mark.parametrize(
    "result",
    [
        SimulationResult(status=ExecutionStatus.SUCCESS),
        SimulationResult(status=ExecutionStatus.FAILURE, errors=["convergence failure"]),
        SimulationResult(
            status=ExecutionStatus.FAILURE,
            errors=["Spectre simulation timed out after 300 seconds"],
        ),
        SimulationResult(status=ExecutionStatus.FAILURE, errors=["spectre crashed"]),
    ],
)
def test_raise_for_environment_error_ignores_point_specific_failures(
    result: SimulationResult,
) -> None:
    raise_for_environment_error(result, OTA5T_NETLIST)


def test_spectre_log_reads_captured_metadata() -> None:
    assert spectre_log(SimulationResult(status=ExecutionStatus.SUCCESS)) is None
    with_log = SimulationResult(
        status=ExecutionStatus.SUCCESS, metadata={"spectre_log": "0 errors"}
    )
    assert spectre_log(with_log) == "0 errors"


def test_simulate_netlist_keeps_and_captures_log_from_work_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """work_dir runs are not deleted, and Spectre's `point.log` is read back
    into result.metadata even for the default temp-dir path."""
    from bopac import spectre as spectre_mod

    class FakeSimulator:
        @classmethod
        def local(cls, **kw):
            return cls()

        def run_simulation(self, netlist):
            (netlist.parent / "point.log").write_text("spectre completes with 0 errors")
            return SimulationResult(status=ExecutionStatus.SUCCESS)

    monkeypatch.setattr(spectre_mod, "SpectreSimulator", FakeSimulator)

    wd = tmp_path / "run"
    result = spectre_mod.simulate_netlist(OTA5T_NETLIST, {"w_dp": 1.0}, work_dir=wd)
    assert spectre_log(result) == "spectre completes with 0 errors"
    assert (wd / "point.scs").is_file()  # kept, not cleaned up
    assert (wd / "point.log").is_file()


def test_simulate_netlist_records_stage_timings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every result carries per-stage wall times under TIMINGS_KEY; a
    non-stock simulator (here a test double) is timed as one opaque
    ``spectre`` stage."""
    from bopac import spectre as spectre_mod

    class FakeSimulator:
        @classmethod
        def local(cls, **kw):
            return cls()

        def run_simulation(self, netlist):
            return SimulationResult(status=ExecutionStatus.SUCCESS)

    monkeypatch.setattr(spectre_mod, "SpectreSimulator", FakeSimulator)
    result = spectre_mod.simulate_netlist(OTA5T_NETLIST, {"w_dp": 1.0}, work_dir=tmp_path)
    timings = result.metadata[spectre_mod.TIMINGS_KEY]
    assert set(timings) == {"render", "spectre", "vb_parse", "psf_parse"}
    assert all(v >= 0.0 for v in timings.values())


def test_simulate_netlist_merges_extra_psf(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`extra_psf` globs raw PSF files the directory parser skips (stb.stb) and
    merges their traces into result.data, stem-prefixed."""
    from bopac import spectre as spectre_mod

    stb_psf = (
        'HEADER\n"title" "stb"\nSWEEP\n"freq" "sweep"\nTRACE\n"loopGain" "V"\n'
        'VALUE\n"freq" 1\n"loopGain" (100 0)\n"freq" 1e6\n"loopGain" (1 -1)\nEND\n'
    )

    class FakeSimulator:
        @classmethod
        def local(cls, *, work_dir, **kw):
            (Path(work_dir) / "point.raw").mkdir(parents=True, exist_ok=True)
            (Path(work_dir) / "point.raw" / "stb.stb").write_text(stb_psf)
            return cls()

        def run_simulation(self, netlist):
            return SimulationResult(status=ExecutionStatus.SUCCESS, data={"dc_x": [1.0]})

    monkeypatch.setattr(spectre_mod, "SpectreSimulator", FakeSimulator)

    wd = tmp_path / "run"
    result = spectre_mod.simulate_netlist(
        OTA5T_NETLIST, {"w_dp": 1.0}, work_dir=wd, extra_psf=("*.stb",)
    )
    assert "stb_loopGain" in result.data
    assert len(result.data["stb_loopGain"]) == 2
    assert result.data["dc_x"] == [1.0]  # existing traces untouched


def test_simulate_netlists_runs_batch_in_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Parallel batch: results come back in input order, each point in its
    own <work_dir>/point_NNNN/ subdir, and the rendered w_dp reaches Spectre."""
    from bopac import spectre as spectre_mod

    class FakeSimulator:
        work_dir: object = None

        @classmethod
        def local(cls, *, work_dir, **kw):
            inst = cls()
            inst.work_dir = work_dir
            return inst

        def run_simulation(self, netlist):
            match = re.search(r"\bw_dp=(\S+)", netlist.read_text())
            assert match is not None
            return SimulationResult(
                status=ExecutionStatus.SUCCESS, metadata={"w_dp": match.group(1)}
            )

    monkeypatch.setattr(spectre_mod, "SpectreSimulator", FakeSimulator)

    overrides = [{"w_dp": float(i)} for i in range(5)]
    results = spectre_mod.simulate_netlists(
        OTA5T_NETLIST, overrides, max_workers=3, work_dir=tmp_path
    )
    assert [r.metadata["w_dp"] for r in results] == ["0.0", "1.0", "2.0", "3.0", "4.0"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"point_{i:04d}" for i in range(5)]


def test_simulate_netlists_empty_returns_empty() -> None:
    assert simulate_netlists(OTA5T_NETLIST, []) == []


def test_simulate_netlist_forwards_spectre_args(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """spectre_args=(...) (e.g. spectre_mode_args("mx")) reaches
    SpectreSimulator.local -- the only hook to switch off the classic engine."""
    from bopac import spectre as spectre_mod

    seen: list[list[str]] = []

    class FakeSimulator:
        @classmethod
        def local(cls, *, spectre_args, **kw):
            seen.append(list(spectre_args))
            return cls()

        def run_simulation(self, netlist):
            return SimulationResult(status=ExecutionStatus.SUCCESS)

    monkeypatch.setattr(spectre_mod, "SpectreSimulator", FakeSimulator)

    spectre_mod.simulate_netlist(
        OTA5T_NETLIST, {"w_dp": 1.0}, work_dir=tmp_path,
        spectre_args=spectre_mod.spectre_mode_args("mx"),
    )
    assert seen == [["+preset=mx", "+mt"]]


def test_simulate_netlist_uses_fast_parser_when_opted_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`fast_psf_parser=True` (the plumbing behind `SpectreProblem
    .spectre_fast_psf_parser`) routes `extra_psf` through `bopac_psf`
    instead of `virtuoso_bridge`'s parser -- same merged result either way."""
    pytest.importorskip("bopac_psf")
    from bopac import spectre as spectre_mod

    class FakeSimulator:
        @classmethod
        def local(cls, *, work_dir, **kw):
            (Path(work_dir) / "point.raw").mkdir(parents=True, exist_ok=True)
            (Path(work_dir) / "point.raw" / "stb.stb").write_text(STB_PSF)
            return cls()

        def run_simulation(self, netlist):
            return SimulationResult(status=ExecutionStatus.SUCCESS, data={"dc_x": [1.0]})

    monkeypatch.setattr(spectre_mod, "SpectreSimulator", FakeSimulator)

    wd = tmp_path / "run"
    result = spectre_mod.simulate_netlist(
        OTA5T_NETLIST, {"w_dp": 1.0}, work_dir=wd, extra_psf=("*.stb",),
        fast_psf_parser=True,
    )
    assert "stb_loopGain" in result.data
    assert len(result.data["stb_loopGain"]) == 2
    assert result.data["stb_loopGain"][0] == complex(100, 0)
    assert result.data["stb_loopGain"][1] == complex(1, -1)
    assert result.data["dc_x"] == [1.0]


def test_fast_parser_missing_extension_fails_the_point_not_the_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If `bopac_psf` isn't installed, `fast_psf_parser=True` produces a
    clean ERROR SimulationResult (a message pointing at how to build the
    extension) instead of an ImportError blowing up the whole campaign."""
    import builtins

    from bopac import spectre as spectre_mod

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "bopac_psf":
            raise ImportError("simulated: bopac_psf not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    psf = tmp_path / "x.stb"
    psf.write_text(STB_PSF)
    result = spectre_mod._parse_spectre_psf_ascii_fast(psf)
    assert result.status == ExecutionStatus.ERROR
    assert "bopac_psf" in result.errors[0]
    assert "not installed" in result.errors[0] or "fast-psf" in result.errors[0]


def test_fast_parser_file_not_found_and_empty_file_match_original_error_shape(
    tmp_path: Path,
) -> None:
    """Same file-existence/empty-content handling as `virtuoso_bridge`'s
    `parse_spectre_psf_ascii` -- ported line-for-line, doesn't touch the
    Rust extension at all for these two cases (never gets that far)."""
    missing = tmp_path / "does_not_exist.stb"
    result = _parse_spectre_psf_ascii_fast(missing)
    assert result.status == ExecutionStatus.ERROR
    assert "not found" in result.errors[0]

    empty = tmp_path / "empty.stb"
    empty.write_text("   \n\n")
    result = _parse_spectre_psf_ascii_fast(empty)
    assert result.status == ExecutionStatus.ERROR
    assert "empty" in result.errors[0]


# ---------------------------------------------------------------------------
# Differential tests: bopac_psf (Rust) vs virtuoso_bridge.spectre.parsers
# (the pure-Python original) must produce byte-for-byte identical `data`
# dicts on the same input -- a parsing bug that's silently wrong is worse
# than the slow status quo. NaN-aware since a missing-signal fill is NaN by
# design (see rust/bopac_psf/src/swept.rs).
#
# (A numpy-array representation for swept signals was tried here too --
# see git history around this file -- and reverted after benchmarking
# showed a small, reproducible memory regression on real production-shaped
# files versus the plain-list version below; only a synthetic adversarial
# shape favored it. `bopac_psf` returns plain `list`s, same as the Python
# original.)
# ---------------------------------------------------------------------------


def _scalar_close(a, b) -> bool:
    if isinstance(a, complex) or isinstance(b, complex):
        a, b = complex(a), complex(b)
        return _floats_close(a.real, b.real) and _floats_close(a.imag, b.imag)
    if isinstance(a, float) and isinstance(b, float):
        return _floats_close(a, b)
    return a == b


def _floats_close(a: float, b: float) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _assert_data_matches(rust_data: dict, py_data: dict) -> None:
    assert set(rust_data) == set(py_data), (
        f"key mismatch -- rust-only: {sorted(set(rust_data) - set(py_data))}, "
        f"python-only: {sorted(set(py_data) - set(rust_data))}"
    )
    for key, pv in py_data.items():
        rv = rust_data[key]
        if isinstance(pv, list):
            assert isinstance(rv, list), f"{key}: expected a list from bopac_psf too"
            assert len(rv) == len(pv), f"{key}: length {len(rv)} (rust) vs {len(pv)} (python)"
            for i, (rx, px) in enumerate(zip(rv, pv, strict=True)):
                assert _scalar_close(rx, px), f"{key}[{i}]: rust={rx!r} python={px!r}"
        else:
            assert _scalar_close(rv, pv), f"{key}: rust={rv!r} python={pv!r}"


def _make_large_swept_psf(n_steps: int = 200_000, n_signals: int = 8) -> str:
    """A synthetic, script-generated (not committed) delta-compressed swept
    PSF ASCII file -- exercises the same step-interpolation/NaN-fill path a
    huge real pss/pnoise file would, at a size that's fast to generate and
    parse in a test but still large enough (tens of MB, hundreds of
    thousands of VALUE lines) to meaningfully stand in for the memory/time
    behavior that mattered in the original 9.5GB incident."""
    lines = ["HEADER", '"title" "stress"', "SWEEP", '"time" "sweep"', "TRACE"]
    lines.extend(f'"sig{i}" "V"' for i in range(n_signals))
    lines.append("VALUE")
    for step in range(n_steps):
        lines.append(f'"time" {step * 1e-9:.9e}')
        # Delta-compression: only touch a couple of signals most steps,
        # every signal on the very first step (matches real Spectre output).
        touched = range(n_signals) if step == 0 else (step % n_signals,)
        lines.extend(f'"sig{i}" {math.sin(step * 0.001 + i):.9e}' for i in touched)
    lines.append("END")
    lines.append("")
    return "\n".join(lines)


DIFFERENTIAL_FIXTURES = {
    "swept_complex_delta_compressed": STB_PSF,
    "swept_missing_signal_nan_fill": (
        'SWEEP\n"time" "sweep"\nTRACE\n"a" "V"\n"b" "V"\n'
        'VALUE\n"time" 0\n"a" 1.0\n"time" 1\n"b" 2.0\n"time" 2\nEND\n'
    ),
    "swept_group_indirection": (
        'SWEEP\n"freq" "sweep"\nTRACE\n" 401" GROUP 1\n"CLK_NET" "V"\n'
        'VALUE\n"freq" 1\n" 401" 0.5\n"freq" 2\n" 401" 0.9\nEND\n'
    ),
    "non_swept_flat_and_typed": (
        'HEADER\nVALUE\n"M0:gm" "S" 1.906e-04 PROP("units" "A/V")\n"plainNum" 3.5\n'
        '"mode" "S"\nEND\n'
    ),
    "non_swept_struct_typed": (
        'TYPE\n"bsimimg" STRUCT(\n"gm" FLOAT DOUBLE PROP(\n"units" "A/V"\n)\n'
        '"vth" FLOAT DOUBLE PROP(\n"units" "V"\n)\n)\n'
        'VALUE\n"M0" "bsimimg" (\n9.4e-05\n4.27e-01\n)\n'
        '"M1" "bsimimg" (\n1.0e-04\n5.0e-01\n)\nEND\n'
    ),
    "truncated_mid_value": (
        'SWEEP\n"time" "sweep"\nTRACE\n"a" "V"\nVALUE\n"time" 0\n"a" 1.0\n\n'
    ),
}


@pytest.mark.parametrize("name", sorted(DIFFERENTIAL_FIXTURES))
def test_fast_parser_matches_python_parser_on_fixtures(name: str) -> None:
    bopac_psf = pytest.importorskip("bopac_psf")
    from virtuoso_bridge.spectre.parsers import _parse_psf_ascii_content

    content = DIFFERENTIAL_FIXTURES[name]
    py_data = _parse_psf_ascii_content(content)
    rust_data = bopac_psf.parse_psf_ascii_content(content)
    _assert_data_matches(rust_data, py_data)


def test_fast_parser_matches_python_parser_on_large_synthetic_sweep() -> None:
    """Large (hundreds of thousands of VALUE lines) synthetic stress file --
    same NaN-fill/step-interpolation path as the real incident's pss/pnoise
    output, generated in-test rather than committed as a fixture."""
    bopac_psf = pytest.importorskip("bopac_psf")
    from virtuoso_bridge.spectre.parsers import _parse_psf_ascii_content

    content = _make_large_swept_psf(n_steps=50_000, n_signals=6)
    py_data = _parse_psf_ascii_content(content)
    rust_data = bopac_psf.parse_psf_ascii_content(content)
    _assert_data_matches(rust_data, py_data)


def test_fast_parser_never_panics_on_truncated_file_at_any_offset() -> None:
    """A malformed/truncated PSF file must come back as a clean, comparable
    result at every truncation point -- never a Rust panic crossing the
    pyo3 boundary (which pyo3 would otherwise surface as a `PanicException`,
    not caught by `except Exception` in `_parse_spectre_psf_ascii_fast`)."""
    bopac_psf = pytest.importorskip("bopac_psf")
    from virtuoso_bridge.spectre.parsers import _parse_psf_ascii_content

    full = _make_large_swept_psf(n_steps=50, n_signals=4)
    # Fuzz: truncate at every 17th byte offset -- cheap enough to run in
    # full, wide enough to cross every section boundary and mid-line cut.
    for cut in range(0, len(full), 17):
        truncated = full[:cut]
        # Must not raise (a panic would surface here as an exception from
        # the pyo3 boundary; parse_psf_ascii_content itself must not raise
        # either -- panics are caught and converted inside the extension).
        rust_data = bopac_psf.parse_psf_ascii_content(truncated)
        py_data = _parse_psf_ascii_content(truncated)
        # Both parsers are equally "best effort" on truncated input; require
        # them to agree, not to recover any particular amount of data.
        _assert_data_matches(rust_data, py_data)


def test_fast_parser_header_matches_python_parser() -> None:
    bopac_psf = pytest.importorskip("bopac_psf")
    from virtuoso_bridge.spectre.parsers import _parse_psf_ascii_header

    content = (
        'HEADER\n"PSFversion" "1.00"\n"simulator" "spectre"\n'
        '"tolerance.relative" 1.0e-03\nTYPE\nVALUE\n"x" 1\nEND\n'
    )
    assert bopac_psf.parse_psf_ascii_header(content) == _parse_psf_ascii_header(content)

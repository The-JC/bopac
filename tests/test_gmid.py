"""Offline tests for the gm/ID LUT builder.

No Spectre here: the sweep runner is exercised only through `reshape_run` /
`assemble_lut` with synthetic PSF dicts, and the interpolation API is
checked against a square-law analytic LUT with closed-form gm/ID, ID/W, fT.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from bopac import spectre
from bopac.gmid import DIM_ORDER, GmidConfig, GmidLut, assemble_lut, reshape_run
from bopac.gmid.cli import main as gmid_main

# -- analytic square-law LUT ------------------------------------------------

_K = 2.0e-4       # transconductance parameter (A/V^2)
_VTH = 0.4        # threshold (V), constant
_LAMBDA = 0.02    # channel-length modulation proxy for gds
_COX = 8.0e-3     # F/m^2, for the gate cap
_W = 1.0e-6       # characterization width (m)


def _analytic_lut() -> GmidLut:
    L = np.array([50e-9, 100e-9, 200e-9])
    vsb = np.array([0.0])
    corner = np.array(["tt"])
    temp = np.array([27.0])
    vds = np.linspace(0.1, 0.8, 8)
    vgs = np.linspace(0.45, 0.80, 15)  # vov 0.05..0.40 -> gm/ID 40..5, monotone

    shape = (L.size, vsb.size, corner.size, temp.size, vds.size, vgs.size)
    vov = (vgs - _VTH)[None, None, None, None, None, :]
    inv_L = (1.0 / L)[:, None, None, None, None, None]

    idv = 0.5 * _K * _W * inv_L * vov**2 * np.ones(shape)
    gm = _K * _W * inv_L * vov * np.ones(shape)
    gds = _LAMBDA * idv
    gmb = 0.2 * gm
    vth = np.full(shape, _VTH)
    vdsat = vov * np.ones(shape)
    cgg = (2.0 / 3.0) * _COX * _W * L[:, None, None, None, None, None] * np.ones(shape)
    cgd = 0.1 * cgg

    return GmidLut(
        model="analytic_n", type="n", w=_W, nf=1,
        L=L, vsb=vsb, corner=corner, temp=temp, vds=vds, vgs=vgs,
        data={"id": idv, "gm": gm, "gds": gds, "gmb": gmb,
              "vth": vth, "vdsat": vdsat, "cgg": cgg, "cgd": cgd},
        meta={"pdk_path": "/fake/pdk"},
    )


# -- config ---------------------------------------------------------------

_GOOD_CFG = {
    "model": "nfet",
    "type": "n",
    "corners": ["tt"],
    "temps": [27],
    "w": 1e-6,
    "nf": 1,
    "vgs": {"start": 0.0, "stop": 0.8, "step": 0.1},
    "vds": {"start": 0.0, "stop": 0.8, "step": 0.2},
    "L": [0.1e-6, 0.2e-6, 1e-6],
    "vsb": [0.0],
}


def test_config_load_and_expand(tmp_path):
    import yaml

    path = tmp_path / "nfet.yaml"
    path.write_text(yaml.safe_dump(_GOOD_CFG))
    cfg = GmidConfig.from_yaml(path)

    assert cfg.device_name == "nfet"
    assert cfg.sign == 1.0
    assert cfg.n_runs == 3  # 3 L x 1 vsb x 1 corner x 1 temp
    assert len(cfg.runs()) == 3
    assert cfg.grid_shape == (3, 1, 1, 1, 5, 9)  # vds 0..0.8/0.2 -> 5, vgs 0..0.8/0.1 -> 9


def test_config_p_type_sign_and_device():
    cfg = GmidConfig.from_dict({**_GOOD_CFG, "type": "p"})
    assert cfg.sign == -1.0
    assert cfg.device_name == "pfet"


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        ({"type": "x"}, "must be 'n' or 'p'"),
        ({"model": ""}, "non-empty"),
        ({"vgs": {"start": 0.0, "stop": 0.8, "step": 0.03}}, "does not divide"),
        ({"L": [100e-9, 50e-9]}, "strictly increasing"),
        ({"vsb": [-0.1]}, "must be >= 0"),
        ({"nf": 0}, "must be >= 1"),
    ],
)
def test_config_rejects_bad(mutate, match):
    with pytest.raises(ValueError, match=match):
        GmidConfig.from_dict({**_GOOD_CFG, **mutate})


# -- HDF5 round-trip ----------------------------------------------------

def test_hdf5_save_load_roundtrip(tmp_path):
    lut = _analytic_lut()
    dest = lut.save(tmp_path / "analytic_n.h5")
    assert dest.exists()

    back = GmidLut.load(dest)
    assert back.model == "analytic_n"
    assert back.type == "n"
    assert back.nf == 1
    assert back.w == pytest.approx(_W)
    assert list(back.corner) == ["tt"]
    np.testing.assert_allclose(back.vgs, lut.vgs)
    for k in lut.data:
        np.testing.assert_allclose(back.data[k], lut.data[k])
    assert back.meta["dim_order"] == ",".join(DIM_ORDER)
    assert back.meta["pdk_path"] == "/fake/pdk"


# -- post-build sanity check -----------------------------------------

def test_check_passes_on_a_real_looking_lut():
    assert _analytic_lut().check() == []


def test_check_flags_empty_lut():
    lut = _analytic_lut()
    for k in lut.data:
        lut.data[k][:] = np.nan
    assert any("empty" in m for m in lut.check())


def test_check_flags_a_tiled_single_operating_point():
    """The 'sweep didn't run, one op-point resized across the grid' failure."""
    lut = _analytic_lut()
    for k in lut.data:
        lut.data[k][:] = lut.data[k][..., :1]  # every VGS column now flat
    msgs = lut.check()
    assert any("flat" in m for m in msgs)


def test_lookup_on_grid_point_matches_square_law():
    lut = _analytic_lut()
    L, vds, vgs = 100e-9, lut.vds[3], 0.60  # vov = 0.2
    r = lut.lookup(L=L, vds=float(vds), vgs=vgs)

    vov = vgs - _VTH
    assert r["id"] == pytest.approx(0.5 * _K * _W / L * vov**2, rel=1e-6)
    assert r["gm"] == pytest.approx(_K * _W / L * vov, rel=1e-6)
    assert r["gm_id"] == pytest.approx(2.0 / vov, rel=1e-6)
    assert r["oob"] == 0.0


def test_lookup_interpolates_between_l_values():
    lut = _analytic_lut()
    # ID ~ 1/L, so the midpoint in L is *not* the mean of the two IDs;
    # check against the exact square-law value at L = 75 nm.
    vgs = 0.60
    r = lut.lookup(L=75e-9, vds=0.5, vgs=vgs)
    vov = vgs - _VTH
    # linear-in-L interpolation of a 1/L quantity: weight 0.5 between 50n and 100n
    expected = 0.5 * (0.5 * _K * _W / 50e-9 * vov**2 + 0.5 * _K * _W / 100e-9 * vov**2)
    assert r["id"] == pytest.approx(expected, rel=1e-6)


def test_lookup_flags_out_of_range():
    lut = _analytic_lut()
    r = lut.lookup(L=1e-9, vds=0.5, vgs=0.6)  # L below the grid
    assert r["oob"] == 1.0


def test_by_gmid_inverts_to_square_law_design_point():
    lut = _analytic_lut()
    L, vds = 100e-9, 0.5
    d = lut.by_gmid(10.0, L=L, vds=vds)  # gm/ID = 2/vov => vov = 0.2

    assert d["vgs"] == pytest.approx(_VTH + 0.2, abs=2e-3)
    assert d["vov"] == pytest.approx(0.2, abs=2e-3)
    assert d["gmid"] == pytest.approx(10.0, rel=2e-3)
    assert d["id_w"] == pytest.approx(0.5 * _K / L * 0.2**2, rel=1e-2)
    gm = _K * _W / L * 0.2
    cgg = (2.0 / 3.0) * _COX * _W * L
    assert d["ft"] == pytest.approx(gm / (2 * np.pi * cgg), rel=1e-2)
    assert d["oob"] == 0.0


def test_by_gmid_clips_and_flags():
    lut = _analytic_lut()
    d = lut.by_gmid(500.0, L=100e-9, vds=0.5)  # far past weak-inversion end
    assert d["oob"] == 1.0
    assert d["ill_conditioned"] == 1.0


def test_grid_curve_shapes():
    lut = _analytic_lut()
    x, y = lut.grid("id_w", vs="gmid", L=100e-9, vds=0.5)
    assert x.shape == y.shape
    assert 0 < x.size <= lut.vgs.size
    assert np.all(np.diff(x) >= 0)  # sorted ascending in gm/ID

    xv, yv = lut.grid("ft", vs="vgs", L=50e-9, vds=0.4)
    assert xv.shape == yv.shape == (lut.vgs.size,)


# -- sweep assembly with synthetic PSF --------------------------------

def _fake_result(cfg: GmidConfig, *, per_l_scale: float = 1.0):
    """A SimulationResult-like object holding a nested VGS x VDS sweep for M0,
    shaped like parse_sweep_psf_directory's `sweep_points` output."""
    vgs = cfg.vgs.values()
    vds = cfg.vds.values()
    vov = np.clip(vgs - _VTH, 1e-6, None)
    sweep_points = {}
    for j, _vd in enumerate(vds, start=1):
        idv = 0.5 * _K * per_l_scale * vov**2
        # keys as parse_sweep_psf_directory yields them: bare `M0:<param>`,
        # one inner VGS sweep per (1-based) VDS step
        sweep_points[j] = {
            "M0:ids": list(idv),
            "M0:gm": list(_K * per_l_scale * vov),
            "M0:gds": list(_LAMBDA * idv),
            "M0:gmbs": list(0.2 * _K * per_l_scale * vov),
            "M0:vth": [_VTH] * vgs.size,
            "M0:vdssat": list(vov),
            "M0:cgg": [1e-15] * vgs.size,
            "M0:cgd": [1e-16] * vgs.size,
        }

    class _R:
        ok = True
        data: dict = {}
        metadata = {"sweep_points": sweep_points}

    return _R()


def test_reshape_and_assemble_build_a_queryable_lut():
    cfg = GmidConfig.from_dict(_GOOD_CFG)
    per_run = {}
    for run in cfg.runs():
        arrays = reshape_run(_fake_result(cfg, per_l_scale=1e-6 / run.L), cfg)
        assert arrays["gm"].shape == (cfg.vds.values().size, cfg.vgs.values().size)
        per_run[run] = arrays

    lut = assemble_lut(cfg, per_run)
    assert lut.grid_shape == cfg.grid_shape
    r = lut.lookup(L=cfg.L[1], vds=0.4, vgs=0.6)
    assert r["gm_id"] == pytest.approx(2.0 / 0.2, rel=1e-6)
    assert not np.isnan(lut.data["gm"]).any()


def test_reshape_run_raises_when_trace_missing():
    cfg = GmidConfig.from_dict(_GOOD_CFG)

    class _R:
        ok = True
        data = {"M0:gm": [1.0] * 40}  # gm present, id absent
        metadata: dict = {}

    with pytest.raises(KeyError, match="no PSF trace"):
        reshape_run(_R(), cfg)


# -- netlist rendering ----------------------------------------------

def test_mos_tb_renders_with_sweep_params_substituted():
    from bopac.gmid.sweep import render_corner_netlist

    cfg = GmidConfig.from_dict(_GOOD_CFG)
    text = render_corner_netlist(cfg, "tt")

    assert "section=tt" in text
    assert "nfet" in text
    assert "$CORNER" not in text and "$DEVICE" not in text
    assert "vgs_stop=0.8" in text
    assert "vds_step=0.2" in text
    assert "wch=1e-06" in text or "wch=1e-6" in text

    # The sweep analyses MUST stay `sw<N>` / `dc<N>`: virtuoso_bridge's
    # parse_sweep_psf_directory only matches per-step files via `sw\d+-\d+_`,
    # so renaming them (e.g. back to `swpvds`) makes it silently drop every
    # sweep point and reshape_run sees one tiled operating point.
    assert re.search(r"\bsw\d+\s+sweep\b", text)
    assert re.search(r"\bdc\d+\s+dc\b", text)

    # per-run params are still substitution points for spectre.render_netlist
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".scs", delete=False) as tf:
        tf.write(text)
        path = tf.name
    rendered = spectre.render_netlist(
        __import__("pathlib").Path(path), {"lch": 2e-8, "vsb": 0.0, "tempc": 27},
        env={"SPECTRE_MODEL_PATH": "/pdk", "BOPAC_MODEL_LIB": "m.lib.scs"},
    )
    assert "lch=2e-08" in rendered
    assert "/pdk/m.lib.scs" in rendered
    assert "\\\n" not in rendered  # parameters statement stays on one line
    # `temp` must not be declared as a user parameter (reserved Spectre global)
    assert "tempc=27" in rendered and "parameters" in rendered
    assert "temp=tempc" in rendered


# -- CLI dry-run ----------------------------------------------------

def test_cli_dry_run_prints_run_count(capsys, monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["bopac-gmid", "--config", "configs/gmid/nfet.example.yaml", "--dry-run"],
    )
    rc = gmid_main()
    out = capsys.readouterr().out
    assert rc == 0
    assert "4 Spectre run(s)" in out          # 4 L values, 1 corner/temp/vsb
    assert "Total: 4 Spectre run(s)" in out


def test_at_vgs_reproduces_by_gmid_and_follows_length() -> None:
    """`at_vgs` at `by_gmid`'s own VGS and L gives back the same operating
    point; the same VGS at a longer L (a mirror follower with its own
    length) carries less current per width."""
    lut = _analytic_lut()
    op = lut.by_gmid(15.0, L=0.1e-6, vds=0.4)
    back = lut.at_vgs(op["vgs"], L=0.1e-6, vds=0.4)
    for k in ("gmid", "id_w", "gm", "vth"):
        assert back[k] == pytest.approx(op[k], rel=1e-9), k
    longer = lut.at_vgs(op["vgs"], L=0.2e-6, vds=0.4)
    assert longer["id_w"] < op["id_w"]
    assert lut.at_vgs(5.0, L=0.1e-6, vds=0.4)["oob"] == 1.0   # VGS off the grid

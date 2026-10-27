"""bopac.draft: the one model behind `bopac-new` and the board's New tab --
import -> draft -> YAML -> SpecProblem, lossless re-loading of hand-written
configs, validation, and the rules that protect existing files."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest
import yaml

from bopac import draft as dr
from bopac.config import load_config
from bopac.draft import (
    Constraint,
    Draft,
    Finger,
    GmidGroup,
    MaestroImport,
    Measurement,
    Param,
    SaveError,
)
from bopac.problems.spec import SpecProblem

ROOT = Path(__file__).parent.parent

_NETLIST = """\
simulator lang=spectre
parameters wf_n_um=1 nf_n=4 l_n_um=0.1 vc=0.5 c_fF=100 wireopt=3
R0 (a b) resistor r=1k
saveOptions options save=allpub
"""


def _norm(cfg: dict) -> dict:
    """Constraint strings compared by meaning (`-160.0` == `-160`)."""
    cfg = dict(cfg)
    cfg["outcome_constraints"] = [
        (m[1], m[2], float(m[3])) for c in cfg.get("outcome_constraints", [])
        if (m := re.match(r"\s*(\w+)\s*(<=|>=)\s*(\S+)\s*$", c))]
    return cfg


def _fake_import(tmp_path: Path) -> MaestroImport:
    (tmp_path / "specs" / "demo").mkdir(parents=True)
    (tmp_path / "specs" / "demo" / "netlist.scs").write_text(_NETLIST)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "default.yaml").write_text(
        "survey: 2d\nbatch_size: 4\nthreads: 8\nbo: {acqf: logei, kernel: rbf}\n"
        "spectre_mode: ax\nspectre_workers: 8\nocean_workers: 2\n")
    return MaestroImport(
        name="demo", source="lib/cell", test="t1", tests=["t1"],
        variables={"wf_n_um": "1.0", "nf_n": "4", "l_n_um": "0.1", "vc": "0.5", "c_fF": "100",
                   "wireopt": "3", "ghost": "7", "label": "abc"},
        outputs=[{"name": "gain", "expr": 'value(vdb("/out") 1)'},
                 {"name": "cur", "expr": "average(itime('tran \"/V2/MINUS\"))"},
                 {"name": "bad", "expr": 'IDC("/I0/XMN1/D")'},
                 {"name": "v /out; tran (V)", "expr": "x"}, {"name": None, "expr": "1+1"}],
        netlist_rel="specs/demo/netlist.scs", netlist_text=_NETLIST,
        reference={"gain": 20.0}, specs={"gain": "> 60"})


# -- lossless round trip ----------------------------------------------------------

def test_roundtrip_of_a_hand_written_config_keeps_everything():
    path = ROOT / "tests" / "data" / "oscillator_problem.yaml"
    raw = yaml.safe_load(path.read_text())
    d = dr.load_draft(path)
    assert d.extends == "default" and d.created_by_tool is False
    assert _norm(dr.to_config(d, ROOT)) == _norm(raw)
    # and through the text serializer too
    assert _norm(yaml.safe_load(dr.to_yaml(d, ROOT))) == _norm(raw)
    spec = dr.to_config(d, ROOT)["spec"]
    for key in ("derived", "fingers", "drop", "fixed", "measurements", "parameters"):
        assert spec[key] == raw["spec"][key]


def test_roundtrip_keeps_unmodelled_keys_and_gmid():
    cfg = {
        "extends": "default", "problem": "spec", "trials": 20, "threads": 4,
        "bo": {"acqf": "lognei", "kernel": "rbf"}, "viz": {"contour": ["a", "b"]},
        "seed_points": [{"a": 1.0}], "objective": "gain",
        "outcome_constraints": ["p <= 0.05"],
        "spec": {
            "name": "x", "netlist": "n.scs", "save": "all",
            "parameters": [{"name": "gmid_a", "bounds": [5.0, 25.0]},
                           {"name": "ib", "bounds": [1.0, 50.0], "scale": "log"}],
            "gmid": {"vdd": 0.8, "vds_frac": 0.33, "w_bounds_um": [0.05, 5000.0],
                     "groups": [{"name": "a", "lut": "lut/n.h5", "gmid": "gmid_a", "l": 0.1,
                                 "current": "ib / 2", "width": "w_a"},
                                {"name": "b", "like": "a", "current": "ib", "width": "w_b",
                                 "unit": "mA"}]},
            "fingers": {"w_a": ["wf_a", "nf_a"]}, "drop": ["gmid_a"],
            "measurements": [{"name": "gain", "expr": "g()", "floor": 0.0},
                             {"name": "p", "expr": "p()", "floor": 1.0}],
        },
    }
    out = dr.to_config(dr.from_config(cfg))
    assert out == cfg
    assert yaml.safe_load(dr.to_yaml(dr.from_config(cfg))) == cfg


def test_objective_parsing_directions_and_raw():
    for obj, metric, direction, raw in [("-1 * fom", "fom", "min", ""), ("gain", "gain", "max", ""),
                                        ("a, -1 * b", "", "min", "a, -1 * b")]:
        d = dr.from_config({"problem": "spec", "objective": obj,
                            "spec": {"name": "x", "netlist": "n", "measurements": []}})
        assert (d.objective_metric, d.objective_dir, d.objective_raw) == (metric, direction, raw)
        assert dr.to_config(d)["objective"] == obj.replace("-1 * fom", "-1 * fom")


def test_from_config_rejects_other_problems():
    with pytest.raises(ValueError, match="spec"):
        dr.from_config({"problem": "miller", "trials": 3})


# -- import -> draft -> YAML -> SpecProblem (offline) --------------------------------

def test_initial_draft_classifies_variables_and_translates_measurements(tmp_path):
    d = dr.initial_draft(_fake_import(tmp_path), tmp_path)
    roles = {p.name: p.role for p in d.params}
    assert roles == {"wf_n_um": "search", "nf_n": "fixed", "l_n_um": "search", "vc": "search",
                     "c_fF": "search", "wireopt": "fixed"}
    # (`ghost` is not in the netlist and `label` is not numeric: both skipped)
    wf = next(p for p in d.params if p.name == "wf_n_um")
    assert (wf.scale, wf.lo, wf.hi, wf.guessed) == ("log", 0.333333, 3.0, True)
    by = {m.name: m for m in d.measurements}
    assert set(by) == {"gain", "cur", "bad"}  # unnamed / waveform-label outputs skipped
    assert by["gain"].expr == 'value(vdb("out") 1)' and by["gain"].enabled
    assert by["cur"].expr == "average((-1 * itime('tran \"V2:p\")))"
    assert by["bad"].problems and not by["bad"].enabled
    assert d.reference == {"gain": 20.0} and d.maestro_specs == {"gain": "> 60"}
    assert d.settings == dr.NEW_CAMPAIGN_SETTINGS
    assert dr.effective_settings(d, tmp_path)["survey"] == "2d"
    assert d.nominal["vc"] == 0.5


def test_full_offline_pipeline_to_a_working_spec_problem(tmp_path):
    imp = _fake_import(tmp_path)
    d = dr.initial_draft(imp, tmp_path)
    d.objective_metric, d.objective_dir = "gain", "max"
    d.constraints = [Constraint("cur", "<=", 0.01)]
    next(m for m in d.measurements if m.name == "gain").floor = -100.0
    assert [i for i in dr.validate(d, tmp_path, netlist_text=_NETLIST) if i.level == "error"] == []
    path = dr.save(d, tmp_path)
    assert path == tmp_path / "configs" / "demo.yaml" and path.read_text().startswith(dr.HEADER)
    cfg = load_config(path)
    assert cfg["survey"] == "2d" and cfg["objective"] == "gain"  # extends: default merged in
    assert "REVIEW bounds (guessed)" in path.read_text()
    assert "UNTRANSLATED bad" in path.read_text()
    assert dr.deep_validate(d, tmp_path) == []
    spec = cfg["spec"]
    spec["netlist"] = str(tmp_path / spec["netlist"])
    p = SpecProblem(spec=spec)
    try:
        assert [q.name for q in p.parameters] == ["wf_n_um", "l_n_um", "vc", "c_fF"]
        assert p._netlist_params({q.name: 1.0 for q in p.parameters})["nf_n"] == 4
    finally:
        p.teardown()


def test_deep_validate_reports_the_real_error(tmp_path):
    d = dr.initial_draft(_fake_import(tmp_path), tmp_path)
    d.objective_metric = "gain"
    d.constraints = []  # no floor and no constraint to derive one -> SpecProblem.setup refuses
    d.settings = {"bo.floored": "keep"}  # (with `drop` the tool supplies the objective's floor)
    (issue,) = dr.deep_validate(d, tmp_path)
    assert issue.level == "error" and "no failure floor" in issue.msg


# -- static validation ----------------------------------------------------------------

def _ok_draft() -> Draft:
    return Draft(
        name="ok", netlist="n.scs",
        params=[Param("a", "search", "log", 1.0, 10.0), Param("b", "fixed", value=2.0)],
        measurements=[Measurement("gain", "g()", -100.0)],
        objective_metric="gain", objective_dir="max")


def _errors(d: Draft, **kw) -> list[str]:
    return [str(i) for i in dr.validate(d, **kw) if i.level == "error"]


def test_validate_accepts_a_good_draft():
    assert _errors(_ok_draft()) == []


@pytest.mark.parametrize(("mutate", "expect"), [
    (lambda d: setattr(d, "name", "../evil"), "name"),
    (lambda d: setattr(d.params[0], "hi", 0.5), "below upper"),
    (lambda d: setattr(d.params[0], "lo", 0.0), "positive lower bound"),
    (lambda d: setattr(d.params[0], "role", "fixed"), "no searched parameter"),
    (lambda d: d.params.append(Param("a", "fixed", value=1.0)), "defined twice"),
    (lambda d: setattr(d.measurements[0], "expr", "f(1"), "unclosed"),
    (lambda d: setattr(d.measurements[0], "name", "t"), "reserved"),
    (lambda d: setattr(d, "objective_metric", "nope"), "not an enabled measurement"),
    (lambda d: setattr(d.measurements[0], "floor", None), "needs a failure floor"),
    (lambda d: d.constraints.append(Constraint("nope", ">=", 1.0)), "not an enabled measurement"),
    (lambda d: setattr(d.measurements[0], "enabled", False), "no enabled measurement"),
])
def test_validate_rejects(mutate, expect):
    d = _ok_draft()
    mutate(d)
    assert any(expect in e for e in _errors(d)), _errors(d)


def test_validate_floor_not_needed_when_a_constraint_derives_one():
    d = _ok_draft()
    d.measurements[0].floor = None
    d.constraints = [Constraint("gain", ">=", 20.0)]
    assert _errors(d) == []


def test_validate_checks_netlist_names_including_fingers_and_drop():
    d = _ok_draft()
    d.params = [Param("w", "search", "log", 1.0, 10.0), Param("l", "search", "log", 0.1, 1.0)]
    d.fingers = [Finger("w", "wf_n_um", "nf_n")]
    d.drop = []
    errs = _errors(d, netlist_text=_NETLIST)
    assert any("'l'" in e for e in errs) and not any("'w'" in e or "wf_n_um" in e for e in errs)
    d.drop = ["l"]
    d.params.append(Param("l_n_um", "fixed", value=0.1))
    assert _errors(d, netlist_text=_NETLIST) == []


def test_validate_gmid(tmp_path):
    d = _ok_draft()
    d.gmid_groups = [GmidGroup("g", "w_g", "ib", lut="lut/missing.h5", gmid="gmid_g", l="l_g")]
    errs = _errors(d, root=tmp_path)
    assert any("not found" in e for e in errs) and any("vdd" in e for e in errs)
    d.gmid_vdd = 0.8
    d.gmid_groups.append(GmidGroup("t", "w_t", "ib", like="zzz"))
    assert any("like zzz" in e for e in _errors(d, root=tmp_path))
    d.gmid_groups[0] = GmidGroup("g", "w_g", "ib")
    assert any("needs lut" in e for e in _errors(d, root=tmp_path))


# -- the rules that protect existing files -------------------------------------------

def test_save_refuses_hand_written_configs_and_requires_overwrite(tmp_path):
    (tmp_path / "configs").mkdir()
    hand = tmp_path / "configs" / "ok.yaml"
    hand.write_text("# my careful comments\nproblem: spec\n")
    with pytest.raises(SaveError, match="not created by this tool"):
        dr.save(_ok_draft(), tmp_path, overwrite=True)
    assert hand.read_text().startswith("# my careful")  # untouched
    hand.unlink()
    p = dr.save(_ok_draft(), tmp_path)
    with pytest.raises(SaveError, match="already exists"):
        dr.save(_ok_draft(), tmp_path)
    assert dr.save(_ok_draft(), tmp_path, overwrite=True) == p


@pytest.mark.parametrize("bad", ["../x", "a/b", "a b", "", "1abc", "x" * 60, "a.yaml"])
def test_config_path_rejects_unsafe_names(tmp_path, bad):
    with pytest.raises(SaveError):
        dr.config_path(tmp_path, bad)


def test_default_settings_and_only_overrides_are_written(tmp_path):
    _fake_import(tmp_path)
    assert dr.default_settings(tmp_path)["survey"] == "2d"
    d = _ok_draft()
    d.settings = {"trials": 30, "batch_size": 2, "bo.kernel": "matern52"}
    cfg = dr.to_config(d, tmp_path)
    assert cfg["trials"] == 30 and cfg["batch_size"] == 2 and cfg["bo"] == {"kernel": "matern52"}
    assert "survey" not in cfg and "threads" not in cfg  # equal to the defaults -> inherited


@pytest.mark.parametrize("obj", [
    {"name": "vc", "bounds": [0.166667, 1.5], "scale": "log"},
    {"a": [1, 2.5, "x y", "true", "k:v"]}, {"expr": "pn('pnoise)", "q": 'a "b" c'},
    [1e-9, 1e+20, -160.0, 0.1, 5e-324, 1.5e-12], "plain_word", "needs quote", {"b": True},
])
def test_flow_notation_parses_back_exactly(obj):
    assert yaml.safe_load(dr._flow(obj)) == obj


# -- auto drop / gm/ID conversion / device models -----------------------------------

_GM_NETLIST = """\
simulator lang=spectre
parameters wf_n_um=1 nf_n=4 l_n_um=0.1 ibias=10 vc=0.5
N3 (d g s b) nfet_rf_5t w=(wf_n_um*1e-6)*nf_n l=l_n_um*1e-6 \\
    m=2
N4 (d2 g s b) other_model w=(wf_t_um*1e-6) l=0.1u
R0 (a b) resistor r=1k
"""


def test_auto_drop_only_names_an_expression_references(tmp_path):
    d = _ok_draft()
    d.params = [Param("w_n_um", "search", "log", 1.0, 9.0),
                Param("ratio", "search", "log", 1.0, 2.0),
                Param("typo_name", "search", "log", 1.0, 2.0),
                Param("l_n_um", "search", "log", 0.1, 1.0)]
    d.params.append(Param("w_p_um", "derived", expr="w_n_um * ratio"))
    d.fingers = [Finger("w_n_um", "wf_n_um", "nf_n"), Finger("w_p_um", "wf_t_um", "nf_t")]
    # `ratio` feeds an expression and the netlist lacks it -> dropped for you;
    # `typo_name` feeds nothing and the netlist lacks it -> still an error, not silently dropped
    drop = dr.auto_drop(d, _GM_NETLIST)
    assert drop == {"ratio"}
    errs = _errors(d, netlist_text=_GM_NETLIST)
    assert any("typo_name" in e for e in errs) and not any("'ratio'" in e for e in errs)


def test_to_config_writes_the_auto_drop(tmp_path):
    (tmp_path / "specs").mkdir()
    (tmp_path / "specs" / "g.scs").write_text(_GM_NETLIST)
    d = _ok_draft()
    d.netlist = "specs/g.scs"
    d.params = [Param("ratio", "search", "log", 1.0, 2.0),
                Param("w_n_um", "search", "log", 1.0, 9.0),
                Param("w_p_um", "derived", expr="w_n_um * ratio")]
    d.fingers = [Finger("w_n_um", "wf_n_um", "nf_n")]
    assert dr.to_config(d, tmp_path)["spec"]["drop"] == ["ratio"]


def test_convert_to_gmid_builds_a_consistent_group(tmp_path):
    (tmp_path / "specs").mkdir()
    (tmp_path / "specs" / "g.scs").write_text(_GM_NETLIST)
    (tmp_path / "lut").mkdir()
    d = _ok_draft()
    d.netlist = "specs/g.scs"
    d.gmid_vdd = 0.8
    d.params = [Param("wf_n_um", "search", "log", 0.3, 3.0), Param("nf_n", "fixed", value=4.0),
                Param("l_n_um", "search", "log", 0.05, 0.5),
                Param("ibias", "fixed", value=10.0)]
    msg = dr.convert_to_gmid(d, "wf_n_um", "lut/nfet.h5")
    assert "gm/ID group 'n'" in msg and "l_n_um" in msg
    names = {p.name: p.role for p in d.params}
    assert "wf_n_um" not in names and "nf_n" not in names           # now finger outputs
    assert names["gmid_n"] == "search" and names["i_n"] == "search" and "l_n_um" in names
    # no Maestro value for wf here -> the target finger width is the middle of its bounds
    assert [(f.total, f.wf, f.nf) for f in d.fingers] == [("w_n_um", "wf_n_um", "nf_n")]
    assert d.fingers[0].um == pytest.approx(0.948683)
    (g,) = d.gmid_groups
    assert (g.name, g.width, g.gmid, g.l, g.current, g.lut) == (
        "n", "w_n_um", "gmid_n", "l_n_um", "i_n", "lut/nfet.h5")
    cfg = dr.to_config(d, tmp_path)["spec"]
    assert sorted(cfg["drop"]) == ["gmid_n", "i_n"]  # BO-only helpers withheld from the netlist
    assert not [e for e in _errors(d, root=tmp_path, netlist_text=_GM_NETLIST)
                if "netlist" in e]
    with pytest.raises(ValueError, match="not a parameter"):  # the device is already converted
        dr.convert_to_gmid(d, "wf_n_um", "x")


def test_convert_to_gmid_needs_a_matching_nf_and_adds_l_if_missing():
    d = _ok_draft()
    d.params = [Param("wf_x_um", "search", "log", 0.3, 3.0)]
    with pytest.raises(ValueError, match="no `nf_x`"):
        dr.convert_to_gmid(d, "wf_x_um", "lut/n.h5")
    d.params += [Param("nf_x", "fixed", value=2.0)]
    dr.convert_to_gmid(d, "wf_x_um", "lut/n.h5")
    assert "l_x" in {p.name for p in d.params}  # no length variable found -> a new searched one


def test_netlist_device_models_and_lut_listing(tmp_path):
    assert dr.netlist_device_models(_GM_NETLIST, "wf_n_um") == {"nfet_rf_5t"}
    assert dr.netlist_device_models(_GM_NETLIST, "wf_t_um") == {"other_model"}
    assert dr.netlist_device_models(_GM_NETLIST, "nope") == set()
    (tmp_path / "lut").mkdir()
    (tmp_path / "lut" / "a.h5").write_text("")
    (tmp_path / "lut" / "b.txt").write_text("")
    assert dr.list_luts(tmp_path) == ["lut/a.h5"]


def test_maestro_specs_become_constraints(tmp_path):
    imp = _fake_import(tmp_path)
    imp.specs = {"gain": "> 60", "cur": "<= 5m", "ghost": "> 1", "bad": "range 1 2"}
    d = dr.initial_draft(imp, tmp_path)
    assert d.constraints == [Constraint("gain", ">=", 60.0), Constraint("cur", "<=", 0.005)]


def test_parameter_comments_are_saved_and_reloaded(tmp_path):
    d = _ok_draft()
    d.params[0].note = "keep this under 5 um"
    d.params[1].note = 'quote " and: colon'
    cfg = dr.to_config(d)
    assert cfg["spec"]["notes"] == {"a": "keep this under 5 um", "b": 'quote " and: colon'}
    back = dr.from_config(yaml.safe_load(dr.to_yaml(d)))
    assert {p.name: p.note for p in back.params} == {"a": "keep this under 5 um",
                                                    "b": 'quote " and: colon'}
    assert dr.to_config(back) == cfg
    d.params[0].note = d.params[1].note = ""
    assert "notes" not in dr.to_config(d)["spec"]


def _spec_dir(root: Path, name: str, files=("maestro.ocn", "netlist.scs", "schematic.png")):
    d = root / "specs" / name
    d.mkdir(parents=True)
    for f in files:
        (d / f).write_text(f"{name}:{f}")
    return d


def test_an_unsaved_imports_leftover_is_replaceable_but_a_used_or_edited_one_never(tmp_path):
    from bopac.new import _MARKER, configs_using, is_leftover_import

    (tmp_path / "configs").mkdir()
    _spec_dir(tmp_path, "leftover")  # an import that was cancelled before saving
    assert is_leftover_import(tmp_path, "leftover")

    _spec_dir(tmp_path, "used")  # the same files, but a config uses them
    (tmp_path / "configs" / "mine.yaml").write_text("spec: {netlist: specs/used/netlist.scs}\n")
    assert configs_using(tmp_path, "used") == ["mine.yaml"]
    assert not is_leftover_import(tmp_path, "used")

    extra = _spec_dir(tmp_path, "extra")  # a hand-made file next to the import files
    (extra / "notes.txt").write_text("mine")
    assert not is_leftover_import(tmp_path, "extra")

    d = _spec_dir(tmp_path, "marked")  # marker records the netlist as imported
    import hashlib
    import json

    (d / _MARKER).write_text(json.dumps(
        {"netlist_sha1": hashlib.sha1((d / "netlist.scs").read_bytes()).hexdigest()}))
    assert is_leftover_import(tmp_path, "marked")
    (d / "netlist.scs").write_text("edited by hand")  # ... until the netlist is edited
    assert not is_leftover_import(tmp_path, "marked")

    (tmp_path / "specs" / "empty").mkdir()
    assert is_leftover_import(tmp_path, "empty")
    assert not is_leftover_import(tmp_path, "nonexistent")


def test_fetch_maestro_replaces_a_leftover_only_and_names_who_uses_a_protected_dir(tmp_path):
    from bopac.new import SpecDirExistsError, fetch_maestro

    (tmp_path / "configs").mkdir()
    used = _spec_dir(tmp_path, "used")
    (tmp_path / "configs" / "lc.yaml").write_text("netlist: specs/used/netlist.scs\n")
    with pytest.raises(SpecDirExistsError, match=r"used by lc\.yaml"):
        fetch_maestro("l", "c", name="used", port=1, root=tmp_path)
    assert (used / "netlist.scs").read_text() == "used:netlist.scs"  # untouched
    hand = _spec_dir(tmp_path, "hand")
    (hand / "my_notes.md").write_text("x")
    with pytest.raises(SpecDirExistsError, match="not written by an import"):
        fetch_maestro("l", "c", name="hand", port=1, root=tmp_path)

    left = _spec_dir(tmp_path, "left")  # a leftover: the import is allowed to proceed ...
    try:
        fetch_maestro("l", "c", name="left", port=1, root=tmp_path)
    except SpecDirExistsError:
        pytest.fail("a leftover of an unsaved import must not block a new import")
    except Exception:  # noqa: BLE001 - no Virtuoso on port 1: any connection failure is fine
        pass
    # ... but nothing is deleted until the new export has actually worked
    assert (left / "netlist.scs").read_text() == "left:netlist.scs"


# -- operating points -------------------------------------------------------------------

_OP_NETLIST = """\
simulator lang=spectre
model nch bsim4 type=n
subckt amp in out vdd vss
N1 (out in vss vss) nfet w=1u l=0.1u
N2 (out in vss vss) nch w=1u l=0.1u
P1 (out in vdd vdd) pfet w=1u l=0.1u
R1 (out vss) resistor r=1k
ends amp
I0 (a b vdd vss) amp
N9 (x y vss vss) nfet w=1u l=0.1u
V1 (vdd vss) vsource dc=1
pss (a b) pss fund=1G
dcOpInfo info what=oppoint where=rawfile
"""


def test_mos_instances_walks_the_hierarchy_and_ignores_the_rest():
    assert dr.mos_instances(_OP_NETLIST) == ["I0.N1", "I0.N2", "I0.P1", "N9"]
    # analyses / sources / passives are never devices; an undefined sub-circuit is not entered
    assert dr.mos_instances("I0 (a b) unknown_subckt\nR1 (a b) resistor r=1\n") == []


def test_local_includes_are_expanded_for_the_device_scan(tmp_path):
    (tmp_path / "ota.scs").write_text("subckt ota a b\nN0 (a b b b) nfet w=1u\nends ota\n")
    top = ('include "$SPECTRE_MODEL_PATH/pdk.scs"\n'
           'include "$BOPAC_NETLIST_DIR/ota.scs"\nI0 (a b) ota\n')
    assert dr.mos_instances(top) == []  # not visible until the include is inlined
    text = dr.expand_local_includes(top, tmp_path)
    assert dr.mos_instances(text) == ["I0.N0"]
    assert '$SPECTRE_MODEL_PATH/pdk.scs' in text  # PDK includes are left alone


def test_has_oppoint_and_the_injected_info_analysis():
    from bopac.spectre import OPPOINT_STATEMENT, has_oppoint, with_oppoint_info

    assert has_oppoint(_OP_NETLIST)
    assert has_oppoint("dc dc oppoint=rawfile\n")
    pss_only = ("R1 (a b) resistor r=1\npss  (  g1 g2  )  pss fund=1G\n"
                "pnoise (g1 g2) pnoise start=1\n")
    assert not has_oppoint(pss_only)
    out = with_oppoint_info(pss_only)
    # added before the first analysis, once; a netlist that already has one is untouched
    assert out.index(OPPOINT_STATEMENT) < out.index("pss  (") and out.count(OPPOINT_STATEMENT) == 1
    assert has_oppoint(out) and with_oppoint_info(out) == out
    assert with_oppoint_info(_OP_NETLIST) == _OP_NETLIST
    # instances whose master merely starts like an analysis name are not mistaken for one
    tricky = "I0 (a b) ac_filter\nR1 (a b) resistor r=1\ntran1 tran stop=1n\n"
    assert with_oppoint_info(tricky).index(OPPOINT_STATEMENT) > tricky.index("ac_filter")
    assert with_oppoint_info("R1 (a b) resistor r=1\n").endswith(OPPOINT_STATEMENT + "\n")


def test_op_measurements_use_the_names_the_diagnostics_tab_plots():
    rows = dr.op_measurements(["I0.N1"], ("region", "satmargin", "gmid"))
    by = {m.name: m.expr for m in rows}
    assert set(by) == {"region_I0_N1", "satmargin_I0_N1", "gmid_I0_N1"}
    assert by["gmid_I0_N1"] == 'abs(OP("I0.N1" "gm") / OP("I0.N1" "id"))'
    assert by["satmargin_I0_N1"] == 'abs(OP("I0.N1" "vds")) - abs(OP("I0.N1" "vdssat"))'
    assert all(not dr.check_expression(m.expr) for m in rows)


def test_add_operating_points_dedupes_and_warns():
    d = _ok_draft()
    n, warns = dr.add_operating_points(d, _OP_NETLIST)
    assert n == 4 * 3 and warns == []
    assert dr.add_operating_points(d, _OP_NETLIST) == (0, [])  # nothing new the second time
    n2, _ = dr.add_operating_points(d, _OP_NETLIST, ["gm", "id"])
    assert n2 == 4 * 2
    d2 = _ok_draft()  # no dcOpInfo in the netlist: fine, the run adds the analysis itself
    n3, warns3 = dr.add_operating_points(d2, _OP_NETLIST.replace("dcOpInfo info", "// removed"))
    assert n3 == 12 and warns3 == []
    assert dr.add_operating_points(_ok_draft(), "R1 (a b) resistor r=1\n")[1] == [
        "no MOS devices found in the netlist"]
    with pytest.raises(ValueError, match="unknown operating-point field"):
        dr.add_operating_points(_ok_draft(), _OP_NETLIST, ["nope"])


def test_import_adds_operating_points_by_default_when_there_are_mos_devices(tmp_path):
    imp = _fake_import(tmp_path)
    imp.netlist_text = _OP_NETLIST + "parameters wf_n_um=1\n"
    (tmp_path / "specs" / "demo" / "netlist.scs").write_text(imp.netlist_text)
    names = {m.name for m in dr.initial_draft(imp, tmp_path).measurements}
    assert {"region_I0_N1", "satmargin_N9", "gmid_I0_P1"} <= names
    # even when the netlist writes no operating-point info (a pss-only Maestro export):
    imp.netlist_text = _OP_NETLIST.replace("dcOpInfo info what=oppoint where=rawfile", "")
    assert any(m.name.startswith("region_") for m in dr.initial_draft(imp, tmp_path).measurements)
    # ... but not for a circuit without MOS devices
    imp.netlist_text = _NETLIST
    assert not any(m.name.startswith("region_")
                   for m in dr.initial_draft(imp, tmp_path).measurements)


def test_op_measurements_need_no_warning_about_the_netlist():
    d = _ok_draft()
    d.measurements.append(Measurement("gmid_N1", 'OP("N1" "gm")', None))
    assert not [i for i in dr.validate(d, netlist_text="R0 (a b) resistor r=1\n")
                if "operating-point" in i.msg]  # the run adds the dcOpInfo analysis itself



# -- finger split -------------------------------------------------------------------------

def _finger_draft() -> Draft:
    d = _ok_draft()
    d.params = [
        Param("wf_n_um", "search", "log", 0.34, 3.07, value=1.024, guessed=True),
        Param("nf_n", "fixed", value=20.0),
        Param("l_n_um", "search", "log", 0.05, 0.5, value=0.14),
    ]
    d.nominal = {"wf_n_um": 1.024, "nf_n": 20.0, "l_n_um": 0.14}
    return d


def test_combine_fingers_makes_one_total_width_and_reproduces_the_nominal_point():
    d = _finger_draft()
    msg = dr.combine_fingers(d, "wf_n_um")  # nf_n is found by name
    by = {p.name: p for p in d.params}
    assert "wf_n_um" not in by and "nf_n" not in by
    tot = by["w_n_um"]
    assert (tot.role, tot.scale, tot.guessed) == ("search", "log", True)
    assert tot.value == pytest.approx(20.48) and tot.lo == pytest.approx(20.48 / 3, rel=1e-5)
    assert d.fingers == [Finger("w_n_um", "wf_n_um", "nf_n", 1.024)]  # target = Maestro's finger
    assert d.nominal == {"l_n_um": 0.14, "w_n_um": pytest.approx(20.48)}
    assert "total width w_n_um" in msg
    # the spec this describes splits Maestro's nominal width back into Maestro's nominal fingers
    cfg = dr.to_config(d)["spec"]
    assert cfg["fingers"] == {"w_n_um": ["wf_n_um", "nf_n", 1.024]}
    from bopac.sizing import split_fingers

    out = split_fingers({"w_n_um": 20.48}, {"w_n_um": ("wf_n_um", "nf_n")}, finger_um=1.024)
    assert out == {"nf_n": 20, "wf_n_um": pytest.approx(1.024)}


def test_combine_fingers_options_and_errors():
    d = _finger_draft()
    dr.combine_fingers(d, "wf_n_um", "nf_n", finger_um=2.0)
    assert d.fingers[0].um == 2.0
    d2 = _finger_draft()
    d2.params[0].guessed = False  # hand-edited bounds are kept (times the finger count)
    dr.combine_fingers(d2, "wf_n_um")
    tot = next(p for p in d2.params if p.name == "w_n_um")
    assert (tot.lo, tot.hi) == (pytest.approx(0.34 * 20), pytest.approx(3.07 * 20))
    d3 = _finger_draft()
    with pytest.raises(ValueError, match="not a parameter"):
        dr.combine_fingers(d3, "nope")
    with pytest.raises(ValueError, match="choose it explicitly"):
        dr.combine_fingers(_ok_draft_with("wf_x_um"), "wf_x_um")
    with pytest.raises(ValueError, match="different"):
        dr.combine_fingers(d3, "wf_n_um", "wf_n_um")
    dr.combine_fingers(d3, "wf_n_um")
    with pytest.raises(ValueError, match="not a parameter"):  # already split: gone from params
        dr.combine_fingers(d3, "wf_n_um")


def _ok_draft_with(name: str) -> Draft:
    d = _ok_draft()
    d.params = [Param(name, "search", "log", 0.3, 3.0)]
    return d


def test_combine_fingers_without_nominal_values_falls_back_to_a_flagged_guess():
    d = _ok_draft()
    d.params = [Param("wf_a", "search"), Param("nf_a", "fixed")]  # no bounds, no values
    dr.combine_fingers(d, "wf_a")
    tot = next(p for p in d.params if p.name == "w_a")
    assert (tot.lo, tot.hi, tot.guessed) == (1.0, 100.0, True) and d.fingers[0].um is None


def test_suggest_finger_count_by_name():
    ps = [Param("wf_n_um"), Param("nf_n"), Param("nf_p_um"), Param("wf_p_um")]
    assert dr.suggest_finger_count(ps, "wf_n_um") == "nf_n"
    assert dr.suggest_finger_count(ps, "wf_p_um") == "nf_p_um"
    assert dr.suggest_finger_count(ps, "wf_x_um") is None


def test_finger_target_roundtrips_and_the_gmid_conversion_keeps_it(tmp_path):
    cfg = {"extends": "default", "problem": "spec", "trials": 3, "objective": "gain",
           "spec": {"name": "x", "netlist": "n", "finger_um": 0.5,
                    "parameters": [{"name": "w_a", "bounds": [1.0, 9.0], "scale": "log"}],
                    "fingers": {"w_a": ["wf_a", "nf_a", 0.25], "w_b": ["wf_b", "nf_b"]},
                    "measurements": [{"name": "gain", "expr": "g()"}]}}
    d = dr.from_config(cfg)
    assert [(f.total, f.um) for f in d.fingers] == [("w_a", 0.25), ("w_b", None)]
    assert dr.to_config(d)["spec"]["fingers"] == cfg["spec"]["fingers"]
    assert dr.to_config(d)["spec"]["finger_um"] == 0.5  # unmodelled key kept
    g = _finger_draft()
    dr.convert_to_gmid(g, "wf_n_um", "lut/n.h5")  # gm/ID conversion goes through the same split
    assert g.fingers == [Finger("w_n_um", "wf_n_um", "nf_n", 1.024)]
    # the total is derived from gm/ID, not searched
    assert "w_n_um" not in {p.name for p in g.params}


# -- operators on constraints / the objective ----------------------------------------------

def _op_draft() -> Draft:
    d = _ok_draft()
    d.measurements = [Measurement("f_osc_hz", "freq()", 1.0), Measurement("power", "p()", 1.0),
                      Measurement("fom", "f()", 0.0)]
    d.objective_metric, d.objective_dir = "fom", "min"
    d.constraints = [
        Constraint("f_osc_hz", ">=", 11e9, "log"), Constraint("f_osc_hz", "<=", 13e9, "log"),
        Constraint("power", "<=", 0.05)]
    return d


def test_constraint_operator_makes_a_derived_measurement_and_converts_the_bound():
    cfg = dr.to_config(_op_draft())
    spec = cfg["spec"]
    assert cfg["outcome_constraints"] == [
        f"log_f_osc_hz >= {math.log(11e9):.10g}", f"log_f_osc_hz <= {math.log(13e9):.10g}",
        "power <= 0.05"]
    derived = [m for m in spec["measurements"] if m["name"] == "log_f_osc_hz"]
    assert derived == [{"name": "log_f_osc_hz", "expr": "log(f_osc_hz)", "floor": 0.0}]  # log(1.0)
    assert spec["transforms"] == {"log_f_osc_hz": {"fn": "log", "of": "f_osc_hz"}}
    # one derived measurement serves both bounds; the plain constraint is untouched
    assert sum(m["name"] == "log_f_osc_hz" for m in spec["measurements"]) == 1


def test_operators_load_back_as_operators_and_the_roundtrip_is_stable():
    d = _op_draft()
    d.objective_fn = "db20"
    d.measurements[2].floor = 1.0
    cfg = dr.to_config(d)
    assert cfg["objective"] == "-1 * db20_fom"
    back = dr.from_config(yaml.safe_load(dr.to_yaml(d)))
    assert [(c.metric, c.op, c.fn) for c in back.constraints] == [
        ("f_osc_hz", ">=", "log"), ("f_osc_hz", "<=", "log"), ("power", "<=", "")]
    # the bound is back in the metric's own units
    assert back.constraints[0].bound == pytest.approx(11e9, rel=1e-9)
    assert (back.objective_metric, back.objective_fn, back.objective_dir) == ("fom", "db20", "min")
    # the derived measurements are folded back into the operators
    assert {m.name for m in back.measurements} == {"f_osc_hz", "power", "fom"}
    assert dr.to_config(back) == cfg  # serialising again changes nothing


def test_an_edited_derived_expression_is_kept_as_a_plain_measurement():
    cfg = dr.to_config(_op_draft())
    for m in cfg["spec"]["measurements"]:
        if m["name"] == "log_f_osc_hz":
            m["expr"] = "log(f_osc_hz) + 1"  # the user changed it by hand
    back = dr.from_config(cfg)
    assert any(m.name == "log_f_osc_hz" for m in back.measurements)
    assert back.constraints[0].metric == "log_f_osc_hz" and back.constraints[0].fn == ""


@pytest.mark.parametrize(("fn", "bound", "want"), [
    ("log", math.e, 1.0), ("log10", 1000.0, 3.0), ("db20", 10.0, 20.0), ("sqrt", 9.0, 3.0),
    ("abs", -2.0, 2.0)])
def test_transform_values(fn, bound, want):
    assert dr.transform_value(fn, bound) == pytest.approx(want)
    if fn != "abs":
        inv = dr.TRANSFORMS[fn][2]
        assert inv(want) == pytest.approx(bound)


def test_transform_domain_errors_are_reported_not_raised():
    assert dr.transform_value("log", 0.0) is None and dr.transform_value("log", -3.0) is None
    assert dr.transform_value("sqrt", -1.0) is None
    assert dr.transform_value("log", float("nan")) is None
    d = _op_draft()
    d.constraints[0].bound = -5.0
    errs = _errors(d)
    assert any("outside the domain of log()" in e for e in errs)
    dr.to_config(d)  # serialising an invalid draft must not raise (the preview shows the error)
    d2 = _op_draft()
    d2.constraints[0].fn = "tan"
    assert any("unknown operator" in e for e in _errors(d2))
    d3 = _op_draft()
    d3.objective_fn, d3.measurements[2].floor = "log", -1.0
    assert any("failure floor" in e and "domain" in e for e in _errors(d3))


def test_derived_name_clash_is_an_error():
    d = _op_draft()
    d.measurements.append(Measurement("log_f_osc_hz", "something_else()", 0.0))
    assert any("already exists" in e for e in _errors(d))


def test_objective_operator_needs_the_base_floor_like_a_plain_objective():
    d = _op_draft()
    d.objective_fn = "log"
    d.measurements[2].floor = None  # fom has no constraint to derive one from
    assert any("needs a failure floor" in e for e in _errors(d))
    d.measurements[2].floor = 2.0
    assert _errors(d) == []
    spec = dr.to_config(d)["spec"]
    assert {"name": "log_fom", "expr": "log(fom)", "floor": pytest.approx(math.log(2.0))} in \
        spec["measurements"]


def test_spec_problem_accepts_a_config_with_operators(tmp_path):
    from bopac.problems.spec import SpecProblem

    d = _op_draft()
    d.netlist = "n.scs"
    (tmp_path / "n.scs").write_text("simulator lang=spectre\nparameters a=1 b=2\n")
    d.params = [Param("a", "search", "log", 1.0, 10.0), Param("b", "fixed", value=2.0)]
    cfg = dr.to_config(d, tmp_path)
    spec = {**cfg["spec"], "netlist": str(tmp_path / "n.scs")}
    p = SpecProblem(spec=spec)
    try:
        p.objective, p.outcome_constraints = cfg["objective"], cfg["outcome_constraints"]
        floors = p._derive_floors()  # the derived measurement's floor comes from its constraint
        assert floors["log_f_osc_hz"] < math.log(11e9) and floors["power"] > 0.05
    finally:
        p.teardown()


def _reloaded_import(tmp_path: Path, **over) -> MaestroImport:
    """What a second export gives after the Maestro setup changed: one more variable
    (`c_new_fF`), one more output (`extra_out`), a netlist with a MOS device and operating-point
    info, new reference values."""
    imp = MaestroImport(
        name="demo", source="lib/cell", test="t1", tests=["t1"],
        variables={"wf_n_um": "1.0", "nf_n": "4", "l_n_um": "0.1", "vc": "0.5", "c_fF": "100",
                   "wireopt": "3", "c_new_fF": "50"},
        outputs=[{"name": "gain", "expr": 'value(vdb("/out") 1)'},
                 {"name": "extra_out", "expr": "average(v(\"/net1\"))"},
                 {"name": "v /out; tran (V)", "expr": "x"}],
        netlist_rel="specs/demo/netlist.scs",
        netlist_text=_NETLIST.replace("wireopt=3", "wireopt=3 c_new_fF=50")
        + "N1 (d g s b) nfet w=1u\ndcOpInfo info what=oppoint where=rawfile\n",
        reference={"gain": 21.0}, specs={})
    for k, v in over.items():
        setattr(imp, k, v)
    return imp


def test_merge_reload_adds_what_is_new_and_keeps_every_edit(tmp_path):
    imp0 = _fake_import(tmp_path)
    d = dr.initial_draft(imp0, tmp_path)
    next(p for p in d.params if p.name == "wf_n_um").hi = 7.77          # a hand-edited bound
    next(p for p in d.params if p.name == "wf_n_um").note = "my note"
    next(m for m in d.measurements if m.name == "gain").floor = -50.0
    d.objective_metric, d.constraints = "gain", [Constraint("gain", ">=", 10.0, "log")]
    old = imp0.netlist_text
    what = dr.merge_reload(d, _reloaded_import(tmp_path), old, tmp_path)
    assert what["netlist_changed"] is True and what["new_vars"] == ["c_new_fF"]
    assert what["new_meas"] == ["extra_out"] and what["new_op"] == 3  # region/satmargin/gmid of N1
    by = {p.name: p for p in d.params}
    assert by["c_new_fF"].guessed and by["c_new_fF"].role == "search"
    # nothing the user set was touched
    assert by["wf_n_um"].hi == 7.77 and by["wf_n_um"].note == "my note"
    assert next(m for m in d.measurements if m.name == "gain").floor == -50.0
    assert d.objective_metric == "gain" and d.constraints[0].fn == "log"
    assert d.reference == {"gain": 21.0}  # Maestro's own values refresh
    # a second reload with nothing new changes nothing
    again = dr.merge_reload(d, _reloaded_import(tmp_path), _reloaded_import(tmp_path).netlist_text,
                            tmp_path)
    assert again == {"netlist_changed": False, "new_vars": [], "new_meas": [], "new_op": 0,
                     "gone_vars": [], "fixed_meas": []}


def test_merge_reload_reports_variables_that_left_the_netlist(tmp_path):
    imp0 = _fake_import(tmp_path)
    d = dr.initial_draft(imp0, tmp_path)
    new = _reloaded_import(tmp_path, variables={"wf_n_um": "1.0", "nf_n": "4"},
                           netlist_text="simulator lang=spectre\nparameters wf_n_um=1 nf_n=4\n")
    what = dr.merge_reload(d, new, imp0.netlist_text, tmp_path)
    assert {"l_n_um", "vc", "c_fF", "wireopt"} <= set(what["gone_vars"])
    assert "wf_n_um" not in what["gone_vars"]


def test_merge_reload_leaves_split_and_derived_names_alone(tmp_path):
    imp0 = _fake_import(tmp_path)
    d = dr.initial_draft(imp0, tmp_path)
    dr.combine_fingers(d, "wf_n_um")  # wf_n_um / nf_n are now finger outputs, not parameters
    what = dr.merge_reload(d, _reloaded_import(tmp_path), imp0.netlist_text, tmp_path)
    names = [p.name for p in d.params]
    assert "wf_n_um" not in names and "nf_n" not in names  # not re-added as new variables
    assert what["new_vars"] == ["c_new_fF"] and what["gone_vars"] == []


def test_the_maestro_source_is_recorded_in_the_config_and_survives_a_reload_of_the_file(tmp_path):
    d = dr.initial_draft(_fake_import(tmp_path), tmp_path)
    cfg = dr.to_config(d)
    assert cfg["spec"]["maestro"] == {"source": "lib/cell", "test": "t1"}
    back = dr.from_config(yaml.safe_load(dr.to_yaml(d)))
    assert (back.source, back.test) == ("lib/cell", "t1")
    assert dr.to_config(back) == cfg


# -- converting a *combined* width to gm/ID (the preferred route: combine, then convert) -----

def test_convert_a_combined_total_width_to_gmid_keeps_the_finger_split():
    d = _finger_draft()
    dr.combine_fingers(d, "wf_n_um")           # wf_n_um x nf_n -> searched total w_n_um
    assert dr.convert_targets(d) == ["w_n_um"]  # the total is what can be converted now
    msg = dr.convert_to_gmid(d, "w_n_um", "lut/n.h5")
    assert "finger split kept" in msg and "gm/ID group 'n'" in msg
    by = {p.name: p for p in d.params}
    assert "w_n_um" not in by                     # derived from gm/ID now, no longer searched
    assert by["gmid_n"].role == "search" and by["i_n"].role == "search" and "l_n_um" in by
    assert d.fingers == [Finger("w_n_um", "wf_n_um", "nf_n", 1.024)]   # the split survives
    (g,) = d.gmid_groups
    assert (g.name, g.width, g.gmid, g.l, g.current) == ("n", "w_n_um", "gmid_n", "l_n_um", "i_n")
    assert "w_n_um" not in d.nominal
    spec = dr.to_config(d)["spec"]
    assert spec["fingers"] == {"w_n_um": ["wf_n_um", "nf_n", 1.024]}
    assert [p["name"] for p in spec["parameters"]] == ["l_n_um", "gmid_n", "i_n"]
    assert dr.convert_targets(d) == []            # nothing left to convert
    with pytest.raises(ValueError, match=r"not a parameter|not a searched|already"):
        dr.convert_to_gmid(d, "w_n_um", "lut/n.h5")


def test_convert_targets_lists_totals_and_unsplit_finger_widths():
    d = _finger_draft()
    d.params.append(Param("wf_p_um", "search", "log", 0.3, 3.0, value=0.6))
    d.params.append(Param("nf_p", "fixed", value=10.0))
    assert dr.convert_targets(d) == ["wf_n_um", "wf_p_um"]   # nothing split yet
    dr.combine_fingers(d, "wf_n_um")
    assert dr.convert_targets(d) == ["w_n_um", "wf_p_um"]    # a total, and the still-plain device
    dr.convert_to_gmid(d, "wf_p_um", "lut/p.h5")              # the other route still works
    assert dr.convert_targets(d) == ["w_n_um"]


def test_converting_a_total_that_is_fixed_or_unknown_is_an_error():
    d = _finger_draft()
    dr.combine_fingers(d, "wf_n_um")
    next(p for p in d.params if p.name == "w_n_um").role = "fixed"
    with pytest.raises(ValueError, match="not a searched total width"):
        dr.convert_to_gmid(d, "w_n_um", "lut/n.h5")
    with pytest.raises(ValueError, match="not a parameter"):
        dr.convert_to_gmid(d, "nothing", "lut/n.h5")


def test_a_combined_then_gmid_converted_config_runs_and_splits_the_derived_width(tmp_path):
    """combine -> convert -> serialise -> SpecProblem: the width comes from the LUT inversion and
    is then split into fingers of the target width -- the whole point of the preferred route."""
    from bopac.problems.spec import SpecProblem
    from test_gmid import _analytic_lut

    lut = _analytic_lut()
    lut_path = lut.save(tmp_path / "n.h5")
    (tmp_path / "n.scs").write_text(
        "simulator lang=spectre\nparameters wf_n_um=1 nf_n=1 l_n_um=0.1\nR0 (a b) resistor r=1k\n")
    d = _finger_draft()
    d.netlist, d.gmid_vdd = "n.scs", 0.8
    d.params[2].lo, d.params[2].hi = 0.05, 0.2     # the length bounds must lie inside the LUT
    dr.combine_fingers(d, "wf_n_um")
    dr.convert_to_gmid(d, "w_n_um", str(lut_path))
    cfg = dr.to_config(d, tmp_path)
    spec = {**cfg["spec"], "netlist": str(tmp_path / "n.scs")}
    spec["gmid"]["vds_frac"] = 0.5
    p = SpecProblem(spec=spec)
    try:
        assert [q.name for q in p.parameters] == ["l_n_um", "gmid_n", "i_n"]
        pt = {"l_n_um": 0.1, "gmid_n": 15.0, "i_n": 20.0}
        out = p._netlist_params(pt)
        w_um = (20.0e-6 / lut.by_gmid(15.0, L=0.1e-6, vds=0.4)["id_w"]) * 1e6
        n = max(1, round(w_um / 1.024))                       # the split's target finger width
        assert out["nf_n"] == n and out["wf_n_um"] == pytest.approx(w_um / n)
        assert out["l_n_um"] == 0.1 and "gmid_n" not in out and "i_n" not in out
    finally:
        p.teardown()


# -- run settings: schema, coercion, round trip, validation ------------------------------------

def _setting(key: str) -> dr.Setting:
    return dr.SETTING_BY_KEY[key]


@pytest.mark.parametrize(("key", "raw", "want"), [
    ("trials", "30", 30), ("trials", 30.0, 30), ("bo.num_restarts", " 8 ", 8),
    ("bo.obs_noise", "0.005", 0.005), ("bo.acqf", "lognei", "lognei"),
    ("cache", "false", False), ("cache", True, True), ("spectre_debug", "true", True),
    ("viz.contour", "a, b ,c", ["a", "b", "c"]), ("viz.params", "w_n_um", ["w_n_um"]),
    ("survey", "2d", "2d"), ("survey", "40", 40), ("survey_target_feasible", "auto", "auto"),
    ("survey_target_feasible", "12", 12), ("bo.dropout.d", "all", "all"), ("bo.dropout.d", "7", 7),
    ("spectre_model_path", " /pdk/models ", "/pdk/models"),
    ("trials", "", None), ("bo.acqf", None, None), ("viz.contour", "  ", None),
])
def test_coerce_setting_accepts(key, raw, want):
    assert dr.coerce_setting(_setting(key), raw) == (want, None)


@pytest.mark.parametrize(("key", "raw", "msg"), [
    ("trials", "0", "whole number"), ("trials", "2.5", "whole number"), ("trials", "abc", "trials"),
    ("bo.obs_noise", "-1", "number >= 0"), ("bo.acqf", "ucb", "not one of"),
    ("cache", "maybe", "true or false"), ("viz.contour", "a, 3x", "not names"),
    ("survey", "two", "survey"), ("survey_target_feasible", "lots", "count or"),
    ("bo.dropout.d", "0", "number or `all`"), ("bo.dropout.d", "half", "number or `all`"),
])
def test_coerce_setting_rejects(key, raw, msg):
    value, err = dr.coerce_setting(_setting(key), raw)
    assert value is None and err and msg in err


def test_every_setting_matches_the_real_config_classes():
    """The schema must not drift from what the optimizer accepts: same choices, and every
    key is a field the real class knows (a typo here would be written to the config)."""
    import dataclasses

    from virtuoso_bridge.spectre.runner import SPECTRE_MODE_ARGS

    from bopac import spectre
    from bopac.optim import dropout as dp
    from bopac.optim import strategy as st
    from bopac.optim.viz import VizConfig

    bo = {f.name for f in dataclasses.fields(st.BoConfig)}
    drop = {f.name for f in dataclasses.fields(dp.DropoutConfig)}
    viz = {f.name for f in dataclasses.fields(VizConfig)}
    for x in dr.SETTINGS:
        if x.key.startswith("bo.dropout."):
            assert x.key.split(".")[2] in drop, x.key
        elif x.key.startswith("bo."):
            assert x.key.split(".")[1] in bo, x.key
        elif x.key.startswith("viz."):
            assert x.key.split(".")[1] in viz, x.key
    ch = lambda k: set(dr.SETTING_BY_KEY[k].choices)  # noqa: E731
    assert ch("bo.dropout.fill") == set(dp.FILLS) and ch("bo.dropout.spec") == set(dp.SPECS)
    assert ch("bo.dropout.select") == set(dp.SELECTS)
    assert ch("bo.dropout.validity") == set(dp.VALIDITIES)
    assert ch("bo.kernel") == set(st._KERNELS) and ch("bo.strategy") == set(st._STRATEGIES)
    assert ch("bo.model") == set(st._MODEL_GENERATORS)
    assert ch("bo.acqf") == {"default", *st._ACQF_CLASSES}
    assert ch("bo.floored") == {"keep", "drop"}
    assert ch("spectre_mode") == set(SPECTRE_MODE_ARGS)
    assert ch("spectre_psf_format") == set(spectre.PSF_FORMATS)
    assert len({x.key for x in dr.SETTINGS}) == len(dr.SETTINGS)
    assert {x.group for x in dr.SETTINGS} == set(dr.SETTING_GROUPS)
    # every choice field offers its documented default
    for x in dr.SETTINGS:
        if x.kind == "choice" and x.default is not None:
            assert x.default in x.choices, x.key


def test_settings_roundtrip_incl_dropout_viz_and_booleans():
    cfg = {
        "extends": "default", "problem": "spec", "trials": 40, "survey": "3d",
        "survey_target_feasible": "auto", "survey_max": 90, "prescreen": "partial",
        "cache": False, "geometry_grid_um": 0.005, "threads": 4, "spectre_mode": "mx",
        "spectre_psf_format": "psfbin", "spectre_fast_psf_parser": True, "spectre_debug": False,
        "ocean_workers": 3, "ocean_eval_timeout": 90.0,
        "bo": {"strategy": "dropout", "acqf": "logei", "model": "botorch", "kernel": "matern52",
               "obs_noise": 0.01, "floored": "drop",
               "dropout": {"d": "all", "fill": "best", "select": "mi_local", "validity": "gp",
                           "mi_floor": 0.5}},
        "viz": {"record_every": 5, "contour": ["a", "b"], "params": ["a"], "n_grid": 30},
        "objective": "gain",
        "spec": {"name": "x", "netlist": "n", "parameters": [{"name": "a", "bounds": [1.0, 2.0]}],
                 "measurements": [{"name": "gain", "expr": "g()", "floor": 0.0}]},
    }
    d = dr.from_config(cfg)
    assert d.settings["bo.dropout.validity"] == "gp" and d.settings["cache"] is False
    assert d.settings["viz.contour"] == ["a", "b"] and d.extra == {}
    out = dr.to_config(d)
    assert out == cfg
    assert yaml.safe_load(dr.to_yaml(d)) == cfg


def test_explicit_contour_pairs_stay_in_the_config_untouched():
    cfg = {"extends": "default", "problem": "spec", "trials": 3, "objective": "g",
           "viz": {"record_every": 2, "contour": [["a", "b"], ["a", "c"]]},
           "spec": {"name": "x", "netlist": "n",
                    "parameters": [{"name": "a", "bounds": [1.0, 2.0]}],
                    "measurements": [{"name": "g", "expr": "g()", "floor": 0.0}]}}
    d = dr.from_config(cfg)
    assert d.settings["viz.record_every"] == 2 and "viz.contour" not in d.settings
    assert d.extra == {"viz": {"contour": [["a", "b"], ["a", "c"]]}}
    assert dr.to_config(d)["viz"] == {"record_every": 2, "contour": [["a", "b"], ["a", "c"]]}


def test_dropout_settings_are_only_written_for_the_dropout_strategy():
    d = _ok_draft()
    d.settings = {"bo.dropout.fill": "random", "bo.dropout.validity": "gp"}
    assert "dropout" not in dr.to_config(d).get("bo", {})            # mbm: BoConfig would reject it
    d.settings["bo.strategy"] = "dropout"
    assert dr.to_config(d)["bo"] == {"strategy": "dropout",
                                     "dropout": {"fill": "random", "validity": "gp"}}


def _issue_texts(d, root=None):
    return [(i.level, i.msg) for i in dr.validate(d, root) if i.where == "settings"]


def test_settings_are_validated_with_the_real_config_classes(tmp_path):
    d = _ok_draft()
    assert _issue_texts(d) == []
    d.settings = {"bo.kernel": "rbf", "bo.model": "saas"}     # BoConfig: saas has a fixed kernel
    assert any(lvl == "error" and "saas" in m for lvl, m in _issue_texts(d))
    d.settings = {"prescreen": "partial"}
    assert any("dropout" in m and lvl == "error" for lvl, m in _issue_texts(d))
    d.settings = {"prescreen": "partial", "bo.strategy": "dropout"}
    assert [x for x in _issue_texts(d) if x[0] == "error"] == []
    d.settings = {"bo.dropout.fill": "random"}                # set, but the strategy is mbm
    assert ("warning", "dropout settings are ignored unless the strategy is `dropout`") in \
        _issue_texts(d)
    d.settings = {"bo.acqf": "ehvi"}                          # multi-objective acqf, single metric
    assert any("multi-objective" in m for _lvl, m in _issue_texts(d))
    d.settings = {"viz.contour": ["a", "nope"]}
    assert any(lvl == "warning" and "nope" in m for lvl, m in _issue_texts(d))
    d.settings, d.setting_errors = {}, ["trials: needs a whole number >= 1"]
    assert ("error", "trials: needs a whole number >= 1") in _issue_texts(d)


def test_default_yaml_values_are_the_inherited_baseline_for_validation(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "default.yaml").write_text("bo: {model: saas, kernel: matern52}\n")
    d = _ok_draft()
    assert [x for x in _issue_texts(d, tmp_path) if x[0] == "error"] == []
    d.settings = {"bo.kernel": "rbf"}  # rbf now conflicts with the inherited saas model
    assert any("saas" in m for _lvl, m in _issue_texts(d, tmp_path))
    d.extends = None                    # standalone: the inherited saas is gone
    assert [x for x in _issue_texts(d, tmp_path) if x[0] == "error"] == []


def test_sync_gmid_params_adds_missing_names_only():
    d = dr.Draft(name="t")
    d.params = [dr.Param("gmid_n", "search", "linear", 5.0, 25.0)]
    d.gmid_groups = [dr.GmidGroup(name="n", width="w_n_um", current="2*i_tail + 3e-1",
                                  gmid="gmid_n", l="l_new")]
    added = dr.sync_gmid_params(d)
    assert added == ["l_new", "i_tail"] or sorted(added) == ["i_tail", "l_new"]
    by = {p.name: p for p in d.params}
    assert by["l_new"].scale == "log" and by["i_tail"].guessed and by["i_tail"].lo == 1.0
    assert dr.sync_gmid_params(d) == []   # idempotent; numbers and known names ignored


def test_layout_warnings_use_the_probed_cdf_limits(tmp_path, monkeypatch):
    # synthetic technology data: the repository carries no vendor numbers
    (tmp_path / "node").mkdir()
    (tmp_path / "node" / "cdf_limits.json").write_text(json.dumps({"devices": {
        "testfet": {"l": [2e-8, 1e-5], "wf": [8e-8, 1e-5], "nf_min": 1.0}}}))
    monkeypatch.setenv("BOPAC_TECH_DIR", str(tmp_path))
    nl = "N0 (d g s b) testfet w=(wf_n_um*1e-6) l=(l_n_um*1e-6) nf=nf_n\n"
    d = dr.Draft(name="t")
    d.params = [dr.Param("wf_n_um", "search", "log", 0.05, 2.0),
                dr.Param("l_n_um", "search", "log", 0.02, 1.0)]
    d.fingers = [dr.Finger("w_n_um", "wf_n_um", "nf_n")]
    msgs = dict(dr.layout_warnings(d, nl))
    assert "0.08" in msgs["parameter wf_n_um"]
    assert "parameter l_n_um" not in msgs  # 20 nm is allowed
    d.params[1].lo = 0.01
    assert "length" in dict(dr.layout_warnings(d, nl))["parameter l_n_um"]
    assert dr.layout_warnings(d, "N0 (d g s b) unknownfet w=(wf_n_um*1e-6)\n") == []
    monkeypatch.setenv("BOPAC_TECH_DIR", str(tmp_path / "missing"))   # no tech data: no warnings
    assert dr.layout_warnings(d, nl) == []


def test_length_lower_bound_defaults_to_the_device_minimum(tmp_path, monkeypatch):
    import dataclasses

    tech = tmp_path / "tech" / "node"
    tech.mkdir(parents=True)
    (tech / "cdf_limits.json").write_text(json.dumps({"devices": {
        "testfet": {"l": [2e-8, 1e-5], "wf": [8e-8, 1e-5], "nf_min": 1.0}}}))
    monkeypatch.setenv("BOPAC_TECH_DIR", str(tmp_path / "tech"))
    imp = _fake_import(tmp_path)
    text = _NETLIST + "N0 (d g s b) testfet w=(wf_n_um*1e-6) l=(l_n_um*1e-6) nf=nf_n\n"
    d = dr.initial_draft(dataclasses.replace(imp, netlist_text=text), tmp_path)
    ln = next(p for p in d.params if p.name == "l_n_um")
    assert ln.lo == 0.02 and ln.hi == pytest.approx(0.3) and "PDK minimum" in ln.note
    wf = next(p for p in d.params if p.name == "wf_n_um")
    assert wf.lo == 0.333333                       # only lengths are defaulted
    # a hand-edited bound is never overwritten, and an unknown device leaves the guess alone
    ln.guessed, ln.lo = False, 0.05
    assert dr.apply_min_lengths(d, text, root=tmp_path) == [] and ln.lo == 0.05
    other = dataclasses.replace(imp, netlist_text=text.replace("testfet", "otherfet"))
    d2 = dr.initial_draft(other, tmp_path)
    assert next(p for p in d2.params if p.name == "l_n_um").lo == pytest.approx(0.1 / 3, rel=1e-4)


def test_new_campaigns_start_with_the_validity_model_and_validate_cleanly(tmp_path):
    d = dr.initial_draft(_fake_import(tmp_path), tmp_path)
    d.name = "demo"
    cfg = dr.to_config(d, tmp_path)
    assert cfg["bo"]["strategy"] == "dropout" and cfg["bo"]["floored"] == "drop"
    assert cfg["bo"]["dropout"] == {"d": "all", "validity": "gp", "when_infeasible": "pof"}
    settings = lambda: [i for i in dr.validate(d, tmp_path) if i.where == "settings"]  # noqa: E731
    assert not settings()                                # the real BoConfig agrees
    d.settings["bo.strategy"] = "mbm"                    # switching back drops the dropout block
    assert "dropout" not in dr.to_config(d, tmp_path)["bo"]
    assert all(i.level == "warning" for i in settings())


def test_fmt_num_is_engineering_notation_and_never_changes_the_value():
    assert dr.fmt_num(1e9) == "1e9" and dr.fmt_num(11e9) == "11e9"
    assert dr.fmt_num(2.5e-6) == "2.5e-6" and dr.fmt_num(1.5e-5) == "15e-6"
    assert dr.fmt_num(-160) == "-160" and dr.fmt_num(0.05) == "0.05" and dr.fmt_num(0) == "0"
    assert dr.fmt_num(None) is None and dr.fmt_num(1e6) == "1e6" and dr.fmt_num(123456) == "123456"
    for x in (23.121161109744783, 1.3e10, 4.7e-9, 123456789.0, 0.000123, -2.2e-12, 1e300):
        text = dr.fmt_num(x)
        assert text is not None and float(text) == x


def _objective_draft(tmp_path, *, floored, fn="", direction="min"):
    d = dr.initial_draft(_fake_import(tmp_path), tmp_path)
    d.name = "demo"
    d.objective_metric, d.objective_dir, d.objective_fn = "cur", direction, fn
    d.constraints = [dr.Constraint("gain", ">=", 60.0)]       # `cur` is the unconstrained objective
    for m in d.measurements:
        m.floor = None
    d.settings = {"bo.floored": floored} if floored else {}
    return d


def _objective_errors(d, tmp_path):
    return [i for i in dr.validate(d, tmp_path) if i.where == "objective"]


def test_objective_floor_is_optional_only_with_floored_drop(tmp_path):
    d = _objective_draft(tmp_path, floored="keep")
    assert any("failure floor" in i.msg for i in _objective_errors(d, tmp_path))
    assert dr.objective_floor_auto(d, tmp_path) is None
    d.settings = {"bo.floored": "drop"}
    assert not _objective_errors(d, tmp_path)
    assert dr.objective_floor_auto(d, tmp_path) == 1e30             # minimise: worst is huge
    # the tool writes the sentinel with a marker, and the draft stays blank on reload
    spec = dr.to_config(d, tmp_path)["spec"]["measurements"]
    cur = next(m for m in spec if m["name"] == "cur")
    assert cur["floor"] == 1e30 and cur["floor_auto"] is True
    back = dr.from_config(dr.to_config(d, tmp_path))
    assert next(m for m in back.measurements if m.name == "cur").floor is None
    # an explicit floor always wins
    next(m for m in d.measurements if m.name == "cur").floor = 5.0
    assert dr.objective_floor_auto(d, tmp_path) is None


@pytest.mark.parametrize(("fn", "direction", "sentinel"), [
    ("", "min", 1e30), ("", "max", -1e30), ("log", "min", 1e30), ("log", "max", 1e-30),
    ("sqrt", "max", 0.0), ("abs", "max", 0.0), ("abs", "min", 1e30)])
def test_objective_sentinel_is_worst_and_inside_the_operator_domain(tmp_path, fn, direction,
                                                                    sentinel):
    d = _objective_draft(tmp_path, floored="drop", fn=fn, direction=direction)
    assert dr.objective_floor_auto(d, tmp_path) == sentinel
    names = [m["name"] for m in dr.to_config(d, tmp_path)["spec"]["measurements"]]
    assert (f"{fn}_cur" in names) == bool(fn)                    # the derived one gets a floor too
    assert not _objective_errors(d, tmp_path)


def test_spec_problem_accepts_the_auto_floor_config(tmp_path):
    d = _objective_draft(tmp_path, floored="drop", fn="log", direction="max")
    assert dr.deep_validate(d, tmp_path) == []        # the real SpecProblem.setup is happy
    d.settings = {"bo.floored": "keep"}
    assert any("no failure floor" in i.msg for i in dr.deep_validate(d, tmp_path))


def test_the_maestro_nominal_is_seeded_into_the_survey(tmp_path):
    d = dr.initial_draft(_fake_import(tmp_path), tmp_path)
    d.name = "demo"
    d.params = [p for p in d.params if p.name != "c_fF"]          # keep the example small
    cfg = dr.to_config(d, tmp_path)
    (seed,) = cfg["seed_points"]
    assert set(seed) == {p.name for p in d.params if p.role == "search"}
    assert seed["l_n_um"] == 0.1 and cfg["spec"]["seed_nominal"] is True
    # the tool's own seed is regenerated on reload, not kept as an unmodelled key
    back = dr.from_config(cfg)
    assert "seed_points" not in back.extra
    assert dr.to_config(back, tmp_path)["seed_points"] == [seed]
    # a hand-written seed list is kept as written, and a nominal outside the bounds is not seeded
    back.extra["seed_points"] = [{"hand": 1.0}]
    assert dr.to_config(back, tmp_path)["seed_points"] == [{"hand": 1.0}]
    d.params[0].lo = 5 * d.nominal[d.params[0].name]
    d.params[0].hi = 6 * d.nominal[d.params[0].name]
    assert "seed_points" not in dr.to_config(d, tmp_path)


def test_a_finger_split_total_is_seeded_as_width_times_count(tmp_path):
    d = dr.initial_draft(_fake_import(tmp_path), tmp_path)
    d.name = "demo"
    dr.combine_fingers(d, "wf_n_um", "nf_n")
    seed = dr.nominal_seed(d)
    assert seed is not None and seed["w_n_um"] == pytest.approx(4.0)   # 1.0 um x 4 fingers


def test_seeding_the_nominal_can_be_switched_off(tmp_path):
    d = dr.initial_draft(_fake_import(tmp_path), tmp_path)
    d.name = "demo"
    d.params = [p for p in d.params if p.name != "c_fF"]
    assert "seed_points" in dr.to_config(d, tmp_path)                 # on by default
    d.settings["seed_nominal"] = False
    cfg = dr.to_config(d, tmp_path)
    assert "seed_points" not in cfg and cfg["spec"]["seed_nominal"] is False
    assert "seed_nominal" not in cfg                                  # not a top-level config key
    back = dr.from_config(cfg)                                        # remembered on reload
    assert back.settings["seed_nominal"] is False and "seed_points" not in back.extra
    assert "seed_points" not in dr.to_config(back, tmp_path)
    back.settings["seed_nominal"] = True
    assert dr.to_config(back, tmp_path)["seed_points"]
    assert not [i for i in dr.validate(d, tmp_path) if i.where == "settings"]


def test_spec_problem_accepts_the_seed_marker_either_way(tmp_path):
    d = dr.initial_draft(_fake_import(tmp_path), tmp_path)
    d.name = "demo"
    assert dr.deep_validate(d, tmp_path) == []
    d.settings["seed_nominal"] = False
    assert dr.deep_validate(d, tmp_path) == []


# -- several Maestro tests per campaign ---------------------------------------------------


def _two_test_draft(tmp_path: Path):
    d = dr.initial_draft(_fake_import(tmp_path), tmp_path)
    d.name = "demo"
    d.test = "tran"
    (tmp_path / "specs" / "demo" / "netlist_stb.scs").write_text(_NETLIST)
    d.extra_tests = [dr.TestNetlist("stb", "specs/demo/netlist_stb.scs")]
    d.measurements.append(dr.Measurement("pm", "phase()", 0.0, test="stb"))
    return d


def test_tests_round_trip_through_the_yaml(tmp_path):
    d = _two_test_draft(tmp_path)
    cfg = dr.to_config(d, tmp_path)
    assert cfg["spec"]["tests"] == [{"name": "stb", "netlist": "specs/demo/netlist_stb.scs"}]
    by = {m["name"]: m for m in cfg["spec"]["measurements"]}
    assert by["pm"]["test"] == "stb" and "test" not in by["gain"]    # the primary is the default
    back = dr.from_config(cfg)
    assert back.extra_tests == d.extra_tests and back.test == "tran" == dr.primary_test(back)
    assert next(m for m in back.measurements if m.name == "pm").test == "stb"
    assert all(m.test == "" for m in back.measurements if m.name != "pm")
    assert dr.to_config(back, tmp_path)["spec"]["tests"] == cfg["spec"]["tests"]
    # a single-test draft writes no `tests:` (config unchanged)
    assert "tests" not in dr.to_config(dr.initial_draft(_fake_import(tmp_path / "y"),
                                                       tmp_path / "y"), tmp_path / "y")["spec"]
    assert dr.draft_from_dict(dr.draft_to_dict(d)).extra_tests == d.extra_tests    # the form's ctx


def test_a_derived_measurement_stays_on_its_base_metrics_test(tmp_path):
    d = _two_test_draft(tmp_path)
    d.objective_metric, d.objective_fn = "pm", "abs"
    d.constraints = []
    cfg = dr.to_config(d, tmp_path)
    by = {m["name"]: m for m in cfg["spec"]["measurements"]}
    assert by["abs_pm"]["test"] == "stb"                      # evaluated where `pm` is measured
    back = dr.from_config(cfg)
    assert next(m for m in back.measurements if m.name == "pm").test == "stb"


def test_validate_checks_the_tests(tmp_path):
    def fresh(name: str) -> tuple[Path, dr.Draft]:
        root = tmp_path / name
        return root, _two_test_draft(root)

    def msgs(root: Path, d) -> str:
        return " | ".join(str(i) for i in dr.validate(d, root))

    root, d = fresh("ok")
    assert not [i for i in dr.validate(d, root) if i.where.startswith(("test", "measurement"))]
    root, bad = fresh("bad")
    bad.extra_tests.append(dr.TestNetlist("stb", "specs/demo/netlist_stb.scs"))     # twice
    bad.extra_tests.append(dr.TestNetlist("gone", "specs/demo/absent.scs"))
    bad.extra_tests.append(dr.TestNetlist("bad name", "specs/demo/netlist_stb.scs"))
    m = msgs(root, bad)
    assert "defined twice" in m and "absent.scs not found" in m
    assert "letters, digits" in m and "test gone" in m      # `gone` also has no measurement
    root, wrong = fresh("wrong")
    wrong.measurements[-1].test = "nope"
    assert "'nope' is not one of" in msgs(root, wrong)
    root, cross = fresh("cross")
    cross.measurements.append(dr.Measurement("both", "gain + pm", 0.0, test="stb"))
    assert "measured on test 'tran'" in msgs(root, cross)
    # the extra netlist must declare every overridden name
    root, short = fresh("short")
    (root / "specs" / "demo" / "netlist_stb.scs").write_text("simulator lang=spectre\n")
    assert "does not declare it" in msgs(root, short)


def test_a_saved_multi_test_config_loads_in_the_real_problem(tmp_path):
    d = _two_test_draft(tmp_path)
    d.settings = {"bo.floored": "keep"}
    for m in d.measurements:
        if m.floor is None:
            m.floor = 0.0
    assert dr.deep_validate(d, tmp_path) == []


# -- importing several Maestro tests ------------------------------------------------------


_OCN = '''ocnxlTargetCellView( "wk" "tb_vco" "maestro" )
ocnxlBeginTest("tran")
ocnxlOutputExpr("average(v(\\"/out\\"))" ?name "gain")
ocnxlOutputExpr("1" ?name "power")
ocnxlEndTest()
ocnxlBeginTest("stb")
ocnxlOutputExpr("phase()" ?name "pm")
ocnxlOutputExpr("2" ?name "gain")
ocnxlEndTest()
ocnxlSweepVar("wf_n_um" "1.0")
ocnxlSweepVar("nf_n" "4")
ocnxlSweepVar("l_n_um" "0.1")
'''


class FakeMaestro:
    """A scripted Virtuoso: `sessions` is {id: (lib, cell, tests)}; every netlist export writes the
    test's own text, so which test (and which session) was netlisted is visible afterwards."""

    def __init__(self, sessions: dict) -> None:
        self.sessions = sessions
        self.netlisted: list[tuple[str, str]] = []

    def execute_skill(self, expr: str):
        import re
        from types import SimpleNamespace

        def out(text: str = ""):
            return SimpleNamespace(output=text, errors=[])

        if expr == "maeGetSessions()":
            return out("(" + " ".join(f'"{s}"' for s in self.sessions) + ")")
        m = re.match(r'axlGetSession(Lib|Cell)Name\("(\w+)"\)', expr)
        if m:
            lib, cell, _ = self.sessions[m[2]]
            return out(f'"{lib if m[1] == "Lib" else cell}"')
        m = re.match(r'maeGetSetup\(\?session "(\w+)"\)', expr)
        if m:
            return out("(" + " ".join(f'"{t}"' for t in self.sessions[m[1]][2]) + ")")
        m = re.match(r'axlWriteOceanScriptLCV\("([^"]+)"', expr)
        if m:
            Path(m[1]).write_text(_OCN)
            return out("t")
        m = re.match(
            r'maeCreateNetlistForCorner\("([^"]+)" "Nominal" "([^"]+)" \?session "(\w+)"', expr)
        if m:
            test, remote, sid = m.groups()
            self.netlisted.append((sid, test))
            nl = Path(remote) / "netlist"
            nl.mkdir(parents=True)
            (nl / "input.scs").write_text(_NETLIST + f"// test {test}\n")
            return out("t")
        raise AssertionError(expr)


def test_import_exports_every_selected_test_from_the_matching_session(tmp_path, monkeypatch):
    import bopac.new as bnew

    fake = FakeMaestro({"fnxS1": ("wk", "tb_other", ["x"]),
                        "fnxS2": ("wk", "tb_vco", ["tran", "stb"])})
    monkeypatch.setattr(bnew, "_client", lambda port: fake)
    monkeypatch.setattr(bnew, "screenshot", lambda *a, **k: False)
    imp = bnew.fetch_maestro("wk", "tb_vco", name="demo", port=1, root=tmp_path,
                             test="tran", extra_tests=["stb"])
    assert fake.netlisted == [("fnxS2", "tran"), ("fnxS2", "stb")]       # the right session
    d = tmp_path / "specs" / "demo"
    assert "// test tran" in (d / "netlist.scs").read_text()
    assert "// test stb" in (d / "netlist_stb.scs").read_text()
    assert imp.test == "tran" and [t.name for t in imp.extra] == ["stb"]
    assert imp.extra[0].netlist_rel == "specs/demo/netlist_stb.scs"
    assert [o["name"] for o in imp.extra[0].outputs] == ["pm", "gain"]
    draft = dr.initial_draft(imp, tmp_path)
    assert draft.extra_tests == [dr.TestNetlist("stb", "specs/demo/netlist_stb.scs")]
    on = {m.name: m.test for m in draft.measurements}
    assert on == {"gain": "", "power": "", "pm": "stb", "stb_gain": "stb"}   # collision: prefixed
    # all tests at once, and the default (the first test only) is unchanged behaviour
    every = bnew.fetch_maestro("wk", "tb_vco", name="all", port=1, root=tmp_path, all_tests=True)
    assert [t.name for t in every.extra] == ["stb"]
    solo = bnew.fetch_maestro("wk", "tb_vco", name="solo", port=1, root=tmp_path)
    assert solo.extra == [] and not (tmp_path / "specs" / "solo" / "netlist_stb.scs").exists()


def test_import_refuses_a_session_that_is_not_the_testbench(tmp_path, monkeypatch):
    import bopac.new as bnew

    fake = FakeMaestro({"fnxS1": ("wk", "tb_other", ["x"])})
    monkeypatch.setattr(bnew, "_client", lambda port: fake)
    with pytest.raises(RuntimeError, match=r"wk/tb_vco is not open .*wk/tb_other"):
        bnew.fetch_maestro("wk", "tb_vco", name="demo", port=1, root=tmp_path)
    assert fake.netlisted == [] and not (tmp_path / "specs" / "demo").exists()
    monkeypatch.setattr(bnew, "_client", lambda port: FakeMaestro({}))
    with pytest.raises(RuntimeError, match="open sessions: none"):
        bnew.fetch_maestro("wk", "tb_vco", name="demo", port=1, root=tmp_path)
    ok = FakeMaestro({"fnxS": ("wk", "tb_vco", ["tran", "stb"])})
    monkeypatch.setattr(bnew, "_client", lambda port: ok)
    monkeypatch.setattr(bnew, "screenshot", lambda *a, **k: False)
    with pytest.raises(SystemExit, match="'nope' not in"):
        bnew.fetch_maestro("wk", "tb_vco", name="demo", port=1, root=tmp_path,
                           extra_tests=["nope"])


def test_leftover_detection_covers_every_test_netlist(tmp_path, monkeypatch):
    import bopac.new as bnew

    fake = FakeMaestro({"fnxS": ("wk", "tb_vco", ["tran", "stb"])})
    monkeypatch.setattr(bnew, "_client", lambda port: fake)
    monkeypatch.setattr(bnew, "screenshot", lambda *a, **k: False)
    bnew.fetch_maestro("wk", "tb_vco", name="demo", port=1, root=tmp_path, extra_tests=["stb"])
    assert bnew.is_leftover_import(tmp_path, "demo") is True      # nothing edited, nobody uses it
    extra = tmp_path / "specs" / "demo" / "netlist_stb.scs"
    extra.write_text(extra.read_text() + "// hand edit\n")        # an edited *extra* netlist
    assert bnew.is_leftover_import(tmp_path, "demo") is False     # is protected
    extra.unlink()
    assert bnew.is_leftover_import(tmp_path, "demo") is False     # a missing one too


def test_the_dc_prescreen_is_allowed_with_several_tests(tmp_path):
    d = _two_test_draft(tmp_path)
    d.settings["prescreen"] = "abandon"
    assert "DC-only copy" not in " ".join(str(i) for i in dr.validate(d, tmp_path))


# -- sub-circuit pin currents ---------------------------------------------------------------


_HIER_NETLIST = """\
simulator lang=spectre
parameters wf_n_um=1 nf_n=4 l_n_um=0.1 vc=0.5 c_fF=100 wireopt=3
subckt inner a b VDD
    R0 (a b) resistor r=1k
ends inner
subckt ota INn INp OUT VDD VSS \\
        ibias
    X1 (INn INp VDD) inner
    R1 (OUT VSS) resistor r=1k
ends ota
V1 (VDD 0) vsource dc=0.8 type=dc
I0 (OUT net2 net5 VDD VSS net4) ota
save I0:4 OUT
"""


def test_a_pin_current_is_named_by_the_pins_position():
    from bopac.ocean import Hierarchy, normalize_expr

    h = Hierarchy(_HIER_NETLIST)
    assert h.pin_signal("I0/VDD") == "I0:4"
    assert h.pin_signal("I0/ibias") == "I0:6"                       # on a continued `subckt` line
    assert h.pin_signal("I0/vdd") == "I0:4"                         # case-insensitive
    assert h.pin_signal("I0/X1/VDD") == "I0.X1:3"                   # a nested instance
    assert h.pin_signal("I0/nope") is None and h.pin_signal("Z9/VDD") is None
    assert h.pin_signal("V1/PLUS") is None                          # not a sub-circuit
    expr = '(IDC("/I0/VDD") * 0.8)'
    assert normalize_expr(expr, _HIER_NETLIST).expr == '(IDC("I0:4") * 0.8)'
    assert normalize_expr(expr, h).expr == '(IDC("I0:4") * 0.8)'
    assert normalize_expr(expr).expr == '(IDC("I0.VDD:p") * 0.8)'   # no netlist: the old guess
    assert normalize_expr("itime('tran \"/I0/VDD\")", h).expr == "itime('tran \"I0:4\")"
    # two-terminal elements, devices and plain nets are unaffected by the netlist
    assert normalize_expr('IDC("/V1/MINUS")', h).expr == '(-1 * IDC("V1:p"))'
    assert normalize_expr('IDC("/V1/PLUS")', h).expr == 'IDC("V1:p")'
    assert normalize_expr('VDC("/I0/net5")', h).expr == 'VDC("I0.net5")'
    assert normalize_expr('IDC("/I0/X1/R0")', h).expr == 'IDC("I0.X1.R0:p")'


def test_an_import_names_a_sub_circuit_pin_current_correctly(tmp_path):
    import dataclasses

    imp = _fake_import(tmp_path)
    imp = dataclasses.replace(imp, netlist_text=_HIER_NETLIST, outputs=[
        {"name": "power", "expr": '(IDC("/I0/VDD") * 0.8)'}])
    d = dr.initial_draft(imp, tmp_path)
    assert next(m for m in d.measurements if m.name == "power").expr == '(IDC("I0:4") * 0.8)'


def test_reload_corrects_an_unedited_stale_pin_translation_and_leaves_edits_alone(tmp_path):
    import dataclasses

    imp = _fake_import(tmp_path)
    imp = dataclasses.replace(imp, netlist_text=_HIER_NETLIST, outputs=[])
    d = dr.initial_draft(imp, tmp_path)
    stale = '(IDC("/I0/VDD") * 0.8)'
    d.measurements += [
        dr.Measurement("p_old", '(IDC("I0.VDD:p") * 0.8)', maestro_expr=stale),  # an old import
        dr.Measurement("p_edit", 'IDC("I0.VDD:p") * 0.9', maestro_expr=stale),   # hand-edited
        dr.Measurement("plain", "1", maestro_expr="1"),                          # nothing to fix
    ]
    what = dr.merge_reload(d, imp, _HIER_NETLIST, tmp_path)
    by = {m.name: m.expr for m in d.measurements}
    assert by["p_old"] == '(IDC("I0:4") * 0.8)'
    assert by["p_edit"] == 'IDC("I0.VDD:p") * 0.9' and by["plain"] == "1"
    assert what["fixed_meas"] == ["p_old"]
    assert dr.merge_reload(d, imp, _HIER_NETLIST, tmp_path)["fixed_meas"] == []  # idempotent


def test_ocean_sweep_variable_lists_use_the_first_value():
    from bopac.new import parse_ocean_script

    for value in ('"1u 2u"', '"1u, 2u"', "'(\"1u\" \"2u\")", 'list("1u" "2u")'):
        assert parse_ocean_script(f'ocnxlSweepVar("a" {value})')["variables"] == {"a": "1u"}
    assert parse_ocean_script('ocnxlSweepVar("a" "0.5")')["variables"] == {"a": "0.5"}


def test_viz_enabled_is_a_setting_and_written_when_off(tmp_path):
    imp = _fake_import(tmp_path)
    d = dr.initial_draft(imp, tmp_path)
    assert "viz.enabled" not in d.settings
    assert not any("snapshot" in i.msg for i in dr.validate(d, tmp_path))
    d.settings["viz.enabled"] = False
    assert dr.to_config(d, tmp_path)["viz"]["enabled"] is False


def test_presets_default_matches_a_new_campaign_and_fast_models_a_third():
    d_default = dr.preset_settings("default", 25)
    assert d_default["bo.strategy"] == "dropout" and d_default["bo.dropout.d"] == "all"
    assert d_default["bo.dropout.fill"] is None and d_default["bo.dropout.select"] is None
    assert all(dr.NEW_CAMPAIGN_SETTINGS[k] == v for k, v in d_default.items()
               if k in dr.NEW_CAMPAIGN_SETTINGS and v is not None)
    fast = dr.preset_settings("fast", 25)
    assert fast["bo.dropout.d"] == 8 and fast["bo.dropout.fill"] == "best"
    assert fast["bo.dropout.select"] == "random" and fast["bo.dropout.validity"] == "gp"
    assert dr.preset_settings("fast", 1)["bo.dropout.d"] == 1      # never below one dimension
    assert set(fast) == set(dr.PRESET_KEYS)
    with pytest.raises(ValueError, match="unknown preset"):
        dr.preset_settings("demo", 5)


def test_preset_help_says_what_the_strategy_evidence_supports():
    """docs/strategies.md: random dropout helps on high-dimensional circuits (D >= 12) and not on
    the low-dimensional control (D = 8), where plain BO / TuRBO reach the same or a better optimum;
    `d: all` is plain BO. The descriptions used to promise "the best results" for Default and a
    "somewhat worse" result for Fast, the opposite of the findings."""
    default, fast = dr.PRESETS["default"].help, dr.PRESETS["fast"].help
    for text in (default, fast):
        assert "best results" not in text and "somewhat worse" not in text
        assert "usually worse" not in text and "much faster" not in text
    assert "plain constrained" in default and "d: all" in default
    assert "low-dimensional" in default and "high-dimensional" in default
    assert "old_prior" in default                       # the prior matters for plain BO
    assert "high-dimensional" in fast and "D of 12 and more" in fast
    assert "8-parameter" in fast and "plain-BO control" in fast
    assert "not always faster" in fast                  # a step is not cheaper than Ax's node
    by_key = {s.key: s.help for s in dr.SETTINGS}
    d_help = by_key["bo.dropout.d"]
    assert "plain constrained" in d_help and "not on a low" in d_help
    assert "old_prior" in by_key["bo.kernel"] and "matter a lot" in by_key["bo.kernel"]
    assert "No MI variant has beaten" in by_key["bo.dropout.select"]
    assert "plain constrained BO" in by_key["bo.strategy"]


def test_apply_preset_changes_only_its_keys_and_validates(tmp_path):
    imp = _fake_import(tmp_path)
    d = dr.initial_draft(imp, tmp_path)
    d.objective_metric, d.objective_dir = "gain", "max"
    d.settings["trials"] = 77
    n = sum(p.role == "search" for p in d.params)
    dr.apply_preset(d, "fast")
    assert d.settings["trials"] == 77 and d.settings["bo.dropout.d"] == max(1, round(n / 3))
    assert not [i for i in dr.validate(d, tmp_path) if i.level == "error"]
    dr.apply_preset(d, "default")
    assert d.settings["bo.dropout.d"] == "all" and "bo.dropout.fill" not in d.settings


def test_new_campaign_surveys_until_one_point_is_feasible(tmp_path):
    d = _ok_draft()
    d.settings = dict(dr.NEW_CAMPAIGN_SETTINGS)
    saved = dr.to_config(d, tmp_path)["survey_target_feasible"]
    assert saved == 1 and isinstance(saved, int)   # the runner takes a count or "auto", not "1"
    d.settings["survey_target_feasible"] = ""
    assert "survey_target_feasible" not in dr.to_config(d, tmp_path)

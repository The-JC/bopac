"""Offline tests for the YAML-defined spec problem (bopac.problems.spec),
the OCEAN helpers (bopac.ocean), config layering (bopac.config) and the
Maestro importer's parsers (bopac.new). No Cadence needed: the OCEAN pool is
faked; the live Maestro/Spectre/OCEAN regression is documented in
docs/agents/guided-setup-plan.md."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from bopac import ocean
from bopac.config import deep_merge, load_config, resolve_survey
from bopac.new import parse_ocean_script, parse_spec_string
from bopac.problems.spec import SpecError, SpecProblem, safe_eval

_NETLIST = """\
simulator lang=spectre
parameters wf_n_um=1 nf_n=4 l_um=0.1 vc=0.5 \\
    c_fF=100
R0 (a b) resistor r=1k
"""


# -- safe_eval ---------------------------------------------------------------

def test_safe_eval_arithmetic_and_functions():
    assert safe_eval("w * ratio", {"w": 4.0, "ratio": 1.5}) == 6.0
    assert safe_eval("-log(x) + max(1, 2) ** 2", {"x": 1.0}) == 4.0


@pytest.mark.parametrize(
    "bad", ["__import__('os')", "x.real", "[1][0]", "lambda: 1", "x if y else 2"])
def test_safe_eval_rejects_everything_else(bad):
    with pytest.raises(ValueError, match=r"unsupported syntax|unknown name"):
        safe_eval(bad, {"x": 1.0, "y": 1.0})


def test_safe_eval_unknown_name():
    with pytest.raises(ValueError, match="unknown name"):
        safe_eval("nope + 1", {})


# -- ocean: normalisation / ordering -----------------------------------------

@pytest.mark.parametrize(("src", "want"), [
    ('vh(\'pss "/g1")', 'vh(\'pss "g1")'),
    ('v("/I0/net5")', 'v("I0.net5")'),
    ('getData("/phaseMargin" ?result "stb_margin")',
     'getData("phaseMargin" ?result "stb_margin")'),
    ("average(itime('pss \"/V2/MINUS\"))", "average((-1 * itime('pss \"V2:p\")))"),
    ('IDC("/V0/PLUS")', 'IDC("V0:p")'),
    ('(IDC("/I0/VDD") * 0.8)', '(IDC("I0.VDD:p") * 0.8)'),
    ('OP("/I0/N0" "gmoverid")', 'abs(OP("I0.N0" "gm") / OP("I0.N0" "id"))'),
    ('abs(OP("/I0/P0" "gmoverid"))', 'abs(abs(OP("I0.P0" "gm") / OP("I0.P0" "id")))'),
    ('OP("/I0/N0" "vdsat")', 'OP("I0.N0" "vdssat")'),
    ('OP("/I0/N0" "region")', 'OP("I0.N0" "region")'),
    ('OP("N3" "vgs")', 'OP("N3" "vgs")'),
])
def test_normalize_translates(src, want):
    n = ocean.normalize_expr(src)
    assert n.expr == want and not n.problems


@pytest.mark.parametrize("src", ['IDC("/I0/XMN1/D")'])
def test_normalize_flags_untranslatable(src):
    assert ocean.normalize_expr(src).problems


def test_normalize_is_one_line():
    assert "\n" not in ocean.normalize_expr("a(\n  \"/x\"\n)").expr


def test_order_measurements_dependencies_first():
    exprs = {"fom": "(pn + power)", "pn": "pn('x)", "power": "p()", "f": "abs(fom)"}
    order = ocean.order_measurements(exprs)
    assert order.index("pn") < order.index("fom") < order.index("f")
    assert order.index("power") < order.index("fom")


def test_order_measurements_cycle():
    with pytest.raises(ValueError, match="circular"):
        ocean.order_measurements({"a": "b + 1", "b": "a + 1"})


def test_order_skips_non_identifier_names():
    assert ocean.order_measurements({"v /g1; tran": "x", "ok": "1"}) == ["ok"]


# -- config layering ---------------------------------------------------------

def test_deep_merge_mappings_merge_lists_replace():
    base = {"bo": {"acqf": "logei", "kernel": "rbf"}, "viz": {"contour": [1, 2]}, "t": 1}
    over = {"bo": {"kernel": "matern52"}, "viz": {"contour": [3]}}
    assert deep_merge(base, over) == {
        "bo": {"acqf": "logei", "kernel": "matern52"}, "viz": {"contour": [3]}, "t": 1}


def test_load_config_extends_and_opt_in(tmp_path: Path):
    (tmp_path / "default.yaml").write_text(
        "survey: 2d\nbo: {acqf: logei, kernel: rbf}\nthreads: 8\n")
    (tmp_path / "a.yaml").write_text(
        "extends: default\nproblem: booth\ntrials: 5\nbo: {kernel: matern52}\n")
    (tmp_path / "b.yaml").write_text("problem: booth\ntrials: 5\n")
    a = load_config(tmp_path / "a.yaml")
    assert a == {"survey": "2d", "bo": {"acqf": "logei", "kernel": "matern52"},
                 "threads": 8, "problem": "booth", "trials": 5}
    # no `extends:` -> exactly as written
    assert load_config(tmp_path / "b.yaml") == {"problem": "booth", "trials": 5}


def test_load_config_extends_cycle_and_missing(tmp_path: Path):
    (tmp_path / "x.yaml").write_text("extends: y\n")
    (tmp_path / "y.yaml").write_text("extends: x\n")
    with pytest.raises(ValueError, match="circular"):
        load_config(tmp_path / "x.yaml")
    (tmp_path / "z.yaml").write_text("extends: nothere\n")
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "z.yaml")


def test_repo_default_yaml_is_valid_boconfig():
    from bopac.optim.strategy import BoConfig
    from bopac.optim.viz import VizConfig

    cfg = yaml.safe_load((Path(__file__).parent.parent / "configs/default.yaml").read_text())
    BoConfig.from_dict(cfg["bo"])
    VizConfig.from_dict(cfg["viz"])
    assert resolve_survey(cfg["survey"], 9) == 18


@pytest.mark.parametrize(("v", "d", "want"), [("2d", 9, 18), ("2*d", 5, 10), ("1.5d", 4, 6),
                                        (12, 9, 12), (None, 9, 0), ("3D", 3, 9)])
def test_resolve_survey(v, d, want):
    assert resolve_survey(v, d) == want


def test_resolve_survey_rejects_garbage():
    with pytest.raises(ValueError, match="multiple of d"):
        resolve_survey("two", 3)


# -- importer parsers ---------------------------------------------------------

_OCN = r'''
ocnxlBeginTest("t1")
ocnxlOutputExpr( "pn('pnoise)" ?name "PN" ?plot t ?save t)
ocnxlOutputExpr( "value(FoM 1e+07 ?scale '(roundDown))" ?name "fom" ?plot t)
ocnxlOutputExpr( "v(\"/x\")" ?name "v /x; tran (V)" ?plot t)
ocnxlOutputExpr( "1+1" ?plot t)
ocnxlEndTest() ; "t1"
ocnxlSweepVar("vc" "0.5")
ocnxlSweepVar("nf_n" "20")
ocnxlSweepVar("c_fF" "1n")
'''


def test_parse_ocean_script():
    p = parse_ocean_script(_OCN)
    outs = p["tests"]["t1"]
    assert [o["name"] for o in outs] == ["PN", "fom", "v /x; tran (V)", None]
    assert outs[2]["expr"] == 'v("/x")'
    assert p["variables"] == {"vc": "0.5", "nf_n": "20", "c_fF": "1n"}


def test_parse_spec_string():
    assert parse_spec_string("> 60") == (">", 60.0)
    assert parse_spec_string("<= 5m") == ("<=", 5e-3)
    assert parse_spec_string("") is None and parse_spec_string("range 1 2") is None


# -- SpecProblem ---------------------------------------------------------------

def _spec(tmp_path: Path, **over) -> dict:
    nl = tmp_path / "n.scs"
    nl.write_text(_NETLIST)
    spec = {
        "name": "demo", "netlist": str(nl),
        "parameters": [
            {"name": "w_um", "bounds": [2, 8], "scale": "log"},
            {"name": "ratio", "bounds": [1, 2], "scale": "linear"},
            {"name": "l_um", "bounds": [0.05, 0.5], "scale": "log"},
        ],
        "derived": {"w2_um": "w_um * ratio"},
        "fingers": {"w_um": ["wf_n_um", "nf_n"]},
        "drop": ["ratio", "w2_um"],
        "fixed": {"vc": 0.5},
        "measurements": [
            {"name": "gain", "expr": "g()"},
            {"name": "power", "expr": "p()", "floor": 1.0},
            {"name": "FoM", "expr": "(gain - power)", "floor": 0.0},
            {"name": "wave", "expr": "w()"},
        ],
    }
    spec.update(over)
    return spec


def _problem(tmp_path: Path, **over) -> SpecProblem:
    return SpecProblem(spec=_spec(tmp_path, **over), spectre_work_dir=tmp_path / "wd")


def test_parameters_and_netlist_params(tmp_path):
    p = _problem(tmp_path)
    assert [q.name for q in p.parameters] == ["w_um", "ratio", "l_um"]
    assert p.parameters[0].scaling == "log" and p.parameters[1].scaling == "linear"
    out = p._netlist_params({"w_um": 4.0, "ratio": 1.5, "l_um": 0.1})
    assert out == {"wf_n_um": 1.0, "nf_n": 4, "l_um": 0.1, "vc": 0.5}


def test_setup_dry_renders_and_catches_unknown_netlist_names(tmp_path):
    p = _problem(tmp_path)
    p.objective = "-1 * FoM"
    p.setup()
    bad = _problem(tmp_path, fixed={"vc": 0.5, "not_in_netlist": 1.0})
    bad.objective = "-1 * FoM"
    with pytest.raises(ValueError, match="not_in_netlist"):
        bad.setup()


def test_floor_derived_on_infeasible_side_of_constraints(tmp_path):
    p = _problem(tmp_path, measurements=[
        {"name": "lo", "expr": "1"}, {"name": "hi", "expr": "1"},
        {"name": "band", "expr": "1"}, {"name": "obj", "expr": "1", "floor": 9.0}])
    p.objective = "obj"
    p.outcome_constraints = ["lo >= 60", "hi <= 0.05", "band >= -3"]
    f = p._derive_floors()
    assert f["lo"] < 60 and f["hi"] > 0.05 and f["band"] < -3 and f["obj"] == 9.0
    assert all(math.isfinite(v) for v in f.values())


def test_missing_floor_for_unconstrained_objective_is_an_error(tmp_path):
    p = _problem(tmp_path, measurements=[{"name": "obj", "expr": "1"}])
    p.objective = "-1 * obj"
    with pytest.raises(ValueError, match="no failure floor"):
        p._derive_floors()


def test_finalize_floors_nil_and_never_returns_nan(tmp_path):
    p = _problem(tmp_path)
    p.objective = "-1 * FoM"
    p.outcome_constraints = ["power <= 0.05"]
    p._floors = p._derive_floors()
    out = p._finalize({"gain": None, "power": None, "FoM": None, "wave": None}, set())
    assert out["power"] > 0.05 and out["FoM"] == 0.0 and "gain" not in out
    assert p.unreliable_metrics(out) == {"power", "FoM"} == p.floored_metrics(out)
    assert all(math.isfinite(v) for v in out.values())  # all-nil -> floors, not abandoned


def test_finalize_remembers_what_read_nothing(tmp_path):
    p = _problem(tmp_path)
    p.objective = "-1 * FoM"
    p._floors = p._derive_floors()
    p._finalize({"gain": 1.0, "power": None, "FoM": 2.0, "wave": None}, {"wave"})
    assert p.last_nil == ["power"]  # a waveform is not "nothing"; a nil is


def test_finalize_nonscalar_required_metric_aborts(tmp_path):
    p = _problem(tmp_path)
    p.objective = "-1 * FoM"
    p._floors = p._derive_floors()
    with pytest.raises(SpecError, match="waveform"):
        p._finalize({"FoM": None, "gain": 1.0}, {"FoM"})


def test_required_metric_never_measured_aborts_after_many_trials(tmp_path):
    p = _problem(tmp_path)
    p.objective = "-1 * FoM"
    p._floors = p._derive_floors()
    vals = {"gain": 1.0, "power": 0.1, "FoM": None, "wave": None}
    p._n_clean = 100          # Spectre ran cleanly every time: the signal name is the suspect

    def run_many():
        for _ in range(100):
            p._finalize(vals, set())

    with pytest.raises(SpecError, match="nil in all"):
        run_many()


def test_never_measured_blames_spectre_when_no_run_completed_cleanly(tmp_path):
    p = _problem(tmp_path)
    p.objective = "-1 * FoM"
    p._floors = p._derive_floors()
    p._n_clean = 0            # e.g. a PSS that never locked at any of the sampled points
    dead: dict[str, float | None] = {"gain": None, "power": None, "FoM": None, "wave": None}

    def run_many():
        for _ in range(100):
            p._finalize(dead, set())

    with pytest.raises(SpecError, match="did not complete cleanly in any") as exc:
        run_many()
    assert "seed_points" in str(exc.value) and "mistranslated" not in str(exc.value)


def test_evaluate_point_uses_pool_and_cleans_up(tmp_path, monkeypatch):
    p = _problem(tmp_path)
    p.objective = "-1 * FoM"
    p._floors = p._derive_floors()
    seen = {}

    class FakePool:
        def evaluate(self, raw, measurements, order=None):
            seen["raw"] = raw
            return {"gain": 2.0, "power": 0.5, "FoM": 1.5, "wave": None}, {"wave"}

    monkeypatch.setattr(p, "_get_pool", FakePool)
    monkeypatch.setattr("bopac.spectre.raise_for_environment_error", lambda *a, **k: None)
    run_dir = tmp_path / "wd" / "trial_0000"
    (run_dir / "point.raw").mkdir(parents=True)
    p._keep_raw = False
    res = SimpleNamespace(ok=True, errors=[], metadata={}, data={}, warnings=[])
    metrics, timing = p._evaluate_point(res, run_dir, {})
    assert metrics == {"gain": 2.0, "power": 0.5, "FoM": 1.5}
    assert seen["raw"] == run_dir / "point.raw" and "extract" in timing
    assert not run_dir.exists()  # raw directory deleted after evaluation


def test_cache_version_tracks_spec(tmp_path):
    a = _problem(tmp_path)
    b = _problem(tmp_path, fixed={"vc": 0.6})
    assert a.cache_version != b.cache_version
    assert a.cache_version == _problem(tmp_path).cache_version


def test_registered_and_requires_measurements_or_hook(tmp_path):
    from bopac.problems import PROBLEMS

    assert PROBLEMS["spec"] is SpecProblem
    with pytest.raises(ValueError, match="measurements"):
        _problem(tmp_path, measurements=[])
    with pytest.raises(ValueError, match="missing required key"):
        SpecProblem(spec={"name": "x"})


# -- save restriction ---------------------------------------------------------

_SAVE_NETLIST = """\
simulator lang=spectre
parameters r=1k
V2 (vdd vss) vsource dc=1
R0 (g1 g2) resistor r=r
pss (g1 g2) pss fund=1G
saveOptions options save=allpub
"""


def test_restrict_saves_narrows_to_used_signals():
    from bopac.problems.spec import restrict_saves

    exprs = {"f": "harmonic(xval(getData(\"g1\" ?result \"pss_fd\")) 1)",
             "p": "average((-1 * itime('pss \"V2:p\")))", "s": "vh('pss \"g2\")"}
    restricted = restrict_saves(_SAVE_NETLIST, exprs)
    assert restricted is not None
    text, signals = restricted
    assert signals == ["g1", "V2:p", "g2"]
    assert "save=selected" in text and "save=allpub" not in text
    assert text.rstrip().endswith("save g1 V2:p g2")


@pytest.mark.parametrize("expr", [
    'OP("I0.N0" "gmoverid")',            # operating-point data needs allpub
    'getData("loopGain" ?result "stb")',  # stb is not a plain signal read
    'v("not_in_netlist")',                # a name we cannot place
    "1 + 1",                              # nothing to restrict to
])
def test_restrict_saves_declines_when_unsure(expr):
    from bopac.problems.spec import restrict_saves

    assert restrict_saves(_SAVE_NETLIST, {"m": expr}) is None


def test_restrict_saves_needs_a_saveoptions_line():
    from bopac.problems.spec import restrict_saves

    assert restrict_saves("R0 (a b) resistor r=1\n", {"m": 'v("a")'}) is None


def test_spec_problem_uses_narrowed_netlist(tmp_path):
    nl = tmp_path / "with_save.scs"
    nl.write_text(_NETLIST + "saveOptions options save=allpub\n")
    spec = _spec(tmp_path, netlist=str(nl), measurements=[
        {"name": "a", "expr": "v(\"a\")"}, {"name": "b", "expr": "value(a 1)", "floor": 0.0}])
    p = SpecProblem(spec=spec)
    try:
        assert p.saved_signals == ["a"]
        assert "save=selected" in p.netlist_path.read_text()
        assert p.netlist_path != nl
    finally:
        p.teardown()
    assert not p.netlist_path.exists()  # staging dir removed


# -- gm/ID groups -----------------------------------------------------------------

_GMID_NETLIST = """\
simulator lang=spectre
parameters wf_n_um=1 nf_n=1 wf_t_um=1 nf_t=1 l_um=0.1 ibias=10
R0 (a b) resistor r=1k
"""


def _gmid_problem(tmp_path: Path, **gmid_over):
    from test_gmid import _analytic_lut  # the offline analytic LUT (no PDK needed)

    lut = _analytic_lut()
    lut_path = lut.save(tmp_path / "n.h5")
    nl = tmp_path / "g.scs"
    nl.write_text(_GMID_NETLIST)
    gmid = {
        "vdd": 0.8, "vds_frac": 0.5, "w_bounds_um": [0.05, 5000],
        "groups": [
            {"name": "in", "lut": str(lut_path), "gmid": "gmid_in", "l": "l_in",
             "current": "ibias / 2", "width": "w_in"},
            {"name": "t2", "like": "in", "current": "2 * ibias", "width": "w_t2"},
        ],
    }
    gmid.update(gmid_over)
    spec = {
        "name": "g", "netlist": str(nl),
        "parameters": [{"name": "gmid_in", "bounds": [8, 25]},
                       {"name": "l_in", "bounds": [0.05, 0.2], "scale": "log"},
                       {"name": "ibias", "bounds": [5, 50], "scale": "log"}],
        "gmid": gmid,
        "fingers": {"w_in": ["wf_n_um", "nf_n"], "w_t2": ["wf_t_um", "nf_t"]},
        "drop": ["gmid_in", "l_in"],
        "measurements": [{"name": "m", "expr": "1", "floor": 0.0}],
    }
    return SpecProblem(spec=spec), lut


def test_gmid_group_width_is_current_over_id_w(tmp_path):
    p, lut = _gmid_problem(tmp_path)
    pt = {"gmid_in": 15.0, "l_in": 0.1, "ibias": 20.0}
    op = lut.by_gmid(15.0, L=0.1e-6, vds=0.4)
    w_in = (10.0e-6 / op["id_w"]) * 1e6  # ibias/2 = 10 uA
    widths, ops, clamped = p._gmid_widths(pt)
    assert widths["w_in"] == pytest.approx(w_in)
    assert widths["w_t2"] == pytest.approx(w_in * 4)  # `like: in`, 40 uA vs 10 uA, same bias point
    assert set(ops) == {"in"} and clamped == {"in": False, "t2": False}


def test_gmid_flows_through_fingers_into_the_netlist(tmp_path):
    p, lut = _gmid_problem(tmp_path)
    out = p._netlist_params({"gmid_in": 15.0, "l_in": 0.1, "ibias": 20.0})
    w_in = (10.0e-6 / lut.by_gmid(15.0, L=0.1e-6, vds=0.4)["id_w"]) * 1e6
    n = max(1, round(w_in))
    assert out["nf_n"] == n and out["wf_n_um"] == pytest.approx(w_in / n)
    assert set(out) == {"wf_n_um", "nf_n", "wf_t_um", "nf_t", "ibias"}  # gmid_in / l_in dropped


def test_gmid_width_clamped_and_flagged(tmp_path):
    p, _ = _gmid_problem(tmp_path, w_bounds_um=[0.05, 1.0])  # w_in ~0.55 um, w_t2 ~2.2 um
    widths, _ops, clamped = p._gmid_widths({"gmid_in": 15.0, "l_in": 0.1, "ibias": 20.0})
    assert widths["w_t2"] == 1.0 and clamped == {"in": False, "t2": True}


def test_gmid_diagnostics_reported(tmp_path):
    p, _ = _gmid_problem(tmp_path)
    diag = p._gmid_diagnostics({"gmid_in": 15.0, "l_in": 0.1, "ibias": 20.0})
    assert {"oob_in", "ill_cond_in", "w_clamped_in", "w_clamped_t2"} <= set(diag)
    assert diag["oob_in"] == 0.0


def test_gmid_group_validation(tmp_path):
    from test_gmid import _analytic_lut  # noqa: F401

    with pytest.raises(ValueError, match="duplicate"):
        _gmid_problem(tmp_path, groups=[
            {"name": "a", "lut": "x", "gmid": 10, "l": 0.1, "current": 1, "width": "w1"},
            {"name": "a", "lut": "x", "gmid": 10, "l": 0.1, "current": 1, "width": "w2"}])
    with pytest.raises(ValueError, match="missing 'lut'"):
        _gmid_problem(tmp_path, groups=[{"name": "a", "gmid": 10, "l": 0.1, "current": 1,
                                         "width": "w1"}])
    with pytest.raises(ValueError, match="unknown"):
        _gmid_problem(tmp_path, groups=[{"name": "a", "like": "zzz", "current": 1,
                                         "width": "w1"}])
    with pytest.raises(ValueError, match="unit"):
        _gmid_problem(tmp_path, groups=[{"name": "a", "lut": "x", "gmid": 10, "l": 0.1,
                                         "current": 1, "width": "w1", "unit": "kV"}])


# -- expression / name sanity (these would otherwise wedge the OCEAN reader) -------

@pytest.mark.parametrize("expr", [
    "pn('pnoise)", 'value(v("a") 1e-9)', 'getData("g1" ?result "pss_fd")',
    'strcat("a;b" "(c")',                      # parens / ';' inside a string are fine
    'sprintf(nil "%s\\"(" "x")',               # escaped quote inside a string
])
def test_check_expression_accepts(expr):
    assert ocean.check_expression(expr) is None


@pytest.mark.parametrize(("expr", "why"), [
    ("value(v(\"a\") 1", "unclosed"), ("v(\"a\"))", "unbalanced"),
    ('v("a)', "unterminated"), ("v(\"a\") ; note", "comment"), ("   ", "empty"),
])
def test_check_expression_rejects(expr, why):
    assert why in ocean.check_expression(expr)


@pytest.mark.parametrize("name", ["power_w", "FoM", "_x1", "pn_1k"])
def test_check_name_accepts(name):
    assert ocean.check_name(name) is None


@pytest.mark.parametrize("name", ["v /g1", "1abc", "a-b", "", "t", "nil", "_bo_open", "exit"])
def test_check_name_rejects(name):
    assert ocean.check_name(name)


def test_spec_problem_rejects_bad_measurements(tmp_path):
    for meas, msg in [
        ([{"name": "a", "expr": "f(1"}], "unclosed"),
        ([{"name": "v /g1", "expr": "1"}], "identifier"),
        ([{"name": "t", "expr": "1"}], "reserved"),
        ([{"name": "a", "expr": "1"}, {"name": "a", "expr": "2"}], "twice"),
    ]:
        with pytest.raises(ValueError, match=msg):
            _problem(tmp_path, measurements=meas)


# -- per-split target finger width ------------------------------------------------------------

def test_finger_target_width_per_split_and_default(tmp_path):
    p = _problem(tmp_path, finger_um=2.0,
                 fingers={"w_um": ["wf_n_um", "nf_n"], "w2": ["wf_t_um", "nf_t", 0.5]})
    out = p._netlist_params({"w_um": 8.0, "w2": 3.0, "ratio": 1.0, "l_um": 0.1})
    assert (out["nf_n"], out["wf_n_um"]) == (4, 2.0)      # default target 2.0 um -> 4 fingers
    assert (out["nf_t"], out["wf_t_um"]) == (6, 0.5)      # this split's own target 0.5 um
    base = _problem(tmp_path)  # no finger_um: the codebase default (1 um)
    assert base._netlist_params({"w_um": 8.0, "ratio": 1.0, "l_um": 0.1})["nf_n"] == 8


def test_finger_row_validation(tmp_path):
    with pytest.raises(ValueError, match=r"\[wf, nf\]"):
        _problem(tmp_path, fingers={"w_um": ["wf_n_um"]})
    with pytest.raises(ValueError, match="positive"):
        _problem(tmp_path, fingers={"w_um": ["wf_n_um", "nf_n", 0.0]})


def test_op_measurements_get_the_oppoint_analysis_injected_into_the_staged_netlist(tmp_path):
    nl = tmp_path / "pss_only.scs"
    nl.write_text(_NETLIST + "N1 (a b b b) nfet w=1u\npss (a b) pss fund=1G\n"
                  "saveOptions options save=allpub\n")
    spec = _spec(tmp_path, netlist=str(nl), measurements=[
        {"name": "gm_N1", "expr": 'OP("N1" "gm")'}, {"name": "x", "expr": "1", "floor": 0.0}])
    p = SpecProblem(spec=spec)
    try:
        staged = p.netlist_path.read_text()
        assert p.netlist_path != nl and "dcOpInfo info what=oppoint" in staged
        assert staged.index("dcOpInfo") < staged.index("pss (a b)")
        assert "save=allpub" in staged and p.saved_signals is None  # OP keeps every save
    finally:
        p.teardown()
    # no OP measurement -> the netlist is used as it is
    spec2 = _spec(tmp_path, netlist=str(nl),
                  measurements=[{"name": "x", "expr": "1", "floor": 0.0}])
    p2 = SpecProblem(spec=spec2)
    try:
        assert p2.netlist_path == nl
    finally:
        p2.teardown()


def test_a_cached_measured_point_prevents_the_never_measured_abort(tmp_path):
    """The seed is served from the cache (never through `_finalize`) and every random point is
    dead: the campaign has an anchor, so it must not stop as "never measured"."""
    p = _problem(tmp_path)
    p.objective = "-1 * FoM"
    p._floors = p._derive_floors()
    p.observe_cached({"gain": 1.0, "power": 0.1, "FoM": 2.0})        # the cached seed measured fine
    dead: dict[str, float | None] = {"gain": None, "power": None, "FoM": None, "wave": None}
    for _ in range(100):
        p._finalize(dead, set())                                      # no SpecError
    # ... but a floored value in the cache does not count as measured
    q = _problem(tmp_path)
    q.objective = "-1 * FoM"
    q._floors = q._derive_floors()
    assert q._floors                                                  # something can be floored
    q.observe_cached({**dict.fromkeys(("gain", "power"), 0.0), **q._floors, "FoM": 2.0})
    assert "FoM" in q._ever_measured
    assert not (set(q._floors) - {"FoM"}) & q._ever_measured


# -- several Maestro tests per campaign ----------------------------------------------------


def _multi_spec(tmp_path: Path, **over) -> dict:
    stb = tmp_path / "n_stb.scs"
    stb.write_text(_NETLIST)
    spec = _spec(tmp_path)
    spec["tests"] = [{"name": "stb", "netlist": str(stb)}]
    spec["maestro"] = {"source": "lib/cell", "test": "tran"}
    spec["measurements"] = [
        *spec["measurements"],
        {"name": "pm", "expr": "phase()", "floor": 0.0, "test": "stb"},
        {"name": "gbw", "expr": "bw()", "floor": 1.0, "test": "stb"},
    ]
    spec.update(over)
    return spec


def _multi(tmp_path: Path, **over) -> SpecProblem:
    return SpecProblem(spec=_multi_spec(tmp_path, **over), spectre_work_dir=tmp_path / "wd")


def test_tests_split_the_measurements_by_test_and_stage_each_netlist(tmp_path):
    p = _multi(tmp_path)
    assert [t.name for t in p._tests] == ["tran", "stb"] and p._multi
    assert set(p._tests[0].measure) == {"gain", "power", "FoM", "wave"}
    assert set(p._tests[1].measure) == {"pm", "gbw"}
    assert p._test_of["pm"] == "stb" and p._test_of["gain"] == "tran"   # default: the primary
    assert p.netlist_path == p._tests[0].run_path
    assert not _problem(tmp_path)._multi                                # no `tests:` -> one test


def test_multi_test_schema_errors(tmp_path):
    with pytest.raises(ValueError, match="not one of"):
        _multi(tmp_path, measurements=[{"name": "a", "expr": "1", "test": "nope"}])
    spec = _multi_spec(tmp_path)
    spec["tests"].append({"name": "stb", "netlist": spec["netlist"]})
    with pytest.raises(ValueError, match="defined twice"):
        SpecProblem(spec=spec, spectre_work_dir=tmp_path / "wd")
    spec = _multi_spec(tmp_path)
    spec["tests"] = [{"name": "tran", "netlist": spec["netlist"]}]    # clashes with the primary
    with pytest.raises(ValueError, match="defined twice"):
        SpecProblem(spec=spec, spectre_work_dir=tmp_path / "wd")
    for bad in ({"name": "a b", "netlist": "x"}, {"name": "ok"}):
        spec = _multi_spec(tmp_path)
        spec["tests"] = [bad]
        with pytest.raises(ValueError, match=r"bad test name|missing 'netlist'"):
            SpecProblem(spec=spec, spectre_work_dir=tmp_path / "wd")
    spec = _multi_spec(tmp_path)
    spec["tests"] = [{"name": "stb", "netlist": str(tmp_path / "absent.scs")}]
    with pytest.raises(FileNotFoundError):
        SpecProblem(spec=spec, spectre_work_dir=tmp_path / "wd")
    # a test needs measurements, and a measurement cannot read another test's metric
    spec = _multi_spec(tmp_path)
    spec["measurements"] = [m for m in spec["measurements"] if m.get("test") != "stb"]
    with pytest.raises(ValueError, match="test 'stb' has no measurements"):
        SpecProblem(spec=spec, spectre_work_dir=tmp_path / "wd")
    with pytest.raises(ValueError, match="measured on test 'tran'"):
        _multi(tmp_path, measurements=[{"name": "gain", "expr": "g()"},
                                       {"name": "pm", "expr": "gain + 1", "test": "stb"}])
    with pytest.raises(ValueError, match="cannot be combined"):
        _multi(tmp_path, extract="mod:fn")


def test_cache_version_tracks_every_test_netlist(tmp_path):
    spec = _multi_spec(tmp_path)
    a = SpecProblem(spec=spec, spectre_work_dir=tmp_path / "wd")
    (tmp_path / "n_stb.scs").write_text(_NETLIST + "// changed\n")   # only the extra test changes
    b = SpecProblem(spec=spec, spectre_work_dir=tmp_path / "wd")
    assert a.cache_version != b.cache_version


def _fake_simulate(monkeypatch, calls, *, no_output_for=()):
    """Stands in for spectre.simulate_netlists: one result per point, raw directory laid out as
    `<work_dir>/point_NNNN/point.raw` (like the real one) unless the test is in `no_output_for`."""
    def fake(netlist, params_list, *, work_dir, **kw):
        calls.append((Path(netlist).name, work_dir, len(params_list)))
        out = []
        for i in range(len(params_list)):
            if Path(netlist).name not in no_output_for:
                (Path(work_dir) / f"point_{i:04d}" / "point.raw").mkdir(parents=True,
                                                                        exist_ok=True)
            out.append(SimpleNamespace(ok=True, errors=[], metadata={}, data={}, warnings=[]))
        return out

    monkeypatch.setattr("bopac.spectre.simulate_netlists", fake)
    monkeypatch.setattr("bopac.spectre.raise_for_environment_error", lambda *a, **k: None)


class _EchoPool:
    """OCEAN stand-in: every measurement of the test being evaluated reads its test's tag."""

    def __init__(self, values):
        self.values, self.asked = values, []

    def evaluate(self, raw, measurements, order=None):
        self.asked.append(sorted(measurements))
        return {k: self.values.get(k, 1.0) for k in measurements}, set()


def test_each_point_is_simulated_once_per_test_and_the_metrics_are_merged(tmp_path, monkeypatch):
    p = _multi(tmp_path)
    p.objective = "-1 * FoM"
    p._floors = p._derive_floors()
    calls: list = []
    _fake_simulate(monkeypatch, calls)
    pool = _EchoPool({"gain": 2.0, "power": 0.5, "FoM": 1.5, "pm": 61.0, "gbw": 9e6})
    monkeypatch.setattr(p, "_get_pool", lambda: pool)
    points = [{"w_um": 4.0, "ratio": 1.5, "l_um": 0.1}, {"w_um": 5.0, "ratio": 1.5, "l_um": 0.1}]
    out = p.evaluate_batch(points)
    assert [c[0] for c in calls] == ["netlist.scs", "netlist_stb.scs"] or [
        c[0] for c in calls] == ["n.scs", "n_stb.scs"]                  # one pass per test
    assert calls[0][1] != calls[1][1] and calls[1][1].name == "t_stb"   # separate work dirs
    assert all(c[2] == 2 for c in calls)
    assert out[0] == {"gain": 2.0, "power": 0.5, "FoM": 1.5, "wave": 1.0, "pm": 61.0,
                      "gbw": 9e6}                                       # one dict, both tests
    assert sorted(["pm", "gbw"]) in pool.asked and ["FoM", "gain", "power", "wave"] in pool.asked
    # the single-point path also runs every test (it used to run the primary only)
    calls.clear()
    one = p.evaluate({"w_um": 4.0, "ratio": 1.5, "l_um": 0.1})
    assert one is not None and "pm" in one and len(calls) == 2


def test_a_test_without_output_only_floors_its_own_metrics(tmp_path, monkeypatch):
    p = _multi(tmp_path)
    p.objective = "-1 * FoM"
    p._floors = p._derive_floors()
    _fake_simulate(monkeypatch, [], no_output_for=("n_stb.scs", "netlist_stb.scs"))
    monkeypatch.setattr(p, "_get_pool", lambda: _EchoPool({"gain": 2.0, "power": 0.5, "FoM": 1.5}))
    (out,) = p.evaluate_batch([{"w_um": 4.0, "ratio": 1.5, "l_um": 0.1}])
    assert out is not None and out["gain"] == 2.0           # the primary test still counts
    assert "pm" not in out or out["pm"] == p._floors["pm"]  # the dead test reports its floors
    assert p.last_nil == ["gbw", "pm"]
    # no test produced anything: abandoned
    q = SpecProblem(spec=_multi_spec(tmp_path), spectre_work_dir=tmp_path / "wd_none")
    q.objective = "-1 * FoM"
    q._floors = q._derive_floors()
    _fake_simulate(monkeypatch, [], no_output_for=(
        "n.scs", "n_stb.scs", "netlist.scs", "netlist_stb.scs"))
    monkeypatch.setattr(q, "_get_pool", lambda: _EchoPool({}))
    assert q.evaluate_batch([{"w_um": 4.0, "ratio": 1.5, "l_um": 0.1}]) == [None]


def test_the_never_measured_error_names_the_failing_tests(tmp_path):
    p = _multi(tmp_path)
    p.objective = "-1 * FoM"
    p._floors = p._derive_floors()
    p._n_clean = 0
    p._test_unclean["stb"] = 7
    dead: dict[str, float | None] = dict.fromkeys(
        ("gain", "power", "FoM", "wave", "pm", "gbw"))

    def run_many():
        for _ in range(100):
            p._finalize(dead, set())

    with pytest.raises(SpecError, match=r"\(failing: stb\)"):
        run_many()

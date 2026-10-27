"""The board's New tab, driven through Dash's own callback endpoint
(tests/_dash_driver.py): load a config, live preview + validation, save and the
sync gate, gm/ID conversion, test point and launch (launcher faked)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import yaml

import bopac.board.app as board_app
from _dash_driver import DashDriver
from bopac import draft as dr
from bopac import launch as bl
from bopac.board.pages import new as page
from test_draft import _GM_NETLIST, _fake_import


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.setenv("BOPAC_ROOT", str(tmp_path))
    monkeypatch.delenv("BOPAC_ALLOW_LAUNCH", raising=False)
    imp = _fake_import(tmp_path)
    d = dr.initial_draft(imp, tmp_path)
    d.objective_metric, d.objective_dir = "gain", "max"
    next(m for m in d.measurements if m.name == "gain").floor = -100.0
    d.constraints = [dr.Constraint("cur", "<=", 0.01)]
    dr.save(d, tmp_path)  # configs/demo.yaml, written by the tool
    return tmp_path, DashDriver(board_app.app)


def _setting_wild():
    return {"new-set": [({"kind": "new-set", "key": x.key}, None) for x in dr.SETTINGS]}


def _populate(drv, existing="demo.yaml"):
    dep = drv.find("new-ctx")
    return drv.call(dep, {"new-existing.value": existing}, wildcards=_setting_wild(),
                    trigger="new-load.n_clicks")


def _form(pop: dict, **override) -> dict:
    """Form values (by 'id.prop') as the browser would hold them after `_populate`."""
    v = {
        "new-ctx.data": pop["new-ctx.data"], "new-name.value": pop["new-name.value"],
        "new-params.data": pop["new-params.data"], "new-fingers.data": pop["new-fingers.data"],
        "new-gmid.data": pop["new-gmid.data"], "new-meas.data": pop["new-meas.data"],
        "new-cons.data": pop["new-cons.data"], "new-obj-metric.value": pop["new-obj-metric.value"],
        "new-obj-dir.value": pop["new-obj-dir.value"],
        "new-obj-fn.value": pop["new-obj-fn.value"], "new-vdd.value": pop["new-vdd.value"],
        "new-vdsfrac.value": pop["new-vdsfrac.value"], "new-wmin.value": pop["new-wmin.value"],
        "new-wmax.value": pop["new-wmax.value"], "new-bump.data": 0,
        "new-preset-changed.data": [],
        "__pop__": pop,  # the settings widgets hold what the load put there (see `_preview`)
    }
    v.update(override)
    return v


def _preview(drv, values):
    wild = _setting_wild()
    if "__pop__" in values:  # as in the browser: the widgets carry the loaded settings
        wild = {"new-set": [({"kind": "new-set", "key": x.key}, v) for x, v in
                            zip(dr.SETTINGS, _setting_values(values["__pop__"]), strict=True)]}
    return drv.call(drv.find("new-issues"), values, wildcards=wild, trigger="new-params.data")


def test_page_is_disabled_off_loopback(env, monkeypatch):
    import dash_bootstrap_components as dbc

    monkeypatch.setenv("HOST", "0.0.0.0")
    assert isinstance(page.layout(), dbc.Alert)
    monkeypatch.setenv("HOST", "127.0.0.1")
    assert not isinstance(page.layout(), dbc.Alert)


def test_load_existing_fills_every_table(env):
    root, drv = env
    pop = _populate(drv)
    assert pop["new-name.value"] == "demo"
    names = [r["name"] for r in pop["new-params.data"]]
    # a loaded config lists searched parameters first, then derived, then fixed
    assert names == ["wf_n_um", "l_n_um", "vc", "c_fF", "nf_n", "wireopt"]
    # a measurement the importer could not translate is disabled -> not in the file
    assert {r["name"] for r in pop["new-meas.data"]} == {"gain", "cur"}
    assert pop["new-cons.data"] == [{"metric": "cur", "op": "<=", "bound": "0.01", "fn": ""}]
    assert (pop["new-obj-metric.value"], pop["new-obj-dir.value"]) == ("gain", "max")
    # a dropdown drops a value that is not among its options: they must arrive together
    assert pop["new-obj-metric.value"] in {o["value"] for o in pop["new-obj-metric.options"]}
    assert pop["new-source-msg.children"]["props"]["color"] == "info"
    assert pop["new-schem.src"] == ""  # no schematic.png next to this netlist
    (root / "specs" / "demo" / "schematic.png").write_bytes(b"\x89PNG fake")
    assert _populate(drv)["new-schem.src"].startswith("data:image/png;base64,")


def test_live_preview_validates_and_gates_save_test_launch(env):
    _root, drv = env
    out = _preview(drv, _form(_populate(drv)))
    # saved file == form (the tool wrote it): everything enabled
    assert "matches the form" in out["new-sync.children"]
    assert out["new-save.disabled"] is False and out["new-test.disabled"] is False
    assert out["new-launch.disabled"] is False and out["new-deep.disabled"] is False
    assert out["new-yaml.children"].startswith(dr.HEADER)
    assert {o["value"] for o in out["new-obj-metric.options"]} == {"gain", "cur"}
    assert {o["value"] for o in out["new-cons.dropdown"]["metric"]["options"]} == {"gain", "cur"}


def test_edit_makes_the_form_diverge_and_disables_test_and_launch(env):
    _root, drv = env
    pop = _populate(drv)
    params = [dict(r) for r in pop["new-params.data"]]
    params[0]["hi"] = 5.0  # an edit not yet saved
    out = _preview(drv, _form(pop, **{"new-params.data": params}))
    assert "differs" in out["new-sync.children"]
    assert out["new-save.disabled"] is False
    assert out["new-test.disabled"] is True and out["new-launch.disabled"] is True


def test_errors_disable_save_and_are_listed(env):
    _root, drv = env
    pop = _populate(drv)
    params = [dict(r) for r in pop["new-params.data"]]
    params[0].update(lo=10.0, hi=1.0)  # lower above upper
    out = _preview(drv, _form(pop, **{"new-params.data": params}))
    assert out["new-save.disabled"] is True
    assert "below upper" in json.dumps(out["new-issues.children"])


def test_save_roundtrip_refuses_hand_written_and_needs_overwrite(env):
    root, drv = env
    pop = _populate(drv)
    save = drv.find("new-save-msg")

    def do(**kw):
        return drv.call(save, _form(pop, **kw), trigger="new-save.n_clicks",
                        wildcards=_setting_wild())

    out = do(**{"new-overwrite.value": False})
    assert "already exists" in json.dumps(out["new-save-msg.children"])
    out = do(**{"new-overwrite.value": True})
    assert "Saved configs/demo.yaml" in json.dumps(out["new-save-msg.children"])
    assert out["new-bump.data"] == 1
    (root / "configs" / "hand.yaml").write_text("# my comments\nproblem: spec\n")
    out = drv.call(save, _form(pop, **{"new-name.value": "hand", "new-overwrite.value": True}),
                   trigger="new-save.n_clicks", wildcards=_setting_wild())
    assert "not created by this tool" in json.dumps(out["new-save-msg.children"])
    assert (root / "configs" / "hand.yaml").read_text().startswith("# my comments")


def test_convert_to_gmid_through_the_form(env):
    root, drv = env
    (root / "specs" / "demo" / "netlist.scs").write_text(_GM_NETLIST)  # has wf_n_um / nf_n / l_n_um
    (root / "lut").mkdir()
    (root / "lut" / "n.h5").write_text("")
    pop = _populate(drv)
    conv = drv.find("new-convert-msg")
    form = _form(pop, **{"new-convert-target.value": "wf_n_um", "new-lut.value": "lut/n.h5"})
    out = drv.call(conv, form, wildcards=_setting_wild(), trigger="new-convert.n_clicks")
    assert "Converted" in json.dumps(out["new-convert-msg.children"])
    names = {r["name"] for r in out["new-params.data"]}
    assert {"gmid_n", "i_n"} <= names and "wf_n_um" not in names and "nf_n" not in names
    assert out["new-fingers.data"] == [
        {"total": "w_n_um", "wf": "wf_n_um", "nf": "nf_n", "um": "1"}]
    assert out["new-gmid.data"][0]["lut"] == "lut/n.h5"
    # nothing selected -> a warning, tables untouched
    out = drv.call(conv, _form(pop, **{"new-params.selected_rows": []}), wildcards=_setting_wild(),
                   trigger="new-convert.n_clicks")
    assert "Choose" in json.dumps(out["new-convert-msg.children"])


def test_editing_a_gmid_group_adds_the_parameters_it_names(env):
    _root, drv = env
    pop = _populate(drv)
    groups = [{"name": "n", "width": "w_n_um", "current": "2*i_tail", "gmid": "gmid_n",
               "l": "l_n_um", "unit": "uA"}]
    out = drv.call(
        drv.find("new-gmid-msg"), _form(pop, **{"new-gmid.data": groups}),
        wildcards=_setting_wild(), trigger="new-gmid.data")
    rows = {r["name"]: r for r in out["new-params.data"]}
    assert rows["i_tail"]["scale"] == "log" and "gmid_n" in rows
    assert "i_tail" in json.dumps(out["new-gmid-msg.children"])


def test_test_point_and_launch_use_the_saved_config(env, monkeypatch):
    _root, drv = env
    calls = []

    def fake_launch(req, r):
        calls.append(req)
        log = r / "runs" / "launch_x.log"
        log.parent.mkdir(exist_ok=True)
        log.write_text("hello\n")
        return bl.Job(id="x", created="c", config=req.config, args=[], host=None,
                      submit_host="h", pid=1, log=str(log))

    monkeypatch.setattr(bl, "launch", fake_launch)
    out = drv.call(
        drv.find("new-eval-job"), {"new-name.value": "demo"}, trigger="new-test.n_clicks")
    assert out["new-eval-job.data"] == {"id": "x", "json": "runs/new_eval_demo.json"}
    assert calls[0].eval_only and calls[0].config == "demo.yaml"

    out = drv.call(
        drv.find("new-launch-msg", input_id="new-launch"),
        {"new-name.value": "demo", "new-host.value": "__this__"}, trigger="new-launch.n_clicks")
    assert "Launched" in json.dumps(out["new-launch-msg.children"])
    assert calls[-1].config == "demo.yaml" and not calls[-1].eval_only and calls[-1].host is None


def test_eval_result_table_with_and_without_reference():
    res = {"ok": True, "metrics": {"gain": 20.0, "cur": 0.004}, "reference": {"gain": 20.1},
           "match": {"gain": True}}
    view = str(page.eval_view(res))
    assert "gain" in view and "match" in view and "Maestro" in view
    res2 = {"ok": True, "metrics": {"gain": 20.0}, "reference": {}, "match": {}}
    assert "Not compared with Maestro" in str(page.eval_view(res2))


def test_form_cell_parsing():
    assert page._f("") is None and page._f("abc") is None and page._f("1e3") == 1000.0
    assert page._f(float("inf")) is None


def _ids(component) -> list:
    """Every `id` in a Dash component tree."""
    found = []
    stack = [component]
    while stack:
        c = stack.pop()
        if isinstance(c, (list, tuple)):
            stack.extend(c)
            continue
        cid = getattr(c, "id", None)
        if cid is not None:
            found.append(json.dumps(cid, sort_keys=True) if isinstance(cid, dict) else cid)
        kids = getattr(c, "children", None)
        if kids is not None and not isinstance(kids, str):
            stack.append(kids)  # a list, or a single child component
    return found


def test_no_duplicate_component_ids_on_the_new_and_launch_pages(env):
    from bopac.board.pages import launch as launch_page

    for layout in (page.layout(), launch_page.layout()):
        ids = _ids(layout)
        assert len(ids) > 10
        assert len(ids) == len(set(ids)), sorted({i for i in ids if ids.count(i) > 1})


def test_preview_offers_wf_parameters_for_gmid_conversion(env):
    _root, drv = env
    out = _preview(drv, _form(_populate(drv)))
    assert [o["value"] for o in out["new-convert-target.options"]] == ["wf_n_um"]


def _fake_import_named(root, name):
    imp = _fake_import(root / "scratch_import")  # files live in a private dir
    imp.name = name
    return imp


def _import_call(drv, **values):
    base = {"new-lib.value": "lib", "new-cell.value": "cell", "new-test-name.value": None,
            "new-port.value": 65358, "new-import-name.value": None}
    return drv.call(drv.find("new-ctx"), {**base, **values}, wildcards=_setting_wild(),
                    trigger="new-import.n_clicks")


def test_import_failures_are_reported_not_a_500(env, monkeypatch):
    """Every way an import can fail must come back as a message (a bad return shape
    from the failure path once turned into an HTTP 500 that hid the real error)."""
    from bopac import new as bnew

    _root, drv = env
    out = _import_call(drv, **{"new-lib.value": None})
    assert "Fill in" in json.dumps(out["new-source-msg.children"])

    out = _import_call(drv, **{"new-port.value": None})  # int(None)
    assert out["new-source-msg.children"]["props"]["color"] == "danger"

    def boom(*a, **k):
        raise bnew.SpecDirExistsError("specs/cell exists -- pick another name")

    monkeypatch.setattr(bnew, "fetch_maestro", boom)
    out = _import_call(drv)
    msg = json.dumps(out["new-source-msg.children"])
    assert "pick another name" in msg and "danger" in msg

    def unreachable(*a, **k):
        raise ConnectionError("bridge not reachable on port 65358")

    monkeypatch.setattr(bnew, "fetch_maestro", unreachable)
    assert "not reachable" in json.dumps(_import_call(drv)["new-source-msg.children"])


def test_import_name_defaults_to_the_cell(env, monkeypatch):
    from bopac import new as bnew

    root, drv = env
    seen = {}

    def fake(lib, cell, *, name, **kw):
        seen["name"] = name
        return _fake_import_named(root, name)

    monkeypatch.setattr(bnew, "fetch_maestro", fake)
    out = _import_call(drv, **{"new-cell.value": "tb_x"})
    assert seen["name"] == "tb_x" and out["new-name.value"] == "tb_x"
    assert out["new-source-msg.children"]["props"]["color"] == "success"


_MOS_NETLIST = """\
simulator lang=spectre
parameters wf_n_um=1 nf_n=4 l_n_um=0.1 vc=0.5 c_fF=100 wireopt=3
N1 (d g s b) nfet w=wf_n_um*1u l=l_n_um*1u
P1 (d g v v) pfet w=2u l=0.1u
dcOpInfo info what=oppoint where=rawfile
saveOptions options save=allpub
"""


def test_add_operating_points_button(env):
    root, drv = env
    (root / "specs" / "demo" / "netlist.scs").write_text(_MOS_NETLIST)
    pop = _populate(drv)
    op = drv.find("new-op-msg")
    out = drv.call(op, _form(pop, **{"new-op-fields.value": ["region", "gmid"]}),
                   wildcards=_setting_wild(), trigger="new-add-op.n_clicks")
    names = {r["name"] for r in out["new-meas.data"]}
    assert {"region_N1", "region_P1", "gmid_N1", "gmid_P1"} <= names
    assert "satmargin_N1" not in names  # only the chosen fields
    assert "Added 4" in json.dumps(out["new-op-msg.children"])
    # pressing it again adds nothing new
    again = drv.call(op, _form(pop, **{"new-op-fields.value": ["region", "gmid"],
                                       "new-meas.data": out["new-meas.data"]}),
                     wildcards=_setting_wild(), trigger="new-add-op.n_clicks")
    assert "Nothing new" in json.dumps(again["new-op-msg.children"])
    # and the preview shows the new rows as valid (no errors, floors not needed)
    prev = _preview(drv, _form(pop, **{"new-meas.data": out["new-meas.data"]}))
    assert prev["new-save.disabled"] is False


def test_add_operating_points_needs_no_oppoint_netlist(env):
    root, drv = env
    (root / "specs" / "demo" / "netlist.scs").write_text(
        _MOS_NETLIST.replace("dcOpInfo info what=oppoint where=rawfile", ""))
    pop = _populate(drv)
    out = drv.call(drv.find("new-op-msg"), _form(pop, **{"new-op-fields.value": ["region"]}),
                   wildcards=_setting_wild(), trigger="new-add-op.n_clicks")
    msg = json.dumps(out["new-op-msg.children"])
    assert "Added 2" in msg and "warning" not in msg  # the run adds the analysis by itself


def test_eval_view_lists_what_was_not_measured():
    res = {"ok": True, "metrics": {"gain": 1.0}, "reference": {}, "match": {},
           "not_measured": ["region_N1", "gmid_N1"]}
    assert "Not measured at this point (2): region_N1, gmid_N1" in str(page.eval_view(res))


def test_combine_fingers_through_the_form(env):
    _root, drv = env
    pop = _populate(drv)
    # the preview offers the likely variables first, and picking wf suggests its nf
    prev = _preview(drv, _form(pop))
    assert prev["new-split-wf.options"][0]["value"] == "wf_n_um"
    assert prev["new-split-nf.options"][0]["value"] == "nf_n"
    sug = drv.call(drv.find("new-split-nf"), {"new-split-wf.value": "wf_n_um",
                                              "new-params.data": pop["new-params.data"]})
    assert sug["new-split-nf.value"] == "nf_n"

    comb = drv.find("new-split-msg")
    pair = {"new-split-wf.value": "wf_n_um", "new-split-nf.value": "nf_n"}
    out = drv.call(comb, _form(pop, **pair, **{"new-split-um.value": None}),
                   wildcards=_setting_wild(), trigger="new-split.n_clicks")
    names = {r["name"] for r in out["new-params.data"]}
    assert "w_n_um" in names and "wf_n_um" not in names and "nf_n" not in names
    # the loaded config remembers Maestro's values (wf 1.0 um x 4): target finger = 1.0 um
    assert out["new-fingers.data"] == [
        {"total": "w_n_um", "wf": "wf_n_um", "nf": "nf_n", "um": "1"}]
    assert "Combined" in json.dumps(out["new-split-msg.children"])
    # an explicit target finger width is kept
    out = drv.call(comb, _form(pop, **pair, **{"new-split-um.value": 0.5}),
                   wildcards=_setting_wild(), trigger="new-split.n_clicks")
    assert out["new-fingers.data"][0]["um"] == "0.5"
    # nothing chosen / a bad pair -> a warning, tables untouched
    out = drv.call(comb, _form(pop, **{"new-split-wf.value": None}), wildcards=_setting_wild(),
                   trigger="new-split.n_clicks")
    assert "Choose" in json.dumps(out["new-split-msg.children"]) and "new-params.data" not in out
    same = {"new-split-wf.value": "wf_n_um", "new-split-nf.value": "wf_n_um"}
    out = drv.call(comb, _form(pop, **same), wildcards=_setting_wild(),
                   trigger="new-split.n_clicks")
    assert "different" in json.dumps(out["new-split-msg.children"])


def test_constraint_operator_through_the_form_and_a_reload(env):
    _root, drv = env
    pop = _populate(drv)
    # constrain log(gain): a constraint row with the `log` operator, bound in gain's own units
    cons = [{"metric": "gain", "op": ">=", "bound": 10.0, "fn": "log"},
            {"metric": "cur", "op": "<=", "bound": 0.01, "fn": ""}]
    form = _form(pop, **{"new-cons.data": cons, "new-obj-fn.value": ""})
    prev = _preview(drv, form)
    yaml_text = prev["new-yaml.children"]
    assert "log_gain" in yaml_text and "log(gain)" in yaml_text
    assert f"log_gain >= {math.log(10.0):.10g}" in yaml_text
    assert {o["value"] for o in prev["new-cons.dropdown"]["fn"]["options"]} >= {"", "log", "db20"}
    assert prev["new-save.disabled"] is False
    # save, then load it back: the operator is an operator again, the bound in gain's units
    sv = drv.call(drv.find("new-save-msg"), {**form, "new-overwrite.value": True},
                  wildcards=_setting_wild(), trigger="new-save.n_clicks")
    assert "Saved" in json.dumps(sv["new-save-msg.children"])
    back = _populate(drv)
    assert back["new-cons.data"][0]["fn"] == "log"
    assert float(back["new-cons.data"][0]["bound"]) == pytest.approx(10.0, rel=1e-9)
    assert {r["name"] for r in back["new-meas.data"]} == {"gain", "cur"}  # derived one folded away
    # an objective operator
    obj = drv.call(drv.find("new-issues"), _form(back, **{"new-obj-fn.value": "db20",
                                                          "new-obj-metric.value": "gain"}),
                   wildcards=_setting_wild(), trigger="new-obj-fn.value")
    assert "db20_gain" in obj["new-yaml.children"]
    assert "objective:" in obj["new-yaml.children"]


def test_a_bound_outside_the_operators_domain_is_an_error_in_the_preview(env):
    _root, drv = env
    pop = _populate(drv)
    cons = [{"metric": "gain", "op": ">=", "bound": -1.0, "fn": "log"}]
    prev = _preview(drv, _form(pop, **{"new-cons.data": cons}))
    assert prev["new-save.disabled"] is True
    assert "outside the domain of log()" in json.dumps(prev["new-issues.children"])


def test_selected_and_edited_cells_keep_readable_text():
    """The default selected-cell highlight left dim text on a gray ground; the tables must
    state a light text colour for the active / selected / editing states explicitly."""
    t = page._table("x", [{"id": "a", "name": "a"}])
    states = {r["if"]["state"]: r for r in t.style_data_conditional if "state" in r.get("if", {})}
    for st in ("active", "selected"):
        assert states[st]["color"].lower() in ("#f2f4f8", "#ffffff")
        assert states[st]["backgroundColor"] != states[st]["color"]
    css = " ".join(r["selector"] + r["rule"] for r in t.css)
    assert ".focused" in css and "input.dash-cell-value" in css
    assert t.style_cell["textAlign"] == "left"
    assert "row_selectable" not in t.to_plotly_json()["props"]  # no confusing row radio buttons


def test_combine_clears_its_selections_and_stops_offering_the_pair(env):
    """Once wf/nf are combined they must not stay selected, nor be offered again (nor the
    new total) -- regardless of whether the dropdown would clear a stale value on its own."""
    _root, drv = env
    pop = _populate(drv)
    pair = {"new-split-wf.value": "wf_n_um", "new-split-nf.value": "nf_n"}
    out = drv.call(drv.find("new-split-msg"), _form(pop, **pair, **{"new-split-um.value": 0.5}),
                   wildcards=_setting_wild(), trigger="new-split.n_clicks")
    assert out["new-split-wf.value"] is None and out["new-split-nf.value"] is None
    assert out["new-split-um.value"] is None
    after = _form(pop, **{"new-params.data": out["new-params.data"],
                          "new-fingers.data": out["new-fingers.data"]})
    prev = _preview(drv, after)
    split_offered = {o["value"] for k in ("new-split-wf.options", "new-split-nf.options")
                     for o in prev[k]}
    assert not split_offered & {"wf_n_um", "nf_n", "w_n_um"}   # a split pair is never re-offered
    convert_offered = {o["value"] for o in prev["new-convert-target.options"]}
    assert "w_n_um" in convert_offered                          # ... but its total can be converted
    assert not convert_offered & {"wf_n_um", "nf_n"}
    # a failed combine leaves the selections alone (so the user can fix them)
    bad = drv.call(drv.find("new-split-msg"), _form(pop, **{"new-split-wf.value": "wf_n_um",
                                                           "new-split-nf.value": None}),
                   wildcards=_setting_wild(), trigger="new-split.n_clicks")
    assert "new-split-wf.value" not in bad and "Choose" in json.dumps(bad["new-split-msg.children"])


def test_convert_clears_the_chosen_device(env):
    root, drv = env
    (root / "specs" / "demo" / "netlist.scs").write_text(_GM_NETLIST)
    (root / "lut").mkdir()
    (root / "lut" / "n.h5").write_text("")
    pop = _populate(drv)
    chosen = {"new-convert-target.value": "wf_n_um", "new-lut.value": "lut/n.h5"}
    out = drv.call(drv.find("new-convert-msg"), _form(pop, **chosen),
                   wildcards=_setting_wild(), trigger="new-convert.n_clicks")
    assert out["new-convert-target.value"] is None
    prev = _preview(drv, _form(pop, **{"new-params.data": out["new-params.data"],
                                       "new-fingers.data": out["new-fingers.data"],
                                       "new-gmid.data": out["new-gmid.data"]}))
    assert "wf_n_um" not in {o["value"] for o in prev["new-convert-target.options"]}


def test_confirmations_dismiss_themselves_but_problems_stay():
    assert page._alert("done", "success").duration == 3500
    assert page._alert("note", "info").duration == 6000
    for color in ("warning", "danger"):
        a = page._alert("read me", color)
        assert a.duration is None and a.dismissable is True  # stays until closed


def _reload_call(drv, pop, **override):
    values = _form(pop, **{"new-port.value": 65358, **override})
    return drv.call(drv.find("new-ctx"), values, wildcards=_setting_wild(),
                    trigger="new-reload.n_clicks")


def test_reload_from_maestro_keeps_edits_and_adds_what_is_new(env, monkeypatch):
    from bopac import new as bnew
    from test_draft import _reloaded_import

    _root, drv = env
    pop = _populate(drv)
    params = [dict(r) for r in pop["new-params.data"]]
    for r in params:
        if r["name"] == "wf_n_um":
            r["hi"], r["note"] = 7.77, "keep me"  # edits made before the reload
    seen = {}

    def fake_fetch(lib, cell, *, name, port, test, root, force, **kw):
        seen.update(lib=lib, cell=cell, name=name, test=test, force=force, port=port)
        imp = _reloaded_import(root)
        (root / "specs" / name / "netlist.scs").write_text(imp.netlist_text)  # the new export
        return imp

    monkeypatch.setattr(bnew, "fetch_maestro", fake_fetch)
    out = _reload_call(drv, pop, **{"new-params.data": params})
    # reloads the config's own testbench into its own spec directory, replacing its files
    assert seen == {"lib": "lib", "cell": "cell", "name": "demo", "test": "t1", "force": True,
                    "port": 65358}
    rows = {r["name"]: r for r in out["new-params.data"]}
    assert rows["wf_n_um"]["hi"] == "7.77" and rows["wf_n_um"]["note"] == "keep me"  # edits kept
    assert "c_new_fF" in rows                                                       # new variable
    meas = {r["name"] for r in out["new-meas.data"]}
    assert {"extra_out", "region_N1", "gmid_N1"} <= meas                            # new outputs
    msg = json.dumps(out["new-source-msg.children"])
    assert "netlist changed" in msg and "1 new variable" in msg and "3 new operating-point" in msg
    assert out["new-name.value"] == "demo"


def test_reload_failures_are_messages_not_errors(env, monkeypatch):
    from bopac import new as bnew

    _root, drv = env
    # nothing loaded yet
    out = drv.call(drv.find("new-ctx"), {"new-port.value": 65358}, wildcards=_setting_wild(),
                   trigger="new-reload.n_clicks")
    assert "Import or load a config first" in json.dumps(out["new-source-msg.children"])
    pop = _populate(drv)

    def unreachable(*a, **k):
        raise ConnectionError("bridge not reachable on port 65358")

    monkeypatch.setattr(bnew, "fetch_maestro", unreachable)
    out = _reload_call(drv, pop)
    assert "not reachable" in json.dumps(out["new-source-msg.children"])
    # a config that does not know its Maestro source asks for it
    ctx = dict(pop["new-ctx.data"], source="", test="")
    out = _reload_call(drv, pop, **{"new-ctx.data": ctx})
    assert "does not record" in json.dumps(out["new-source-msg.children"])
    inputs = {"new-ctx.data": ctx, "new-lib.value": "l", "new-cell.value": "c"}
    out = _reload_call(drv, pop, **inputs)
    assert "not reachable" in json.dumps(out["new-source-msg.children"])  # falls back to the inputs


def _collect(component, kind):
    """Every component of type `kind` in a Dash tree."""
    out, stack = [], [component]
    while stack:
        c = stack.pop()
        if isinstance(c, (list, tuple)):
            stack.extend(c)
            continue
        if isinstance(c, kind):
            out.append(c)
        kids = getattr(c, "children", None)
        if kids is not None and not isinstance(kids, str):
            stack.append(kids)
    return out


def test_every_new_tab_button_has_a_hover_tip_on_a_wrapper(env):
    import dash_bootstrap_components as dbc

    layout = page.layout()
    buttons = [b.id for b in _collect(layout, dbc.Button)]
    tips = {t.id: t.target for t in _collect(layout, dbc.Tooltip)}
    assert buttons and not [b for b in buttons if b not in page._TIPS], (
        "a button was added without a tip -- add it to _TIPS")
    for b in buttons:
        assert tips[f"{b}-tip"] == f"{b}-wrap"  # the tip hangs off the wrapper, not the button
    wrappers = {w.id for w in _collect(layout, page.html.Span) if getattr(w, "id", None)}
    assert {f"{b}-wrap" for b in buttons} <= wrappers


def _text(children) -> str:
    return json.dumps(children)


def test_disabled_buttons_say_why(env):
    _root, drv = env
    # nothing loaded: everything that needs a config explains that
    out = drv.call(drv.find("new-issues"), {"new-ctx.data": None}, wildcards=_setting_wild(),
                   trigger="new-ctx.data")
    for b in ("save", "test", "launch", "deep"):
        assert "import from Maestro or load a config first" in _text(out[f"new-{b}-tip.children"])
    # a saved, unchanged config: nothing disabled, so the tips only say what the button does
    pop = _populate(drv)
    out = _preview(drv, _form(pop))
    assert out["new-test.disabled"] is False
    assert "Disabled" not in _text(out["new-test-tip.children"])
    assert "Run ONE Spectre" in _text(out["new-test-tip.children"])
    # edited but not saved -> test / launch say so, save does not need a reason
    params = [dict(r) for r in pop["new-params.data"]]
    params[0]["hi"] = 5.0
    out = _preview(drv, _form(pop, **{"new-params.data": params}))
    assert "differs from the saved file" in _text(out["new-test-tip.children"])
    assert "differs from the saved file" in _text(out["new-launch-tip.children"])
    assert "Disabled" not in _text(out["new-save-tip.children"])
    # a validation error disables save, and the tip names the problem
    params[0].update(lo=10.0, hi=1.0)
    out = _preview(drv, _form(pop, **{"new-params.data": params}))
    assert "problem(s) to fix first" in _text(out["new-save-tip.children"])
    assert "below upper" in _text(out["new-save-tip.children"])
    assert "problem(s) to fix first" in _text(out["new-test-tip.children"])
    # an unsaved name: run buttons ask for a save
    out = _preview(drv, _form(pop, **{"new-name.value": "brand_new"}))
    assert "not saved yet" in _text(out["new-test-tip.children"])
    out = _preview(drv, _form(pop, **{"new-name.value": ""}))
    assert "enter a config name" in _text(out["new-deep-tip.children"])


def test_launch_page_stop_tip_explains_why_it_is_disabled():
    import bopac.board.app  # noqa: F401
    from bopac.board.pages import launch as launch_page

    assert "Disabled" not in launch_page._stop_tip(True)
    assert "no longer running" in launch_page._stop_tip(False)
    assert "cannot be reached" in launch_page._stop_tip(None)


def test_combine_then_convert_the_combined_width_through_the_form(env):
    root, drv = env
    (root / "specs" / "demo" / "netlist.scs").write_text(_GM_NETLIST)
    (root / "lut").mkdir()
    (root / "lut" / "n.h5").write_text("")
    pop = _populate(drv)
    pair = {"new-split-wf.value": "wf_n_um", "new-split-nf.value": "nf_n"}
    comb = drv.call(drv.find("new-split-msg"), _form(pop, **pair), wildcards=_setting_wild(),
                    trigger="new-split.n_clicks")
    after = {
        "new-params.data": comb["new-params.data"],
        "new-fingers.data": comb["new-fingers.data"],
    }
    prev = _preview(drv, _form(pop, **after))
    assert [o["value"] for o in prev["new-convert-target.options"]] == ["w_n_um"]
    conv = drv.call(drv.find("new-convert-msg"),
                    _form(pop, **after, **{"new-convert-target.value": "w_n_um",
                                           "new-lut.value": "lut/n.h5"}),
                    wildcards=_setting_wild(), trigger="new-convert.n_clicks")
    assert "finger split kept" in json.dumps(conv["new-convert-msg.children"])
    names = {r["name"] for r in conv["new-params.data"]}
    assert {"gmid_n", "i_n"} <= names and "w_n_um" not in names
    assert [r["total"] for r in conv["new-fingers.data"]] == ["w_n_um"]  # split kept
    assert conv["new-gmid.data"][0]["width"] == "w_n_um"
    assert conv["new-convert-target.value"] is None


# -- run settings: grouped widgets, dropdowns for choices -------------------------------------

def _setting_values(populated: dict) -> list:
    """The per-setting widget values a populate response carries, in SETTINGS order."""
    got = {}
    for k, v in populated.items():
        if k.endswith(".value") and k.startswith("{"):
            got[json.loads(k.rsplit(".value", 1)[0])["key"]] = v
    return [got[x.key] for x in dr.SETTINGS]


def _wild(**values):
    """Settings widget values by key (everything else unset)."""
    return {"new-set": [({"kind": "new-set", "key": x.key}, values.get(x.key, ""))
                        for x in dr.SETTINGS]}


def test_run_settings_are_grouped_and_choices_are_dropdowns(env):
    import dash_bootstrap_components as dbc
    from dash import dcc

    layout = page.layout()
    acc = _collect(layout, dbc.Accordion)
    assert len(acc) == 1
    titles = [i.title for i in reversed(_collect(acc[0], dbc.AccordionItem))]  # document order
    assert [t.rsplit(" (", 1)[0] for t in titles] == list(dr.SETTING_GROUPS)
    widgets = {}
    for c in _collect(acc[0], (dbc.Input, dcc.Dropdown)):
        widgets[c.id["key"]] = c
    assert set(widgets) == {x.key for x in dr.SETTINGS}                 # one widget per setting
    for x in dr.SETTINGS:
        w = widgets[x.key]
        if x.kind in ("choice", "bool"):
            assert isinstance(w, dcc.Dropdown), x.key
            assert w.options[0]["value"] == "" and "default" in w.options[0]["label"]
            offered = {o["value"] for o in w.options[1:]}
            assert offered == ({"true", "false"} if x.kind == "bool" else set(x.choices))
        elif x.kind == "list":  # parameter names as removable boxes
            assert isinstance(w, dcc.Dropdown) and w.multi, x.key
        else:
            assert isinstance(w, dbc.Input), x.key
    for key in ("bo.acqf", "bo.kernel", "spectre_mode", "bo.dropout.validity"):
        assert isinstance(widgets[key], dcc.Dropdown)                    # the ones asked for
    assert [x for x in dr.SETTINGS if x.kind in ("choice", "bool") and not x.help] == []


def test_settings_flow_into_the_preview_and_conflicts_block_saving(env):
    _root, drv = env
    pop = _populate(drv)
    prev = drv.call(
        drv.find("new-issues"), _form(pop), trigger="new-params.data",
        wildcards=_wild(**{"bo.strategy": "dropout", "bo.dropout.validity": "gp",
                           "bo.dropout.fill": "random", "cache": "false", "spectre_mode": "mx",
                           "viz.record_every": 5, "trials": 25}))
    text = prev["new-yaml.children"]
    cfg = yaml.safe_load(text)
    assert cfg["trials"] == 25 and cfg["cache"] is False and cfg["spectre_mode"] == "mx"
    assert cfg["bo"]["strategy"] == "dropout"
    assert cfg["bo"]["dropout"] == {"validity": "gp", "fill": "random"}
    assert cfg["viz"] == {"record_every": 5}
    assert prev["new-save.disabled"] is False
    # rbf + saas is rejected by BoConfig itself: the issue appears and Save is blocked
    bad = drv.call(drv.find("new-issues"), _form(pop), trigger="new-params.data",
                   wildcards=_wild(**{"bo.model": "saas", "bo.kernel": "rbf"}))
    assert bad["new-save.disabled"] is True and "saas" in json.dumps(bad["new-issues.children"])
    # an unparsable value is reported on the form, not swallowed
    typo = drv.call(drv.find("new-issues"), _form(pop), trigger="new-params.data",
                    wildcards=_wild(trials="soon"))
    assert typo["new-save.disabled"] is True and "trials" in json.dumps(typo["new-issues.children"])


def test_settings_survive_save_and_load(env):
    root, drv = env
    pop = _populate(drv)
    chosen = _wild(**{"bo.strategy": "dropout", "bo.dropout.validity": "gp", "cache": "false",
                      "viz.contour": ["wf_n_um", "l_n_um"], "survey_target_feasible": "auto",
                      "spectre_psf_format": "psfbin", "trials": 12})
    sv = drv.call(drv.find("new-save-msg"), {**_form(pop), "new-overwrite.value": True},
                  wildcards=chosen, trigger="new-save.n_clicks")
    assert "Saved" in json.dumps(sv["new-save-msg.children"])
    saved = yaml.safe_load((root / "configs" / "demo.yaml").read_text())
    assert saved["bo"]["dropout"] == {"validity": "gp"}
    assert saved["survey_target_feasible"] == "auto"
    assert saved["viz"] == {"contour": ["wf_n_um", "l_n_um"]}
    back = _populate(drv)
    widgets = {x.key: v for x, v in zip(dr.SETTINGS, _setting_values(back), strict=True)}
    assert widgets["bo.strategy"] == "dropout" and widgets["bo.dropout.validity"] == "gp"
    assert widgets["cache"] == "false" and widgets["spectre_psf_format"] == "psfbin"
    assert widgets["viz.contour"] == ["wf_n_um", "l_n_um"] and widgets["trials"] == 12
    assert widgets["bo.acqf"] == ""  # untouched settings stay "inherit the default"


_ALL_SETTINGS = json.dumps(
    {"key": ["ALL"], "kind": "new-set"}, separators=(",", ":"), sort_keys=True)


def test_list_settings_offer_the_parameters_as_options(env):
    _root, drv = env
    pop = _populate(drv)
    keys = [k for k in pop if k.startswith("{") and k.endswith(".options")]
    opts = {json.loads(k.rsplit(".options", 1)[0])["key"]: v for k, v in pop.items() if k in keys}
    names = {r["name"] for r in pop["new-params.data"]}
    assert names and {o["value"] for o in opts["viz.contour"]} == names
    # editing the parameter table refreshes them
    out = drv.call(drv.find(_ALL_SETTINGS, input_id="new-params"), _form(pop, **{
        "new-params.data": [*pop["new-params.data"], {"name": "extra_um", "role": "search"}]}),
        wildcards=_setting_wild(), trigger="new-params.data")
    got = {json.loads(k.rsplit(".options", 1)[0])["key"]: v
           for k, v in out.items() if k.startswith("{") and k.endswith(".options")}
    assert "extra_um" in {o["value"] for o in got["viz.params"]}


def test_fields_named_by_the_validation_are_highlighted(env):
    _root, drv = env
    pop = _populate(drv)
    params = [dict(r) for r in pop["new-params.data"]]
    searched = next(r for r in params if r["role"] == "search")
    searched["lo"], searched["hi"] = 5.0, 1.0            # lower bound above the upper
    out = drv.call(drv.find("new-issues"), _form(pop, **{"new-params.data": params,
                                                         "new-name.value": "bad name!"}),
                   trigger="new-params.data", wildcards=_wild(trials="soon"))
    rules = out["new-params.style_data_conditional"]
    tinted = [r for r in rules if r.get("backgroundColor") in page._TINT.values()]
    assert any(searched["name"] in r["if"]["filter_query"] for r in tinted)
    assert out["new-name.className"] == "issue-error"
    assert out['{"key":"trials","kind":"new-set"}.className'] == "issue-error"
    # a clean form carries no highlight beyond the base styling
    ok = drv.call(drv.find("new-issues"), _form(pop), trigger="new-params.data",
                  wildcards=_wild())
    assert not [r for r in ok["new-params.style_data_conditional"]
                if r.get("backgroundColor") in page._TINT.values()]
    assert ok["new-name.className"] == ""


def test_objective_issues_highlight_only_the_field_they_are_about(env):
    _root, drv = env
    pop = _populate(drv)

    def classes(**over):
        out = drv.call(drv.find("new-issues"), _form(pop, **over), trigger="new-params.data",
                       wildcards=_wild())
        return {k: out[f"{k}.className"] for k in ("new-obj-metric", "new-obj-dir", "new-obj-fn")}

    assert classes(**{"new-obj-metric.value": "nope"}) == {
        "new-obj-metric": "issue-error", "new-obj-dir": "", "new-obj-fn": ""}
    assert classes(**{"new-obj-fn.value": "bogus"}) == {
        "new-obj-metric": "", "new-obj-dir": "", "new-obj-fn": "issue-error"}
    assert set(classes().values()) == {""}                       # a metric chosen: nothing left


# -- several Maestro tests -------------------------------------------------------------


def test_further_tests_picked_at_import_reach_the_importer(env, monkeypatch):
    from bopac import new as bnew

    root, drv = env
    seen: dict = {}

    def fake(lib, cell, *, name, **kw):
        seen.update(kw)
        return _fake_import_named(root, name)

    monkeypatch.setattr(bnew, "fetch_maestro", fake)
    _import_call(drv)
    assert seen["extra_tests"] == []                                  # default: one test, as before
    _import_call(drv, **{"new-test-name.value": "tran",
                         "new-extra-tests.value": ["stb", "tran"]})
    assert seen["test"] == "tran" and seen["extra_tests"] == ["stb"]  # the primary is not "further"


def test_the_test_column_appears_only_for_a_campaign_with_several_tests(env):
    _root, drv = env
    pop = _populate(drv)
    col = drv.find("new-meas", input_id="new-ctx")
    one = drv.call(col, {"new-ctx.data": pop["new-ctx.data"]}, trigger="new-ctx.data")
    assert one["new-meas.hidden_columns"] == ["test"]
    ctx = {**pop["new-ctx.data"],
           "extra_tests": [{"name": "stb", "netlist": "specs/demo/netlist_stb.scs"}]}
    many = drv.call(col, {"new-ctx.data": ctx}, trigger="new-ctx.data")
    assert many["new-meas.hidden_columns"] == []
    options = [o["value"] for o in many["new-meas.dropdown"]["test"]["options"]]
    assert options == ["t1", "stb"]                                    # primary first


def test_a_measurements_test_is_kept_through_the_form_and_written_to_the_config(env):
    root, drv = env
    (root / "specs" / "demo" / "netlist_stb.scs").write_text(
        (root / "specs" / "demo" / "netlist.scs").read_text())
    pop = _populate(drv)
    assert {r["test"] for r in pop["new-meas.data"]} == {"t1"}         # shown as the primary's name
    ctx = {**pop["new-ctx.data"],
           "extra_tests": [{"name": "stb", "netlist": "specs/demo/netlist_stb.scs"}]}
    meas = [dict(r) for r in pop["new-meas.data"]]
    meas.append({"name": "pm", "expr": "phase()", "floor": "0", "test": "stb", "enabled": "yes"})
    out = _preview(drv, _form(pop, **{"new-ctx.data": ctx, "new-meas.data": meas}))
    text = out["new-yaml.children"]
    assert "tests:" in text and "netlist_stb.scs" in text
    cfg = yaml.safe_load(text)
    by = {m["name"]: m for m in cfg["spec"]["measurements"]}
    assert by["pm"]["test"] == "stb" and "test" not in by["gain"]       # only a non-primary says so
    assert "has no enabled measurement" not in json.dumps(out["new-issues.children"])


def test_deleting_a_finger_split_row_brings_the_parameters_back(env):
    _root, drv = env
    pop = _populate(drv)
    pair = {"new-split-wf.value": "wf_n_um", "new-split-nf.value": "nf_n"}
    comb = drv.call(drv.find("new-split-msg"), _form(pop, **pair, **{"new-split-um.value": None}),
                    wildcards=_setting_wild(), trigger="new-split.n_clicks")
    seen = comb["new-fingers.data"]
    split_form = _form(pop, **{"new-params.data": comb["new-params.data"]})
    undo = drv.find("new-fingers-msg")
    out = drv.call(undo, {**split_form, "new-fingers.data": [], "new-fingers-seen.data": seen},
                   wildcards=_setting_wild())
    by = {r["name"]: r for r in out["new-params.data"]}
    assert "w_n_um" not in by
    assert by["wf_n_um"]["role"] == "search" and by["nf_n"]["role"] == "fixed"
    assert "Split undone" in json.dumps(out["new-fingers-msg.children"])
    # a rename (same row count) is not a deletion
    renamed = [{**seen[0], "total": "w_other"}]
    out = drv.call(undo, {**split_form, "new-fingers.data": renamed, "new-fingers-seen.data": seen},
                   wildcards=_setting_wild())
    assert "new-params.data" not in out


def _set_key(key: str, prop: str = "value") -> str:
    return json.dumps({"kind": "new-set", "key": key}, separators=(",", ":"), sort_keys=True) \
        + f".{prop}"


def test_presets_fill_only_the_strategy_settings(env):
    _root, drv = env
    pop = _populate(drv)
    n_search = sum(1 for r in pop["new-params.data"] if r["role"] == "search")
    dep = drv.find("new-preset-msg")
    out = drv.call(dep, _form(pop, **{"new-preset.value": "fast"}), wildcards=_setting_wild())
    third = max(1, round(n_search / 3))
    assert out[_set_key("bo.dropout.d")] in (str(third), third)
    assert out[_set_key("bo.dropout.fill")] == "best"
    assert out[_set_key("bo.dropout.select")] == "random"
    assert out[_set_key("bo.strategy")] == "dropout"
    assert _set_key("trials") not in out and _set_key("spectre_mode") not in out  # untouched
    msg = json.dumps(out["new-preset-msg.children"])
    assert "Fast" in msg and "changed" in msg
    # only what differs from the form is listed and marked: the form held no settings yet, so
    # the preset's keys change from "default" (blank) -- a key already at the preset's value is not
    changed = out["new-preset-changed.data"]
    assert "set-2" in out["new-set-acc.active_item"]   # the Dropout BO group is opened
    assert "bo.dropout.fill" in changed and "bo.dropout.select" in changed
    assert "trials" not in changed
    # back to the default: `d: all`, fill / select cleared to inherit
    out = drv.call(dep, _form(pop, **{"new-preset.value": "default"}), wildcards=_setting_wild())
    assert out[_set_key("bo.dropout.d")] == "all"
    for key in ("bo.dropout.fill", "bo.dropout.select"):
        assert out[_set_key(key)] in ("", None)


def test_preset_highlights_survive_the_preview_and_clear_on_load(env):
    _root, drv = env
    pop = _populate(drv)
    # the preview adds the class to the changed settings on top of any issue class
    prev = _preview(drv, _form(pop, **{"new-preset-changed.data": ["bo.dropout.d", "trials"]}))
    assert "preset-changed" in prev[_set_key("bo.dropout.d", "className")]
    assert "preset-changed" in prev[_set_key("trials", "className")]
    assert "preset-changed" not in prev[_set_key("bo.acqf", "className")]
    # the small callback toggles the class without touching the others
    dep = drv.find('{"key":["ALL"],"kind":"new-set"}', "new-preset-changed")
    classes = {"new-set": [({"kind": "new-set", "key": x.key},
                            "issue-warning" if x.key == "trials" else "preset-changed"
                            if x.key == "bo.acqf" else None) for x in dr.SETTINGS]}
    out = drv.call(dep, {"new-preset-changed.data": ["trials"]}, wildcards=classes)
    assert out[_set_key("trials", "className")] == "issue-warning preset-changed"
    assert out[_set_key("bo.acqf", "className")] == ""
    # a (re)load clears the marks and the dropdown
    clear_dep = drv.find("new-preset-changed", "new-ctx")
    clear = drv.call(clear_dep, {"new-ctx.data": pop["new-ctx.data"]})
    assert clear["new-preset-changed.data"] == [] and clear["new-preset.value"] is None

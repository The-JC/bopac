"""New tab: define a campaign from a Maestro testbench (or edit an existing spec
config), check it, save it as `configs/<name>.yaml`, test one point, launch it.

It is a form over `bopac.draft.Draft` -- the same model and serializer `bopac-new`
uses, so the file this page writes and the file the CLI writes are one format:

    Import from Maestro / Load config ──> tables + inputs   (filled ONCE, by these two buttons)
    every edit ──> `form_to_draft` ──> live YAML preview + static validation
    Validate (deep) / Save / Test point / Launch  ──> the same `form_to_draft`

State lives in the form itself plus one `dcc.Store` holding what the tables do not
show (netlist path, unmodelled YAML keys, Maestro reference values, ...). Test
point and Launch work on the *saved* file and are disabled while the form differs
from it.

Like the Launch page it starts processes, reads/writes files and talks to Virtuoso, so
it is disabled unless the board is bound to loopback (see `pages/launch.py`).
"""

from __future__ import annotations

import base64
import json
import math
import re
from pathlib import Path
from typing import Any

import dash
import dash_bootstrap_components as dbc
import yaml
from dash import (
    ALL,
    Input,
    Output,
    State,
    callback,
    clientside_callback,
    ctx,
    dash_table,
    dcc,
    html,
)

from bopac import draft as dr
from bopac import launch as bl
from bopac.board.components import dark_table_styles
from bopac.board.docs_link import setting_doc_url
from bopac.board.pages.launch import _root, launch_enabled

_THIS = "__this__"
_ROLES = ["search", "fixed", "derived", "off"]
_YESNO = ["yes", "no"]
_UNITS = ["uA", "nA", "mA", "A"]


# -- pure helpers: Draft <-> form rows -------------------------------------------------


def _opt(values) -> list[dict[str, str]]:
    return [{"label": v, "value": v} for v in values]


def _f(x: Any) -> float | None:
    """A table cell -> float: `1e9`, `11e9`, `11G`, `4.7u`, spaces and a decimal comma are all
    understood (blank / garbage -> None)."""
    if x in (None, ""):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        v = dr._num(str(x).strip().replace(",", "."))
        if v is None:
            return None
    return v if math.isfinite(v) else None


def rows_from_draft(d: dr.Draft) -> dict[str, list[dict]]:
    return {
        "params": [
            {
                "name": p.name,
                "role": p.role,
                "scale": p.scale,
                "lo": dr.fmt_num(p.lo),
                "hi": dr.fmt_num(p.hi),
                "value": dr.fmt_num(p.value),
                "expr": p.expr,
                "note": p.note,
            }
            for p in d.params
        ],
        "fingers": [
            {"total": f.total, "wf": f.wf, "nf": f.nf, "um": dr.fmt_num(f.um)} for f in d.fingers
        ],
        "gmid": [
            {
                "name": g.name,
                "width": g.width,
                "current": g.current,
                "lut": g.lut,
                "gmid": g.gmid,
                "l": g.l,
                "like": g.like,
                "unit": g.unit,
            }
            for g in d.gmid_groups
        ],
        "meas": [
            {
                "name": m.name,
                "expr": m.expr,
                "floor": dr.fmt_num(m.floor),
                "test": m.test or dr.primary_test(d),
                "enabled": "yes" if m.enabled else "no",
                "maestro": m.maestro_expr,
                "problems": "; ".join(m.problems),
            }
            for m in d.measurements
        ],
        "cons": [
            {"metric": c.metric, "op": c.op, "bound": dr.fmt_num(c.bound), "fn": c.fn}
            for c in d.constraints
        ],
    }


def _test_of(row: dict, d: dr.Draft) -> str:
    """A measurement row's test as the draft stores it ("" = the primary test)."""
    t = str(row.get("test") or "").strip()
    return "" if t in ("", dr.primary_test(d)) else t


def draft_from_form(
    ctx_data: dict,
    name: str,
    params: list[dict],
    fingers: list[dict],
    gmid: list[dict],
    meas: list[dict],
    cons: list[dict],
    obj_metric: str | None,
    obj_dir: str | None,
    obj_fn: str | None,
    vdd,
    vds_frac,
    wmin,
    wmax,
    settings: list,
) -> dr.Draft:
    """The `Draft` the form currently describes (everything not in a table comes
    from the stored context)."""
    d = dr.draft_from_dict(ctx_data)
    d.name = (name or "").strip()
    old = {p.name: p for p in d.params}
    d.params = [
        dr.Param(
            name=str(r.get("name") or "").strip(),
            role=r.get("role") or "search",
            scale=r.get("scale") or "linear",
            lo=_f(r.get("lo")),
            hi=_f(r.get("hi")),
            value=_f(r.get("value")),
            expr=str(r.get("expr") or ""),
            note=str(r.get("note") or ""),
            guessed=old.get(str(r.get("name") or "").strip(), dr.Param("")).guessed,
        )
        for r in params
        if str(r.get("name") or "").strip()
    ]
    d.fingers = [
        dr.Finger(
            str(r.get("total") or "").strip(),
            str(r.get("wf") or "").strip(),
            str(r.get("nf") or "").strip(),
            _f(r.get("um")),
        )
        for r in fingers
        if str(r.get("total") or "").strip()
    ]
    d.gmid_groups = [
        dr.GmidGroup(
            name=str(r.get("name") or "").strip(),
            width=str(r.get("width") or "").strip(),
            current=str(r.get("current") or "").strip(),
            lut=str(r.get("lut") or ""),
            gmid=str(r.get("gmid") or "").strip(),
            l=str(r.get("l") or "").strip(),
            like=str(r.get("like") or "").strip(),
            unit=r.get("unit") or "uA",
        )
        for r in gmid
        if str(r.get("name") or "").strip()
    ]
    d.measurements = [
        dr.Measurement(
            name=str(r.get("name") or "").strip(),
            expr=str(r.get("expr") or ""),
            floor=_f(r.get("floor")),
            enabled=(r.get("enabled") or "yes") == "yes",
            maestro_expr=str(r.get("maestro") or ""),
            problems=[p for p in str(r.get("problems") or "").split("; ") if p],
            test=_test_of(r, d),
        )
        for r in meas
        if str(r.get("name") or "").strip()
    ]
    d.constraints = [
        dr.Constraint(str(r["metric"]), r.get("op") or ">=", b, str(r.get("fn") or ""))
        for r in cons
        if r.get("metric") and (b := _f(r.get("bound"))) is not None
    ]
    if obj_metric:
        d.objective_metric, d.objective_raw = obj_metric, ""
    d.objective_dir = obj_dir or "min"
    d.objective_fn = obj_fn or ""
    d.gmid_vdd = _f(vdd)
    d.gmid_vds_frac = _f(vds_frac) or 0.33
    d.gmid_w_bounds = (_f(wmin) or 0.05, _f(wmax) or 5000.0)
    d.settings, d.setting_errors = {}, []
    for x, raw in zip(dr.SETTINGS, settings, strict=False):
        value, err = dr.coerce_setting(x, raw)
        if err:
            d.setting_errors.append(err)
        elif value is not None:
            d.settings[x.key] = value
    return d


def eval_view(result: dict) -> Any:
    """The `--eval --json` result as a table."""
    rows = []
    ref, match = result.get("reference") or {}, result.get("match") or {}
    for k, v in sorted((result.get("metrics") or {}).items()):
        cells = [html.Td(k), html.Td(f"{v:.6g}")]
        if ref:
            ok = match.get(k)
            cells += [
                html.Td(f"{ref[k]:.6g}" if k in ref else "—"),
                html.Td(
                    ""
                    if ok is None
                    else (
                        dbc.Badge("match", color="success")
                        if ok
                        else dbc.Badge("differs", color="warning")
                    )
                ),
            ]
        rows.append(html.Tr(cells))
    missing = result.get("not_measured") or []
    head = ["metric", "value"] + (["Maestro", ""] if ref else [])
    note = (
        ""
        if ref
        else html.Div(
            "Not compared with Maestro: this is not Maestro's nominal point "
            "(or no reference values were imported).",
            className="small text-muted",
        )
    )
    return html.Div(
        [
            dbc.Table(
                [html.Thead(html.Tr([html.Th(h) for h in head])), html.Tbody(rows)],
                size="sm",
                borderless=True,
            ),
            note,
            html.Div(
                f"Not measured at this point ({len(missing)}): {', '.join(missing)}",
                className="small text-warning",
            )
            if missing
            else "",
        ]
    )


def list_spec_configs(root: Path) -> list[str]:
    out = []
    for p in sorted((Path(root) / "configs").glob("*.yaml")):
        if p.name.startswith("_exp_"):
            continue  # an experiment's generated variant

        try:
            cfg = yaml.safe_load(p.read_text()) or {}
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(cfg, dict) and cfg.get("problem") == "spec":
            out.append(p.name)
    return out


def sync_state(d: dr.Draft, root: Path) -> str:
    """`none` (not saved) | `in_sync` | `modified` -- the saved file vs the form,
    compared by meaning (comments differ after a reload, the config does not)."""
    try:
        path = dr.config_path(root, d.name)
    except dr.SaveError:
        return "none"
    if not path.is_file():
        return "none"
    try:
        saved = yaml.safe_load(path.read_text())
    except yaml.YAMLError:
        return "modified"
    return "in_sync" if saved == dr.to_config(d, root) else "modified"


# -- layout -------------------------------------------------------------------------------


_FN_OPTIONS = [
    {"label": "none", "value": ""},
    *({"label": f"{k}()", "value": k} for k in dr.TRANSFORMS),
]


def _meas_dropdown(tests: list[str]) -> dict:
    return {"enabled": {"options": _opt(_YESNO)}, "test": {"options": _opt(tests)}}


def _cons_dropdown(metric_names: list[str]) -> dict:
    return {
        "op": {"options": _opt([">=", "<="])},
        "metric": {"options": _opt(metric_names)},
        "fn": {"options": _FN_OPTIONS},
    }


_DROPDOWN_CSS = [
    # a focused cell and the editor typed into it
    {
        "selector": ".dash-spreadsheet td.focused, .dash-spreadsheet td.focused *",
        "rule": "color: #f2f4f8 !important",
    },
    {
        # only the cell and its input are painted: a background on the hidden shadow copy of the
        # value (or any wrapper) can cover the text caret (Safari)
        "selector": ".dash-spreadsheet td.focused, .dash-spreadsheet td.focused input",
        "rule": "background-color: #23404b !important",
    },
    {
        "selector": ".dash-spreadsheet td.focused .cell-value-shadow, "
        ".dash-spreadsheet td.focused .dash-cell-value-container",
        "rule": "background-color: transparent !important",
    },
    {
        "selector": ".dash-spreadsheet td input.dash-cell-value, .dash-spreadsheet td textarea",
        "rule": (
            "color: #f2f4f8 !important; background-color: #23404b !important; "
            "caret-color: #f2f4f8 !important; -webkit-text-fill-color: #f2f4f8 !important; "
            "text-shadow: none !important; opacity: 1 !important"
        ),
    },
    {
        "selector": ".Select-menu-outer",
        "rule": (
            "display: block !important; z-index: 2000; background-color: #20242e !important; "
            "color: #c5cad6 !important; border: 1px solid #1c9aad !important; min-width: 130px"
        ),
    },
    {
        "selector": ".Select-option",
        "rule": (
            "background-color: #20242e !important; color: #c5cad6 !important; padding: 4px 8px"
        ),
    },
    {
        "selector": ".Select-option.is-focused",
        "rule": ("background-color: #1c9aad !important; color: #ffffff !important"),
    },
    {"selector": ".Select-option.is-selected", "rule": "font-weight: bold"},
    {"selector": ".Select-value-label", "rule": "color: #c5cad6 !important"},
    {
        "selector": ".Select-control",
        "rule": ("background-color: transparent !important; border: none !important"),
    },
    {"selector": ".Select-arrow", "rule": "border-top-color: #c5cad6 !important"},
    {"selector": ".Select-placeholder", "rule": "color: #8a90a0 !important"},
]


# typed as text so what you type is kept (`11e9`, `11G`, a stray space): a numeric column drops
# input it cannot parse and re-renders everything in plain decimals
_NUMBER_COLUMNS = ("lo", "hi", "value", "um", "floor", "bound")

_BASE_COND: dict[str, list] = {}  # each table's own row styling; issue highlights are added to it


def _table(
    tid: str,
    columns: list[dict],
    dropdown: dict | None = None,
    *,
    cond: list | None = None,
    hidden: list[str] | None = None,
) -> dash_table.DataTable:
    styles = dark_table_styles()
    styles["style_cell"] = {
        **styles.get("style_cell", {}),
        "fontSize": "12px",
        "padding": "3px 8px",
        "minWidth": "60px",
        "maxWidth": "420px",
        "overflow": "hidden",
        "textOverflow": "ellipsis",
    }
    # the cell you click / edit: DataTable's default highlight keeps a dimmed text colour on a
    # gray ground (unreadable on this theme) -- state it explicitly
    selected = {"backgroundColor": "#23404b", "color": "#f2f4f8", "border": "1px solid #1c9aad"}
    styles["style_data_conditional"] = [
        *styles.get("style_data_conditional", []),
        *(cond or []),
        {"if": {"state": "active"}, **selected},
        {"if": {"state": "selected"}, **selected},
    ]
    _BASE_COND[tid] = styles["style_data_conditional"]
    # the table sets overflow (for its horizontal scroll), which clips a cell's dropdown
    # menu; and the menu / selected value default to dark ink on a light ground
    styles["style_table"] = {"overflow": "visible"}
    styles["style_cell"]["overflow"] = "visible"
    styles["style_cell"]["textAlign"] = "left"
    numeric = [c["id"] for c in columns if c["id"] in _NUMBER_COLUMNS]
    narrow = [c["id"] for c in columns if c["id"] in ("fn", "op")]
    wide = [c["id"] for c in columns if c["id"] in ("expr", "note", "problems", "current")]
    styles["style_cell_conditional"] = [
        *({"if": {"column_id": c}, "textAlign": "right"} for c in numeric),
        *({"if": {"column_id": c}, "minWidth": "240px", "width": "30%"} for c in wide),
        # short choices (operator: log / abs ..., comparison: >= / <=) need no more than this
        *(
            {"if": {"column_id": c}, "width": "90px", "minWidth": "70px", "maxWidth": "110px"}
            for c in narrow
        ),
    ]
    return dash_table.DataTable(
        id=tid,
        columns=columns,
        data=[],
        editable=True,
        row_deletable=True,
        dropdown={k: {"clearable": False, **v} for k, v in (dropdown or {}).items()},
        hidden_columns=list(hidden or []),
        css=_DROPDOWN_CSS,
        **styles,
    )


def _col(i: str, name: str, **kw) -> dict:
    return {"id": i, "name": name, **kw}


def _card(title: str, *body, hint: str | None = None) -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H6(title, className="mb-1"),
                *([html.Div(hint, className="small text-muted mb-2")] if hint else []),
                *body,
            ]
        ),
        className="mb-3",
    )


def _default_text(x: dr.Setting, dflt) -> str:
    if x.key == "bo.kernel" and dflt is None:
        return "BoTorch default (RBF)"
    if dflt is None:
        return "unset"
    if isinstance(dflt, bool):
        return "on" if dflt else "off"
    return str(dflt)


def _setting_widget(x: dr.Setting, defaults: dict) -> dbc.Col:
    """One run setting: a dropdown for a choice / on-off, a number or text input otherwise,
    with its explanation underneath. An empty value means "inherit the default"."""
    wid = {"kind": "new-set", "key": x.key}
    dflt = _default_text(x, defaults.get(x.key, x.default))
    if x.kind in ("choice", "bool"):
        values = ("true", "false") if x.kind == "bool" else x.choices
        labels = {"true": "on", "false": "off"}
        control = dcc.Dropdown(
            id=wid,
            clearable=False,
            maxHeight=340,  # the default 200 px hides the tail of longer lists (spectre_mode: 9)
            value="",
            options=[
                {"label": f"(default: {dflt})", "value": ""},
                *({"label": labels.get(v, v), "value": v} for v in values),
            ],
        )
    elif x.kind == "list":
        # parameter names as removable boxes, like the operating-point fields; the options
        # (this campaign's parameters) are filled in by `_list_setting_options`
        control = dcc.Dropdown(
            id=wid,
            multi=True,
            clearable=False,
            maxHeight=340,
            value=[],
            options=[],
            placeholder=f"default: {dflt}",
        )
    else:
        kw = (
            {"type": "number", "min": 0, "step": 1 if x.kind == "int" else "any"}
            if x.kind in ("int", "float")
            else {"type": "text"}
        )
        control = dbc.Input(id=wid, placeholder=f"default: {dflt}", debounce=True, **kw)
    return dbc.Col(
        [
            dbc.Label(x.label, className="small mb-0"),
            control,
            html.Div(
                [
                    x.help,
                    " ",
                    html.A(
                        "docs ↗",
                        href=setting_doc_url(x.key),
                        target="_blank",
                        rel="noopener",
                        className="setting-docs",
                    ),
                ],
                className="small text-muted",
            ),
        ],
        md=4,
        sm=6,
        className="mb-3",
    )


def _preset_row() -> dbc.Row:
    """The preset dropdown: fills the strategy settings (`dr.PRESET_KEYS`) in one step."""
    return dbc.Row(
        [
            dbc.Col(
                [
                    dbc.Label("preset", className="small mb-0"),
                    dcc.Dropdown(
                        id="new-preset",
                        clearable=True,
                        placeholder="apply a preset ...",
                        options=[{"label": p.label, "value": k} for k, p in dr.PRESETS.items()],
                    ),
                ],
                md=3,
                sm=6,
            ),
            dbc.Col(
                html.Div(
                    id="new-preset-msg",
                    className="small text-muted",
                    children=" ".join(
                        f"{p.label}: {p.help}".replace("`", "") for p in dr.PRESETS.values()
                    ),
                ),
                md=9,
                className="d-flex align-items-end pb-1",
            ),
        ],
        className="mb-3",
    )


def _settings_accordion(root: Path, extends_default: bool = True) -> dbc.Accordion:
    """The run settings, one collapsible sub-category per group."""
    defaults = dr.default_settings(root) if extends_default else {}
    items = []
    for i, group in enumerate(dr.SETTING_GROUPS):
        fields = [x for x in dr.SETTINGS if x.group == group]
        items.append(
            dbc.AccordionItem(
                dbc.Row([_setting_widget(x, defaults) for x in fields]),
                title=f"{group} ({len(fields)})",
                item_id=f"set-{i}",
            )
        )
    return dbc.Accordion(
        items, id="new-set-acc", always_open=True, active_item=["set-0", "set-1"], flush=True
    )


# -- hover tips: what a button does (and, filled in live, why it is disabled) ----------------

_TIPS: dict[str, str] = {
    "new-import": "Read the testbench from your open Maestro session (read-only): the netlist, "
    "output expressions and a schematic screenshot, written to specs/<name>/.",
    "new-load": "Load a saved `problem: spec` config into the form to edit it.",
    "new-reload": "Re-export the netlist and outputs from Maestro for THIS config, e.g. after "
    "you changed the Maestro setup. Your edits stay; new variables, outputs and devices are "
    "added at the end of their tables.",
    "new-add-param": "Add an empty parameter row.",
    "new-add-finger": "Add an empty finger-split row (total width -> per-finger width + count).",
    "new-add-gmid": "Add an empty gm/ID group row.",
    "new-add-meas": "Add an empty measurement row (an OCEAN expression).",
    "new-add-cons": "Add an empty constraint row.",
    "new-add-op": "Add region / saturation margin / gm/ID (and the fields chosen on the right) "
    "as measurements for every MOS device in the netlist. Recorded for every trial.",
    "new-split": "Merge a per-finger width and a finger-count variable into ONE searched total "
    "width; each trial splits it back into fingers. Pick both variables first.",
    "new-convert": "Size the chosen device by gm/ID: a combined total width (w_<x>, the preferred "
    "route: Combine first) keeps its finger split and is derived from a gm/ID, a length and a "
    "current instead of being searched. Needs a LUT from `bopac-gmid`.",
    "new-deep": "Build the real problem from this form and run its setup: checks the netlist "
    "names, failure floors and gm/ID LUTs (a few seconds).",
    "new-enqueue": "Queue the saved config (+ seed) for `bopac-queue run` instead of launching it "
    "here (progress: Queue tab).",
    "new-save": "Write configs/<name>.yaml. A hand-written config is never overwritten.",
    "new-test": "Run ONE Spectre + OCEAN evaluation of the saved config (Maestro's nominal point "
    "unless you changed it) and show the metrics next to Maestro's own.",
    "new-launch": "Start the saved config as a campaign on the chosen machine "
    "(progress: Launch page / Runs page).",
}
#: buttons whose tip gains a "Disabled: <reason>" line, computed by `_preview`
_DYNAMIC_TIPS = ("new-save", "new-test", "new-launch", "new-deep")


def tip_children(button_id: str, reason: str | None = None):
    """A button's tooltip: what it does, plus why it is disabled (when it is)."""
    parts = [html.Div(_TIPS[button_id])]
    if reason:
        parts.append(html.Div(f"Disabled: {reason}", className="text-warning mt-1"))
    return parts


def _tip_wrap(button: dbc.Button) -> html.Span:
    """The button inside a span that carries its tooltip (a disabled <button> gets no hover)."""
    bid = button.id
    return html.Span(
        [
            button,
            dbc.Tooltip(
                tip_children(bid),
                target=f"{bid}-wrap",
                id=f"{bid}-tip",
                placement="top",
                delay={"show": 200, "hide": 0},
            ),
        ],
        id=f"{bid}-wrap",
        className="tip-wrap",
    )


def _add_tips(node) -> None:
    """Wrap every button listed in `_TIPS` found under `node` (in place)."""

    def tipped(c) -> bool:
        return isinstance(c, dbc.Button) and getattr(c, "id", None) in _TIPS

    kids = getattr(node, "children", None)
    if isinstance(kids, (list, tuple)):
        node.children = [_tip_wrap(k) if tipped(k) else (_add_tips(k) or k) for k in kids]
    elif kids is not None and not isinstance(kids, str):
        if tipped(kids):
            node.children = _tip_wrap(kids)
        else:
            _add_tips(kids)


def _layout_body(**_kwargs):
    if not launch_enabled():
        return dbc.Alert(
            "The New tab is disabled: the board is not bound to a loopback address (it writes "
            "files, starts processes and talks to Virtuoso). Start it with `bopac-board` "
            "(127.0.0.1) and tunnel with ssh -L, or set BOPAC_ALLOW_LAUNCH=1.",
            color="warning",
        )
    root = _root()
    try:
        from bopac.new import _default_port

        port = _default_port()
    except (OSError, ValueError):
        port = 65432
    luts = dr.list_luts(root)
    pool = bl.candidate_hosts()

    def add(i, label):
        return dbc.Button(label, id=i, size="sm", color="outline-secondary", className="mt-1")

    return html.Div(
        [
            html.H4("New campaign"),
            dcc.Store(id="new-ctx"),
            dcc.Store(id="new-clickaway"),
            dcc.Store(id="new-fingers-seen"),
            dcc.Store(id="new-preset-changed", data=[]),
            dcc.Store(id="new-eval-job"),
            dcc.Store(id="new-bump", data=0),
            dbc.Row(
                [
                    dbc.Col(
                        _card(
                            "1 · Source",
                            dbc.Tabs(
                                [
                                    dbc.Tab(
                                        dbc.Row(
                                            [
                                                dbc.Col(
                                                    [
                                                        dbc.Input(
                                                            id="new-lib",
                                                            placeholder="library",
                                                            list="new-lib-opts",
                                                            debounce=True,
                                                            autoComplete="off",
                                                        ),
                                                        html.Datalist(id="new-lib-opts"),
                                                    ],
                                                    md=3,
                                                ),
                                                dbc.Col(
                                                    [
                                                        dbc.Input(
                                                            id="new-cell",
                                                            placeholder="testbench cell",
                                                            list="new-cell-opts",
                                                            debounce=True,
                                                            autoComplete="off",
                                                        ),
                                                        html.Datalist(id="new-cell-opts"),
                                                    ],
                                                    md=3,
                                                ),
                                                dbc.Col(
                                                    [
                                                        dbc.Input(
                                                            id="new-test-name",
                                                            placeholder="test (default: first)",
                                                            list="new-test-opts",
                                                            autoComplete="off",
                                                        ),
                                                        html.Datalist(id="new-test-opts"),
                                                    ],
                                                    md=3,
                                                ),
                                                dbc.Col(
                                                    [
                                                        dbc.Input(
                                                            id="new-port",
                                                            type="number",
                                                            value=port,
                                                        ),
                                                        html.Div(
                                                            id="new-bridge-status",
                                                            className="small mt-1",
                                                        ),
                                                    ],
                                                    md=3,
                                                ),
                                                dbc.Col(
                                                    dbc.Input(
                                                        id="new-import-name",
                                                        placeholder="name for the new config",
                                                    ),
                                                    md=6,
                                                    className="mt-2",
                                                ),
                                                dbc.Col(
                                                    dbc.Button(
                                                        "Import from Maestro",
                                                        id="new-import",
                                                        color="primary",
                                                    ),
                                                    md=3,
                                                    className="mt-2",
                                                ),
                                                dbc.Col(
                                                    [
                                                        dbc.Label(
                                                            "further tests to run in every trial "
                                                            "(optional; the one above is the "
                                                            "primary test)",
                                                            className="small mb-0",
                                                        ),
                                                        dcc.Dropdown(
                                                            id="new-extra-tests",
                                                            multi=True,
                                                            options=[],
                                                            placeholder="none",
                                                            maxHeight=300,
                                                        ),
                                                    ],
                                                    md=12,
                                                    className="mt-2",
                                                ),
                                            ]
                                        ),
                                        label="From Maestro",
                                        tab_id="t-maestro",
                                    ),
                                    dbc.Tab(
                                        dbc.Row(
                                            [
                                                dbc.Col(
                                                    dcc.Dropdown(
                                                        id="new-existing",
                                                        options=list_spec_configs(root),
                                                        placeholder="a `problem: spec` config",
                                                    ),
                                                    md=6,
                                                ),
                                                dbc.Col(
                                                    dbc.Button(
                                                        "Load", id="new-load", color="secondary"
                                                    ),
                                                    md=3,
                                                ),
                                            ],
                                            className="mt-1",
                                        ),
                                        label="Edit existing",
                                        tab_id="t-existing",
                                    ),
                                ],
                                active_tab="t-maestro",
                            ),
                            dbc.Button(
                                "Reload from Maestro",
                                id="new-reload",
                                size="sm",
                                color="outline-primary",
                                className="mt-2",
                            ),
                            html.Span(
                                " re-exports the netlist and outputs from the open Maestro "
                                "session (after you changed its setup); your edits stay, new "
                                "variables / outputs / devices are added",
                                className="small text-muted ms-2",
                            ),
                            dcc.Loading(html.Div(id="new-source-msg", className="mt-2")),
                            html.Details(
                                [
                                    html.Summary("Schematic", className="small"),
                                    html.Img(id="new-schem", style={"maxWidth": "100%"}),
                                ],
                                open=True,
                                className="mt-2",
                            ),
                            hint="Import reads your open Maestro session (read-only) and "
                            "exports the netlist, output expressions and a schematic "
                            "screenshot into specs/<name>/.",
                        ),
                        md=12,
                    ),
                ]
            ),
            _card(
                "2 · Parameters",
                _table(
                    "new-params",
                    [
                        _col("name", "name"),
                        _col("role", "role", presentation="dropdown"),
                        _col("scale", "scale", presentation="dropdown"),
                        _col("lo", "lower"),
                        _col("hi", "upper"),
                        _col("value", "value"),
                        _col("expr", "derived expression"),
                        _col("note", "comment"),
                    ],
                    {
                        "role": {"options": _opt(_ROLES)},
                        "scale": {"options": _opt(["linear", "log"])},
                    },
                    cond=[{"if": {"filter_query": '{role} = "off"'}, "opacity": 0.45}],
                ),
                add("new-add-param", "+ parameter"),
                hint="search = optimised in [lower, upper] (log for decades); "
                "fixed = held at value; "
                "derived = netlist value from an expression of other parameters; off = ignored.",
            ),
            _card(
                "3 · Device sizing",
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Div(
                                    "Finger splits (a searched total width → per-finger width "
                                    "+ count; target finger width in um)",
                                    className="small",
                                ),
                                _table(
                                    "new-fingers",
                                    [
                                        _col("total", "total width"),
                                        _col("wf", "per-finger"),
                                        _col("nf", "count"),
                                        _col("um", "target finger (um)"),
                                    ],
                                ),
                                add("new-add-finger", "+ finger split"),
                                html.Div(id="new-fingers-msg", className="mt-1 small"),
                            ],
                            md=5,
                        ),
                        dbc.Col(
                            [
                                html.Div(
                                    "gm/ID groups (width from gm/ID, L and current)",
                                    className="small",
                                ),
                                _table(
                                    "new-gmid",
                                    [
                                        _col("name", "group"),
                                        _col("width", "width →"),
                                        _col("current", "current expr"),
                                        _col("lut", "LUT", presentation="dropdown"),
                                        _col("gmid", "gm/ID"),
                                        _col("l", "L (um)"),
                                        _col("like", "like"),
                                        _col("unit", "unit", presentation="dropdown"),
                                    ],
                                    {
                                        "lut": {"options": _opt(luts)},
                                        "unit": {"options": _opt(_UNITS)},
                                    },
                                ),
                                add("new-add-gmid", "+ gm/ID group"),
                                html.Div(id="new-gmid-msg", className="mt-1"),
                            ],
                            md=7,
                        ),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                dbc.Label("finger width variable", className="small mb-0"),
                                dcc.Dropdown(id="new-split-wf", options=[], placeholder="wf_<x>"),
                            ],
                            md=3,
                        ),
                        dbc.Col(
                            [
                                dbc.Label("finger count variable", className="small mb-0"),
                                dcc.Dropdown(id="new-split-nf", options=[], placeholder="nf_<x>"),
                            ],
                            md=3,
                        ),
                        dbc.Col(
                            [
                                dbc.Label("target finger width (um)", className="small mb-0"),
                                dbc.Input(
                                    id="new-split-um",
                                    type="number",
                                    min=0,
                                    placeholder="the Maestro value",
                                    debounce=True,
                                ),
                            ],
                            md=2,
                        ),
                        dbc.Col(
                            dbc.Button(
                                "Combine into total width",
                                id="new-split",
                                color="outline-primary",
                                size="sm",
                                className="mt-4",
                            ),
                            md=3,
                        ),
                    ],
                    className="mt-2",
                ),
                html.Div(id="new-split-msg", className="mt-1 small"),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                dbc.Label("supply vdd (V)", className="small mb-0"),
                                dbc.Input(id="new-vdd", type="number", step=0.05, debounce=True),
                            ],
                            md=2,
                        ),
                        dbc.Col(
                            [
                                dbc.Label("vds / vdd", className="small mb-0"),
                                dbc.Input(
                                    id="new-vdsfrac",
                                    type="number",
                                    step=0.01,
                                    value=0.33,
                                    debounce=True,
                                ),
                            ],
                            md=2,
                        ),
                        dbc.Col(
                            [
                                dbc.Label("min width (um)", className="small mb-0"),
                                dbc.Input(id="new-wmin", type="number", value=0.05, debounce=True),
                            ],
                            md=2,
                        ),
                        dbc.Col(
                            [
                                dbc.Label("max width (um)", className="small mb-0"),
                                dbc.Input(id="new-wmax", type="number", value=5000, debounce=True),
                            ],
                            md=2,
                        ),
                        dbc.Col(
                            [
                                dbc.Label("device to convert", className="small mb-0"),
                                dcc.Dropdown(
                                    id="new-convert-target",
                                    options=[],
                                    placeholder="w_<x> (combined) or wf_<x>",
                                ),
                            ],
                            md=2,
                        ),
                        dbc.Col(
                            [
                                dbc.Label("LUT", className="small mb-0"),
                                dcc.Dropdown(
                                    id="new-lut",
                                    options=luts,
                                    placeholder="LUT",
                                    value=luts[0] if luts else None,
                                    clearable=False,
                                ),
                            ],
                            md=2,
                        ),
                        dbc.Col(
                            dbc.Button(
                                "Convert to gm/ID",
                                id="new-convert",
                                color="outline-primary",
                                size="sm",
                                className="mt-4",
                            ),
                            md=2,
                        ),
                    ],
                    className="mt-2",
                ),
                html.Div(id="new-convert-msg", className="mt-1 small"),
                hint="Finger split: pick a per-finger width and a finger-count variable and press "
                "Combine -- they become one searched total width (log scale), split back into "
                "fingers each trial. To size that device by gm/ID, choose its combined total "
                "width (w_<x>) and press Convert: it becomes a gm/ID group "
                "with new gmid_<x> and i_<x> parameters (bounds are guesses -- review them). "
                "Build the LUTs with `bopac-gmid`; the VDS the LUT is inverted at is "
                "vds/vdd times vdd.",
            ),
            _card(
                "4 · Measurements",
                _table(
                    "new-meas",
                    [
                        _col("name", "name"),
                        _col("expr", "OCEAN expression"),
                        _col("floor", "failure floor"),
                        _col("test", "test", presentation="dropdown"),
                        _col("enabled", "use", presentation="dropdown"),
                        _col("problems", "import note", editable=False),
                    ],
                    _meas_dropdown(["main"]),
                    cond=[{"if": {"filter_query": '{enabled} = "no"'}, "opacity": 0.45}],
                    hidden=["test"],  # shown once the campaign has more than one test
                ),
                dbc.Row(
                    [
                        dbc.Col(add("new-add-meas", "+ measurement"), md="auto"),
                        dbc.Col(
                            dbc.Button(
                                "Add operating points",
                                id="new-add-op",
                                size="sm",
                                color="outline-primary",
                                className="mt-1",
                            ),
                            md="auto",
                        ),
                        dbc.Col(
                            dcc.Dropdown(
                                id="new-op-fields",
                                multi=True,
                                clearable=False,
                                value=list(dr.DEFAULT_OP_FIELDS),
                                options=[
                                    {"label": f"{k} -- {lbl}", "value": k}
                                    for k, (lbl, _e) in dr.OP_FIELDS.items()
                                ],
                            ),
                            md=6,
                        ),
                    ],
                    className="align-items-center",
                ),
                html.Div(id="new-op-msg", className="small mt-1"),
                hint="Evaluated on the Spectre results by OCEAN. The failure floor is the value a "
                "failed trial gets -- required for the objective unless a constraint implies one. "
                "Every enabled measurement is recorded for each trial (diagnostics.parquet, the "
                "Diagnostics tab); only the objective and constraints are modelled. Operating "
                "points (region / saturation margin / gm/ID per device, named as the Diagnostics "
                "tab expects) are added by default when the netlist writes them.",
            ),
            _card(
                "5 · Objective and constraints",
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                dbc.Label("optimise", className="small mb-0"),
                                dcc.Dropdown(id="new-obj-metric", options=[], placeholder="metric"),
                            ],
                            md=4,
                        ),
                        dbc.Col(
                            [
                                dbc.Label("operator", className="small mb-0"),
                                dcc.Dropdown(
                                    id="new-obj-fn",
                                    options=_FN_OPTIONS,
                                    value="",
                                    clearable=False,
                                ),
                            ],
                            md=2,
                        ),
                        dbc.Col(
                            [
                                dbc.Label("direction", className="small mb-0"),
                                dbc.RadioItems(
                                    id="new-obj-dir",
                                    options=[
                                        {"label": "minimise", "value": "min"},
                                        {"label": "maximise", "value": "max"},
                                    ],
                                    value="min",
                                    inline=True,
                                ),
                            ],
                            md=3,
                        ),
                    ]
                ),
                html.Div(id="new-obj-raw", className="small text-muted mt-4 mb-2"),
                _table(
                    "new-cons",
                    [
                        _col("metric", "metric", presentation="dropdown"),
                        _col("fn", "operator", presentation="dropdown"),
                        _col("op", "", presentation="dropdown"),
                        _col("bound", "bound"),
                    ],
                    _cons_dropdown([]),
                ),
                add("new-add-cons", "+ constraint"),
                hint="An operator is applied to the metric before the comparison -- "
                "e.g. log on f_osc constrains log(f_osc). Type the bound in the metric's own "
                "units (11e9, not 23.1): it is converted for you, and the derived measurement "
                "(log_f_osc, with its failure floor) is created automatically. abs constrains "
                "|metric|. The same operator list applies to the objective.",
            ),
            _card(
                "6 · Run settings",
                _preset_row(),
                _settings_accordion(root),
                hint='Grouped by what they control. "(default: …)" / the placeholder is what '
                "configs/default.yaml gives; only what you change is written to the config. "
                "Dropout BO settings apply only with the dropout strategy. Default is plain "
                "constrained BO; Fast is random dropout, which helped on high-dimensional "
                "circuits (D of 12 and more) and not on a low-dimensional one: see Which "
                "strategy when, and run a plain-BO control.",
            ),
            _card(
                "7 · Check, save, run",
                html.Div(id="new-issues"),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                dbc.Label("config name", className="small mb-0"),
                                dbc.Input(id="new-name", placeholder="name"),
                            ],
                            md=3,
                        ),
                        dbc.Col(
                            dbc.Checkbox(
                                id="new-overwrite",
                                label="overwrite if this tool wrote it",
                                value=False,
                            ),
                            md=3,
                            className="mt-4",
                        ),
                        dbc.Col(
                            [
                                dbc.Button(
                                    "Validate (deep)",
                                    id="new-deep",
                                    color="outline-secondary",
                                    className="me-2",
                                ),
                                dbc.Button(
                                    "Save", id="new-save", color="primary", className="me-2"
                                ),
                                dbc.Button(
                                    "Test point",
                                    id="new-test",
                                    color="outline-info",
                                    className="me-2",
                                ),
                                dbc.Button("Launch", id="new-launch", color="success"),
                                dbc.Button(
                                    "Add to queue",
                                    id="new-enqueue",
                                    color="outline-success",
                                    className="ms-2",
                                ),
                                dbc.Input(
                                    id="new-qseed",
                                    type="number",
                                    placeholder="seed",
                                    className="d-inline-block ms-2",
                                    style={"width": "6rem"},
                                ),
                            ],
                            md=6,
                            className="mt-3",
                        ),
                    ],
                    className="mb-2",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Dropdown(
                                id="new-host",
                                clearable=False,
                                value=_THIS,
                                options=[
                                    {"label": "launch on this machine", "value": _THIS},
                                    *({"label": h, "value": h} for h in pool),
                                ],
                            ),
                            md=4,
                        ),
                    ],
                    className="mt-2",
                ),
                html.Div(id="new-launch-msg", className="mt-2"),
                html.Div(id="new-sync", className="small mb-1"),
                html.Div(id="new-unsaved", className="unsaved-flag", style={"display": "none"}),
                html.Div(id="new-save-msg"),
                dcc.Loading(html.Div(id="new-deep-out")),
                html.Div(id="new-eval-out", className="mt-2"),
                dcc.Interval(id="new-tick", interval=3000),
                html.Hr(),
                html.Div("YAML preview", className="small text-muted"),
                html.Pre(
                    id="new-yaml",
                    className="small",
                    style={"maxHeight": "420px", "overflow": "auto"},
                ),
            ),
        ]
    )


def layout(**kwargs):
    page = _layout_body(**kwargs)
    if not isinstance(page, dbc.Alert):  # the "disabled off-loopback" notice has no buttons
        _add_tips(page)
    return page


# -- callbacks ------------------------------------------------------------------------------

_FORM_STATES = [
    State("new-ctx", "data"),
    State("new-name", "value"),
    State("new-params", "data"),
    State("new-fingers", "data"),
    State("new-gmid", "data"),
    State("new-meas", "data"),
    State("new-cons", "data"),
    State("new-obj-metric", "value"),
    State("new-obj-dir", "value"),
    State("new-obj-fn", "value"),
    State("new-vdd", "value"),
    State("new-vdsfrac", "value"),
    State("new-wmin", "value"),
    State("new-wmax", "value"),
    State({"kind": "new-set", "key": ALL}, "value"),
]
_FORM_INPUTS = [Input(s.component_id, s.component_property) for s in _FORM_STATES]


#: how long (ms) a confirmation stays before it dismisses itself; problems (warning / danger)
#: stay until closed -- they have to be read
_AUTO_DISMISS_MS = {"success": 3500, "info": 6000}


def _alert(msg, color: str = "danger") -> dbc.Alert:
    return dbc.Alert(
        msg,
        color=color,
        dismissable=True,
        duration=_AUTO_DISMISS_MS.get(color),
        className="mb-1",
    )


def _datalist(fn, *args) -> list:
    """`html.Option`s from a bridge query; a down bridge / bad port just gives no suggestions."""
    try:
        return [html.Option(value=v) for v in fn(*args)]
    except (OSError, ValueError, RuntimeError, TimeoutError, ConnectionError):
        return []


@callback(
    Output("new-bridge-status", "children"),
    Input("new-port", "value"),
    Input("new-import", "n_clicks"),
)
def _bridge_status(port, _n):
    """Is virtuoso-bridge set up and answering on this port? (re-checked on a port change and
    after each import attempt)"""
    if not launch_enabled():
        raise dash.exceptions.PreventUpdate
    from bopac import bridge

    steps = [*bridge.check(int(port) if port else None), *bridge.check_tools()]
    bad = [x for x in steps if not x.ok]
    good = not bad
    text = "virtuoso-bridge, Spectre, OCEAN OK" if good else "; ".join(
        bridge.summary([x]) if x.name.startswith("bridge") or x.name in ("Virtuoso answers",
        "Maestro available", "virtuoso_bridge package") else f"{x.name}: {x.detail} -- {x.fix}"
        for x in bad[:1])
    return html.Span(
        "● " + text,
        className="text-success" if good else "text-danger",
        title="\n".join(f"{'ok  ' if x.ok else 'FAIL'} {x.name} {x.detail}".strip()
                        for x in steps),
    )


@callback(Output("new-lib-opts", "children"), Input("new-port", "value"))
def _lib_options(port):
    if not launch_enabled() or not port:
        raise dash.exceptions.PreventUpdate
    from bopac.new import list_libraries

    return _datalist(list_libraries, int(port))


@callback(
    Output("new-cell-opts", "children"), Input("new-lib", "value"), State("new-port", "value")
)
def _cell_options(lib, port):
    if not launch_enabled() or not lib or not port:
        return []
    from bopac.new import list_cells

    return _datalist(list_cells, int(port), lib.strip())


@callback(
    Output("new-test-opts", "children"),
    Input("new-cell", "value"),
    State("new-lib", "value"),
    State("new-port", "value"),
)
def _test_options(cell, lib, port):
    if not launch_enabled() or not (cell and lib and port):
        return []
    from bopac.new import list_tests

    return _datalist(list_tests, int(port), lib.strip(), cell.strip())


@callback(
    Output("new-extra-tests", "options"),
    Input("new-cell", "value"),
    State("new-lib", "value"),
    State("new-port", "value"),
)
def _extra_test_options(cell, lib, port):
    """The testbench's tests, to pick further ones from (empty when the bridge is down)."""
    if not launch_enabled() or not (cell and lib and port):
        return []
    from bopac.new import list_tests

    try:
        return _opt(list_tests(int(port), lib.strip(), cell.strip()))
    except (OSError, ValueError, RuntimeError, TimeoutError, ConnectionError):
        return []


@callback(
    Output("new-meas", "hidden_columns"),
    Output("new-meas", "dropdown"),
    Input("new-ctx", "data"),
)
def _meas_test_column(ctx_data):
    """The `test` column is only shown for a campaign with more than one Maestro test; its
    dropdown offers that campaign's tests."""
    d = dr.draft_from_dict(ctx_data) if ctx_data else None
    tests = dr.test_names(d) if d else ["main"]
    dropdown = {k: {"clearable": False, **v} for k, v in _meas_dropdown(tests).items()}
    return ([] if d and d.extra_tests else ["test"]), dropdown


def _list_options(names: list[str], values: list) -> list:
    """Per setting: the parameter names to pick from for a list setting (plus whatever is
    already chosen, so a dropdown never clears a value), `no_update` for the others."""
    out: list = []
    for x, v in zip(dr.SETTINGS, values, strict=True):
        if x.kind != "list":
            out.append(dash.no_update)
            continue
        have = list(v) if isinstance(v, (list, tuple)) else []
        out.append(_opt([*names, *(n for n in have if n not in names)]))
    return out


def _param_names(d: dr.Draft) -> list[str]:
    return [p.name for p in d.params if p.role != "off"]


@callback(
    Output({"kind": "new-set", "key": ALL}, "options", allow_duplicate=True),
    Input("new-params", "data"),
    State({"kind": "new-set", "key": ALL}, "value"),
    prevent_initial_call=True,
)
def _list_setting_options(params, values):
    """Keep the slice / contour parameter pickers in step with the parameter table."""
    names = [str(r.get("name") or "").strip() for r in (params or []) if r.get("role") != "off"]
    return _list_options([n for n in names if n], values)


def _populate_failure(msg) -> tuple:
    """Outputs of `_populate` that change nothing but the message. The per-setting
    wildcard output (`{"kind": "new-set", "key": ALL}`) must be a *list* even for
    `no_update` -- a bare `no_update` there makes Dash answer 500 and hides `msg`.
    Positions come from `_POPULATE_OUT` itself, so adding an output cannot desync this."""
    out: list = []
    for o in _POPULATE_OUT:
        wildcard = isinstance(o.component_id, dict)
        out.append([dash.no_update] * len(dr.SETTINGS) if wildcard else dash.no_update)
    out[-1] = msg  # the source message is the last output
    return tuple(out)


def _populate_outputs(d: dr.Draft, root: Path, shot: Path | None, msg) -> tuple:
    rows = rows_from_draft(d)
    src = ""
    if shot is not None and shot.is_file():
        src = "data:image/png;base64," + base64.b64encode(shot.read_bytes()).decode()
    raw = f"Objective kept as written: {d.objective_raw}" if d.objective_raw else ""
    widget_values = [dr.setting_to_widget(x, d.settings.get(x.key)) for x in dr.SETTINGS]
    return (
        dr.draft_to_dict(d),
        d.name,
        rows["params"],
        rows["fingers"],
        rows["gmid"],
        rows["meas"],
        rows["cons"],
        d.objective_metric or None,
        _opt([m.name for m in d.measurements if m.enabled]),
        d.objective_dir,
        d.objective_fn,
        d.gmid_vdd,
        d.gmid_vds_frac,
        d.gmid_w_bounds[0],
        d.gmid_w_bounds[1],
        widget_values,
        _list_options(_param_names(d), widget_values),
        src,
        raw,
        msg,
    )


_POPULATE_OUT = [
    Output("new-ctx", "data"),
    Output("new-name", "value"),
    Output("new-params", "data"),
    Output("new-fingers", "data"),
    Output("new-gmid", "data"),
    Output("new-meas", "data"),
    Output("new-cons", "data"),
    Output("new-obj-metric", "value"),
    # a dropdown clears a value that is not (yet) among its options, so the load
    # step must supply them together with the value
    Output("new-obj-metric", "options", allow_duplicate=True),
    Output("new-obj-dir", "value"),
    Output("new-obj-fn", "value"),
    Output("new-vdd", "value"),
    Output("new-vdsfrac", "value"),
    Output("new-wmin", "value"),
    Output("new-wmax", "value"),
    Output({"kind": "new-set", "key": ALL}, "value"),
    Output({"kind": "new-set", "key": ALL}, "options", allow_duplicate=True),
    Output("new-schem", "src"),
    Output("new-obj-raw", "children"),
    Output("new-source-msg", "children"),
]


def _reload(ctx_data, form, lib, cell, test, port, root: Path) -> tuple:
    """Re-export the config's Maestro testbench into its own `specs/<name>/` and merge the
    result into the form's draft (see `draft.merge_reload`)."""
    from bopac.new import fetch_maestro

    d = draft_from_form(ctx_data, *form)
    source = d.source or (f"{lib}/{cell}" if lib and cell else "")
    if "/" not in source:
        return _populate_failure(
            _alert(
                "This config does not record which Maestro testbench it came from (it predates "
                "reload): enter the library and cell under 'From Maestro' (and the test), then "
                "press Reload again.",
                "warning",
            )
        )
    lib_, cell_ = source.split("/", 1)
    nl = Path(d.netlist) if d.netlist else None
    if nl is None or nl.parent.parent.name != "specs" or not (root / nl).is_file():
        return _populate_failure(
            _alert("The config's netlist is not under specs/<name>/, so it cannot be reloaded.")
        )
    old_text = (root / nl).read_text()
    imp = fetch_maestro(
        lib_,
        cell_,
        name=nl.parent.name,
        port=int(port),
        test=(d.test or test or None),
        extra_tests=[t.name for t in d.extra_tests],  # the campaign's tests stay in it
        root=root,
        force=True,
    )
    what = dr.merge_reload(d, imp, old_text, root)
    bits = [
        "netlist changed" if what["netlist_changed"] else "netlist unchanged",
        f"{len(what['new_vars'])} new variable(s)",
        f"{len(what['new_meas'])} new output(s)",
        f"{what['new_op']} new operating-point measurement(s)",
    ]
    if what["fixed_meas"]:
        bits.append(f"re-translated {', '.join(what['fixed_meas'])} (sub-circuit pin current)")
    msg = [
        _alert(
            f"Reloaded {imp.source} / {imp.test}: {', '.join(bits)}. Your edits are kept; "
            "anything new is added at the end of its table, flagged for review.",
            "success",
        )
    ]
    if what["gone_vars"]:
        msg.append(
            _alert(
                f"No longer in the netlist: {', '.join(what['gone_vars'])} -- remove or rename "
                "them (the checks below flag them).",
                "warning",
            )
        )
    return _populate_outputs(d, root, imp.screenshot, msg)


@callback(
    *_POPULATE_OUT,
    Input("new-import", "n_clicks"),
    Input("new-load", "n_clicks"),
    Input("new-reload", "n_clicks"),
    State("new-lib", "value"),
    State("new-cell", "value"),
    State("new-test-name", "value"),
    State("new-extra-tests", "value"),
    State("new-port", "value"),
    State("new-import-name", "value"),
    State("new-existing", "value"),
    *_FORM_STATES,
    prevent_initial_call=True,
)
def _populate(_i, _l, _r, lib, cell, test, extra, port, name, existing, ctx_data, *form):
    if not launch_enabled():
        raise dash.exceptions.PreventUpdate
    root = _root()
    if ctx.triggered_id == "new-load" and not existing:
        raise dash.exceptions.PreventUpdate
    if ctx.triggered_id == "new-reload" and ctx_data is None:
        return _populate_failure(
            _alert("Import or load a config first, then reload it.", "warning")
        )
    try:
        if ctx.triggered_id == "new-reload":
            return _reload(ctx_data, form, lib, cell, test, port, root)
        if ctx.triggered_id == "new-load":
            d = dr.load_draft(root / "configs" / existing)
            shot = (root / d.netlist).parent / "schematic.png" if d.netlist else None
            return _populate_outputs(
                d,
                root,
                shot,
                _alert(
                    f"Loaded {existing}. Comments in the file are not preserved: save under a new "
                    "name (a hand-written config is never overwritten).",
                    "info",
                ),
            )
        name = (name or cell or "").strip()
        if not (lib and cell and name):
            return _populate_failure(_alert("Fill in the library and the cell."))
        from bopac.new import fetch_maestro

        imp = fetch_maestro(
            lib,
            cell,
            name=name,
            port=int(port),
            test=(test or None),
            extra_tests=[t for t in (extra or []) if t != (test or "")],
            root=root,
        )
        d = dr.initial_draft(imp, root)
        n_bad = sum(bool(m.problems) for m in d.measurements)
        untranslated = f", {n_bad} untranslated" if n_bad else ""
        msg = _alert(
            f"Imported {imp.source} / {imp.test} (tests: {', '.join(imp.tests)}): "
            f"{len(d.params)} variables, {len(d.measurements)} outputs"
            f"{untranslated}"
            ". Review the guessed bounds, choose an objective, set failure floors."
            + (
                " (Replaced an earlier import of this name that was never saved.)"
                if imp.replaced_leftover
                else ""
            ),
            "success",
        )
        return _populate_outputs(d, root, imp.screenshot, msg)
    except (
        dr.SaveError,
        FileExistsError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        SystemExit,
        RuntimeError,
        TimeoutError,
        ConnectionError,
        yaml.YAMLError,
    ) as exc:
        return _populate_failure(_alert(f"{type(exc).__name__}: {exc}"))


def _table_adder(table: str, button: str, blank: dict) -> None:
    @callback(
        Output(table, "data", allow_duplicate=True),
        Input(button, "n_clicks"),
        State(table, "data"),
        prevent_initial_call=True,
    )
    def _add(n, rows):
        if not n:
            raise dash.exceptions.PreventUpdate
        return [*(rows or []), dict(blank)]


for _t, _b, _blank in [
    ("new-params", "new-add-param", {"name": "", "role": "search", "scale": "log"}),
    ("new-fingers", "new-add-finger", {"total": "", "wf": "", "nf": ""}),
    ("new-gmid", "new-add-gmid", {"name": "", "unit": "uA"}),
    ("new-meas", "new-add-meas", {"name": "", "expr": "", "enabled": "yes"}),
    ("new-cons", "new-add-cons", {"metric": "", "op": ">=", "fn": ""}),
]:
    _table_adder(_t, _b, _blank)


_TABLE_IDS = ("new-params", "new-fingers", "new-gmid", "new-meas", "new-cons")

# a corner flag (and a leave-the-page prompt) while the form differs from the saved config
clientside_callback(
    """function(note) {
        var unsaved = !!note && note.indexOf('saved \\u2713') < 0;
        window.bopacUnsaved = unsaved;
        window.onbeforeunload = unsaved ? function(e) { e.preventDefault(); return ''; } : null;
        return [unsaved ? 'Unsaved changes: ' + note : '', {display: unsaved ? 'block' : 'none'}];
    }""",
    Output("new-unsaved", "children"),
    Output("new-unsaved", "style"),
    Input("new-sync", "children"),
)


# a click outside the tables (assets/clickaway.js) un-highlights the selected cell
clientside_callback(
    "function(t) { return [" + ",".join(["null", "[]"] * len(_TABLE_IDS)) + "]; }",
    *(o for tid in _TABLE_IDS for o in (Output(tid, "active_cell"), Output(tid, "selected_cells"))),
    Input("new-clickaway", "data"),
    prevent_initial_call=True,
)


@callback(
    Output("new-params", "data", allow_duplicate=True),
    Output("new-gmid-msg", "children"),
    Input("new-gmid", "data"),
    *_FORM_STATES,
    prevent_initial_call=True,
)
def _sync_gmid(groups, ctx_data, *form):
    """Editing a gm/ID group's current / gm/ID / L cell to name a parameter that does not exist
    yet adds that parameter (guessed bounds) instead of leaving the group dangling."""
    if not launch_enabled() or ctx_data is None:
        raise dash.exceptions.PreventUpdate
    d = draft_from_form(ctx_data, *form)
    added = dr.sync_gmid_params(d)
    if not added:
        raise dash.exceptions.PreventUpdate
    return rows_from_draft(d)["params"], _alert(
        f"Added parameter(s) {', '.join(added)} (guessed bounds -- review).", "info"
    )


@callback(
    Output("new-params", "data", allow_duplicate=True),
    Output("new-fingers-seen", "data"),
    Output("new-fingers-msg", "children"),
    Input("new-fingers", "data"),
    State("new-fingers-seen", "data"),
    *_FORM_STATES,
    prevent_initial_call=True,
)
def _unsplit(rows, seen, ctx_data, *form):
    """Deleting a finger-split row gives the per-finger width and the finger count back as
    parameters (and drops the combined total width) instead of losing them."""
    if not launch_enabled() or ctx_data is None:
        raise dash.exceptions.PreventUpdate
    rows = rows or []
    now = [dict(r) for r in rows]
    if seen is None or len(now) >= len(seen):
        return dash.no_update, now, dash.no_update
    d = draft_from_form(ctx_data, *form)
    kept = {str(r.get("total") or "").strip() for r in now}
    done = []
    for r in seen:
        total = str(r.get("total") or "").strip()
        if total and total not in kept:
            f = dr.Finger(total, str(r.get("wf") or "").strip(), str(r.get("nf") or "").strip(),
                          _f(r.get("um")))
            if (what := dr.split_back(d, f)):
                done.append(what)
    if not done:
        return dash.no_update, now, dash.no_update
    return rows_from_draft(d)["params"], now, _alert(
        "Split undone: " + "; ".join(done) + ". Review the bounds.", "info")


def _shown(x: dr.Setting, widget_value) -> str:
    """A setting widget value as text for the preset message ("" = the inherited default)."""
    if widget_value in (None, "", []):
        return "default"
    return ", ".join(widget_value) if isinstance(widget_value, list) else str(widget_value)


@callback(
    Output({"kind": "new-set", "key": ALL}, "value", allow_duplicate=True),
    Output("new-preset-msg", "children"),
    Output("new-preset-changed", "data"),
    Output("new-set-acc", "active_item"),
    Input("new-preset", "value"),
    State("new-set-acc", "active_item"),
    *_FORM_STATES,
    prevent_initial_call=True,
)
def _apply_preset(name, open_items, ctx_data, *form):
    """Fill the preset's settings (strategy, acquisition, dropout `d` / `fill` / `select`, ...);
    every other setting stays as it is. The settings that actually changed are listed (old ->
    new) and highlighted in the settings below until the next preset or load."""
    if not name or not launch_enabled():
        raise dash.exceptions.PreventUpdate
    keep = [dash.no_update] * len(dr.SETTINGS)
    if ctx_data is None:
        return (
            keep,
            _alert("Import or load a config first: a preset sizes `d` from its searched "
                   "parameters.", "warning"),
            dash.no_update,
            dash.no_update,
        )
    d = draft_from_form(ctx_data, *form)
    n_search = sum(p.role == "search" for p in d.params)
    values = dr.preset_settings(name, n_search)
    before = dict(zip((x.key for x in dr.SETTINGS), form[-1], strict=False))
    out, changes = [], []
    for x in dr.SETTINGS:
        if x.key not in values:
            out.append(dash.no_update)
            continue
        new = dr.setting_to_widget(x, values[x.key])
        out.append(new)
        if _shown(x, new) != _shown(x, before.get(x.key)):
            changes.append((x, _shown(x, before.get(x.key)), _shown(x, new)))
    label = dr.PRESETS[name].label
    if changes:
        items = [html.Li([html.Code(x.key), f": {old} \u2192 ", html.B(new)])
                 for x, old, new in changes]
        head = (f"Preset {label} applied ({n_search} searched parameters), "
                f"{len(changes)} setting(s) changed (highlighted below):")
        msg = _alert([head, html.Ul(items, className="mb-0")], "success")
    else:
        msg = _alert(f"Preset {label}: nothing to change, the settings already match.", "info")
    # open the setting groups that contain a change, so the highlight is visible
    groups = {x.group for x, _o, _n in changes}
    opened = list(open_items or [])
    for i, group in enumerate(dr.SETTING_GROUPS):
        if group in groups and f"set-{i}" not in opened:
            opened.append(f"set-{i}")
    return out, msg, [x.key for x, _o, _n in changes], opened


@callback(
    Output({"kind": "new-set", "key": ALL}, "className", allow_duplicate=True),
    Input("new-preset-changed", "data"),
    State({"kind": "new-set", "key": ALL}, "className"),
    prevent_initial_call=True,
)
def _mark_preset_changes(changed, classes):
    """Add / remove the `preset-changed` highlight when the list of changed settings changes
    (`_preview` keeps it on every later edit)."""
    marked = set(changed or ())
    out = []
    for x, cur in zip(dr.SETTINGS, classes, strict=False):
        rest = [c for c in str(cur or "").split() if c != "preset-changed"]
        out.append(" ".join([*rest, *(["preset-changed"] if x.key in marked else [])]))
    return out


@callback(
    Output("new-preset-changed", "data", allow_duplicate=True),
    Output("new-preset", "value"),
    Input("new-ctx", "data"),
    prevent_initial_call=True,
)
def _clear_preset_marks(_ctx):
    """A (re)loaded or imported config starts without preset highlights."""
    return [], None


def _likely_first(d: dr.Draft, prefix: str) -> list[str]:
    """Searched / fixed parameter names, those starting with `prefix` first."""
    taken = {x for f in d.fingers for x in (f.total, f.wf, f.nf)}  # already split / the total
    names = [p.name for p in d.params if p.role in ("search", "fixed") and p.name not in taken]
    return sorted(names, key=lambda n: (not n.startswith(prefix), names.index(n)))


@callback(
    Output("new-split-nf", "value"),
    Input("new-split-wf", "value"),
    State("new-params", "data"),
    prevent_initial_call=True,
)
def _suggest_nf(wf, params):
    """Choosing a finger-width variable pre-selects the finger-count variable named after it."""
    if not wf or not launch_enabled():
        raise dash.exceptions.PreventUpdate
    guess = dr.suggest_finger_count(
        [dr.Param(str(r.get("name") or "")) for r in (params or [])], str(wf)
    )
    if guess is None:
        raise dash.exceptions.PreventUpdate
    return guess


@callback(
    Output("new-params", "data", allow_duplicate=True),
    Output("new-fingers", "data", allow_duplicate=True),
    Output("new-split-msg", "children"),
    Output("new-split-wf", "value", allow_duplicate=True),
    Output("new-split-nf", "value", allow_duplicate=True),
    Output("new-split-um", "value", allow_duplicate=True),
    Input("new-split", "n_clicks"),
    State("new-split-wf", "value"),
    State("new-split-nf", "value"),
    State("new-split-um", "value"),
    *_FORM_STATES,
    prevent_initial_call=True,
)
def _combine(n, wf, nf, um, ctx_data, *form):
    """Combine a per-finger width and a finger count into one searched total width."""
    if not n or not launch_enabled() or ctx_data is None:
        raise dash.exceptions.PreventUpdate
    if not wf or not nf:
        return (
            dash.no_update,
            dash.no_update,
            _alert("Choose the finger-width and the finger-count variable.", "warning"),
            dash.no_update,
            dash.no_update,
            dash.no_update,
        )
    d = draft_from_form(ctx_data, *form)
    try:
        what = dr.combine_fingers(d, str(wf), str(nf), finger_um=_f(um))
    except ValueError as exc:
        return (
            dash.no_update,
            dash.no_update,
            _alert(str(exc), "warning"),
            dash.no_update,
            dash.no_update,
            dash.no_update,
        )
    rows = rows_from_draft(d)
    # the pair is consumed: clear the selections instead of leaving the old names showing
    return (
        rows["params"],
        rows["fingers"],
        _alert(f"Combined: {what}. Review the bounds (a guess from the Maestro value).", "success"),
        None,
        None,
        None,
    )


@callback(
    Output("new-meas", "data", allow_duplicate=True),
    Output("new-op-msg", "children"),
    Input("new-add-op", "n_clicks"),
    State("new-op-fields", "value"),
    *_FORM_STATES,
    prevent_initial_call=True,
)
def _add_op(n, fields, ctx_data, *form):
    """Add per-device operating-point measurements for every MOS device in the netlist."""
    if not n or not launch_enabled() or ctx_data is None:
        raise dash.exceptions.PreventUpdate
    root = _root()
    d = draft_from_form(ctx_data, *form)
    nl = root / d.netlist if d.netlist else None
    if nl is None or not nl.is_file():
        return dash.no_update, _alert("No netlist loaded yet.", "warning")
    if not fields:
        return dash.no_update, _alert("Choose at least one operating-point field.", "warning")
    added, warnings = dr.add_operating_points(d, nl.read_text(), fields, base_dir=nl.parent)
    msg = [
        _alert(
            f"Added {added} operating-point measurements ({', '.join(fields)} for each MOS device)."
            if added
            else "Nothing new to add (all those measurements already exist).",
            "success" if added else "info",
        ),
        *[_alert(w, "warning") for w in warnings],
    ]
    return rows_from_draft(d)["meas"], msg


@callback(
    Output("new-params", "data", allow_duplicate=True),
    Output("new-fingers", "data", allow_duplicate=True),
    Output("new-gmid", "data", allow_duplicate=True),
    Output("new-convert-msg", "children"),
    Output("new-convert-target", "value", allow_duplicate=True),
    Input("new-convert", "n_clicks"),
    State("new-convert-target", "value"),
    State("new-lut", "value"),
    *_FORM_STATES,
    prevent_initial_call=True,
)
def _convert(n, target, lut, ctx_data, *form):
    if not n or not launch_enabled() or ctx_data is None:
        raise dash.exceptions.PreventUpdate
    keep = dash.no_update  # tables and the selection stay as they are when nothing was converted
    if not target:
        return (
            keep,
            keep,
            keep,
            _alert(
                "Choose the device to convert first: its combined total width (w_<x>) or its "
                "per-finger width (wf_<x>).",
                "warning",
            ),
            keep,
        )
    if not lut:
        return (
            keep,
            keep,
            keep,
            _alert("No LUT available -- build one with `bopac-gmid` (docs/gmid.md).", "warning"),
            keep,
        )
    d = draft_from_form(ctx_data, *form)
    try:
        what = dr.convert_to_gmid(d, str(target), lut)
    except ValueError as exc:
        return keep, keep, keep, _alert(str(exc), "warning"), keep
    rows = rows_from_draft(d)
    return (
        rows["params"],
        rows["fingers"],
        rows["gmid"],
        _alert(f"Converted: {what}. Set vdd, review the new bounds.", "success"),
        None,  # the device is consumed: clear the selection
    )


# -- highlighting the fields the validation names ---------------------------------------------

_ROW_KEY = {"new-params": "name", "new-meas": "name", "new-cons": "metric", "new-gmid": "name"}
_TINT = {"error": "rgba(229, 72, 77, 0.28)", "warning": "rgba(240, 160, 32, 0.25)"}
_SETTING_KEYS = [x.key for x in dr.SETTINGS]


def _issue_targets(d: dr.Draft, issues: list) -> dict:
    """What each issue points at: table rows (by key), the name / objective fields and run
    settings, with the worst level per target. An issue is placed by its `where` label
    ("parameter X", "constraint M", ...); free-text ones (the deep check, netlist) by the
    parameter / measurement names their message mentions."""
    rows: dict[str, dict[str, str]] = {t: {} for t in _ROW_KEY}
    single: dict[str, str] = {}
    settings: dict[str, str] = {}

    def put(store: dict, key: str, level: str) -> None:
        if store.get(key) != "error":
            store[key] = level

    names = {
        "new-params": {p.name for p in d.params},
        "new-meas": {m.name for m in d.measurements},
        "new-gmid": {g.name for g in d.gmid_groups},
        "new-cons": {c.metric for c in d.constraints},
    }
    for i in issues:
        w, lvl = i.where, i.level
        kind, _, ident = w.partition(" ")
        if kind == "parameter":
            put(rows["new-params"], ident, lvl)
        elif kind == "measurement":
            put(rows["new-meas"], ident, lvl)
        elif kind == "constraint":
            put(rows["new-cons"], ident, lvl)
        elif kind == "gm/ID" and ident.startswith("group "):
            put(rows["new-gmid"], ident.removeprefix("group "), lvl)
        elif kind == "operator":
            put(rows["new-cons"], ident.partition("(")[2].rstrip(")"), lvl)
        elif w == "name":
            put(single, "new-name", lvl)
        elif w == "objective":  # each message is about one field
            if "operator" in i.msg:
                put(single, "new-obj-fn", lvl)
            else:
                put(single, "new-obj-metric", lvl)
                if "floor" in i.msg and d.objective_metric:  # the floor is typed in the table
                    put(rows["new-meas"], d.objective_metric, lvl)
        elif w == "settings":
            for x in dr.SETTINGS:
                if i.msg.startswith(f"{x.label}:") or re.search(rf"\b{re.escape(x.key)}\b", i.msg):
                    put(settings, x.key, lvl)
        else:  # netlist / spec / measurements / parameters ...: by the names in the message
            for tid in ("new-params", "new-meas"):
                for n in names[tid]:
                    if n and re.search(rf"(?<![\w.]){re.escape(n)}(?![\w])", i.msg):
                        put(rows[tid], n, lvl)
    return {"rows": rows, "single": single, "settings": settings}


def _setting_classes(levels: dict, changed) -> list[str]:
    """Per-setting classNames: the issue level (error / warning) and `preset-changed` for the
    keys the last preset changed."""
    marked = set(changed or ())
    return [
        " ".join(c for c in (f"issue-{levels[k]}" if levels.get(k) else "",
                             "preset-changed" if k in marked else "") if c)
        for k in _SETTING_KEYS
    ]


def _highlight_outputs(
    d: dr.Draft | None = None, issues: list | None = None, changed=()
) -> tuple:
    """Values for the highlight outputs of `_preview`: five table stylings, the name and the
    three objective fields, then the per-setting classNames."""
    t = (
        _issue_targets(d, issues or [])
        if d is not None
        else {"rows": {}, "single": {}, "settings": {}}
    )
    tables = []
    for tid, col in _ROW_KEY.items():
        rules = [
            {
                "if": {"filter_query": f'{{{col}}} = "{key}"'},
                "backgroundColor": _TINT[lvl],
            }
            for key, lvl in t["rows"].get(tid, {}).items()
        ]
        tables.append([*_BASE_COND.get(tid, []), *rules])  # the cell highlight stays on top
    cls = lambda lvl: f"issue-{lvl}" if lvl else ""  # noqa: E731
    single = [
        cls(t["single"].get(k)) for k in ("new-name", "new-obj-metric", "new-obj-dir", "new-obj-fn")
    ]
    settings = _setting_classes(t["settings"], changed)
    return (*tables, *single, settings)


_HIGHLIGHT_OUT = [
    *(Output(tid, "style_data_conditional") for tid in _ROW_KEY),
    Output("new-name", "className"),
    Output("new-obj-metric", "className"),
    Output("new-obj-dir", "className"),
    Output("new-obj-fn", "className"),
    Output({"kind": "new-set", "key": ALL}, "className"),
]


@callback(
    Output("new-issues", "children"),
    Output("new-yaml", "children"),
    Output("new-obj-metric", "options"),
    Output("new-cons", "dropdown"),
    Output("new-convert-target", "options"),
    Output("new-split-wf", "options"),
    Output("new-split-nf", "options"),
    Output("new-sync", "children"),
    Output("new-save", "disabled"),
    Output("new-test", "disabled"),
    Output("new-launch", "disabled"),
    Output("new-deep", "disabled"),
    *(Output(f"{b}-tip", "children") for b in _DYNAMIC_TIPS),
    *_HIGHLIGHT_OUT,
    *_FORM_INPUTS,
    Input("new-bump", "data"),
    State("new-preset-changed", "data"),
)
def _preview(ctx_data, *form_and_tail):
    form = form_and_tail[:-2]
    changed = form_and_tail[-1]
    if not launch_enabled() or ctx_data is None:
        return (
            html.Span("Import from Maestro or load a config to start.", className="text-muted"),
            "",
            [],
            _cons_dropdown([]),
            [],
            [],
            [],
            "",
            True,
            True,
            True,
            True,
            *(tip_children(b, "import from Maestro or load a config first") for b in _DYNAMIC_TIPS),
            *_highlight_outputs(changed=changed),
        )
    root = _root()
    d = draft_from_form(ctx_data, *form)
    nl = root / d.netlist if d.netlist else None
    text = nl.read_text() if nl is not None and nl.is_file() else None
    issues = dr.validate(d, root, netlist_text=text)
    names = [m.name for m in d.measurements if m.enabled]
    errors = [i for i in issues if i.level == "error"]
    badges = [
        html.Div(
            [
                dbc.Badge(
                    i.level, color="danger" if i.level == "error" else "warning", className="me-2"
                ),
                html.Span(f"{i.where}: {i.msg}"),
            ],
            className="small",
        )
        for i in issues
    ]
    view = badges or [dbc.Badge("no issues", color="success")]
    try:
        yaml_text = dr.to_yaml(d, root)
    except (ValueError, TypeError) as exc:
        yaml_text, errors = f"(cannot serialise yet: {exc})", [*errors, object()]
    sync = sync_state(d, root) if not errors else "none"
    first_error = next((str(e) for e in errors if isinstance(e, dr.Issue)), None)
    problems = f"{len(errors)} problem(s) to fix first" + (
        f" ({first_error})" if first_error else ""
    )
    not_saved = {
        "none": "the config is not saved yet -- it runs the saved file (Save first)",
        "modified": "the form differs from the saved file (Save to update it)",
    }
    run_reason = problems if errors else not_saved.get(sync)
    deep_reason = (
        "enter a config name first"
        if not d.name
        else None
        if text
        else f"the netlist {d.netlist or '(none)'} was not found"
    )
    note = {
        "none": "not saved",
        "in_sync": "saved ✓ -- matches the form",
        "modified": "saved file differs from the form -- Save to update it",
    }[sync]
    return (
        view,
        yaml_text,
        _opt(names),
        _cons_dropdown(names),
        _opt(dr.convert_targets(d)),
        _opt(_likely_first(d, "wf")),
        _opt(_likely_first(d, "nf")),
        note,
        bool(errors),
        sync != "in_sync",
        sync != "in_sync",
        not d.name or not text,
        tip_children("new-save", problems if errors else None),
        tip_children("new-test", run_reason),
        tip_children("new-launch", run_reason),
        tip_children("new-deep", deep_reason),
        *_highlight_outputs(d, issues, changed),
    )


@callback(
    Output("new-save-msg", "children"),
    Output("new-bump", "data"),
    Input("new-save", "n_clicks"),
    State("new-overwrite", "value"),
    State("new-bump", "data"),
    *_FORM_STATES,
    prevent_initial_call=True,
)
def _save(n, overwrite, bump, ctx_data, *form):
    if not n or not launch_enabled() or ctx_data is None:
        raise dash.exceptions.PreventUpdate
    root = _root()
    d = draft_from_form(ctx_data, *form)
    try:
        path = dr.save(d, root, overwrite=bool(overwrite))
    except dr.SaveError as exc:
        return _alert(str(exc)), bump
    return _alert(f"Saved {path.relative_to(root)}.", "success"), (bump or 0) + 1


@callback(
    Output("new-deep-out", "children"),
    Input("new-deep", "n_clicks"),
    *_FORM_STATES,
    prevent_initial_call=True,
)
def _deep(n, ctx_data, *form):
    if not n or not launch_enabled() or ctx_data is None:
        raise dash.exceptions.PreventUpdate
    d = draft_from_form(ctx_data, *form)
    issues = dr.deep_validate(d, _root())
    if not issues:
        return _alert(
            "The spec builds and its setup passes (netlist names, floors, gm/ID LUTs).", "success"
        )
    return [_alert(str(i), "danger" if i.level == "error" else "warning") for i in issues]


@callback(
    Output("new-eval-job", "data"),
    Output("new-launch-msg", "children", allow_duplicate=True),
    Input("new-test", "n_clicks"),
    State("new-name", "value"),
    prevent_initial_call=True,
)
def _test_point(n, name):
    if not n or not launch_enabled() or not name:
        raise dash.exceptions.PreventUpdate
    root = _root()
    out = f"runs/new_eval_{name}.json"
    (root / out).unlink(missing_ok=True)
    try:
        job = bl.launch(bl.LaunchRequest(config=f"{name}.yaml", eval_only=True, json_out=out), root)
    except (bl.LaunchError, ValueError) as exc:
        return dash.no_update, _alert(str(exc))
    return {"id": job.id, "json": out}, _alert(
        "Test point started (one Spectre run + OCEAN, ~1 min on a loaded host).", "info"
    )


@callback(
    Output("new-eval-out", "children"),
    Input("new-tick", "n_intervals"),
    Input("new-eval-job", "data"),
)
def _eval_poll(_n, job_ref):
    if not launch_enabled() or not job_ref:
        raise dash.exceptions.PreventUpdate
    root = _root()
    job = next((j for j in bl.list_jobs(root) if j.id == job_ref["id"]), None)
    if job is None:
        return ""
    alive = bl.is_alive(job)
    result_path = root / job_ref["json"]
    parts: list = [
        html.Div(
            [
                html.Strong("Test point "),
                dbc.Badge("running…" if alive else "done", color="info" if alive else "secondary"),
            ]
        )
    ]
    if result_path.is_file():
        try:
            res = json.loads(result_path.read_text())
            parts.append(
                eval_view(res)
                if res.get("ok")
                else _alert(
                    "No metrics came back (the simulation failed or nothing could be measured) -- "
                    "see the log below.",
                    "warning",
                )
            )
        except (OSError, ValueError):
            pass
    parts.append(
        html.Details(
            [
                html.Summary("log", className="small text-muted"),
                html.Pre(bl.log_tail(job, 30), className="small"),
            ]
        )
    )
    return parts


@callback(
    Output("new-launch-msg", "children"),
    Input("new-launch", "n_clicks"),
    State("new-name", "value"),
    State("new-host", "value"),
    prevent_initial_call=True,
)
def _launch(n, name, host):
    if not n or not launch_enabled() or not name:
        raise dash.exceptions.PreventUpdate
    try:
        job = bl.launch(
            bl.LaunchRequest(config=f"{name}.yaml", host=None if host in (None, _THIS) else host),
            _root(),
        )
    except (bl.LaunchError, ValueError) as exc:
        return _alert(str(exc))
    return dbc.Alert(
        [
            "Launched ",
            html.Code(job.config),
            f" on {job.where} (pid {job.pid}). ",
            dcc.Link("Open the Launch page", href="/launch"),
            " or the Runs page.",
        ],
        color="success",
        dismissable=True,
    )


@callback(
    Output("new-launch-msg", "children", allow_duplicate=True),
    Input("new-enqueue", "n_clicks"),
    State("new-name", "value"),
    State("new-qseed", "value"),
    prevent_initial_call=True,
)
def _enqueue(n, name, seed):
    """Queue the saved config (+ seed) for `bopac-queue run` instead of launching locally."""
    if not n or not launch_enabled() or not name:
        raise dash.exceptions.PreventUpdate
    from bopac.board.pages import queue as qpage

    try:
        jid = qpage.enqueue_config(f"{name}.yaml", seed, _root())
    except (OSError, ValueError) as exc:
        return _alert(str(exc))
    return dbc.Alert(
        ["Queued ", html.Code(jid), ". ", dcc.Link("Open the Queue page", href="/queue")],
        color="success",
        dismissable=True,
    )


dash.register_page(__name__, path="/new", name="New", layout=layout)

"""The "copy design" popup: pick which values (BO parameters / netlist
values) and which format (`analysis.DESIGN_FORMATS`: YAML, a tab-separated
table, ``--fix`` flags, JSON), see a preview, copy it.

A page adds the popup once (`design_modal()`) and any number of
`open_button(...)`s; each button carries its own context in its
pattern-matching id -- the run(s) (comma-joined) and the trial (-1 = the
incumbent). The run page's header button copies the *selected* trial instead,
so it has its own opener (`run.py`'s `_open_selected_design`) writing the same
`design-ctx` store.
"""

from __future__ import annotations

import dash
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, callback, ctx, dcc, html

from bopac import analysis
from bopac.board import data

MODAL, CTX, SOURCE, FORMAT, PREVIEW, CLOSE = (
    "design-modal", "design-ctx", "design-source", "design-format", "design-preview",
    "design-close",
)
_SOURCES = {"param": "BO parameters", "netlist": "netlist values (Maestro variables)"}
INCUMBENT = -1


def _results_dir():
    from bopac.board import app as _app

    return _app.results_dir()


def open_button(runs: list[str], label: str = "copy design…", *, trial: int = INCUMBENT,
                **button_kw):
    """A button that opens the popup for `runs` (one run, or several for the
    compare page) at `trial` (default: each run's incumbent)."""
    return dbc.Button(
        label,
        id={"type": "design-open", "runs": ",".join(runs), "trial": int(trial)},
        color="info", outline=True, size="sm", **button_kw,
    )


def design_modal():
    return html.Div([
        dcc.Store(id=CTX),
        dbc.Modal(
            [
                dbc.ModalHeader(dbc.ModalTitle("Copy design")),
                dbc.ModalBody([
                    html.Div(id="design-what", className="text-muted small mb-2"),
                    dbc.Row([
                        dbc.Col([
                            html.Label("values", className="picker-label"),
                            dbc.RadioItems(
                                id=SOURCE, value="param",
                                options=[{"label": v, "value": k} for k, v in _SOURCES.items()],
                            ),
                        ], md=5),
                        dbc.Col([
                            html.Label("format", className="picker-label"),
                            dbc.RadioItems(
                                id=FORMAT, value="yaml",
                                options=[{"label": v, "value": k}
                                         for k, v in analysis.DESIGN_FORMATS.items()],
                            ),
                        ], md=7),
                    ], class_name="mb-2"),
                    html.Pre(id=PREVIEW, className="design-preview"),
                ]),
                dbc.ModalFooter([
                    html.Span([dcc.Clipboard(target_id=PREVIEW, className="copy-chip-icon"),
                               html.Span("copy", className="copy-chip-label")],
                              className="copy-chip me-auto", title="copy the preview"),
                    dbc.Button("close", id=CLOSE, size="sm", color="secondary", outline=True),
                ]),
            ],
            id=MODAL, is_open=False, size="lg", scrollable=True,
        ),
    ])


def designs_for(names: list[str], trial: int | None, source: str, results_dir):
    """`(label, values)` per run for `analysis.design_text`."""
    out = []
    for name in names:
        try:
            run = data.get_run(name, results_dir)
        except (ValueError, OSError):
            continue
        values = analysis.design(run, trial, kind=source)
        label = analysis.design_label(run, trial)
        if source == "netlist":
            label += "  (netlist values)"
        out.append((label, values))
    return out


@callback(
    Output(MODAL, "is_open"),
    Output(CTX, "data"),
    Input({"type": "design-open", "runs": ALL, "trial": ALL}, "n_clicks"),
    Input(CLOSE, "n_clicks"),
    prevent_initial_call=True,
)
def _open_design(clicks, _close):
    trig = ctx.triggered_id
    if trig == CLOSE:
        return False, dash.no_update
    if not isinstance(trig, dict) or not any(clicks or []):
        raise dash.exceptions.PreventUpdate   # pattern inputs fire once on render
    trial = None if trig["trial"] == INCUMBENT else int(trig["trial"])
    return True, {"runs": trig["runs"].split(","), "trial": trial}


@callback(
    Output(PREVIEW, "children"),
    Output("design-what", "children"),
    Output(SOURCE, "options"),
    Input(CTX, "data"),
    Input(SOURCE, "value"),
    Input(FORMAT, "value"),
    prevent_initial_call=True,
)
def _preview_design(context, source, fmt):
    if not context:
        raise dash.exceptions.PreventUpdate
    rd = _results_dir()
    names, trial = context["runs"], context.get("trial")
    netlist = designs_for(names, trial, "netlist", rd)
    has_netlist = any(v for _, v in netlist)
    options = [{"label": _SOURCES["param"], "value": "param"},
               {"label": _SOURCES["netlist"] + ("" if has_netlist else " -- not recorded"),
                "value": "netlist", "disabled": not has_netlist}]
    if source == "netlist" and not has_netlist:
        source = "param"
    designs = netlist if source == "netlist" else designs_for(names, trial, "param", rd)
    text = analysis.design_text(designs, fmt) or "(no design to copy -- no feasible incumbent)"
    which = "incumbent" if trial is None else f"trial {trial}"
    what = (f"{names[0]} -- {which}" if len(names) == 1
            else f"{len(names)} runs -- each run's {which}")
    return text, what, options

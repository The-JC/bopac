"""The "back-annotate" popup: write a run's best design (or the trial picked in a chart) back into
the Maestro testbench it came from.

Nothing is written until the apply button is pressed. Opening the popup *reads* the open Maestro
session(s) and shows each design variable's current value next to the new one; applying sets only
variables the session already has and reads them back (`bopac.backannotate`). The popup is added
once to the run page (`modal()`); the header button (`BUTTON`) opens it for the run and the
selected trial.

Like Launch, it is only available when the board is bound to loopback: it drives your Virtuoso.
"""

from __future__ import annotations

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback, ctx, dcc, html

from bopac import analysis
from bopac import backannotate as ba
from bopac.board import data

BUTTON = "ba-open"
MODAL, CTX, WHAT, PORT, SESSION, REFRESH, WARN, TABLE, APPLY, CLOSE, MSG, BUMP = (
    "ba-modal", "ba-ctx", "ba-what", "ba-port", "ba-session", "ba-refresh", "ba-warn", "ba-table",
    "ba-apply", "ba-close", "ba-msg", "ba-bump",
)


def _results_dir():
    from bopac.board import app as _app

    return _app.results_dir()


def _root():
    from bopac.board.pages.launch import _root as root

    return root()


def _enabled() -> bool:
    from bopac.board.pages.launch import launch_enabled

    return launch_enabled()


def design_variables(name: str, trial: int | None) -> tuple[dict[str, str], str]:
    """`({maestro_var: text}, problem)` of a run's trial (None: the incumbent)."""
    run = data.get_run(name, _results_dir())
    problem = str(run.manifest.get("problem") or "")
    values = analysis.design(run, trial, kind="netlist") or {}
    return ba.maestro_variables(values, problem), problem


def button(*, enabled_design: bool = True):
    """The run header's button (its label follows the selected trial, see `run.py`)."""
    why = None
    if not _enabled():
        why = "Back-annotating drives your Virtuoso: available when the board runs on loopback."
    elif not enabled_design:
        why = "This run has no feasible incumbent to back-annotate."
    return html.Span(
        dbc.Button("back-annotate…", id=BUTTON, color="success", outline=True, size="sm",
                   class_name="ms-2", disabled=why is not None),
        className="tip-wrap",
        title=why or "Write the incumbent (or the trial selected in a chart) back into its "
        "Maestro testbench as design variables. Asks first and shows what changes.",
    )


def modal():
    return html.Div([
        dcc.Store(id=CTX),
        dcc.Store(id=BUMP, data=0),
        dbc.Modal(
            [
                dbc.ModalHeader(dbc.ModalTitle("Back-annotate to Maestro")),
                dbc.ModalBody([
                    html.Div(id=WHAT, className="text-muted small mb-2"),
                    dbc.Row([
                        dbc.Col([
                            html.Label("bridge port", className="picker-label"),
                            dbc.Input(id=PORT, type="number", value=ba.default_port(),
                                      debounce=True, size="sm"),
                        ], md=3),
                        dbc.Col([
                            html.Label("Maestro session", className="picker-label"),
                            dcc.Dropdown(id=SESSION, options=[], clearable=False,
                                         placeholder="no session found"),
                        ], md=9),
                    ], className="mb-2"),
                    html.Div(id=WARN),
                    dcc.Loading(html.Div(id=TABLE), type="dot", color="#6cc3d5"),
                    html.Div(id=MSG, className="mt-2"),
                ]),
                dbc.ModalFooter([
                    dbc.Button("Refresh", id=REFRESH, size="sm", color="outline-secondary",
                               className="me-auto"),
                    dbc.Button("Close", id=CLOSE, size="sm", color="secondary", className="me-2"),
                    dbc.Button("Set variables in Maestro", id=APPLY, size="sm", color="success",
                               disabled=True),
                ]),
            ],
            id=MODAL, size="lg", scrollable=True, is_open=False, keyboard=True,
        ),
    ])


_STATE_TEXT = {
    "changed": ("will change", "warning"),
    "same": ("already set", "secondary"),
    "missing": ("not in Maestro -- skipped", "danger"),
}


def _table(rows: list[ba.Row]):
    body = []
    for r in rows:
        text, color = _STATE_TEXT[r.state]
        body.append(html.Tr([
            html.Td(html.Code(r.name)),
            html.Td(r.current if r.current is not None else "—", className="text-muted"),
            html.Td(r.new, className="fw-bold"),
            html.Td(dbc.Badge(text, color=color)),
        ]))
    return dbc.Table([html.Thead(html.Tr([html.Th(h) for h in (
        "design variable", "in Maestro now", "best design", "")])), html.Tbody(body)],
        size="sm", borderless=True, className="mb-0")


def _what(name: str, trial: int | None, problem: str, expected) -> str:
    which = "incumbent" if trial is None else f"trial {trial}"
    src = f" · from {expected[0]}/{expected[1]}" if expected else ""
    return f"{name} -- {which}{src}"


@callback(
    Output(MODAL, "is_open"), Output(CTX, "data"), Output(MSG, "children", allow_duplicate=True),
    Input(BUTTON, "n_clicks"), Input(CLOSE, "n_clicks"),
    State("selected-trial", "data"), State("run-name", "data"),
    prevent_initial_call=True,
)
def _open(n, _close, selected, name):
    if ctx.triggered_id == CLOSE:
        return False, dash.no_update, dash.no_update
    if not n or not name or not _enabled():
        raise dash.exceptions.PreventUpdate
    return True, {"run": name, "trial": None if selected is None else int(selected)}, ""


_APPLY_LABEL = "Set variables in Maestro"


def _nothing(alert, what: str = "") -> tuple:
    """`_plan`'s outputs when there is nothing to show but a message (apply stays disabled)."""
    return alert, "", what, [], None, True, _APPLY_LABEL


@callback(
    Output(TABLE, "children"), Output(WARN, "children"), Output(WHAT, "children"),
    Output(SESSION, "options"), Output(SESSION, "value"), Output(APPLY, "disabled"),
    Output(APPLY, "children"),
    Input(CTX, "data"), Input(REFRESH, "n_clicks"), Input(SESSION, "value"),
    Input(BUMP, "data"), State(PORT, "value"),
    prevent_initial_call=True,
)
def _plan(context, _refresh, session, _bump, port):
    """Read the open session(s) and the variables' current values (writes nothing)."""
    if not context or not _enabled():
        raise dash.exceptions.PreventUpdate
    name, trial = context["run"], context["trial"]
    no = dash.no_update
    try:
        variables, problem = design_variables(name, trial)
    except (ValueError, OSError) as exc:
        return _nothing(dbc.Alert(str(exc), color="danger"))
    expected = ba.expected_source(_root(), problem)
    what = _what(name, trial, problem, expected)
    if not variables:
        return _nothing(dbc.Alert("This run has no design to back-annotate (no feasible "
                                  "incumbent).", color="warning"), what)
    try:
        pl = ba.plan(variables, expected=expected, session=session or None,
                     port=int(port) if port else None)
    except ba.BackAnnotateError as exc:
        return _nothing(dbc.Alert(str(exc), color="danger"), what)
    options = [{"label": s.label, "value": s.id} for s in pl.sessions]
    warn = [dbc.Alert(w, color="warning", className="py-1 small") for w in pl.warnings]
    if pl.blocked:
        warn.append(dbc.Alert(pl.blocked, color="danger", className="py-1 small"))
    # choose the session for the user only when they have not picked one themselves
    value = no if (session and ctx.triggered_id == SESSION) else (
        pl.session.id if pl.session else None)
    n = pl.n_changes
    label = (f"Set {n} variable{'s' if n != 1 else ''} in Maestro" if n
             else "Nothing to change")
    return (_table(pl.rows) if pl.rows else "", warn, what, options, value, not pl.can_apply,
            label)


@callback(
    Output(MSG, "children", allow_duplicate=True), Output(BUMP, "data"),
    Input(APPLY, "n_clicks"),
    State(CTX, "data"), State(SESSION, "value"), State(PORT, "value"), State(BUMP, "data"),
    prevent_initial_call=True,
)
def _apply(n, context, session, port, bump):
    if not n or not context or not session or not _enabled():
        raise dash.exceptions.PreventUpdate
    try:
        variables, _problem = design_variables(context["run"], context["trial"])
        results = ba.apply(variables, session, port=int(port) if port else None)
    except (ba.BackAnnotateError, ValueError, OSError) as exc:
        return dbc.Alert(str(exc), color="danger"), dash.no_update
    done = [r for r in results if not r.skipped and not r.unchanged and r.ok]
    bad = [r for r in results if not r.skipped and not r.unchanged and not r.ok]
    skipped = [r for r in results if r.skipped]
    alerts = []
    if done:
        alerts.append(dbc.Alert(
            f"Set {len(done)} variable(s) in the Maestro session and read them back. Run "
            "the simulation there to check the design.", color="success", className="py-2"))
    if bad:
        alerts.append(dbc.Alert(
            "Not what was written: " + ", ".join(f"{r.name} (wanted {r.wanted}, read {r.got})"
                                                 for r in bad), color="danger", className="py-2"))
    if skipped:
        alerts.append(dbc.Alert("Skipped (not variables of this session): "
                                + ", ".join(r.name for r in skipped),
                                color="secondary", className="py-2 small"))
    return alerts, (bump or 0) + 1

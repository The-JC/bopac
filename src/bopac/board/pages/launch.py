"""Launch page: start / stop campaigns from the board (what `bopac-run` does on
the command line), on this machine or a pool host.

A launched campaign is an ordinary detached `bopac-run` process (`bopac.launch`)
-- it appears on the Runs page by itself through its `status.json`; this page
only tracks the *launch*: state, the run directories it opened, a log tail, Stop
(SIGINT: the run is finalized in place, exactly like Ctrl-C).

Starting processes from a web page is only acceptable for a single user on a
loopback-bound board (the documented `ssh -L` setup): the page is disabled
unless `HOST` is a loopback address (`bopac-board` pins it) or
`BOPAC_ALLOW_LAUNCH=1` says you know better.
"""

from __future__ import annotations

import os
from pathlib import Path

import dash
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, callback, clientside_callback, ctx, dcc, html

from bopac import experiment as ex
from bopac import launch as bl

_LOOPBACK = {"127.0.0.1", "localhost", "::1"}
_THIS = "__this__"


def launch_enabled() -> bool:
    return os.environ.get("BOPAC_ALLOW_LAUNCH") == "1" or os.environ.get("HOST", "") in _LOOPBACK


def _root() -> Path:
    return Path(os.environ.get("BOPAC_ROOT") or Path.cwd())


def _num(v) -> int | None:
    """A dbc number input: None / '' -> None, else an int (a float like 5.5
    is passed on as-is so `validate` rejects it with a clear message)."""
    if v is None or v == "":
        return None
    return int(v) if float(v).is_integer() else v


def request_from_form(
    config, trials, survey, batch_size, threads, seed, repeat, host, hosts
) -> bl.LaunchRequest:
    survey = (survey or "").strip() or None
    return bl.LaunchRequest(
        config=config or "", trials=_num(trials), survey=survey, seed=_num(seed),
        threads=_num(threads), batch_size=_num(batch_size), repeat=_num(repeat) or 1,
        host=None if host in (None, "", _THIS) else host,
        hosts=list(hosts) if hosts else None,
    )


def progress_bar(o: bl.Outcome, *, height: str = "0.9rem"):
    """Trials done out of planned; striped + animated while the launch runs. Blank until the
    first run has said how many trials it plans."""
    if not o.total:
        return html.Div()
    pct = round(100 * (o.fraction or 0.0))
    return dbc.Progress(
        value=pct, label=f"{o.done}/{o.total}", color=o.color, striped=o.label == "running",
        animated=o.label == "running", style={"height": height, "minWidth": "10rem",
                                              "maxWidth": "28rem"}, className="my-1",
    )


def _fmt(x: float | None) -> str:
    return "—" if x is None else f"{x:.6g}"


def result_line(s: ex.ArmSummary) -> str:
    """What a launch has found so far: the best objective (a median and range over several runs),
    how often a feasible design turned up, and after how many trials."""
    if not s.runs:
        return ""
    many = len(s.runs) > 1
    name = s.metric or "objective"
    if s.bests:
        text = f"best {name} {_fmt(s.best)}"
        if many and len(s.bests) > 1:
            text = (f"best {name} {_fmt(s.best)} (median {_fmt(s.median_best)}, "
                    f"{_fmt(min(s.bests))} … {_fmt(max(s.bests))})")
    else:
        text = "no feasible design yet"
    if many:
        first = s.median_first_feasible
        text += f" · feasible in {s.found}/{len(s.runs)} runs"
        if first is not None:
            text += f" · first feasible at trial {_fmt(first)} (median)"
    elif s.runs[0].feasible:
        text += f" · {s.runs[0].feasible} feasible trials, first at #{s.runs[0].first_feasible}"
    return text


def _outcome_cell(o: bl.Outcome, result: str = ""):
    """The state badge, the progress bar and a one-line detail (each run's trials / why it
    failed)."""
    return [
        dbc.Badge(o.label, color=o.color),
        progress_bar(o),
        html.Div(result, className="small", style={"maxWidth": "28rem"}) if result else html.Div(),
        html.Div(o.detail[:140] + ("…" if len(o.detail) > 140 else ""), title=o.detail,
                 className="small text-muted", style={"maxWidth": "28rem"}),
    ]


def _state_badge(alive: bool | None) -> dbc.Badge:
    if alive is None:
        return dbc.Badge("unreachable", color="warning")
    if alive:
        return dbc.Badge("running", color="success")
    return dbc.Badge("exited", color="secondary")


def _stop_tip(alive: bool | None) -> str:
    what = "Interrupt this campaign (Ctrl-C): the run is finalized in place, nothing is lost."
    if alive is True:
        return what
    why = ("this launch is no longer running" if alive is False
           else "its host cannot be reached, so its state is unknown")
    return f"{what} Disabled: {why}."


def _remove_tip(alive: bool | None) -> str:
    what = "Forget this launch (its record and log). The runs it produced are kept."
    if alive is False:
        return what
    why = ("it is still running -- stop it first" if alive is True
           else "its host cannot be reached, so it may still be running")
    return f"{what} Disabled: {why}."


def jobs_view(jobs: list[bl.Job]):
    if not jobs:
        return dbc.Alert("No launches yet.", color="light")
    rows = []
    for j in jobs:
        alive = bl.is_alive(j)
        o = bl.outcome(j, alive)
        run_paths = bl.run_dirs(j)
        summary = ex.launch_summary(j) if j.kind != "eval" and run_paths else None
        links = [dcc.Link(d.name, href=f"/run/{d.name}", className="me-2") for d in run_paths]
        if len(run_paths) >= 2:  # all the runs of this launch side by side
            links.append(html.Div(dcc.Link(
                dbc.Button(f"Compare all {len(run_paths)} runs", size="sm", color="outline-primary",
                           className="mt-1"),
                href="/compare?runs=" + ",".join(d.name for d in run_paths))))
        flags = " ".join(a for a in j.args if a != "--plain")
        rows.append(html.Tr([
            html.Td(html.Code(j.id)),
            html.Td(j.config),
            html.Td(j.where),
            html.Td(_outcome_cell(o, result_line(summary) if summary else "")),
            html.Td(bl.fmt_duration(o.wall), className="text-nowrap"),
            html.Td(links or html.Span("—", className="text-muted")),
            html.Td([
                html.Span(
                    dbc.Button("Load setup", id={"kind": "launch-setup", "id": j.id}, size="sm",
                               color="outline-primary", disabled=j.kind == "eval"),
                    className="tip-wrap me-1",
                    title="Fill the launch form at the top with this launch's setup (config, "
                    "trials, survey, seed, repeat, hosts ...) to run it again or tweak it."
                    if j.kind != "eval" else "A test point has no campaign setup to load.",
                ),
                html.Span(
                    dbc.Button("Log", id={"kind": "launch-log", "id": j.id}, size="sm",
                               color="outline-info"),
                    className="tip-wrap me-1",
                    title="Open the full log of this launch (scrollable; follows a running one).",
                ),
                html.Span(
                    dbc.Button("Stop", id={"kind": "launch-stop", "id": j.id}, size="sm",
                               color="outline-danger", disabled=alive is not True),
                    className="tip-wrap me-1",
                    title=_stop_tip(alive),
                ),
                html.Span(
                    dbc.Button("Remove", id={"kind": "launch-remove", "id": j.id}, size="sm",
                               color="outline-secondary", disabled=alive is not False),
                    className="tip-wrap",
                    title=_remove_tip(alive),
                ),
            ]),
        ]))
        rows.append(html.Tr(html.Td(
            html.Details([html.Summary(flags, className="small text-muted"),
                          html.Pre(bl.log_tail(j, 25), className="launch-log launch-log-inline")]),
            colSpan=7)))
    heads = ("launch", "config", "where", "state", "wall time", "runs", "")
    return dbc.Table([html.Thead(html.Tr([html.Th(h) for h in heads])), html.Tbody(rows)],
                     size="sm", borderless=True)


def layout(**_kwargs):
    root = _root()
    pool = bl.candidate_hosts()
    if not launch_enabled():
        return dbc.Alert(
            "Launching is disabled: the board is not bound to a loopback address. Start it "
            "with `bopac-board` (127.0.0.1) and tunnel with ssh -L, or set BOPAC_ALLOW_LAUNCH=1.",
            color="warning")
    configs = bl.list_configs(root)
    field = lambda label, comp: dbc.Col([dbc.Label(label, className="small mb-0"), comp],  # noqa: E731
                                        md=2, xs=6)
    num = lambda i, ph: dbc.Input(id=i, type="number", min=1, step=1, placeholder=ph,  # noqa: E731
                                  debounce=True)
    return html.Div([
        html.H4("Launch a campaign"),
        dbc.Row([
            dbc.Col([dbc.Label("config", className="small mb-0"),
                     dcc.Dropdown(id="launch-config", options=configs,
                                  value=configs[0] if configs else None, clearable=False)], md=4),
            field("trials", num("launch-trials", "from config")),
            field("survey", dbc.Input(id="launch-survey", type="text", placeholder="e.g. 2d")),
            field("batch size", num("launch-batch", "from config")),
        ], className="mb-2"),
        dbc.Row([
            field("threads", num("launch-threads", "from config")),
            field("seed", dbc.Input(id="launch-seed", type="number", min=0, step=1,
                                    placeholder="random")),
            field("repeat", dbc.Input(id="launch-repeat", type="number", min=1, step=1, value=1)),
            dbc.Col([dbc.Label("run on (repeat = 1)", className="small mb-0"),
                     dcc.Dropdown(id="launch-host", clearable=False, value=_THIS,
                                  options=[{"label": "this machine", "value": _THIS},
                                           *({"label": h, "value": h} for h in pool)])], md=3),
            dbc.Col([dbc.Label("spread over (repeat > 1, blank = whole pool)",
                               className="small mb-0"),
                     dcc.Dropdown(id="launch-hosts", multi=True, options=pool)], md=3),
        ], className="mb-3"),
        html.Span(
            dbc.Button("Launch", id="launch-go", color="primary", className="me-2"),
            className="tip-wrap",
            title="Start the chosen config as a detached campaign (on this machine or a pool "
            "host). It shows up below and on the Runs page.",
        ),
        html.Span(
            dbc.Button("Add to queue", id="launch-enqueue", color="outline-primary",
                       className="me-2"),
            className="tip-wrap",
            title="Queue this request for `bopac-queue run` (it starts when a pool host has "
            "free capacity) instead of launching it now. A chosen host is kept as a constraint.",
        ),
        html.Span(
            dbc.Button("Show host load", id="launch-load", color="outline-secondary", size="sm"),
            className="tip-wrap",
            title="Rank the host pool by its current load (cload) to pick a quiet machine.",
        ),
        html.Div(id="launch-msg", className="mt-2"),
        dcc.Loading(html.Div(id="launch-load-out", className="mt-2 small"), type="dot",
                    color="#6cc3d5"),
        html.Hr(),
        html.H5("Experiment: compare a setting"),
        html.Div(
            "Runs one config several ways -- one run setting varied over a few values, the same "
            "seeds for every value -- then lines the results up (feasible found, trials to first "
            "feasible, best objective) and links the Compare page.",
            className="small text-muted mb-2",
        ),
        dbc.Row([
            dbc.Col([dbc.Label("config", className="small mb-0"),
                     dcc.Dropdown(id="exp-config", options=configs,
                                  value=configs[0] if configs else None, clearable=False)],
                    md=3),
            dbc.Col([dbc.Label("setting to vary", className="small mb-0"),
                     dcc.Dropdown(id="exp-key", clearable=False, maxHeight=340,
                                  options=[{"label": f"{x.label}  ({x.key})", "value": x.key}
                                           for x in ex.variable_settings()],
                                  value=_DEFAULT_EXP_KEY)], md=5),
            dbc.Col([
                dbc.Label("values", className="small mb-0"),
                # a fixed list of options (choice / on-off): removable chips with autocomplete
                html.Div(dcc.Dropdown(id="exp-values-pick", multi=True, clearable=False,
                                      maxHeight=340, **_pick_widgets(_DEFAULT_EXP_KEY)["pick"]),
                         id="exp-pick-wrap"),
                # numbers and free text have no list to pick from: type them, comma separated
                html.Div(dbc.Input(id="exp-values", type="text", placeholder="e.g. 3, 5, 8"),
                         id="exp-text-wrap", style={"display": "none"}),
            ], md=4),
        ], className="mb-2"),
        dbc.Row([
            field("seeds per value", dbc.Input(id="exp-seeds", type="number", min=1, max=16,
                                               step=1, value=3)),
            field("trials", num("exp-trials", "from config")),
            field("survey", dbc.Input(id="exp-survey", type="text", placeholder="from config")),
            dbc.Col([dbc.Label("spread over (blank = whole pool)", className="small mb-0"),
                     dcc.Dropdown(id="exp-hosts", multi=True, options=pool)], md=4),
        ], className="mb-3"),
        html.Span(
            dbc.Button("Start experiment", id="exp-go", color="primary", className="me-2"),
            className="tip-wrap",
            title="Write one variant config per value (extending the chosen config), launch each "
            "with the same seeds, and track them below.",
        ),
        html.Div(id="exp-msg", className="mt-2"),
        html.Div(id="exp-list", className="mt-3"),
        html.Hr(),
        html.Div([
            html.H5("Launches", className="d-inline me-3"),
            html.Span(
                dbc.Button("Remove all stopped", id="launch-clear", size="sm",
                           color="outline-secondary"),
                className="tip-wrap",
                title="Forget every launch that has exited (records and logs; the runs are kept).",
            ),
        ]),
        dcc.Store(id="launch-bump", data=0),
        dcc.Store(id="launch-log-job"),
        dcc.Store(id="launch-confirm"),
        dbc.Modal(
            [
                dbc.ModalHeader(dbc.ModalTitle("Remove")),
                dbc.ModalBody(id="launch-confirm-body"),
                dbc.ModalFooter([
                    dbc.Button("Cancel", id="launch-confirm-cancel", size="sm",
                               color="secondary", className="me-auto"),
                    dbc.Button("Remove, keep the runs", id="launch-confirm-keep", size="sm",
                               color="outline-primary", className="me-2"),
                    dbc.Button("Remove and move runs to Trash", id="launch-confirm-trash",
                               size="sm", color="danger"),
                ]),
            ],
            id="launch-confirm-modal", is_open=False, keyboard=True,
        ),
        dcc.Store(id="launch-scroll"),
        dcc.Store(id="launch-scroll-done"),
        dcc.Store(id="launch-log-scroll"),
        dbc.Modal(
            [
                dbc.ModalHeader(dbc.ModalTitle(id="launch-log-title")),
                dbc.ModalBody(
                    html.Pre(id="launch-log-body", className="launch-log"),
                ),
                dbc.ModalFooter([
                    dbc.Checkbox(id="launch-log-follow", label="follow (auto-refresh, stay at "
                                 "the end)", value=True, className="me-3"),
                    dbc.Checkbox(id="launch-log-wrap", label="wrap lines", value=True,
                                 className="me-auto"),
                    dbc.Button("Refresh", id="launch-log-refresh", size="sm",
                               color="outline-secondary", className="me-2"),
                    dbc.Button("To top", id="launch-log-top", size="sm",
                               color="outline-secondary", className="me-2"),
                    dbc.Button("Copy log", id="launch-log-copy", size="sm",
                               color="outline-secondary", className="me-2"),
                    dbc.Button("Close", id="launch-log-close", size="sm", color="secondary"),
                ]),
            ],
            id="launch-log-modal", size="xl", scrollable=True, is_open=False, keyboard=True,
        ),
        dcc.Interval(id="launch-tick", interval=4000),
        html.Div(id="launch-jobs"),
    ])


@callback(
    Output("launch-msg", "children"), Output("launch-bump", "data"),
    Input("launch-go", "n_clicks"),
    State("launch-config", "value"), State("launch-trials", "value"),
    State("launch-survey", "value"), State("launch-batch", "value"),
    State("launch-threads", "value"), State("launch-seed", "value"),
    State("launch-repeat", "value"), State("launch-host", "value"),
    State("launch-hosts", "value"), State("launch-bump", "data"),
    prevent_initial_call=True,
)
def _go(n, config, trials, survey, batch, threads, seed, repeat, host, hosts, bump):
    if not n or not launch_enabled():
        raise dash.exceptions.PreventUpdate
    try:
        job = bl.launch(request_from_form(config, trials, survey, batch, threads, seed,
                                         repeat, host, hosts or []), _root())
    except (bl.LaunchError, ValueError, TypeError) as exc:
        return dbc.Alert(str(exc), color="danger", dismissable=True), bump
    return (dbc.Alert(f"Launched {job.config} on {job.where} (pid {job.pid}).",
                      color="success", dismissable=True), (bump or 0) + 1)


@callback(
    Output("launch-msg", "children", allow_duplicate=True),
    Input("launch-enqueue", "n_clicks"),
    State("launch-config", "value"), State("launch-trials", "value"),
    State("launch-survey", "value"), State("launch-batch", "value"),
    State("launch-threads", "value"), State("launch-seed", "value"),
    State("launch-repeat", "value"), State("launch-host", "value"),
    State("launch-hosts", "value"),
    prevent_initial_call=True,
)
def _enqueue(n, config, trials, survey, batch, threads, seed, repeat, host, hosts):
    if not n or not launch_enabled():
        raise dash.exceptions.PreventUpdate
    from bopac.board.pages import queue as qpage

    try:
        jid = qpage.enqueue_request(request_from_form(
            config, trials, survey, batch, threads, seed, repeat, host, hosts or []), _root())
    except (bl.LaunchError, ValueError, TypeError, OSError) as exc:
        return dbc.Alert(str(exc), color="danger", dismissable=True)
    link = dcc.Link("Open the Queue tab", href="/queue")
    return dbc.Alert(["Queued ", html.Code(jid), ". ", link],
                     color="success", dismissable=True)


@callback(Output("launch-jobs", "children"), Input("launch-tick", "n_intervals"),
          Input("launch-bump", "data"))
def _jobs(_n, _bump):
    if not launch_enabled():
        raise dash.exceptions.PreventUpdate
    return jobs_view(bl.list_jobs(_root()))


@callback(Output("launch-bump", "data", allow_duplicate=True),
          Input({"kind": "launch-stop", "id": ALL}, "n_clicks"), State("launch-bump", "data"),
          prevent_initial_call=True)
def _stop(clicks, bump):
    trig = ctx.triggered_id
    if not launch_enabled() or not isinstance(trig, dict) or not any(c for c in clicks if c):
        raise dash.exceptions.PreventUpdate
    for j in bl.list_jobs(_root()):
        if j.id == trig["id"]:
            bl.stop(j)
    return (bump or 0) + 1


@callback(Output("launch-load-out", "children"), Input("launch-load", "n_clicks"),
          prevent_initial_call=True)
def _load(n):
    if not n or not launch_enabled():
        raise dash.exceptions.PreventUpdate
    pool = bl.candidate_hosts()
    if not pool:
        return "No pool configured (.env.hosts / BOPAC_REPEAT_HOSTS)."
    loads = bl.host_loads(pool)
    ranked = sorted(pool, key=lambda h: loads.get(bl.short_host(h), float("inf")))
    return " · ".join(f"{h}: {loads[bl.short_host(h)]:.1f}" if bl.short_host(h) in loads
                      else f"{h}: ?" for h in ranked)


dash.register_page(__name__, path="/launch", name="Launch", layout=layout)


def _trash_runs_into(failed: list[str]):
    """A `trash_runs` callback for `launch.remove_job`: move each run to the board's Trash
    (restorable on the Trash page); a run that cannot be moved (still active) is reported."""
    def trash(runs: list[Path]) -> None:
        from bopac.board import data

        for r in runs:
            try:
                data.trash_run(r.name, r.parent)
            except (data.RunBusyError, FileNotFoundError, ValueError, OSError) as exc:
                failed.append(f"{r.name}: {exc}")
    return trash


def _affected_runs(root: Path, pending: dict) -> list[Path]:
    """The runs a removal would touch (what the confirmation lists)."""
    kind, ident = pending.get("kind"), pending.get("id")
    jobs = bl.list_jobs(root, limit=10_000)
    if kind == "job":
        jobs = [j for j in jobs if j.id == ident]
    elif kind == "all":
        jobs = [j for j in jobs if bl.is_alive(j) is False]
    elif kind == "exp":
        e = next((e for e in ex.list_experiments(root, limit=10_000) if e.id == ident), None)
        ids = {a.job_id for a in e.arms} if e else set()
        jobs = [j for j in jobs if j.id in ids]
    else:
        return []
    seen: list[Path] = []
    for j in jobs:
        seen += [r for r in bl.run_dirs(j) if r not in seen]
    return seen


def _confirm_body(pending: dict, runs: list[Path]):
    what = {"job": "this launch", "all": "every stopped launch",
            "exp": "this experiment"}.get(str(pending.get("kind")), "this")
    shown = ", ".join(r.name for r in runs[:6]) + (f" and {len(runs) - 6} more"
                                                   if len(runs) > 6 else "")
    return [
        html.P(f"Forget {what}: its record and log are removed."),
        html.P([html.Strong(f"{len(runs)} run(s)"), " were produced"
                + (f": {shown}." if runs else ".")]) if runs else
        html.P("It has no runs on disk."),
        html.P("Keep them (they stay on the Runs page), or move them to the Trash "
               "(restorable from the Trash page)?", className="text-muted small mb-0"),
    ]


@callback(
    Output("launch-confirm-modal", "is_open"), Output("launch-confirm", "data"),
    Output("launch-confirm-body", "children"), Output("launch-confirm-trash", "disabled"),
    Output("launch-bump", "data", allow_duplicate=True),
    Output("launch-msg", "children", allow_duplicate=True),
    Input({"kind": "launch-remove", "id": ALL}, "n_clicks"), Input("launch-clear", "n_clicks"),
    Input({"kind": "exp-remove", "id": ALL}, "n_clicks"),
    Input("launch-confirm-keep", "n_clicks"), Input("launch-confirm-trash", "n_clicks"),
    Input("launch-confirm-cancel", "n_clicks"),
    State("launch-confirm", "data"), State("launch-bump", "data"),
    prevent_initial_call=True,
)
def _remove(launch_clicks, clear, exp_clicks, keep, trash, cancel, pending, bump):
    """Remove asks first: keep the runs, move them to the Trash, or cancel."""
    trig = ctx.triggered_id
    no = dash.no_update
    if not launch_enabled() or trig is None:
        raise dash.exceptions.PreventUpdate
    root = _root()
    if trig == "launch-confirm-cancel":
        return False, None, no, no, no, no
    if trig in ("launch-confirm-keep", "launch-confirm-trash"):
        if not pending or not (keep or trash):
            raise dash.exceptions.PreventUpdate
        failed: list[str] = []
        cb = _trash_runs_into(failed) if trig == "launch-confirm-trash" else None
        kind, ident = pending.get("kind"), pending.get("id")
        if kind == "all":
            n = bl.remove_stopped(root, trash_runs=cb)
        elif kind == "exp":
            n = int(ex.remove(root, ident, trash_runs=cb))
        else:
            n = int(bl.remove_job(root, ident, trash_runs=cb))
        text = ("Nothing was removed (it is still running or its host is unreachable)." if not n
                else f"Removed {n} {'item' if n == 1 else 'items'}"
                + (" and moved their runs to the Trash." if cb else " (runs kept)."))
        alerts = [dbc.Alert(text, color="success" if n else "warning", dismissable=True,
                            duration=6000)]
        alerts += [dbc.Alert(f"Could not trash {f}", color="warning", dismissable=True)
                   for f in failed]
        return False, None, no, no, (bump or 0) + 1, alerts
    # one of the Remove buttons: ask
    if trig == "launch-clear":
        if not clear:
            raise dash.exceptions.PreventUpdate
        pend = {"kind": "all", "id": None}
    elif isinstance(trig, dict) and trig.get("kind") == "launch-remove":
        if not any(c for c in launch_clicks if c):
            raise dash.exceptions.PreventUpdate
        pend = {"kind": "job", "id": trig["id"]}
    elif isinstance(trig, dict) and trig.get("kind") == "exp-remove":
        if not any(c for c in exp_clicks if c):
            raise dash.exceptions.PreventUpdate
        pend = {"kind": "exp", "id": trig["id"]}
    else:
        raise dash.exceptions.PreventUpdate
    if pend["kind"] == "all" and not any(bl.is_alive(j) is False for j in bl.list_jobs(root)):
        return False, None, no, no, no, dbc.Alert(
            "No stopped launches to remove.", color="info", dismissable=True, duration=4000)
    runs = _affected_runs(root, pend)
    return True, pend, _confirm_body(pend, runs), not runs, no, no


@callback(
    Output("launch-log-modal", "is_open"), Output("launch-log-job", "data"),
    Input({"kind": "launch-log", "id": ALL}, "n_clicks"), Input("launch-log-close", "n_clicks"),
    prevent_initial_call=True,
)
def _open_log(clicks, close):
    trig = ctx.triggered_id
    if not launch_enabled() or trig is None:
        raise dash.exceptions.PreventUpdate
    if trig == "launch-log-close":
        return False, dash.no_update
    if isinstance(trig, dict) and any(c for c in clicks if c):
        return True, trig["id"]
    raise dash.exceptions.PreventUpdate


@callback(
    Output("launch-log-body", "children"), Output("launch-log-title", "children"),
    Input("launch-log-job", "data"), Input("launch-log-refresh", "n_clicks"),
    Input("launch-tick", "n_intervals"),
    State("launch-log-modal", "is_open"), State("launch-log-follow", "value"),
    prevent_initial_call=True,
)
def _show_log(job_id, _refresh, _tick, is_open, follow):
    """The log of the chosen launch. The 4 s tick only refreshes it while the window is open,
    "follow" is on and the launch is still running (so scrolling back through a finished log is
    never reset)."""
    if not launch_enabled() or not job_id or not is_open:
        raise dash.exceptions.PreventUpdate
    job = next((j for j in bl.list_jobs(_root()) if j.id == job_id), None)
    if job is None:
        return "(this launch was removed)", job_id
    if ctx.triggered_id == "launch-tick" and not (follow and bl.is_alive(job)):
        raise dash.exceptions.PreventUpdate
    o = bl.outcome(job, bl.is_alive(job))
    return bl.log_text(job), f"{job.config} on {job.where} -- {o.label}"


clientside_callback(
    """function(body, follow, top) {
        var e = document.getElementById('launch-log-body');
        if (!e) { return ''; }
        var box = e.closest('.modal-body') || e;
        var ctx = window.dash_clientside.callback_context;
        var trig = ctx && ctx.triggered_id;
        if (trig === 'launch-log-top') { box.scrollTop = 0; }
        else if (follow) { box.scrollTop = box.scrollHeight; }
        return '';
    }""",
    Output("launch-log-scroll", "data"),
    Input("launch-log-body", "children"), Input("launch-log-follow", "value"),
    Input("launch-log-top", "n_clicks"),
    prevent_initial_call=True,
)


clientside_callback(
    """function(n, body) {
        var ctx = window.dash_clientside.callback_context;
        if (!ctx || ctx.triggered_id !== 'launch-log-copy') { return 'Copy log'; }
        var e = document.getElementById('launch-log-body');
        var text = e ? e.innerText : (typeof body === 'string' ? body : '');
        function fallback() {
            var t = document.createElement('textarea');
            t.value = text; t.style.position = 'fixed'; t.style.opacity = '0';
            document.body.appendChild(t); t.select();
            var ok = false;
            try { ok = document.execCommand('copy'); } catch (err) { ok = false; }
            document.body.removeChild(t);
            return ok ? 'Copied' : 'Copy failed';
        }
        if (navigator.clipboard && window.isSecureContext) {
            return navigator.clipboard.writeText(text).then(
                function() { return 'Copied'; }, function() { return fallback(); });
        }
        return fallback();
    }""",
    Output("launch-log-copy", "children"),
    Input("launch-log-copy", "n_clicks"), Input("launch-log-body", "children"),
    prevent_initial_call=True,
)


# -- experiments ----------------------------------------------------------------------------


def experiment_card(root: Path, e: ex.Experiment):
    """One experiment: title, aggregate progress, the per-value summary, Compare / Stop / Remove."""
    finished = ex.is_finished(root, e)
    if finished:
        ex.fix_batch_ids(root, e)    # arms that shared one batch id get their own
    rows = ex.summarize(root, e)
    done, total = sum(r.done for r in rows), sum(r.total for r in rows)
    o = bl.Outcome("finished" if finished else "running", "success", "", done, total)
    link = ex.compare_url(root, e)
    body = [
        html.Tr([html.Td(r.value, className="fw-bold"), html.Td(len(r.runs)),
                 html.Td(f"{r.found}/{len(r.runs)}" if r.runs else "—"),
                 html.Td(_fmt(r.median_first_feasible)),
                 html.Td(_fmt(r.median_best)
                         + (f"  ({_fmt(min(r.bests))} … {_fmt(max(r.bests))})"
                            if len(r.bests) > 1 else "")),
                 html.Td(f"{r.done}/{r.total}" if r.total else "—"),
                 html.Td(dcc.Link("compare runs", href="/compare?runs="
                                  + ",".join(x.name for x in r.runs))
                         if len(r.runs) >= 2 else "—")])
        for r in rows
    ]
    return dbc.Card(dbc.CardBody([
        html.Div([
            html.Strong(e.title, className="me-3"),
            html.Span(f"{e.base} · {e.seeds} seed(s) from {e.seed} · {e.created} · "
                      f"wall {bl.fmt_duration(ex.wall_seconds(root, e))}",
                      className="small text-muted"),
        ]),
        progress_bar(o),
        dbc.Table([
            html.Thead(html.Tr([html.Th(h) for h in (
                "value", "runs", "feasible found", "first feasible (median trial)",
                "best objective (median, range)", "trials", "")])),
            html.Tbody(body)], size="sm", borderless=True, className="mb-2"),
        html.Div([
            dcc.Link(dbc.Button("Compare runs", size="sm", color="primary", className="me-2"),
                     href=link) if link else html.Span(
                dbc.Button("Compare runs", size="sm", color="primary", disabled=True,
                           className="me-2"),
                className="tip-wrap", title="Available once every arm has opened a run."),
            html.Span(dbc.Button("Stop", id={"kind": "exp-stop", "id": e.id}, size="sm",
                                 color="outline-danger", disabled=finished, className="me-2"),
                      className="tip-wrap",
                      title="Interrupt every arm (each run is finalized in place)."),
            html.Span(dbc.Button("Remove", id={"kind": "exp-remove", "id": e.id}, size="sm",
                                 color="outline-secondary", disabled=not finished),
                      className="tip-wrap",
                      title="Forget this experiment (record, variant configs, launch records). "
                      "The runs are kept." if finished else
                      "Disabled: an arm is still running -- stop it first."),
        ]),
    ]), className="mb-3")


def experiments_view(root: Path):
    exps = ex.list_experiments(root)
    if not exps:
        return html.Div("No experiments yet.", className="small text-muted")
    return html.Div([experiment_card(root, e) for e in exps])


@callback(Output("exp-list", "children"), Input("launch-tick", "n_intervals"),
          Input("launch-bump", "data"))
def _exp_list(_n, _bump):
    if not launch_enabled():
        raise dash.exceptions.PreventUpdate
    return experiments_view(_root())


_DEFAULT_EXP_KEY = "bo.dropout.when_infeasible"
_MAX_PRESELECTED = 6      # an experiment compares at most 6 values


def _pick_widgets(key: str | None) -> dict:
    """What the experiment's value controls look like for a setting: a multi-select of its
    options (choice / on-off, all preselected when there are few) or, for numbers and free text,
    a plain text field."""
    from bopac import draft as dr

    s = dr.SETTING_BY_KEY.get(key or "")
    if s is not None and s.kind in ("choice", "bool"):
        vals = ("true", "false") if s.kind == "bool" else tuple(s.choices)
        labels = {"true": "on", "false": "off"}
        opts = [{"label": labels.get(v, v), "value": v} for v in vals]
        return {"pick": {"options": opts,
                         "value": list(vals) if len(vals) <= _MAX_PRESELECTED else []},
                "show_pick": True}
    return {"pick": {"options": [], "value": []}, "show_pick": False}


@callback(
    Output("exp-values-pick", "options"), Output("exp-values-pick", "value"),
    Output("exp-pick-wrap", "style"), Output("exp-text-wrap", "style"),
    Output("exp-values", "value"),
    Input("exp-key", "value"),
)
def _exp_values_for(key):
    """Choosing a setting swaps the value controls: chips with autocomplete for a fixed list of
    options, a text field for numbers / free text."""
    from bopac import draft as dr

    if dr.SETTING_BY_KEY.get(key or "") is None:
        raise dash.exceptions.PreventUpdate
    w = _pick_widgets(key)
    show, hide = {}, {"display": "none"}
    return (w["pick"]["options"], w["pick"]["value"], show if w["show_pick"] else hide,
            hide if w["show_pick"] else show, "")


@callback(
    Output("exp-msg", "children"), Output("launch-bump", "data", allow_duplicate=True),
    Input("exp-go", "n_clicks"),
    State("exp-config", "value"), State("exp-key", "value"), State("exp-values", "value"),
    State("exp-values-pick", "value"), State("exp-seeds", "value"), State("exp-trials", "value"),
    State("exp-survey", "value"), State("exp-hosts", "value"), State("launch-bump", "data"),
    prevent_initial_call=True,
)
def _exp_go(n, config, key, values, picked, seeds, trials, survey, hosts, bump):
    if not n or not launch_enabled():
        raise dash.exceptions.PreventUpdate
    if _pick_widgets(key)["show_pick"]:
        raw = [str(v) for v in picked or []]
    else:
        raw = [v.strip() for v in str(values or "").split(",") if v.strip()]
    try:
        survey_v = None
        if survey not in (None, ""):
            survey_v = int(survey) if str(survey).strip().isdigit() else str(survey).strip()
        e = ex.start(_root(), config or "", key or "", raw, _num(seeds) or 0,
                     trials=_num(trials), survey=survey_v, hosts=hosts or None)
    except (ex.ExperimentError, bl.LaunchError, ValueError, TypeError, OSError) as exc:
        return dbc.Alert(str(exc), color="danger", dismissable=True), bump
    return (dbc.Alert(f"Started experiment {e.id}: {e.title}.", color="success",
                      dismissable=True, duration=6000), (bump or 0) + 1)


@callback(
    Output("launch-bump", "data", allow_duplicate=True),
    Input({"kind": "exp-stop", "id": ALL}, "n_clicks"),
    State("launch-bump", "data"), prevent_initial_call=True,
)
def _exp_stop(stops, bump):
    trig = ctx.triggered_id
    if not launch_enabled() or not isinstance(trig, dict) or not any(c for c in stops if c):
        raise dash.exceptions.PreventUpdate
    root = _root()
    exp = next((e for e in ex.list_experiments(root) if e.id == trig["id"]), None)
    if exp is None:
        raise dash.exceptions.PreventUpdate
    ex.stop(root, exp)
    return (bump or 0) + 1


@callback(Output("launch-log-body", "className"), Input("launch-log-wrap", "value"))
def _log_wrap(wrap):
    """Wrapped lines (default) or one line per log line with a horizontal scrollbar."""
    return "launch-log" if wrap else "launch-log nowrap"


@callback(
    Output("launch-config", "value", allow_duplicate=True), Output("launch-trials", "value"),
    Output("launch-survey", "value"), Output("launch-batch", "value"),
    Output("launch-threads", "value"), Output("launch-seed", "value"),
    Output("launch-repeat", "value"), Output("launch-host", "value"),
    Output("launch-hosts", "value"), Output("launch-msg", "children", allow_duplicate=True),
    Output("launch-scroll", "data"),
    Input({"kind": "launch-setup", "id": ALL}, "n_clicks"), State("launch-scroll", "data"),
    prevent_initial_call=True,
)
def _load_setup(clicks, scroll):
    """Put a launch's setup back into the form at the top (and scroll there)."""
    trig = ctx.triggered_id
    if not launch_enabled() or not isinstance(trig, dict) or not any(c for c in clicks if c):
        raise dash.exceptions.PreventUpdate
    root = _root()
    job = next((j for j in bl.list_jobs(root) if j.id == trig["id"]), None)
    keep = dash.no_update
    if job is None:
        raise dash.exceptions.PreventUpdate
    try:
        req = bl.request_from_job(job, root)
    except ValueError as exc:
        return (keep,) * 9 + (dbc.Alert(str(exc), color="warning", dismissable=True), keep)
    note = ""
    if job.config.startswith("_exp_"):
        note = " (an experiment's variant: its base config is loaded, without the varied setting)"
    known = req.config in bl.list_configs(root)
    msg = dbc.Alert(
        (f"Loaded the setup of launch {job.id}{note}." if known else
         f"Config {req.config} no longer exists in configs/ -- the rest of the setup is loaded."),
        color="info" if known else "warning", dismissable=True, duration=6000)
    survey = None if req.survey is None else str(req.survey)
    return (req.config if known else keep, req.trials, survey, req.batch_size, req.threads,
            req.seed, req.repeat, req.host or _THIS, req.hosts or [], msg, (scroll or 0) + 1)


clientside_callback(
    "function(n) { if (n) { window.scrollTo({top: 0, behavior: 'smooth'}); } return ''; }",
    Output("launch-scroll-done", "data"), Input("launch-scroll", "data"),
    prevent_initial_call=True,
)

"""Queue page: the `bopac-queue` state (hosts, jobs), with cancel / retry and enqueue forms.

It only reads and writes `state.json`; the scheduler (`bopac-queue run`) is a separate process.
The only ssh from here is the host probe, on the "Probe hosts" button (cached for a while).
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import time
from pathlib import Path
from typing import Any

import dash
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, callback, clientside_callback, ctx, dcc, html

from bopac import campaign_queue as cq
from bopac.board.pages.launch import _root, launch_enabled

PROBE_TTL_S = 120.0
LOG_LINES = 500
LOG_MAX_BYTES = 512 * 1024   # read at most this much from the end of a log
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_PROBE: dict[str, Any] = {"t": 0.0, "rows": []}
_COLORS = {cq.PENDING: "secondary", cq.RUNNING: "primary", cq.DONE: "success",
           cq.FAILED: "danger", cq.CANCELLED: "light"}


def store() -> cq.Store:
    return cq.Store(Path(os.environ.get("BOPAC_QUEUE_DIR") or cq.STATE_DIR))


def enqueue_config(config: str, seed: Any, root: Path) -> str:
    """Queue `config` (+ seed) to run from the code dir `root`; returns the job id."""
    spec: dict[str, Any] = {"config": config, "cwd": str(root)}
    if seed not in (None, ""):
        spec["seed"] = int(seed)
        spec["id"] = f"{Path(config).stem}_s{int(seed)}_{int(time.time()) % 100000}"
    else:
        spec["id"] = f"{Path(config).stem}_{int(time.time()) % 100000}"
    job = cq.make_job(spec, store().dir)
    store().add([job])
    return job.id


def enqueue_request(req: Any, root: Path) -> str:
    """Queue a Launch-page `LaunchRequest` (config, trials/seed/..., host constraint)."""
    from bopac import launch as bl

    if req.repeat > 1:
        raise ValueError("repeat > 1 is not queued: add one job per seed instead")
    if req.eval_only:
        raise ValueError("test-point evaluations are not queued")
    cfg = bl.validate(req, root)
    args = bl.build_args(req, cfg.name)[3:]   # drop `--config X --plain` (the job adds them)
    spec: dict[str, Any] = {"config": f"configs/{cfg.name}", "cwd": str(root), "args": args,
                            "hosts": [req.host] if req.host else []}
    tag = f"_s{req.seed}" if req.seed is not None else ""
    spec["id"] = f"{cfg.stem}{tag}_{int(time.time()) % 100000}"
    job = cq.make_job(spec, store().dir)
    store().add([job])
    return job.id


def enqueue_synthetic(text: str, root: Path) -> str:
    """Queue one arm of the synthetic study, `PROBLEM:ARM:SEED:TRIALS[:SURVEY]`; the problem and
    arm must exist in `<root>/scripts/synthetic_study.py` (`ValueError` says which does not)."""
    problem, arm, seed, trials, survey = cq.parse_synthetic(text, root)
    ns = argparse.Namespace(file=None, id=None, cwd=str(root), weight=None, host=None,
                            config=None, seed=None, out=None, extra=[],
                            synthetic=f"{problem}:{arm}:{seed}:{trials}:{survey}")
    job = cq.make_job(cq._specs_from_args(ns)[0], store().dir)
    store().add([job])
    return job.id


def enqueue_command(text: str, root: Path, weight: Any = None) -> str:
    argv = shlex.split(text)
    if not argv:
        raise ValueError("empty command")
    job = cq.make_job({"id": f"cmd_{int(time.time()) % 10**6}", "command": argv,
                       "cwd": str(root), "weight": int(weight) if weight else None},
                      store().dir)
    store().add([job])
    return job.id


def read_tail(path: str, lines: int = LOG_LINES) -> str | None:
    """The last `lines` lines of a job log, ANSI colours stripped; None when it cannot be read.

    Logs sit in the queue state dir on the shared home, so the board reads them directly
    without ssh to the worker."""
    try:
        with Path(path).open("rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - LOG_MAX_BYTES))
            data = f.read()
    except OSError:
        return None
    text = _ANSI.sub("", data.decode("utf-8", "replace")).replace("\r\n", "\n")
    if size > LOG_MAX_BYTES:
        text = text.split("\n", 1)[-1]   # the first line is cut mid-way
    return "\n".join(text.rstrip("\n").split("\n")[-max(1, int(lines)):])


def log_view(jobs: list[cq.Job], sel: str | None, lines: int = LOG_LINES) -> tuple[str, str]:
    """(title, text) for the log panel of job `sel`."""
    if not sel:
        return "Press Log on a job to read its output.", ""
    j = next((j for j in jobs if j.id == sel), None)
    if j is None:
        return f"{sel}: not in the queue any more.", ""
    where = f" on {j.host}" if j.host else ""
    title = f"{j.id} ({j.status}{where}) {j.log}"
    text = read_tail(j.log, lines)
    if text is None:
        return title, f"(log not readable from this host: {j.log})"
    return title, text or "(empty so far)"


def probe_rows(force: bool = False) -> list[dict[str, Any]]:
    """Host table rows from the (cached) ssh probe; `force` re-probes."""
    if force or time.time() - _PROBE["t"] > PROBE_TTL_S:
        sch = cq.Scheduler(store(), cq.PoolCfg.load(None))
        _PROBE["rows"], _PROBE["t"] = sch.host_table(store().load()), time.time()
    return _PROBE["rows"]


def host_table(rows: list[dict[str, Any]], jobs: list[cq.Job]) -> Any:
    if not rows:
        return html.Span("Not probed yet: press Probe hosts.", className="text-muted")
    body = []
    for r in rows:
        mine = sum(j.weight for j in jobs if j.status == cq.RUNNING and j.host == r["host"])
        name = r["host"] + (" (gpu)" if r.get("gpu") else "")
        if not r["up"]:
            cells = [name, f"❌ {r.get('error', 'unreachable')}", "", "", ""]
        else:
            cells = [f"✅ {name}", f"{r['load']:.1f}", f"{r['free_gb']:.0f} GB",
                     f"{r['used']}/{r['slots']} used ({mine} queued, {r['nproc']} bopac procs)"
                     if not r["guard"] else f"?/{r['slots']}",
                     "skipped by guard" if r["guard"] else "ok"]
        body.append(html.Tr([html.Td(c) for c in cells]))
    cols = ("host", "load", "free disk", "slots", "guard")
    head = html.Thead(html.Tr([html.Th(c) for c in cols]))
    return dbc.Table([head, html.Tbody(body)], size="sm", className="mb-0")


def job_table(jobs: list[cq.Job]) -> Any:
    if not jobs:
        return html.Span("Queue is empty.", className="text-muted")
    order = {cq.RUNNING: 0, cq.PENDING: 1, cq.FAILED: 2, cq.DONE: 3, cq.CANCELLED: 4}
    rows = []
    for j in sorted(jobs, key=lambda j: order.get(j.status, 9)):
        link = (dcc.Link(Path(j.run_dir).name, href=f"/run/{Path(j.run_dir).name}")
                if j.run_dir else "")
        if j.status in (cq.PENDING, cq.RUNNING):
            act = dbc.Button("Cancel", id={"kind": "queue-cancel", "id": j.id}, size="sm",
                             color="outline-danger")
        elif j.status in (cq.FAILED, cq.CANCELLED):
            act = dbc.Button("Retry", id={"kind": "queue-retry", "id": j.id}, size="sm",
                             color="outline-primary")
        else:
            act = ""
        logb = dbc.Button("Log", id={"kind": "queue-log", "id": j.id}, size="sm",
                          color="outline-secondary", className="me-1")
        rows.append(html.Tr([
            html.Td(j.id), html.Td(dbc.Badge(j.status, color=_COLORS.get(j.status, "secondary"))),
            html.Td(j.host or ""), html.Td(j.weight), html.Td(j.retries), html.Td(link),
            html.Td(j.note, className="small text-muted"), html.Td([logb, act])]))
    head = html.Thead(html.Tr([html.Th(c) for c in
                               ("id", "status", "host", "workers", "retries", "run", "note", "")]))
    return dbc.Table([head, html.Tbody(rows)], size="sm", hover=True)


def scheduler_banner(st: cq.Store) -> Any:
    if st.scheduler_alive():
        return dbc.Alert("Scheduler running.", color="success", className="py-1 mb-2")
    return dbc.Alert(["Scheduler not running: jobs stay pending. Start ",
                      html.Code("bopac-queue run"), " on the master host."],
                     color="warning", className="py-1 mb-2")


def layout(**_kwargs):
    return html.Div([
        html.H3("Queue", className="d-inline me-3"),
        dcc.Interval(id="queue-tick", interval=5000),
        html.Div(id="queue-sched", className="mt-2"),
        html.Div([dbc.Button("Probe hosts", id="queue-probe", size="sm", color="secondary",
                             className="mb-2"),
                  html.Div(id="queue-hosts")]),
        html.H5("Jobs", className="mt-3"),
        html.Div(id="queue-jobs"),
        html.H5("Add", className="mt-3"),
        dbc.Row([
            dbc.Col(dbc.InputGroup([
                dbc.Input(id="queue-synth", placeholder="PROBLEM:ARM:SEED:TRIALS"),
                dbc.Button("Add synthetic arm", id="queue-add-synth", color="outline-success")])),
            dbc.Col(dbc.InputGroup([
                dbc.Input(id="queue-cmd", placeholder="command, e.g. python -u scripts/x.py"),
                dbc.Input(id="queue-weight", type="number", placeholder="workers",
                          style={"maxWidth": "7rem"}),
                dbc.Button("Add command", id="queue-add-cmd", color="outline-success")])),
        ]),
        html.Div(id="queue-msg", className="mt-2"),
        dcc.Store(id="queue-log-job"),
        dcc.Store(id="queue-log-scroll"),
        dbc.Modal(
            [
                dbc.ModalHeader(dbc.ModalTitle(id="queue-log-title", className="fs-6 text-break")),
                dbc.ModalBody(html.Pre(id="queue-log-body", className="launch-log")),
                dbc.ModalFooter([
                    dbc.Checkbox(id="queue-log-follow", value=True, className="me-3",
                                 label="follow (auto-refresh a running job, stay at the end)"),
                    dbc.Checkbox(id="queue-log-wrap", label="wrap lines", value=True,
                                 className="me-3"),
                    html.Span("last", className="small me-1"),
                    dbc.Input(id="queue-log-lines", type="number", value=LOG_LINES, min=10,
                              step=100, size="sm", style={"width": "5.5rem"}),
                    html.Span("lines", className="small me-auto ms-1"),
                    dbc.Button("Refresh", id="queue-log-refresh", size="sm",
                               color="outline-secondary", className="me-2"),
                    dbc.Button("To top", id="queue-log-top", size="sm",
                               color="outline-secondary", className="me-2"),
                    dbc.Button("Copy log", id="queue-log-copy", size="sm",
                               color="outline-secondary", className="me-2"),
                    dbc.Button("Close", id="queue-log-close", size="sm", color="secondary"),
                ]),
            ],
            id="queue-log-modal", size="xl", scrollable=True, is_open=False, keyboard=True,
        ),
    ])


@callback(
    Output("queue-sched", "children"),
    Output("queue-hosts", "children"),
    Output("queue-jobs", "children"),
    Output("queue-msg", "children"),
    Input("queue-tick", "n_intervals"),
    Input("queue-probe", "n_clicks"),
    Input("queue-add-synth", "n_clicks"),
    Input("queue-add-cmd", "n_clicks"),
    Input({"kind": "queue-cancel", "id": ALL}, "n_clicks"),
    Input({"kind": "queue-retry", "id": ALL}, "n_clicks"),
    State("queue-synth", "value"),
    State("queue-cmd", "value"),
    State("queue-weight", "value"),
)
def _refresh(_tick, probe, _synth, _cmd, cancels, retries, synth_text, cmd_text, weight):
    st, trig, msg = store(), ctx.triggered_id, dash.no_update
    try:
        if trig == "queue-add-synth" and synth_text and launch_enabled():
            msg = dbc.Alert(f"Queued {enqueue_synthetic(synth_text, _root())}", color="success")
        elif trig == "queue-add-cmd" and cmd_text and launch_enabled():
            msg = dbc.Alert(f"Queued {enqueue_command(cmd_text, _root(), weight)}",
                            color="success")
        elif isinstance(trig, dict) and trig["kind"] == "queue-cancel" and any(cancels or []):
            st.cancel(trig["id"])
        elif isinstance(trig, dict) and trig["kind"] == "queue-retry" and any(retries or []):
            st.retry(trig["id"])
    except (ValueError, KeyError) as exc:
        msg = dbc.Alert(str(exc), color="danger")
    jobs = st.load()
    rows = probe_rows(force=True) if trig == "queue-probe" and probe else _PROBE["rows"]
    return scheduler_banner(st), host_table(rows, jobs), job_table(jobs), msg


@callback(
    Output("queue-log-modal", "is_open"), Output("queue-log-job", "data"),
    Input({"kind": "queue-log", "id": ALL}, "n_clicks"), Input("queue-log-close", "n_clicks"),
    prevent_initial_call=True,
)
def _open_log(clicks, _close):
    trig = ctx.triggered_id
    if trig == "queue-log-close":
        return False, dash.no_update
    if isinstance(trig, dict) and any(c for c in clicks if c):   # not a re-rendered table
        return True, trig["id"]
    raise dash.exceptions.PreventUpdate


@callback(
    Output("queue-log-body", "children"), Output("queue-log-title", "children"),
    Input("queue-log-job", "data"), Input("queue-log-modal", "is_open"),
    Input("queue-log-refresh", "n_clicks"), Input("queue-log-lines", "value"),
    Input("queue-tick", "n_intervals"), State("queue-log-follow", "value"),
    State("queue-log-modal", "is_open"),
    prevent_initial_call=True,
)
def _show_log(job_id, _open, _refresh, lines, _tick, follow, is_open):
    """The log of the chosen job. The 5 s tick only refreshes it while the window is open,
    "follow" is on and the job is still going (a finished log can be scrolled without being
    reset)."""
    if not job_id or not is_open:
        raise dash.exceptions.PreventUpdate
    jobs = store().load()
    if ctx.triggered_id == "queue-tick":
        job = next((j for j in jobs if j.id == job_id), None)
        if not (follow and job and job.status in (cq.PENDING, cq.RUNNING)):
            raise dash.exceptions.PreventUpdate
    title, text = log_view(jobs, job_id, lines or LOG_LINES)
    return text, title


@callback(Output("queue-log-body", "className"), Input("queue-log-wrap", "value"))
def _log_wrap(wrap):
    return "launch-log" if wrap else "launch-log nowrap"


clientside_callback(
    """function(body, follow, top) {
        var e = document.getElementById('queue-log-body');
        if (!e) { return ''; }
        var box = e.closest('.modal-body') || e;
        var ctx = window.dash_clientside.callback_context;
        var trig = ctx && ctx.triggered_id;
        if (trig === 'queue-log-top') { box.scrollTop = 0; }
        else if (follow) { box.scrollTop = box.scrollHeight; }
        return '';
    }""",
    Output("queue-log-scroll", "data"),
    Input("queue-log-body", "children"), Input("queue-log-follow", "value"),
    Input("queue-log-top", "n_clicks"),
    prevent_initial_call=True,
)


clientside_callback(
    """function(n, body) {
        var ctx = window.dash_clientside.callback_context;
        if (!ctx || ctx.triggered_id !== 'queue-log-copy') { return 'Copy log'; }
        var e = document.getElementById('queue-log-body');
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
    Output("queue-log-copy", "children"),
    Input("queue-log-copy", "n_clicks"), Input("queue-log-body", "children"),
    prevent_initial_call=True,
)


dash.register_page(__name__, path="/queue", name="Queue", layout=layout)

"""Trash page: soft-deleted runs, with restore + empty-trash."""

from __future__ import annotations

import dash
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, callback, ctx, dcc, html

from bopac.board import data


def _results_dir():
    from bopac.board import app as _app

    return _app.results_dir()


def _human_size(n: int) -> str:
    step = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if step < 1024 or unit == "GB":
            return f"{step:.0f} {unit}" if unit == "B" else f"{step:.1f} {unit}"
        step /= 1024
    return f"{n} B"


def trash_rows(entries: list[dict]):
    """A list-group item per trashed run, each with a Restore button whose id
    carries the trashed dir name."""
    if not entries:
        return dbc.Alert("Trash is empty.", color="light")
    items = [
        dbc.ListGroupItem(
            [
                html.Div(
                    [
                        html.Span(e["original"], className="fw-bold"),
                        html.Span(
                            f"  trashed {e['trashed_at']}  ·  {_human_size(e['size'])}",
                            className="text-muted small",
                        ),
                    ]
                ),
                dbc.Button(
                    "Restore",
                    id={"kind": "trash-restore", "name": e["name"]},
                    size="sm",
                    color="outline-primary",
                ),
            ],
            className="d-flex justify-content-between align-items-center",
        )
        for e in entries
    ]
    return dbc.ListGroup(items)


def layout(**_kwargs):
    return html.Div(
        [
            html.Div(
                [
                    html.H3("Trash", className="d-inline me-3"),
                    dbc.Button("Empty trash", id="trash-empty", color="outline-danger", size="sm"),
                    dcc.Link("Back to runs", href="/", className="small ms-3"),
                ],
                className="mb-3",
            ),
            html.Div(id="trash-list"),
        ]
    )


@callback(
    Output("trash-list", "children"),
    Input("trash-empty", "n_clicks"),
    Input({"kind": "trash-restore", "name": ALL}, "n_clicks"),
)
def _refresh(empty_clicks, restore_clicks):
    """Dispatch on which control fired (Empty trash, or one Restore button
    via its pattern-matched id), then re-render the list either way. A
    restore that fails (the trashed dir vanished, or the original name is
    back in use) is a silent no-op -- the row just stays in the trash list
    for another attempt."""
    trig = ctx.triggered_id
    rd = _results_dir()
    if trig == "trash-empty" and empty_clicks:
        data.empty_trash(rd)
    elif (
        isinstance(trig, dict)
        and trig.get("kind") == "trash-restore"
        and any(restore_clicks or [])
    ):
        try:
            data.restore_run(trig["name"], rd)
        except (OSError, ValueError):
            pass
    return trash_rows(data.list_trash(rd))


dash.register_page(__name__, path="/trash", name="Trash", layout=layout)

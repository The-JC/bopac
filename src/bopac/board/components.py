"""Reusable board UI: the per-figure error boundary, the running-run card,
the stat strip, the type-to-confirm delete modal, and the small objective /
state formatters.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import cast

import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import dcc, html

from bopac.analysis import _eng
from bopac.board.theme import state_color
from bopac.optim.viz import constraint_list, objective_metrics

_GRAPH_CONFIG = {"displaylogo": False, "responsive": True}


def graph(
    fig_or_callable: go.Figure | Callable[[], go.Figure],
    id: str | dict | None = None,
):
    """A `dcc.Graph`, but if *building* the figure raises, a small warning
    `dbc.Alert` instead of a blank panel (plan 5.5 -- the boundary wraps
    figure **construction**, so pass a callable for anything that can throw).
    `id` may be a plain string or a pattern-matching dict."""
    if isinstance(id, dict):
        name = id.get("name", "figure")
    else:
        name = id or getattr(fig_or_callable, "__name__", "figure")
    try:
        # cast: `callable()` narrowing loses the callable's return type for the
        # type checker, so it can't see this is a Figure.
        fig = cast("go.Figure", fig_or_callable() if callable(fig_or_callable)
                   else fig_or_callable)
    except Exception as exc:  # noqa: BLE001 -- the boundary is the whole point
        return dbc.Alert(f"couldn't render {name}: {exc}", color="warning", class_name="my-2")
    # Pin the DOM node's height to the figure's own height so Plotly measures a
    # settled box on mount -- otherwise it renders squished and slowly grows
    # into the column as Bootstrap's flex layout settles.
    h = int(getattr(fig.layout, "height", None) or 420)
    style = {"width": "100%", "height": f"{h}px"}
    kw = {
        "figure": fig, "config": _GRAPH_CONFIG, "style": style,
        "className": "board-graph",
        "clear_on_unhover": True,  # so the cross-figure hover sync can clear the echo
    }
    if id is not None:
        kw["id"] = id
    return dcc.Graph(**kw)


#: dark telemetry styling for every `dash_table.DataTable` -- the tables render
#: in a shadow context that doesn't inherit `board.css`, so the dark ground,
#: light ink and cyan-tinted header have to be passed as kwargs. Spread into a
#: DataTable(...) call: `DataTable(..., **dark_table_styles())`.
_T_PAPER, _T_SURFACE, _T_BORDER, _T_INK, _T_ACCENT = (
    "#1b1e27", "#20242e", "#2b303c", "#c5cad6", "#1c9aad",
)


def dark_table_styles() -> dict:
    return {
        "style_as_list_view": True,
        "style_table": {"overflowX": "auto"},
        "style_cell": {
            "fontFamily": "inherit", "fontSize": "13px", "padding": "6px 10px",
            "backgroundColor": _T_SURFACE, "color": _T_INK,
            "border": f"1px solid {_T_BORDER}",
        },
        "style_header": {
            "fontWeight": "400", "textTransform": "uppercase", "letterSpacing": "0.06em",
            "fontSize": "11px", "backgroundColor": _T_PAPER, "color": _T_ACCENT,
            "border": f"1px solid {_T_BORDER}",
        },
        "style_data": {"backgroundColor": _T_SURFACE, "border": f"1px solid {_T_BORDER}"},
        "style_filter": {"backgroundColor": _T_PAPER, "color": _T_INK},
        "style_data_conditional": [
            {"if": {"state": "active"},
             "backgroundColor": "rgba(28,154,173,0.16)", "border": f"1px solid {_T_ACCENT}"},
        ],
    }


def stat_strip(items: list[tuple[str, str]]):
    """A horizontal row of label / value pairs."""
    return html.Div(
        [
            html.Div(
                [html.Div(label, className="stat-label"), html.Div(value, className="stat-value")],
                className="stat-item",
            )
            for label, value in items
        ],
        className="stat-strip",
    )


def _fmt_eng(x) -> str:
    try:
        return _eng(float(x))
    except (TypeError, ValueError):
        return "—"


def _fmt_hms(seconds) -> str:
    try:
        s = int(float(seconds))
    except (TypeError, ValueError):
        return "—"
    h, rem = divmod(s, 3600)
    m, _ = divmod(rem, 60)
    return f"{h}:{m:02d}" if h else f"0:{m:02d}"


def fmt_objective(objective: str, constraints: list[str] | None = None) -> str:
    """`"max gbw  s.t.  power ≤ 1m, gain ≥ 40"` -- the goal part from the
    objective string, the constraint part from the raw specs."""
    if not objective:
        return "objective unknown"
    goal = " · ".join(f"{'max' if mx else 'min'} {m}" for m, mx in objective_metrics(objective))
    cons = constraint_list(constraints or [])
    if not cons:
        return goal
    parts = ", ".join(
        f"{c.metric} {'≤' if c.op == '<=' else '≥'} {_fmt_eng(c.bound)}" for c in cons
    )
    return f"{goal}  s.t.  {parts}"


def state_badge(state: str):
    return dbc.Badge(state, color=state_color(state), class_name="text-uppercase")


def run_card(row: pd.Series):
    """The Running-section card: problem · objective, a progress bar, best
    value, elapsed, the state badge, an Open link and a Delete button whose
    id carries the run name."""
    name = row["name"]
    planned = row.get("trials_planned")
    done = row.get("trials_done")
    try:
        frac = max(0.0, min(1.0, float(done) / float(planned)))
        pct = round(frac * 100)
        label = f"{int(done)} / {int(planned)}"
    except (TypeError, ValueError, ZeroDivisionError):
        pct, label = 0, "—"

    best = row.get("best_value")
    best_txt = _fmt_eng(best) if best is not None and not _isna(best) else "—"

    return dbc.Card(
        dbc.CardBody(
            [
                html.Div(
                    [
                        html.Span(row.get("problem") or "?", className="fw-bold"),
                        html.Span("  ·  "),
                        html.Span(
                            fmt_objective(row.get("objective") or ""), className="text-muted"
                        ),
                        state_badge(row.get("state") or "unknown"),
                    ],
                    className="d-flex gap-2 align-items-center flex-wrap mb-2",
                ),
                dbc.Progress(
                    value=pct, label=label, striped=True, animated=True, class_name="mb-2"
                ),
                stat_strip(
                    [
                        ("best", best_txt),
                        ("elapsed", _fmt_hms(row.get("wall_s"))),
                        ("started", str(row.get("started_at") or "—")[:19].replace("T", " ")),
                    ]
                ),
                html.Div(
                    [
                        dbc.Button("Open", href=f"/run/{name}", color="primary", size="sm"),
                        dbc.Button(
                            "Delete",
                            id={"kind": "home-delete", "name": name},
                            color="outline-danger",
                            size="sm",
                        ),
                    ],
                    className="d-flex gap-2 mt-2",
                ),
            ]
        ),
        class_name="run-card mb-3",
    )


def confirm_ids(prefix: str) -> dict[str, str]:
    """The child-component ids of a `confirm_modal(prefix)` -- so callbacks
    reference them without stringly-typed magic."""
    return {
        "modal": f"{prefix}-modal",
        "confirm": f"{prefix}-confirm",
        "cancel": f"{prefix}-cancel",
        "store": f"{prefix}-target",
        "name": f"{prefix}-name",
        "msg": f"{prefix}-msg",
    }


def confirm_modal(prefix: str, target: str | None = None):
    """A one-click "Delete run?" confirmation modal (soft-delete to
    `results/.trash/`). Child ids come from `confirm_ids(prefix)`; the caller
    wires open/close/confirm and fills `ids["name"]` / `ids["store"]` with the
    run to delete."""
    ids = confirm_ids(prefix)
    return dbc.Modal(
        [
            dbc.ModalHeader(dbc.ModalTitle("Delete run")),
            dbc.ModalBody(
                [
                    html.P(
                        [
                            "Soft-delete ",
                            html.Code(target or "this run", id=ids["name"]),
                            " to results/.trash/? You can restore it from the Trash page.",
                        ]
                    ),
                    html.Div(id=ids["msg"], className="text-danger small mt-1"),
                    dcc.Store(id=ids["store"], data=target),
                ]
            ),
            dbc.ModalFooter(
                [
                    dbc.Button("Cancel", id=ids["cancel"], color="secondary", outline=True),
                    dbc.Button("Delete", id=ids["confirm"], color="danger"),
                ]
            ),
        ],
        id=ids["modal"],
        is_open=False,
    )


def _isna(v) -> bool:
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return v is None


def format_index_value(col: str, value):
    """Cell formatting for the Finished DataTable: `wall_s` as `h:mm`,
    `best_value` engineering, timestamps trimmed to the minute."""
    if _isna(value):
        return ""
    if col == "wall_s":
        return _fmt_hms(value)
    if col == "best_value":
        return _fmt_eng(value)
    if col in ("started_at", "finished_at"):
        return str(value)[:16].replace("T", " ")
    if isinstance(value, float) and math.isfinite(value):
        return _fmt_eng(value)
    return value


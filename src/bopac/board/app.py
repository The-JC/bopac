"""Dash app factory + shell layout + routing.

`get_app(results_dir)` builds the multi-page Dash app (Pages API, one page
per file in `pages/`) -- once per process; a later call just re-points the
results dir. Importing this module builds it (so the page modules, which call
`dash.register_page`, have an app to attach to) and binds `app` / `server`;
`gunicorn "bopac.board.app:server"` and the CLI both go through `get_app`.

Figure construction is wrapped in `analysis.no_stamp()` (in `board/data.py`):
the PNG run-name / title chrome is redundant under the board's sticky run
header. That is a scoped `ContextVar`, so importing the board never mutates
the figure library for `notebooks/analyze.py` or other in-process callers.
"""

from __future__ import annotations

from pathlib import Path

import dash
import dash_bootstrap_components as dbc
from dash import dcc, html
from flask import abort, send_file

from bopac.board import data
from bopac.board.docs_link import DOCS_URL
from bopac.board.theme import DBC_THEME

# Process-wide app state, dict-wrapped so setters don't need `global`:
# `results_dir` is what the pages read (via `results_dir()`); `app` is the one
# Dash instance (see `get_app`).
_STATE: dict = {"results_dir": Path(data.DEFAULT_RESULTS), "app": None}



def results_dir() -> Path:
    return _STATE["results_dir"]


def set_results_dir(path: str | Path) -> None:
    _STATE["results_dir"] = Path(path)


def _shell() -> html.Div:
    return dbc.Container(
        [
            dbc.Navbar(
                dbc.Container(
                    [
                        dbc.NavbarBrand(
                            html.Img(
                                src=dash.get_asset_url("boac_logo.svg"),
                                alt="bopac",
                                title="bopac campaign board",
                                className="brand-logo",
                            ),
                            href="/",
                        ),
                        dbc.Nav(
                            [
                                dbc.NavLink("Runs", href="/", active="exact"),
                                dbc.NavLink("New", href="/new", active="exact"),
                                dbc.NavLink("Launch", href="/launch", active="exact"),
                                dbc.NavLink("Queue", href="/queue", active="exact"),
                                dbc.NavLink("Trash", href="/trash", active="exact"),
                                dbc.NavLink(
                                    "Docs",
                                    href=DOCS_URL,
                                    target="_blank",
                                    external_link=True,
                                    id="nav-docs",
                                ),
                            ],
                            navbar=True,
                        ),
                    ],
                    fluid=True,
                ),
                class_name="board-navbar mb-3",
                dark=True,
                color=None,
            ),
            # A spinner while a page's layout is being built (the compare
            # page loads every run it shows; a cold run page loads its
            # trials). Targeted at the page router's own output only, so the
            # Runs page's refresh tick and in-page figure updates don't flash
            # it; in-page loading has its own `dcc.Loading`s.
            dcc.Loading(
                dash.page_container,
                target_components={"_pages_content": "children"},
                delay_show=250,
                overlay_style={"visibility": "visible", "opacity": 0.35},
                custom_spinner=html.Div(
                    [dbc.Spinner(color="info"), html.Span("loading data…", className="ms-2")],
                    className="page-loading",
                ),
            ),
        ],
        fluid=True,
        class_name="board-container",
    )


def _register_static_routes(server) -> None:
    """Serve `results/<name>/dashboard.html` (the Ax-native report) so the run
    page can embed it in an iframe. Idempotent -- `get_app` may run twice
    (module-level `app` + the CLI's own)."""
    if "_run_dashboard" in server.view_functions:
        return

    @server.route("/results/<name>/dashboard.html")
    def _run_dashboard(name: str):
        try:
            d = data.run_dir(name, results_dir())
        except ValueError:
            abort(404)
        f = d / "dashboard.html"
        if not f.is_file():
            abort(404)
        return send_file(f)


def get_app(results_dir: str | Path = data.DEFAULT_RESULTS) -> dash.Dash:
    """The board Dash app, rooted at `results_dir`. Built once per process --
    a second call just re-points the results dir and returns the same app.
    (Standalone `@callback`s land in a global registry that only the *first*
    `Dash()` fully picks up, so building a second instance would drop
    callbacks.)"""
    set_results_dir(results_dir)
    if _STATE["app"] is not None:
        return _STATE["app"]
    app = dash.Dash(
        __name__,
        use_pages=True,
        pages_folder="",  # no auto-scan -- pages register under their real package name below
        external_stylesheets=[DBC_THEME],
        suppress_callback_exceptions=True,
        title="bopac board",
    )
    # `dash.register_page` must run after Dash() instantiation; importing the
    # page modules here registers them (idempotent -- sys.modules-cached).
    from bopac.board.pages import compare, home, launch, new, queue, run, trash  # noqa: F401

    app.layout = _shell()
    _register_static_routes(app.server)
    _STATE["app"] = app
    return app


# Built at import so `dash.register_page` in the page modules has an app, and so
# `gunicorn "bopac.board.app:server"` resolves. `get_app(<dir>)` re-points it.
app = get_app()


def warm(app_: dash.Dash) -> None:
    """Make Dash register every callback now. It does that lazily on the first request, and when
    several arrive together right after a (re)start -- an open browser tab polling -- one of them
    can reach `dispatch` first and fail with `KeyError: Callback function not found for output
    ...`. Serving a first (in-process) request up front removes the race."""
    try:
        app_.server.test_client().get("/_dash-dependencies")
    except Exception:  # noqa: BLE001 -- warming is best-effort; the first real request still works
        pass


server = app.server
warm(app)

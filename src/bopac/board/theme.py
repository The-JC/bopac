"""dbc theme choice + the bopac Plotly template wiring.

The Plotly template itself lives in `bopac.analysis` (`apply_theme`, the
`COLORWAY` / semantic colour constants) so the marimo notebook and the board
render identically. This module only re-exports those and names the
Bootstrap theme the Dash shell loads.
"""

from __future__ import annotations

import dash_bootstrap_components as dbc

from bopac.analysis import (  # noqa: F401 -- re-exported for board.* consumers
    COLORWAY,
    CONSTRAINT_SHADE,
    FEASIBLE,
    INCUMBENT,
    INFEASIBLE,
    SURVEY_LINE,
    apply_theme,
)

#: Dark slate Bootstrap theme -- the closest stock match to the analysis
#: figures' `#1b1e27` telemetry ground and system-ui type. DARKLY's stock
#: `#375a7f` primary is overridden to the cyan accent in `assets/board.css`.
DBC_THEME = dbc.themes.DARKLY

#: The cyan telemetry accent (== analysis.COLORWAY[0]) -- board.css pins the
#: Bootstrap `--bs-primary` / link colours to it; kept here as the single
#: source so a Python consumer can reach for it too.
ACCENT = COLORWAY[0]

#: Per-state accent, shared by the home cards and the run-page badge.
STATE_COLOR = {
    "running": "primary",
    "finished": "success",
    "interrupted": "secondary",
    "stale": "warning",
    "unknown": "light",
}


def state_color(state: str) -> str:
    return STATE_COLOR.get(state, "light")

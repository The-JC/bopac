"""`bopac-board` -- the Plotly/Dash campaign board.

A home page listing every run under `results/` (running on top, finished
below, sortable / searchable) and a per-run detail page (Overview / Progress
/ ... tabs) built on `bopac.analysis`'s figures. Soft-delete moves a run to
`results/.trash/`.

Nothing heavy is imported at package load -- `get_app()` pulls in Dash lazily.
"""

from __future__ import annotations

__all__ = ["get_app"]


def get_app(*args, **kwargs):
    """Build the board Dash app (see `bopac.board.app.get_app`)."""
    from bopac.board.app import get_app as _get_app

    return _get_app(*args, **kwargs)

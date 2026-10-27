"""Minimal ANSI colour helpers for campaign console output.

Every helper is a no-op when stdout is not a TTY or when ``NO_COLOR`` is set
(https://no-color.org), so redirected logs, pytest captures and CI stay
plain-text -- string assertions in tests keep matching.
"""

from __future__ import annotations

import os
import sys
import textwrap

_ENABLED = sys.stdout.isatty() and not os.environ.get("NO_COLOR")

_CODES = {
    "bold": "1",
    "dim": "2",
    "red": "31",
    "green": "32",
    "yellow": "33",
    "cyan": "36",
}


def paint(text: str, *styles: str) -> str:
    """Wrap ``text`` in the given ANSI styles (e.g. ``"green"``, ``"bold"``),
    or return it unchanged when colour is disabled."""
    if not _ENABLED or not styles:
        return text
    seq = ";".join(_CODES[s] for s in styles)
    return f"\033[{seq}m{text}\033[0m"


def ok(text: str) -> str:
    return paint(text, "green")


def bad(text: str) -> str:
    return paint(text, "red")


def warn(text: str) -> str:
    return paint(text, "yellow")


def info(text: str) -> str:
    return paint(text, "cyan")


def dim(text: str) -> str:
    return paint(text, "dim")


def box(lines: list[str], *styles: str, width: int = 76) -> str:
    """A bordered box around `lines` (each wrapped to `width` columns, so one
    long sentence can't blow the box out to an unreadable 150+ column line),
    painted in `styles` -- for a warning that needs to stand out in
    scrollback, not just a colored line that scrolls past."""
    wrapped = [
        w
        for line in lines
        for w in (textwrap.wrap(line, width) if line else [""])
    ]
    border = "=" * (width + 4)
    body = "\n".join(f"| {w.ljust(width)} |" for w in wrapped)
    return paint(f"{border}\n{body}\n{border}", *styles)

"""`python -m bopac.board` -- same entry point as `bopac-board`."""

from __future__ import annotations

from bopac.board.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

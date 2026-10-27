"""`bopac-board` -- start the campaign board web app.

Usage:
    bopac-board                       # serve ./results on 127.0.0.1:6006
    bopac-board --results runs/       # a different results dir
    bopac-board --port 6007 --debug

Binds to loopback only. To view a campaign board on a remote machine, tunnel
rather than exposing the port:

    ssh -L 6006:localhost:6006 you@server

then open http://localhost:6006. One port now (TensorBoard is gone). For a
persistent instance, run it under gunicorn instead:

    gunicorn "bopac.board.app:server" -b 127.0.0.1:6006
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """`bopac-board` entry point: parse args, pin `HOST`/`PORT` (see the
    tcsh note below) before Dash reads them, build the app, and serve it."""
    parser = argparse.ArgumentParser(
        prog="bopac-board",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)

    # Dash.run() does `host = os.getenv("HOST", host)` / `port = os.getenv("PORT", ...)`
    # -- and tcsh auto-exports `HOST` (to the FQDN), which silently overrides
    # `--host` and binds the board to a public interface. Pin the env to the
    # parsed args so `--host 127.0.0.1` actually means loopback.
    os.environ["HOST"] = args.host
    os.environ["PORT"] = str(args.port)

    from bopac.board.app import get_app, warm

    app = get_app(args.results)
    warm(app)  # callbacks registered before the first (possibly concurrent) real request
    print(
        f"serving {args.results.resolve()} on http://{args.host}:{args.port}",
        file=sys.stderr,
    )
    app.run(host=args.host, port=args.port, debug=args.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

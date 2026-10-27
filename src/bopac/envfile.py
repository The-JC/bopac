"""``python -m bopac.envfile`` -- show the settings file and the effective values; ``--init``
writes a commented template. The logic lives in `bopac._envfile` (imported by `bopac` itself)."""

from __future__ import annotations

from bopac._envfile import KNOWN, describe, load, main, parse, path, template

__all__ = ["KNOWN", "describe", "load", "main", "parse", "path", "template"]

if __name__ == "__main__":
    raise SystemExit(main())

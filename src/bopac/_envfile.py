"""The user-level settings file ``~/.config/bopac/env`` (override: ``$BOPAC_ENV_FILE``; an empty
value disables it).

``KEY=VALUE`` lines, ``#`` comments, an optional ``export`` prefix and optional quotes. The file
is read once when `bopac` is imported, so every entry point (`bopac-run`, `bopac-board`,
`bopac-queue`, `bopac-new`, `python -m ...`) sees the same settings. A variable that is already
set in the real environment wins over the file.

``python -m bopac.envfile`` (see `bopac.envfile`) shows every known key with its effective
value and where it comes from; ``--init`` writes a commented template if the file does not exist.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

DEFAULT_PATH = "~/.config/bopac/env"

#: key -> what it does (also the template's comments)
KNOWN: dict[str, str] = {
    "VB_REMOTE_PORT": "virtuoso-bridge port `bopac-new` connects to (else ~/.virtuoso-bridge/.env)",
    "VB_CADENCE_CSHRC": "cshrc the bridge sources before Spectre runs",
    "BOPAC_ALLOW_LAUNCH": "1 = allow the board's Launch tab on a non-loopback host",
    "BOPAC_BOARD_URL": "base URL of the board, used for compare links (e.g. http://127.0.0.1:6006)",
    "BOPAC_DOCS_URL": "documentation link shown in the board",
    "BOPAC_QUEUE_DIR": "state directory of bopac-queue (default ~/.cache/bopac/queue)",
    "BOPAC_ROOT": "repository root used by the board's Launch / New tabs (default: cwd)",
    "BOPAC_TECH_DIR": "technology data directory (vendor data, git-ignored; default ./tech)",
    "BOPAC_TECH": "technology in use: sub-directory of the tech dir with lut/ and cdf_limits.json",
    "BOPAC_OCEAN": "ocean command, e.g. '/usr/sepp/bin/cds_ic-23.10.030 ocean'",
    "BOPAC_OCEAN_WATCH": "seconds between parent checks of OCEAN interpreters (0 = off, default 5)",
    "BOPAC_SCRATCH": "bulky temporary files (default /scratch/$USER/bopac_work, else /tmp)",
    "BOPAC_DASHBOARD": "1 = write the large Ax HTML dashboard",
    "BOPAC_PLAIN": "1 = plain progress output instead of the live table",
    "BOPAC_NO_CPPEXT": "1 = skip the optional C++ extension",
    "NO_COLOR": "any value = no colours in the terminal output",
}


def path() -> Path | None:
    raw = os.environ.get("BOPAC_ENV_FILE", DEFAULT_PATH)
    return Path(raw).expanduser() if raw else None


def parse(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not key.replace("_", "").isalnum():
            continue
        if value[:1] in ("'", '"'):
            end = value.find(value[0], 1)
            value = value[1:end] if end > 0 else value[1:]
        else:
            value = value.split(" #", 1)[0].strip()
        if value.startswith("~/"):
            value = str(Path(value).expanduser())
        out[key] = value
    return out


def set_value(key: str, value: str) -> Path:
    """Write `key=value` into the env file (replace the key's line, else append), creating it."""
    f = path()
    if f is None:
        raise ValueError("the env file is disabled (BOPAC_ENV_FILE is empty)")
    f.parent.mkdir(parents=True, exist_ok=True)
    lines = f.read_text().splitlines() if f.exists() else []
    new = f"{key}={value}"
    for i, line in enumerate(lines):
        if line.strip().removeprefix("export ").lstrip().partition("=")[0].strip() == key:
            lines[i] = new
            break
    else:
        lines.append(new)
    f.write_text("\n".join(lines) + "\n")
    return f


def load() -> dict[str, str]:
    """Apply the file to `os.environ` (existing variables win); returns what it set."""
    p = path()
    if p is None or not p.is_file():
        return {}
    try:
        values = parse(p.read_text())
    except OSError:
        return {}
    applied = {k: v for k, v in values.items() if k not in os.environ}
    os.environ.update(applied)
    return applied


def template() -> str:
    lines = ["# bopac settings: KEY=VALUE, read at startup by every bopac entry point.",
             "# A variable already set in the shell wins over this file.", ""]
    for key, doc in KNOWN.items():
        lines += [f"# {doc}", f"#{key}=", ""]
    return "\n".join(lines)


def describe() -> list[tuple[str, str, str]]:
    """``(key, effective value, source)`` for every known key."""
    p = path()
    from_file = parse(p.read_text()) if p is not None and p.is_file() else {}
    rows = []
    for key in KNOWN:
        if key in from_file and os.environ.get(key) == from_file[key]:
            rows.append((key, from_file[key], "file"))
        elif key in os.environ:
            rows.append((key, os.environ[key], "environment"))
        else:
            rows.append((key, "", "unset"))
    return rows


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    p = path()
    if "--init" in args:
        if p is None:
            print("BOPAC_ENV_FILE is empty: the file is disabled")
            return 1
        if p.exists():
            print(f"{p} already exists")
            return 1
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(template())
        print(f"wrote {p}")
        return 0
    print(f"settings file: {p or '(disabled)'}"
          f"{'' if p is None or p.is_file() else '  (does not exist; --init writes a template)'}")
    for key, value, source in describe():
        print(f"  {key:<20} {value or '-':<44} {source}")
    return 0

"""Is virtuoso-bridge set up and reachable? A short, ordered checklist that stops at the first
failing step and says how to fix it.

Used by `bopac-new --check-bridge` and the board's New tab (a status line next to the port).
Nothing here writes to Virtuoso: the last step only evaluates `1+1` and asks whether the
Maestro functions exist.
"""

from __future__ import annotations

import shlex
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ENV_FILE = Path.home() / ".virtuoso-bridge" / ".env"


@dataclass
class Step:
    name: str
    ok: bool
    detail: str = ""
    fix: str = ""


def env_port() -> int | None:
    """`VB_REMOTE_PORT` of `~/.virtuoso-bridge/.env`, None if there is no such setting."""
    try:
        for line in ENV_FILE.read_text().splitlines():
            if line.strip().startswith("VB_REMOTE_PORT="):
                return int(line.split("=", 1)[1].strip())
    except (OSError, ValueError):
        pass
    return None


def check(port: int | None = None, *, client: Any = None) -> list[Step]:
    """Run the checklist; the list ends at the first failing step. `client` is for tests."""
    steps: list[Step] = []

    def done(step: Step) -> bool:
        steps.append(step)
        return step.ok

    if client is None:
        try:
            import virtuoso_bridge  # noqa: F401
        except ImportError as exc:
            done(Step("virtuoso_bridge package", False, str(exc),
                      "pip install virtuoso-bridge into the environment bopac runs in"))
            return steps
        done(Step("virtuoso_bridge package", True))
        configured = env_port()
        if port is None:
            port = configured
        if port is None:
            done(Step("bridge port", False, f"no VB_REMOTE_PORT in {ENV_FILE}",
                      "start the bridge (`virtuoso-bridge start`) or give --port / the port field"))
            return steps
        note = "" if configured in (None, port) else f" (the .env says {configured})"
        done(Step("bridge port", True, f"{port}{note}"))
        try:
            socket.create_connection(("127.0.0.1", port), timeout=2).close()
        except OSError as exc:
            done(Step("bridge listening", False, f"127.0.0.1:{port}: {exc}",
                      "the port changes when the bridge restarts: re-read "
                      f"{ENV_FILE} or restart it, and load the SKILL side in Virtuoso"))
            return steps
        done(Step("bridge listening", True))
        try:
            from virtuoso_bridge import VirtuosoClient

            client = VirtuosoClient.local(port=port)
        except Exception as exc:  # noqa: BLE001 -- any bridge failure is a step result
            done(Step("bridge client", False, str(exc), "check the virtuoso-bridge version"))
            return steps

    def sk(expr: str) -> str:
        r = client.execute_skill(expr)
        if getattr(r, "errors", None):
            raise RuntimeError(str(r.errors))
        return (r.output or "").strip()

    try:
        got = sk("1+1")
    except Exception as exc:  # noqa: BLE001 -- any bridge failure is a step result
        done(Step("Virtuoso answers", False, str(exc),
                  "is Virtuoso running with the bridge loaded (CIW: load the bridge SKILL file)?"))
        return steps
    if not done(Step("Virtuoso answers", got == "2", f"1+1 -> {got!r}",
                     "the bridge reached something that is not a SKILL interpreter")):
        return steps
    try:
        has = sk("fboundp('maeGetSessions)")
    except Exception as exc:  # noqa: BLE001 -- any bridge failure is a step result
        done(Step("Maestro available", False, str(exc)))
        return steps
    done(Step("Maestro available", has not in ("", "nil"),
              "" if has not in ("", "nil") else "maeGetSessions is not defined",
              "open ADE Assembler once (or load the Maestro SKILL API) in this Virtuoso"))
    return steps


_TOOLS_CACHE: dict[str, tuple[float, list[Step]]] = {}
_TOOLS_TTL = 120.0  # seconds: the checks start real processes (and take a license)


def check_tools(*, cached: bool = True) -> list[Step]:
    """Are the simulators there? Spectre (what `virtuoso_bridge`'s `SpectreSimulator.local`
    runs: `spectre` on PATH or `$VB_SPECTRE_BIN`, with its version and license) and OCEAN
    (`ocean -nograph` as `bopac.ocean` starts it). Both run on *this* machine, not through the
    Virtuoso connection. The result is kept for two minutes."""
    hit = _TOOLS_CACHE.get("tools")
    if cached and hit and time.monotonic() - hit[0] < _TOOLS_TTL:
        return hit[1]
    steps = [_check_spectre(), _check_ocean()]
    _TOOLS_CACHE["tools"] = (time.monotonic(), steps)
    return steps


def _spectre_argv() -> list[str]:
    """The Spectre command exactly as the runs use it (`$VB_SPECTRE_BIN` of the bridge's .env
    may be "launcher spectre")."""
    from virtuoso_bridge.spectre.runner import SpectreSimulator

    return shlex.split(SpectreSimulator.local()._spectre_cmd) or ["spectre"]


def _check_spectre() -> Step:
    fix = ("put `spectre` on PATH (source the Cadence setup) or set VB_SPECTRE_BIN in "
           f"{ENV_FILE}")
    try:
        argv = _spectre_argv()
    except Exception as exc:  # noqa: BLE001 -- any failure is a step result
        return Step("Spectre", False, str(exc), fix)
    if shutil.which(argv[0]) is None:
        return Step("Spectre", False, f"{argv[0]} not found", fix)
    try:
        r = subprocess.run([*argv, "-V"], capture_output=True, text=True, timeout=60,
                           check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return Step("Spectre", False, f"{' '.join(argv)} -V: {exc}", fix)
    lines = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
    version = next((x.strip() for x in lines if "version" in x.lower()), lines[0] if lines else "")
    if r.returncode != 0 or not version:
        return Step("Spectre", False, f"{' '.join(argv)} -V failed: {version or r.returncode}",
                    fix)
    return Step("Spectre", True, f"{' '.join(argv)} -- {version}")


def _check_ocean() -> Step:
    from bopac.ocean import resolve_ocean_cmd

    argv = [*resolve_ocean_cmd(), "-nograph"]
    fix = "put `ocean` on PATH or set BOPAC_OCEAN (e.g. '/usr/sepp/bin/cds_ic-23.10.030 ocean')"
    try:
        r = subprocess.run(argv, input="exit\n", capture_output=True, text=True, timeout=90,
                           check=False)
    except FileNotFoundError:
        return Step("OCEAN", False, f"{argv[0]} not found", fix)
    except subprocess.TimeoutExpired:
        return Step("OCEAN", False, "did not start within 90 s",
                    "a license wait? try `ocean -nograph` by hand")
    except OSError as exc:
        return Step("OCEAN", False, str(exc), fix)
    text = (r.stdout or "") + (r.stderr or "")
    if r.returncode != 0 and "ocean" not in text.lower():
        return Step("OCEAN", False, f"exit {r.returncode}: {text.strip()[:120]}", fix)
    return Step("OCEAN", True, " ".join(argv))


def ok(steps: list[Step]) -> bool:
    return bool(steps) and all(s.ok for s in steps)


def summary(steps: list[Step]) -> str:
    """One line: all good, or the failing step with its fix."""
    if ok(steps):
        return "virtuoso-bridge OK"
    bad = steps[-1]
    return f"virtuoso-bridge: {bad.name} failed" + (f" ({bad.detail})" if bad.detail else "") + (
        f" -- {bad.fix}" if bad.fix else "")

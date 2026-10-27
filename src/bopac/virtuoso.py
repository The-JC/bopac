"""Thin wrapper around `virtuoso_bridge` for driving a live Maestro session.

Adapted from the VirtuosoKit `sim_run.py` example: attaches to whichever
Maestro GUI session is already open in Virtuoso, sets design variables,
runs the simulation, and reads back every measured output.
"""

from __future__ import annotations

import contextlib
import csv as _csv
import tempfile
import threading
import time
import uuid
from pathlib import Path

from virtuoso_bridge import VirtuosoClient
from virtuoso_bridge.virtuoso.maestro import (
    find_open_session,
    read_results,
    run_simulation,
    set_var,
)


def _session_tests(client: VirtuosoClient, session: str) -> list[str]:
    """The test names configured in an open Maestro session (`maeGetSetup`)."""
    raw = (client.execute_skill(f'maeGetSetup(?session "{session}")').output or "").strip()
    return [tok.strip('"') for tok in raw.strip("()").split() if tok.strip('"')]


def _export_test_outputs(
    client: VirtuosoClient, session: str, test: str, history: str
) -> dict[str, float]:
    """One test's scalar outputs (the `Nominal` column of its Detail table).

    `read_results` / `maeExportOutputView` are single-test -- a multi-test
    testbench (e.g. op point + stb + tran + zout) needs this
    called per test and merged. Waveform outputs (no scalar) are skipped.
    """
    remote = f"/tmp/vb_out_{uuid.uuid4().hex}.csv"
    client.execute_skill(
        f'maeExportOutputView(?session "{session}" ?testName "{test}" '
        f'?historyName "{history}" ?view "Detail" ?fileName "{remote}")'
    )
    local = Path(tempfile.gettempdir()) / f"vb_out_{uuid.uuid4().hex}.csv"
    try:
        client.download_file(remote, str(local))
        text = local.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    finally:
        local.unlink(missing_ok=True)
        try:
            client.execute_skill(f'deleteFile("{remote}")')
        except (RuntimeError, TimeoutError):
            pass

    outputs: dict[str, float] = {}
    in_data = False
    for row in _csv.reader(text.splitlines()):
        if not any(c.strip() for c in row):
            continue
        if len(row) >= 2 and row[0].strip() == "Test" and row[1].strip() == "Output":
            in_data = True
            continue
        if in_data and len(row) >= 3 and row[1].strip():
            try:
                outputs[row[1].strip()] = float(row[2])
            except ValueError:  # waveform / empty / "eval err"
                pass
    return outputs


def connect(port: int = 65432) -> tuple[VirtuosoClient, str]:
    """Connect to a local Virtuoso instance and find the open Maestro session.

    Raises RuntimeError if no Maestro session is open (open the testbench in
    ADE Assembler before running a campaign).
    """
    client = VirtuosoClient.local(port=port)
    session = find_open_session(client)
    if not session:
        raise RuntimeError(
            "No open Maestro session found. Open the testbench in ADE Assembler "
            "before starting the campaign."
        )
    return client, session


@contextlib.contextmanager
def _dialog_dismisser(client: VirtuosoClient, *, every: float = 4.0):
    """While active, click away any modal Virtuoso dialog every `every` seconds.

    A many-corner run trips ADE Assembler's ">100 points, continue?"
    confirmation, which blocks the SKILL channel (and can block
    ``maeRunSimulation`` itself). ``client.dismiss_dialog()`` is X11-only -- it
    works even while a SKILL call is stuck -- so a background thread pressing
    OK keeps the run moving. A no-op when no dialog is up.
    """
    stop = threading.Event()

    def loop() -> None:
        while not stop.wait(every):
            with contextlib.suppress(Exception):
                client.dismiss_dialog()

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=every + 1)


def _run_and_wait_local(
    client: VirtuosoClient, *, session: str, timeout: int, dismiss_dialogs: bool = False
) -> tuple[str, str]:
    """Run the simulation and block until it finishes, via a local /tmp marker file.

    Works for local Virtuoso connections where no SSH tunnel is active: the
    SKILL callback writes the marker using system(), Python polls for it.
    ``dismiss_dialogs=True`` runs a background OK-presser for the duration
    (needed for many-corner batch runs -- see `_dialog_dismisser`).
    """
    nonce = uuid.uuid4().hex[:8]
    marker = f"/tmp/vb_sim_done_{nonce}"

    client.execute_skill(f"""
procedure(_vb_sim_done_{nonce}(session runID)
  system(sprintf(nil "echo done > {marker}"))
  printf("[%s sim done] run %L\\n" nth(2 parseString(getCurrentTime())) runID))
""")

    dismiss = _dialog_dismisser(client) if dismiss_dialogs else contextlib.nullcontext()
    with dismiss:
        history_raw = run_simulation(client, session=session, callback=f"_vb_sim_done_{nonce}")
        history = (history_raw or "").strip().strip('"')
        if not history or history == "nil":
            raise RuntimeError(
                "maeRunSimulation returned nil (simulation not started). "
                "Verify at least one analysis is enabled and no modal dialog is blocking."
            )

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            marker_path = Path(marker)
            if marker_path.exists():
                status = marker_path.read_text().strip()
                marker_path.unlink()
                return history, status or "done"
            time.sleep(2)

    raise TimeoutError(f"Simulation did not finish within {timeout}s")


def _read_outputs(client: VirtuosoClient, session: str, history: str) -> dict[str, float]:
    """Return {output_name: float_value} across *every* test in the session.

    `maeExportOutputView` is single-test, so this exports each test the
    session defines and merges (a multi-test testbench -- op point + stb +
    tran -- is one Maestro run but N result tables). Falls back to the
    single-test `read_results` path only if no test enumerates.
    """
    tests = _session_tests(client, session)
    if tests:
        merged: dict[str, float] = {}
        for t in tests:
            merged.update(_export_test_outputs(client, session, t, history))
        if merged:
            return merged

    results = read_results(client, session, history=history, include_raw=True)
    points = results.get("points", [])

    # Fallback: a single-point CSV has no "Point" column, so the default parser
    # skips every row. Parse the "Test,Output,Nominal,..." header format directly.
    if not points and (raw_csv := results.get("raw_csv")):
        rdr = _csv.reader(raw_csv.splitlines())
        in_data = False
        raw_outputs: dict = {}
        for row in rdr:
            if not row or not any(c.strip() for c in row):
                continue
            if row[0].strip() == "Test" and len(row) >= 2 and row[1].strip() == "Output":
                in_data = True
                continue
            if in_data and len(row) >= 3 and row[1].strip():
                name, value = row[1].strip(), row[2].strip()
                raw_outputs[name] = {"value": value}
        if raw_outputs:
            points = [{"point": 1, "parameters": {}, "outputs": raw_outputs}]

    if not points:
        return {}

    outputs: dict[str, float] = {}
    for name, info in (points[0].get("outputs") or {}).items():
        try:
            outputs[name] = float(info["value"])
        except (ValueError, KeyError):
            pass
    return outputs


def set_design_variables(client: VirtuosoClient, variables: dict[str, str]) -> None:
    """`maeSetVar` each name -> value-string as a global design variable in the
    open Maestro session (no run). Values are strings, e.g. ``{"R": "200k"}``."""
    for name, value in variables.items():
        set_var(client, name, value)


def simulate(
    client: VirtuosoClient, session: str, parameters: dict[str, str], timeout: int = 300
) -> dict[str, float]:
    """Set design variables, run the simulation, return {output_name: value}.

    Args:
        parameters: mapping of variable name to value string, e.g. {"R": "200k"}.
    """
    set_design_variables(client, parameters)
    history, _ = _run_and_wait_local(client, session=session, timeout=timeout)
    return _read_outputs(client, session, history)


_BO_CORNER = "bo_"


def _clear_bo_corners(client: VirtuosoClient, session: str) -> None:
    """Delete every corner named `bo_<i>` from the session -- run before and
    (in a `finally`) after a batch, so a crashed or interrupted run doesn't
    leave stale BO corners cluttering the ADE session for the next one."""
    client.execute_skill(
        f'foreach(cn maeGetSetup(?typeName "corners" ?session "{session}") '
        f'when(rexMatchp("^{_BO_CORNER}" cn) maeDeleteCorner(cn ?session "{session}")))',
        timeout=30,
    )


def _read_corner_outputs(
    client: VirtuosoClient, session: str, test: str, history: str, n: int
) -> dict[int, dict[str, float]]:
    """One test's Detail table, per BO corner: {corner_index: {output: value}}."""
    remote = f"/tmp/vb_bat_{uuid.uuid4().hex}.csv"
    client.execute_skill(
        f'maeExportOutputView(?session "{session}" ?testName "{test}" '
        f'?historyName "{history}" ?view "Detail" ?fileName "{remote}")'
    )
    local = Path(tempfile.gettempdir()) / f"vb_bat_{uuid.uuid4().hex}.csv"
    try:
        client.download_file(remote, str(local))
        rows = list(_csv.reader(local.read_text(encoding="utf-8", errors="replace").splitlines()))
    except OSError:
        return {}
    finally:
        local.unlink(missing_ok=True)
        try:
            client.execute_skill(f'deleteFile("{remote}")')
        except (RuntimeError, TimeoutError):
            pass

    header = next((r for r in rows if r[:2] == ["Test", "Output"]), None)
    if header is None:
        return {}
    cols = {i: header.index(f"{_BO_CORNER}{i}") for i in range(n) if f"{_BO_CORNER}{i}" in header}
    out: dict[int, dict[str, float]] = {i: {} for i in cols}
    seen_header = False
    for r in rows:
        if r[:2] == ["Test", "Output"]:
            seen_header = True
            continue
        if seen_header and len(r) > 2 and r[1].strip():
            for i, ci in cols.items():
                try:
                    out[i][r[1].strip()] = float(r[ci])
                except (ValueError, IndexError):
                    pass
    return out


# ADE Assembler pops a modal "you are about to simulate N points, continue?"
# confirmation once a run exceeds 100 design points -- which would block the
# SKILL channel. Each chunk here also carries the always-present Nominal (+ any
# user corner), so stay a couple points clear of the limit.
_MAX_POINTS_PER_RUN = 96


def _simulate_chunk(
    client: VirtuosoClient, session: str, chunk: list[dict[str, str]], timeout: int
) -> list[dict[str, float]]:
    """Run one wave of at most `max_points_per_run` points as `bo_<i>`
    corners in a single Maestro simulation, then read each corner's column
    back out of every test's Detail table. The `bo_` corners are always
    cleared on the way out (even on failure), so a chunk never leaks state
    into the next one or the interactive session."""
    n = len(chunk)
    _clear_bo_corners(client, session)
    setup = [f'let((s) s="{session}"']
    for i, p in enumerate(chunk):
        name = f"{_BO_CORNER}{i}"
        setup.append(f'  maeSetCorner("{name}" ?enabled t ?session s)')
        for k, v in p.items():
            setup.append(
                f'  maeSetVar("{k}" "{v}" ?typeName "corner" ?typeValue \'("{name}") ?session s)'
            )
    setup.append('  t)')
    client.execute_skill("\n".join(setup), timeout=120)

    try:
        history, _ = _run_and_wait_local(
            client, session=session, timeout=timeout, dismiss_dialogs=True
        )
        merged: list[dict[str, float]] = [{} for _ in range(n)]
        for test in _session_tests(client, session):
            for i, vals in _read_corner_outputs(client, session, test, history, n).items():
                merged[i].update(vals)
        return merged
    finally:
        _clear_bo_corners(client, session)


def simulate_batch(
    client: VirtuosoClient,
    session: str,
    parameters_list: list[dict[str, str]],
    *,
    timeout: int | None = None,
    max_points_per_run: int = _MAX_POINTS_PER_RUN,
) -> list[dict[str, float]]:
    """Simulate several design points in Maestro, dispatched in parallel.

    Each point becomes a corner (``bo_0`` ..) that overrides every design
    variable; ADE's job scheduler runs the corners concurrently (its
    ``maxjobs`` local-job limit -- 8 by default). Reads each corner's column
    out of every test's Detail table and returns one merged ``{output:
    value}`` dict per input point, in input order (an empty dict for a point
    whose columns didn't materialise).

    Points beyond ``max_points_per_run`` are split into back-to-back runs so
    ADE's ">100 points, continue?" confirmation dialog never fires (it would
    block the SKILL channel). A single-point list skips the corner machinery
    and calls `simulate`.
    """
    if len(parameters_list) <= 1:
        return [simulate(client, session, p) for p in parameters_list]

    per_wave = 150  # ~150 s wall per parallel wave of `maxjobs` points
    results: list[dict[str, float]] = []
    for start in range(0, len(parameters_list), max_points_per_run):
        chunk = parameters_list[start:start + max_points_per_run]
        chunk_timeout = timeout or max(600, per_wave * -(-len(chunk) // 8))
        results.extend(_simulate_chunk(client, session, chunk, chunk_timeout))
    return results

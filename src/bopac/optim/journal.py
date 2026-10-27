"""Campaign run-directory journal + end-of-run Ax dashboard export.

`open_run` creates the run directory and writes its live `status.json`; the
returned `RunJournal` appends one `trials.jsonl` line per trial and flushes
`acqf/` parquet snapshots as the campaign runs, then rewrites `status.json`
atomically at the end. `export_dashboard` (Ax-native HTML, independent of any
of this) is unchanged.

Dependency-light on purpose: stdlib ``json`` + ``pandas`` for the parquet
writes, nothing else.
"""

from __future__ import annotations

import json
import os
import socket
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ax.analysis import Analysis, ContourPlot, UtilityProgressionAnalysis
from ax.api.client import Client

#: `trials.jsonl` key listing a trial's floored/placeholder metrics.
UNRELIABLE_COL = "unreliable_metrics"


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


def _native(obj: Any) -> Any:
    """Recursively coerce numpy scalars to native Python so json can serialize."""
    if isinstance(obj, dict):
        return {k: _native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_native(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


#: How often the campaign process refreshes `<run_dir>/heartbeat`, independent
#: of round length (a SAAS/NUTS fit alone can take many minutes), so the board
#: can tell a slow round from a dead process even across hosts (NFS).
HEARTBEAT_INTERVAL_S = 30.0


class RunJournal:
    """The live, appended artifacts of one campaign run directory.

    Created by `open_run`; not instantiated directly. `run_dir` / `run_name`
    are the finalized run location and its `<problem>_<metric>_<timestamp>`
    name.
    """

    def __init__(self, run_dir: Path, run_name: str) -> None:
        self.run_dir = run_dir
        self.run_name = run_name
        self._status: dict = {}
        self._acqf_meta_done = False
        self._hb_stop = threading.Event()
        self._hb_thread: threading.Thread | None = None

    # -- heartbeat ------------------------------------------------------------

    def start_heartbeat(self, interval: float = HEARTBEAT_INTERVAL_S) -> None:
        """Touch `heartbeat` now and every `interval` s from a daemon thread
        until `finish()` / `stop_heartbeat()`. Dies with the process, so a
        hard kill stops the beat. Write errors (e.g. run dir trashed or
        deleted) are swallowed -- a heartbeat must never kill a campaign."""
        if self._hb_thread is not None:
            return
        hb = self.run_dir / "heartbeat"

        def beat() -> None:
            try:
                hb.touch()
            except OSError:
                pass

        beat()

        def loop() -> None:
            while not self._hb_stop.wait(interval):
                beat()

        self._hb_thread = threading.Thread(target=loop, name="bopac-heartbeat", daemon=True)
        self._hb_thread.start()

    def stop_heartbeat(self) -> None:
        self._hb_stop.set()
        if self._hb_thread is not None:
            self._hb_thread.join(timeout=2.0)
            self._hb_thread = None

    # -- status.json ----------------------------------------------------------

    def _write_status(self, data: dict) -> None:
        """Atomically (re)write `status.json` -- write a tmp file, then rename
        it over the target (`Path.replace` == `os.replace`, atomic on POSIX).
        In-memory `self._status` is updated only once the rename succeeds, so a
        failed write never leaves a later `finish()` merging onto a phantom."""
        tmp = self.run_dir / "status.json.tmp"
        tmp.write_text(json.dumps(_native(data), indent=2))
        tmp.replace(self.run_dir / "status.json")  # atomic rename
        self._status = data

    def update_status(self, **fields: Any) -> None:
        """Merge `fields` into `status.json` (e.g. the actual `survey_n` once an
        adaptive survey has decided how many points it took)."""
        self._write_status({**self._status, **fields})

    def finish(self, *, state: str, counts: dict, timing_seconds: dict) -> None:
        """Rewrite `status.json` with the terminal `state` (`"finished"` or
        `"interrupted"`), the trial `counts`, and the `timing_seconds` breakdown,
        merged onto what `open_run` wrote."""
        self.stop_heartbeat()
        self._write_status({
            **self._status,
            "state": state,
            "finished_at": _utcnow_iso(),
            "counts": counts,
            "timing_seconds": timing_seconds,
        })

    # -- trials.jsonl -------------------------------------------------------

    def trial(
        self,
        trial_index: int,
        *,
        status: str,
        node: str,
        params: dict,
        metrics: dict | None,
        timings: dict,
        unreliable: set[str] | None = None,
        extra: dict | None = None,
    ) -> None:
        """Append one JSON line to `trials.jsonl`: `trial_index`, `trial_status`
        (`"COMPLETED"` / `"ABANDONED"`), `generation_node`, every parameter
        column, every metric column (none for an abandoned trial), and each
        timing as `<name>_s`, plus -- only when non-empty -- an
        `unreliable_metrics` list naming the metrics that are floor
        placeholders on this trial (`Problem.unreliable_metrics`), so the
        board can leave them out of its plots. `extra` (scalar values only) is
        merged in as-is -- e.g. the `dropout_*` provenance columns of a
        `strategy: dropout` trial (`bopac.optim.dropout.trial_provenance`).
        Flushed per call; the file is opened in append
        mode so a crash leaves every prior line intact."""
        row = {
            "trial_index": int(trial_index),
            "trial_status": status,
            "generation_node": node,
            **params,
            **(metrics or {}),
            **{f"{k}_s": v for k, v in timings.items()},
        }
        if unreliable:
            row[UNRELIABLE_COL] = sorted(unreliable)
        if extra:
            row.update(extra)
        with (self.run_dir / "trials.jsonl").open("a") as f:
            f.write(json.dumps(_native(row)) + "\n")
            f.flush()

    # -- acqf/ ------------------------------------------------------------

    def acqf_snapshot(
        self, trial_index: int, slices_df, contours=None, *, meta: dict
    ) -> None:
        """Write `acqf/slices/NNNN.parquet` (NNNN = `trial_index`), plus one
        `acqf/contour/<x>__<y>/NNNN.parquet` per entry of `contours` (a
        ``{(x, y): DataFrame}`` mapping). `acqf/meta.json` is written once, on
        the first call."""
        acqf = self.run_dir / "acqf"
        acqf.mkdir(parents=True, exist_ok=True)
        if slices_df is not None:
            (acqf / "slices").mkdir(exist_ok=True)
            slices_df.to_parquet(acqf / "slices" / f"{trial_index:04d}.parquet")
        for (x, y), df in (contours or {}).items():
            pair_dir = acqf / "contour" / f"{x}__{y}"
            pair_dir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(pair_dir / f"{trial_index:04d}.parquet")
        if not self._acqf_meta_done:
            (acqf / "meta.json").write_text(json.dumps(_native(meta), indent=2))
            self._acqf_meta_done = True


def _claim_run_dir(out_dir: Path, label: str, *, attempts: int = 50) -> tuple[str, Path]:
    """Reserve `out_dir/<label>_<timestamp>[-N]/`, atomically, even against
    another process (same host or a different one sharing `out_dir` over
    NFS) racing to claim the same second's timestamp -- two `bopac-run`
    processes launched within a few seconds of each other can still both
    reach here in the very same second, since import/setup time before this
    point varies. `mkdir(exist_ok=False)` is the atomic existence-check;
    `-2`, `-3`, ... only ever shows up in the name on an actual collision."""
    base = f"{label}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"  # noqa: DTZ005
    for n in range(1, attempts + 1):
        run_name = base if n == 1 else f"{base}-{n}"
        run_dir = out_dir / run_name
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return run_name, run_dir
    raise RuntimeError(f"could not claim a unique run directory under {out_dir} for {base!r}")


def open_run(
    out_dir: Path,
    label: str,
    *,
    problem: str,
    objective: str,
    outcome_constraints: list[str],
    parameters: list[dict],
    trials_planned: int,
    survey_n: int,
    batch_id: str | None = None,
) -> RunJournal:
    """Create `out_dir/<run_name>/` and its initial `status.json`
    (`state: "running"`), and return the `RunJournal` bound to it.

    `label` is `<problem>_<objective_metric>` (e.g. `ota5t_gain`), so runs of
    the same circuit against different objectives sort apart. `objective` /
    `outcome_constraints` / `parameters` (each `{name, bounds, scaling}`) are
    recorded so `bopac.analysis` can resolve the objective metric, the
    feasibility split, and the search-parameter set for a still-running run,
    before the finalize-time `manifest.json` exists.

    `batch_id`, when set, is `cli.py`'s `--repeat N` sharing one identifier
    (its launch timestamp) across the N children it starts -- the board's
    home page (`bopac.board.pages.home`) groups runs by this key. `None`
    (the default, and every non-`--repeat` run) leaves the key out of
    `status.json` entirely rather than writing `null` -- `run_index` then
    sees no `batch_id` at all, same as a run from before this field existed.
    """
    run_name, run_dir = _claim_run_dir(out_dir, label)
    journal = RunJournal(run_dir, run_name)
    status = {
        "schema": 1,
        "state": "running",
        "run_name": run_name,
        "problem": problem,
        "objective": objective,
        "outcome_constraints": list(outcome_constraints),
        "parameters": list(parameters),
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "started_at": _utcnow_iso(),
        "trials_planned": trials_planned,
        "survey_n": survey_n,
    }
    if batch_id:
        status["batch_id"] = batch_id
    journal._write_status(status)
    journal.start_heartbeat()
    return journal


def export_dashboard(
    client: Client, run_dir: Path, parameter_names: list[str], metric_name: str
) -> None:
    """Save Ax's own analyses (optimization trace + modeled contour) as one HTML file.

    The contour plot needs exactly two named parameters; with more than two
    (a more complex circuit) it's plotted over the first two declared ones,
    and skipped entirely for a single-parameter problem.
    """
    analyses: list[Analysis] = [UtilityProgressionAnalysis()]
    if len(parameter_names) >= 2:
        analyses.append(
            ContourPlot(
                x_parameter_name=parameter_names[0],
                y_parameter_name=parameter_names[1],
                metric_name=metric_name,
            )
        )

    cards = client.compute_analyses(analyses=analyses, display=False)

    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "dashboard.html").open("w") as f:
        f.write("<html><head><title>bopac campaign dashboard</title></head><body>\n")
        included_plotlyjs = False
        for card in cards:
            get_figure = getattr(card, "get_figure", None)
            if get_figure is None:
                # e.g. NotApplicableStateAnalysisCard: not enough trials yet to
                # fit a model, so this particular analysis has nothing to show.
                title = getattr(card, "title", type(card).__name__)
                f.write(f"<h3>{title}</h3><p>Not available for this run.</p>\n")
                continue
            fig = get_figure()
            f.write(fig.to_html(
                full_html=False,
                include_plotlyjs="cdn" if not included_plotlyjs else False,
            ))
            included_plotlyjs = True
        f.write("</body></html>\n")

"""Pure random (Sobol) search that runs until it is stopped: chunks of `--chunk` survey (Sobol) trials and no BO trials, each a normal
bopac run (`--trials 0 --survey CHUNK`: no model is ever fitted), one new seed per chunk. Stops on Ctrl-C /
SIGTERM (the running chunk is finalised as an interrupted run and kept), when the best feasible
objective drops below `--threshold`, or after `--max-chunks` (smoke tests).

    python random_search_forever.py --config configs/miller_go.yaml --out ~/boimp/AnalogBO/results

Best-so-far over all chunks is printed after each chunk and appended to `--progress` (csv).

Under `bopac-queue` the job is judged by the journal of the chunk it is in (the newest `run_dir:` line of
its log). A chunk is one survey batch, journalled when the whole chunk is done, so give the job a
`first_trial_timeout_s` of the chunk time plus a margin (`bopac-queue add --first-trial-timeout 3600 ...`)
instead of the default of three hours; `--chunk-timeout` below is the script's own limit."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

OPS = {"<=": np.less_equal, ">=": np.greater_equal, "<": np.less, ">": np.greater}
STOP = {"flag": False, "child": None}


def _on_signal(signum, _frame) -> None:
    STOP["flag"] = True
    child = STOP["child"]
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGINT)   # the run finalises itself like on Ctrl-C


def scan(out: Path, batch_id: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """seed -> (objective values, feasible mask) of every run with this batch id (the longest run per
    seed, so a killed and repeated chunk is counted once). Runs without readable trials are skipped."""
    found: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for m in glob.glob(str(out / "*" / "manifest.json")):
        try:
            j = json.loads(Path(m).read_text())
            if j.get("batch_id") != batch_id:
                continue
            t = pd.read_parquet(Path(m).parent / "trials.parquet").sort_values("trial_index")
            y = t[j["objective_metric"]].to_numpy(float)
            ok = np.isfinite(y)
            for c in j["outcome_constraints"]:
                mm = re.match(r"\s*(\w+)\s*(<=|>=|<|>)\s*(\S+)", c)
                v = t[mm.group(1)].to_numpy(float)
                ok &= np.isfinite(v) & OPS[mm.group(2)](v, float(mm.group(3)))
        except (OSError, KeyError, ValueError):
            continue
        seed = int(j["seed"])
        if seed not in found or len(y) > len(found[seed][0]):
            found[seed] = (y, ok)
    return found


def totals(found: dict[int, tuple[np.ndarray, np.ndarray]]) -> tuple[int, int, float]:
    evals = sum(len(y) for y, _ in found.values())
    feas = sum(int(ok.sum()) for _, ok in found.values())
    best = min((float(y[ok].min()) for y, ok in found.values() if ok.any()), default=float("inf"))
    return evals, feas, best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--chunk", type=int, default=2000, help="trials per run")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--threshold", type=float, default=1e-9,
                    help="stop when the best feasible objective is below this (minimised)")
    ap.add_argument("--batch-id", default="randomsearch")
    ap.add_argument("--chunk-timeout", type=float, default=2400.0,
                    help="seconds one chunk may take before it is interrupted (a hung simulation)")
    ap.add_argument("--max-chunks", type=int, default=0, help="0 = no limit")
    ap.add_argument("--progress", type=Path, default=Path("random_search_progress.csv"))
    a = ap.parse_args()
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, _on_signal)

    a.out.mkdir(parents=True, exist_ok=True)
    fails, k = 0, 0
    found = scan(a.out, a.batch_id)
    evals, n_feas, best = totals(found)
    seed = max([a.seed0 - 1, *[sd for sd, (y, _) in found.items() if len(y) >= a.chunk]]) + 1
    if found:
        print(f"[random-search] resuming: {len(found)} runs on disk, {evals} evaluations, {n_feas} feasible, "
              f"best feasible {best:.4g}; next seed {seed}", flush=True)
    if not a.progress.exists():
        a.progress.write_text("time,chunk,seed,evals,feasible,best_feasible\n")
    while not STOP["flag"] and (not a.max_chunks or k < a.max_chunks):
        cmd = [a.python, "-u", "-m", "bopac.cli", "--config", a.config, "--plain", "--out", str(a.out),
               "--trials", "0", "--survey", str(a.chunk), "--batch-size", str(a.batch_size),
               "--threads", str(a.threads), "--no-cache", "--batch-id", a.batch_id, "--seed", str(seed)]
        print(f"[random-search] chunk {k} seed {seed}: {a.chunk} trials", flush=True)
        child = STOP["child"] = subprocess.Popen(cmd, start_new_session=True)
        try:
            rc = child.wait(timeout=a.chunk_timeout)
        except subprocess.TimeoutExpired:
            print(f"[random-search] chunk exceeded {a.chunk_timeout:.0f}s: interrupting it", flush=True)
            os.killpg(child.pid, signal.SIGINT)
            try:
                rc = child.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                rc = child.wait()
        STOP["child"] = None
        found = scan(a.out, a.batch_id)
        if seed in found:
            evals, n_feas, best = totals(found)
            k += 1
            seed += 1
            fails = 0
        elif not STOP["flag"]:
            fails += 1
            print(f"[random-search] seed {seed} left no readable run (exit {rc}), failure {fails}/3", flush=True)
            if fails >= 3:
                return 1
            seed += 1
            time.sleep(60)
            continue
        print(f"[random-search] after {evals} evaluations: {n_feas} feasible, best feasible "
              f"{best:.4g} (chunk exit {rc})", flush=True)
        with a.progress.open("a") as f:
            f.write(f"{time.strftime('%F %T')},{k},{seed - 1},{evals},{n_feas},{best}\n")
        if best < a.threshold:
            print(f"[random-search] best feasible {best:.4g} < threshold {a.threshold:g}: stopping", flush=True)
            break
    print(f"[random-search] done: {evals} evaluations, {n_feas} feasible, best feasible {best:.6g}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Run the dropout-BO MI-selection study on the synthetic ground-truth
problems (`bopac.problems.synthetic`): a grid of (problem x arm x seed)
campaigns via `bopac.optim.runner.run_campaign`, in parallel worker
processes.

Each (problem, arm, seed) campaign writes its own run directory under
`--out` (default `results_synthetic/`, kept separate from real-circuit
`results/`), tagged `batch_id = "<batch-prefix>-<problem>-<arm>"` so the
existing board's per-batch views group seeds, plus a small `study.json`
sidecar in that run directory recording exactly which (problem, arm, seed)
it is -- `synthetic_analysis.py` and a second invocation of this script
both key off that file, not off directory names or timestamps.

Resumable: before submitting any jobs, every existing run directory under
`--out` is scanned once for a `study.json` + a `status.json` with
`state: finished`; any (problem, arm, seed) already covered that way is
skipped. An interrupted run's directory is left on disk (its `study.json`
without a finished `status.json`) and simply not counted -- rerunning
produces a fresh directory for that triple.

Example (the full grid the task has in mind):

    env PYTHONPATH=src python scripts/synthetic_study.py \\
        --problems hartmann6_d30,ackley4_d25,hartmann6_d12,hartmann6_d30_pinned \\
        --arms plain,random,mi,mi_local,mi_weighted,mi_feasible,paper \\
        --seeds 0-19 --trials 500 --survey 4d --workers 8 \\
        --out results_synthetic/

A quick smoke run (what this repo's worktree used to validate the pipeline):

    env PYTHONPATH=src python scripts/synthetic_study.py \\
        --problems hartmann6_d12 --arms random,mi --seeds 0-1 \\
        --trials 50 --survey 10 --workers 2 --out /tmp/syn_smoke
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

#: every arm's `bo:` block (see `docs/configs.md` "strategy: dropout"). All
#: dropout arms share `fill: best` (the config's own documented
#: recommendation) except `paper`, which reproduces the paper's original
#: choice (`fill: pareto`, `select: mi`) for comparison.
ARMS: dict[str, dict[str, Any]] = {
    "plain": {"acqf": "logei"},
    "plain_old": {"acqf": "logei", "kernel": "old_prior"},
    "random_old": {"acqf": "logei", "kernel": "old_prior", "strategy": "dropout",
                   "dropout": {"fill": "best", "select": "random"}},
    "plain_mle": {"acqf": "logei", "kernel": "mle"},
    "random_mle": {"acqf": "logei", "kernel": "mle", "strategy": "dropout",
                   "dropout": {"fill": "best", "select": "random"}},
    "plain_m52": {"acqf": "logei", "kernel": "matern52"},
    "random_m52": {"acqf": "logei", "kernel": "matern52", "strategy": "dropout",
                   "dropout": {"fill": "best", "select": "random"}},
    "plain_af": {"acqf": "logei", "raw_samples": 20000, "num_restarts": 10},
    "random_af": {"acqf": "logei", "raw_samples": 20000, "num_restarts": 10,
                  "strategy": "dropout", "dropout": {"fill": "best", "select": "random"}},
    "turbo": {"acqf": "logei", "strategy": "turbo"},
    "turbo_old": {"acqf": "logei", "kernel": "old_prior", "strategy": "turbo"},
    "plain_old_af": {"acqf": "logei", "kernel": "old_prior", "raw_samples": 100000,
                     "num_restarts": 30, "max_acqf_iter": 500},
    "random_old_af": {"acqf": "logei", "kernel": "old_prior", "raw_samples": 100000,
                      "num_restarts": 30, "max_acqf_iter": 500, "strategy": "dropout",
                      "dropout": {"fill": "best", "select": "random"}},
    "plain_i3": {"acqf": "logei"},
    "plain_old_i3": {"acqf": "logei", "kernel": "old_prior"},
    "hv": {"acqf": "logei", "raw_samples": 512, "num_restarts": 4, "max_acqf_iter": 300,
           "sample_around_best": 0.1},
    "hv_old": {"acqf": "logei", "kernel": "old_prior", "raw_samples": 512, "num_restarts": 4,
               "max_acqf_iter": 300, "sample_around_best": 0.1},
    "random": {"acqf": "logei", "strategy": "dropout",
               "dropout": {"fill": "best", "select": "random"}},
    "mi": {"acqf": "logei", "strategy": "dropout",
           "dropout": {"fill": "best", "select": "mi"}},
    "mi_paper": {"acqf": "logei", "strategy": "dropout",
                 "dropout": {"fill": "pareto", "select": "mi_paper", "d": 10}},
    "mi_local": {"acqf": "logei", "strategy": "dropout",
                 "dropout": {"fill": "best", "select": "mi_local"}},
    "mi_weighted": {"acqf": "logei", "strategy": "dropout",
                    "dropout": {"fill": "best", "select": "mi_weighted"}},
    "mi_feasible": {"acqf": "logei", "strategy": "dropout",
                    "dropout": {"fill": "best", "select": "mi_feasible"}},
    "paper": {"acqf": "logei", "strategy": "dropout",
              "dropout": {"fill": "pareto", "select": "mi"}},
}

#: the `d` sweep: does the MI-vs-random gap depend on `d/D`? `random`/`mi`
#: above already cover D=30's default resolved `d` (`DropoutConfig.d=None`
#: -> `min(10, round(0.35*D))` = 10); `plain` (every arm's `d = D` endpoint)
#: needs no new entry either. Only `d` differs from `random`/`mi` here --
#: same `fill: best`, same `select`.
for _d in (5, 15, 20):
    ARMS[f"random_d{_d}"] = {"acqf": "logei", "strategy": "dropout",
                             "dropout": {"fill": "best", "select": "random", "d": _d}}
    ARMS[f"mi_d{_d}"] = {"acqf": "logei", "strategy": "dropout",
                         "dropout": {"fill": "best", "select": "mi", "d": _d}}
del _d

ALL_PROBLEMS = (
    "hartmann6_d30", "ackley4_d25", "hartmann6_d12", "hartmann6_d30_pinned",
    "dense_geo_d30", "dense_flat_d30",
    "miller_analytic", "miller_analytic_rough", "miller_analytic_log", "miller_analytic_logc",
)

_RUN_DIR_RE = re.compile(r"^run_dir: (?P<path>.+)$", re.MULTILINE)
#: the runner prints `run_dir:` through `term.dim` -- colored when the study
#: is started from a terminal -- so strip ANSI escapes before matching
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_STUDY_FILE = "study.json"


def _parse_seeds(spec: str) -> list[int]:
    """`"0-19"` -> `[0, ..., 19]`; `"0,3,7"` -> `[0, 3, 7]`; a single int too."""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    return out


def _already_done(out_dir: Path) -> set[tuple[str, str, int, int, int]]:
    """(problem, arm, seed, trials, survey_n) 5-tuples with a `study.json`
    AND a finished `status.json` already under `out_dir` -- scanned once,
    up front. `trials`/`survey_n` are part of the key (not just problem/arm/
    seed) so a later run with a *different* budget for the same triple is
    never mistaken for "already done" -- e.g. a tiny manual smoke test into
    the same `--out` as the real study must not get the real study's jobs
    silently skipped."""
    done: set[tuple[str, str, int, int, int]] = set()
    if not out_dir.is_dir():
        return done
    for d in out_dir.iterdir():
        if not d.is_dir():
            continue
        study = d / _STUDY_FILE
        status = d / "status.json"
        if not (study.is_file() and status.is_file()):
            continue
        try:
            meta = json.loads(study.read_text())
            state = json.loads(status.read_text()).get("state")
        except (OSError, ValueError):
            continue
        if state == "finished":
            done.add((
                meta["problem"], meta["arm"], int(meta["seed"]),
                int(meta["trials"]), int(meta["survey"]),
            ))
    return done


@dataclasses.dataclass(frozen=True)
class Job:
    problem: str
    arm: str
    seed: int
    trials: int
    survey: str
    out_dir: str
    batch_prefix: str
    threads: int


def _run_job(job: Job) -> dict:
    """One campaign, in its own (spawned) process. Heavy imports
    (torch/botorch/ax) happen in here, after the thread-count env vars the
    parent already set are in place for this fresh interpreter."""
    import logging

    from bopac.config import resolve_survey
    from bopac.optim.runner import run_campaign
    from bopac.optim.strategy import BoConfig
    from bopac.optim.viz import VizConfig
    from bopac.problems import PROBLEMS

    out_dir = Path(job.out_dir)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{job.problem}-{job.arm}-s{job.seed}.log"

    problem = PROBLEMS[job.problem]()
    bo = BoConfig.from_dict(ARMS[job.arm])
    survey_n = resolve_survey(job.survey, len(problem.parameters))
    batch_id = f"{job.batch_prefix}-{job.problem}-{job.arm}"

    t0 = time.monotonic()
    run_dir: Path | None = None
    error: str | None = None
    with log_path.open("w") as logf, contextlib.redirect_stdout(logf):
        # Ax's own logger (e.g. "ax.api.client") attaches a StreamHandler
        # directly to the "ax" root logger at INFO, independent of
        # redirect_stdout -- one "Trial N marked COMPLETED." line per trial,
        # straight to this (inherited) stderr. At `--trials 500` x 7 arms x
        # 4 problems x 20 seeds that is a lot of console/terminal noise for
        # no diagnostic value, so it's silenced here instead of just muting
        # our own handlers (which Ax's isn't one of).
        ax_logger = logging.getLogger("ax")
        ax_logger.setLevel(logging.WARNING)
        for h in ax_logger.handlers:
            h.setLevel(logging.WARNING)
        try:
            run_campaign(
                problem, trials=job.trials, out_dir=out_dir, survey_n=survey_n,
                seed=job.seed, threads=job.threads, bo=bo,
                viz=VizConfig(enabled=False), progress=None, batch_id=batch_id,
            )
        except Exception as exc:  # noqa: BLE001 -- report, don't crash the pool
            error = repr(exc)
    text = _ANSI_RE.sub("", log_path.read_text())
    m = _RUN_DIR_RE.search(text)
    if m:
        run_dir = Path(m.group("path"))
        (run_dir / _STUDY_FILE).write_text(json.dumps({
            "problem": job.problem, "arm": job.arm, "seed": job.seed,
            "trials": job.trials, "survey": survey_n, "batch_id": batch_id,
        }, indent=2))
    return {
        "problem": job.problem, "arm": job.arm, "seed": job.seed,
        "run_dir": str(run_dir) if run_dir else None,
        "error": error, "elapsed_s": time.monotonic() - t0,
    }


def _cap_thread_env(threads: int) -> None:
    """Set before the pool is created (spawn inherits the parent's env at
    that point) -- native BLAS/OpenMP pools read these once at import, so
    setting them inside the worker after numpy/torch are already imported
    would be too late (see `bopac.optim.runner._limit_native_pools`'s own
    note on the same problem)."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(threads)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", default=",".join(ALL_PROBLEMS))
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--seeds", default="0-19")
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument(
        "--survey", default="4d",
        help="int, or 'Nd' = N x number of parameters (bopac.config.resolve_survey)",
    )
    parser.add_argument("--out", type=Path, default=Path("results_synthetic"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=2,
                        help="torch/BLAS intra-op threads per campaign")
    parser.add_argument("--batch-prefix", default="syn")
    args = parser.parse_args()

    problems = [p.strip() for p in args.problems.split(",") if p.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for p in problems:
        if p not in ALL_PROBLEMS:
            parser.error(f"unknown problem {p!r}; choose from {ALL_PROBLEMS}")
    for a in arms:
        if a not in ARMS:
            parser.error(f"unknown arm {a!r}; choose from {list(ARMS)}")
    seeds = _parse_seeds(args.seeds)

    args.out.mkdir(parents=True, exist_ok=True)
    done = _already_done(args.out)
    # resolve each problem's own survey_n up front (D differs per problem,
    # so "4d" resolves to a different int each) -- needed to dedupe against
    # `done`'s 5-tuples, which record the *resolved* survey_n, not the string.
    from bopac.config import resolve_survey
    from bopac.problems import PROBLEMS

    survey_n_of = {
        p: resolve_survey(args.survey, len(PROBLEMS[p]().parameters)) for p in problems
    }
    jobs = [
        Job(problem=p, arm=a, seed=s, trials=args.trials, survey=args.survey,
            out_dir=str(args.out), batch_prefix=args.batch_prefix,
            threads=args.threads_per_worker)
        for p in problems for a in arms for s in seeds
        if (p, a, s, args.trials, survey_n_of[p]) not in done
    ]
    skipped = len(problems) * len(arms) * len(seeds) - len(jobs)
    print(f"{len(jobs)} job(s) to run, {skipped} already finished (skipped), "
          f"{args.workers} worker(s)")
    if not jobs:
        return 0

    _cap_thread_env(args.threads_per_worker)

    results: list[dict] = []
    if args.workers <= 1:
        # inline, no pool -- easier to debug, and what the tiny test uses
        for job in jobs:
            results.append(_run_job(job))
            _report(results[-1])
    else:
        ctx = get_context("spawn")  # forking after torch/BLAS are loaded can deadlock
        kwargs: dict[str, Any] = {
            "mp_context": ctx,
            "max_tasks_per_child": 1,  # one campaign per worker process, then recycle
        }
        with ProcessPoolExecutor(max_workers=args.workers, **kwargs) as pool:
            for res in pool.map(_run_job, jobs):
                results.append(res)
                _report(res)

    n_err = sum(1 for r in results if r["error"])
    print(f"\n{len(results) - n_err}/{len(results)} campaign(s) finished without error.")
    return 1 if n_err else 0


def _report(res: dict) -> None:
    tag = f"{res['problem']}/{res['arm']}/seed{res['seed']}"
    if res["error"]:
        print(f"  FAILED  {tag}  ({res['elapsed_s']:.0f}s)  {res['error']}")
    else:
        print(f"  done    {tag}  ({res['elapsed_s']:.0f}s)  -> {res['run_dir']}")


if __name__ == "__main__":
    raise SystemExit(main())

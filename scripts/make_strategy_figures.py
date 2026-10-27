"""Illustrative strategy figures for the docs, from SYNTHETIC campaigns (no simulator needed).

    python scripts/make_strategy_figures.py run  --out /scratch/$USER/doc_runs
    python scripts/make_strategy_figures.py plot --runs /scratch/$USER/doc_runs --out docs/images

`run` simulates the campaigns of three small studies (a closed-form stand-in for a two-stage
op-amp, and a 25-dimensional Ackley function) and is resumable: a finished (problem, arm, seed,
trials, survey) is skipped on the next call. `plot` reads the finished run directories with
`bopac.analysis.load_run` -- the same `Run.running_best()` / `Run.feasible_mask()` the board's
convergence and feasibility figures use -- and writes `docs/images/strategy_*.png`, each in a
light and a dark variant like the figures of `make_doc_figures.py`.

The full set is 12 + 6 + 6 campaigns of 60-100 BO trials (about 40 minutes on 6 cores);
`--quick` runs 1 seed and 30 trials per arm to check the pipeline in a few minutes (its figures
are only for testing). Needs matplotlib, which is not a direct dependency of bopac (it comes
with the dev extra / marimo). The figures illustrate the strategies on benchmarks with known
structure; they are small studies (3 seeds, 100 BO trials) and prove nothing about a real
circuit -- see docs/strategies.md for what the real campaigns showed.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

#: `bo:` blocks of the arms the figures compare (cf. `ARMS` in synthetic_study.py)
ARMS: dict[str, dict] = {
    "plain": {"acqf": "logei"},
    "plain_old": {"acqf": "logei", "kernel": "old_prior"},
    "plain_m52": {"acqf": "logei", "kernel": "matern52"},
    "random": {"acqf": "logei", "strategy": "dropout",
               "dropout": {"fill": "best", "select": "random"}},
    "turbo": {"acqf": "logei", "strategy": "turbo"},
    "d2": {"acqf": "logei", "strategy": "dropout",
           "dropout": {"fill": "best", "select": "random", "d": 2}},
    "d8": {"acqf": "logei", "strategy": "dropout",
           "dropout": {"fill": "best", "select": "random", "d": 8}},
    "dall": {"acqf": "logei", "strategy": "dropout",
             "dropout": {"fill": "best", "select": "random", "d": "all"}},
}

#: study -> problem, arms, seeds, BO trials after the survey (`2d` = 2 x D survey points)
STUDIES: dict[str, dict] = {
    "strategies": {"problem": "miller_analytic", "arms": ["plain", "plain_old", "random", "turbo"],
                   "seeds": [0, 1, 2], "trials": 60},
    "dsweep": {"problem": "miller_analytic", "arms": ["d2", "random", "dall"],
               "seeds": [0, 1, 2], "trials": 60},
    "kernel": {"problem": "ackley4_d25", "arms": ["plain", "plain_m52", "plain_old"],
               "seeds": [0, 1], "trials": 60},
}
SURVEY = "2d"
STUDY_FILE = "study.json"


# ------------------------------------------------------------------------------------ run

def _finished(out: Path) -> set[tuple[str, str, int, int]]:
    done: set[tuple[str, str, int, int]] = set()
    for d in out.glob("*/" + STUDY_FILE):
        try:
            meta = json.loads(d.read_text())
            state = json.loads((d.parent / "status.json").read_text()).get("state")
        except (OSError, ValueError):
            continue
        if state == "finished":
            done.add((meta["problem"], meta["arm"], int(meta["seed"]), int(meta["trials"])))
    return done


def _run_job(job: tuple[str, str, int, int, str, int]) -> str:
    """One campaign in its own process (heavy imports happen here, after the thread caps)."""
    problem_name, arm, seed, trials, out, threads = job
    import io
    import logging
    import re

    from bopac.config import resolve_survey
    from bopac.optim.runner import run_campaign
    from bopac.optim.strategy import BoConfig
    from bopac.optim.viz import VizConfig
    from bopac.problems import PROBLEMS

    ax_logger = logging.getLogger("ax")      # one INFO line per trial otherwise
    ax_logger.setLevel(logging.WARNING)
    for handler in ax_logger.handlers:
        handler.setLevel(logging.WARNING)
    problem = PROBLEMS[problem_name]()
    survey_n = resolve_survey(SURVEY, len(problem.parameters))
    batch_id = f"doc-{problem_name}-{arm}"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_campaign(problem, trials=trials, out_dir=Path(out), survey_n=survey_n, seed=seed,
                     threads=threads, bo=BoConfig.from_dict(ARMS[arm]),
                     viz=VizConfig(enabled=False), progress=None, batch_id=batch_id)
    m = re.search(r"^run_dir: (.+)$", re.sub(r"\x1b\[[0-9;]*m", "", buf.getvalue()), re.MULTILINE)
    if m:
        (Path(m[1]) / STUDY_FILE).write_text(json.dumps({
            "problem": problem_name, "arm": arm, "seed": seed, "trials": trials,
            "survey": survey_n, "batch_id": batch_id}, indent=2))
    return f"{problem_name}/{arm}/seed{seed}"


def run(out: Path, workers: int, threads: int, quick: bool, only: list[str]) -> int:
    out.mkdir(parents=True, exist_ok=True)
    done = _finished(out)
    jobs = []
    for name, st in STUDIES.items():
        if only and name not in only:
            continue
        seeds = st["seeds"][:1] if quick else st["seeds"]
        trials = 30 if quick else st["trials"]
        jobs.extend(
            (st["problem"], arm, seed, trials, str(out), threads)
            for arm in st["arms"] for seed in seeds
            if (st["problem"], arm, seed, trials) not in done)
    jobs = list(dict.fromkeys(jobs))     # the studies share arms (random)
    print(f"{len(jobs)} campaign(s) to run, {workers} worker(s) x {threads} thread(s)")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(threads)
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             max_tasks_per_child=1) as pool:
        for tag in pool.map(_run_job, jobs):
            print(f"  done {tag}  ({(time.monotonic() - t0) / 60:.1f} min)", flush=True)
    return 0


# ----------------------------------------------------------------------------------- plot

#: categorical slots 3, 1, 2 and 7 of the docs palette (validated for the light / dark surface);
#: the dash style repeats the identity, so no two lines depend on colour alone
SERIES = {"light": ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"],
          "dark": ["#3987e5", "#d95926", "#199e70", "#9085e9"]}
DASHES = ["-", "--", "-.", ":"]
LABELS = {"plain": "plain BO", "plain_old": "plain BO, old_prior kernel",
          "plain_m52": "matern52 kernel", "random": "random dropout (d = 4)", "turbo": "TuRBO",
          "d2": "d = 2", "d8": "d = 8", "dall": "d = all"}
NS = 1e9      # settleTime is plotted in nanoseconds


def _load(runs_dir: Path):
    """`{(problem, arm): [Run, ...]}` for every finished study run."""
    from bopac import analysis

    groups: dict[tuple[str, str], list] = {}
    for sj in sorted(runs_dir.glob("*/" + STUDY_FILE)):
        meta = json.loads(sj.read_text())
        r = analysis.load_run(sj.parent)
        if r.state == "finished":
            groups.setdefault((meta["problem"], meta["arm"]), []).append(r)
    return groups


def _matrix(runs, kind: str):
    """(runs x trials) of the best feasible objective so far (`best`) or the number of
    feasible trials so far (`feasible`), forward-filled like `analysis.convergence_by_batch`."""
    import numpy as np
    import pandas as pd

    n = max(int(r.trials["trial_index"].max()) + 1 for r in runs)
    mat = np.full((len(runs), n), np.nan)
    for k, r in enumerate(runs):
        idx = r.trials["trial_index"].to_numpy(int)
        if kind == "best":
            mat[k, idx] = r.running_best().to_numpy(float)
        else:
            mat[k, idx] = r.feasible_mask().astype(int).cumsum().to_numpy(float)
        mat[k] = pd.Series(mat[k]).ffill().to_numpy()
    return mat


def _band(ax, mat, color, dash, label, lw=1.8, scale=1.0):
    import numpy as np

    mat = mat * scale
    x = np.arange(mat.shape[1])
    with warnings.catch_warnings():       # all-NaN columns before the first feasible point
        warnings.simplefilter("ignore", RuntimeWarning)
        med, lo, hi = np.nanmedian(mat, axis=0), np.nanmin(mat, axis=0), np.nanmax(mat, axis=0)
    if mat.shape[0] > 1:
        ax.fill_between(x, lo, hi, color=color, alpha=0.14, lw=0, step="post")
    ax.step(x, med, where="post", color=color, ls=dash, lw=lw, label=label)
    return med


def _style(theme: str):
    import make_doc_figures as mdf
    import matplotlib.pyplot as plt

    suffix = mdf.set_theme(theme)
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 120, "font.size": 8.5})
    return suffix, mdf


def _save(fig, out: Path, stem: str, suffix: str):
    import matplotlib.pyplot as plt

    fig.savefig(out / f"{stem}{suffix}.png")
    plt.close(fig)


def _survey_n(runs) -> int:
    return int(runs[0].manifest.get("survey_n", 0))


def fig_strategies(groups, out: Path) -> None:
    import matplotlib.pyplot as plt

    prob, arms = STUDIES["strategies"]["problem"], STUDIES["strategies"]["arms"]
    have = [a for a in arms if (prob, a) in groups]
    if len(have) < 2:
        return
    for theme in ("light", "dark"):
        suffix, mdf = _style(theme)
        cols = SERIES[theme]
        fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.5))
        for i, arm in enumerate(have):
            rs = groups[(prob, arm)]
            _band(ax[0], _matrix(rs, "best"), cols[i], DASHES[i], f"{LABELS[arm]} (n = {len(rs)})",
                  scale=NS)
            _band(ax[1], _matrix(rs, "feasible"), cols[i], DASHES[i], LABELS[arm])
        n0 = _survey_n(groups[(prob, have[0])])
        for a in ax:
            a.axvspan(-0.5, n0 - 0.5, color=mdf.BAND, alpha=0.2, lw=0)
            a.set_xlabel("trial (survey shaded)")
        ax[0].set(yscale="log", ylabel="best feasible settleTime (ns)",
                  title="best feasible objective so far")
        ax[1].set(ylabel="feasible trials so far", title="feasible designs found")
        fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7.5)
        fig.suptitle(f"{prob}: median and min-max band over seeds", y=0.995, fontsize=9)
        fig.tight_layout(rect=(0, 0.13, 1, 0.97))
        _save(fig, out, "strategy_convergence", suffix)


def fig_kernel(groups, out: Path) -> None:
    import matplotlib.pyplot as plt

    prob, arms = STUDIES["kernel"]["problem"], STUDIES["kernel"]["arms"]
    have = [a for a in arms if (prob, a) in groups]
    if len(have) < 2:
        return
    names = {"plain": "default prior (RBF)", "plain_m52": "matern52, default prior",
             "plain_old": "old_prior"}
    for theme in ("light", "dark"):
        suffix, mdf = _style(theme)
        cols = SERIES[theme]
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        for i, arm in enumerate(have):
            rs = groups[(prob, arm)]
            _band(ax, _matrix(rs, "best"), cols[i], DASHES[i], f"{names[arm]} (n = {len(rs)})")
        ax.axvspan(-0.5, _survey_n(groups[(prob, have[0])]) - 0.5, color=mdf.BAND, alpha=0.2, lw=0)
        ax.set(yscale="log", xlabel="trial (survey shaded)",
               ylabel="best feasible f (lower is better)",
               title=f"bo.kernel on {prob} (optimum 0)")
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7.5)
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        _save(fig, out, "strategy_kernel", suffix)


def fig_dsweep(groups, out: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    prob, arms = STUDIES["dsweep"]["problem"], STUDIES["dsweep"]["arms"]
    have = [a for a in arms if (prob, a) in groups]
    if len(have) < 2:
        return
    dval = {"d2": 2, "random": 4, "d8": 8, "dall": 12}
    for theme in ("light", "dark"):
        suffix, mdf = _style(theme)
        cols = SERIES[theme]
        fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.5))
        meds = []
        for arm in have:
            fin = _matrix(groups[(prob, arm)], "best")[:, -1] * NS
            ax[0].plot([dval[arm]] * len(fin), fin, "o", color=cols[0], ms=4, alpha=0.7)
            meds.append(np.nanmedian(fin))
        ax[0].plot([dval[a] for a in have], meds, "-", color=cols[0], lw=1.6,
                   label="median of the seeds")
        ax[0].set(xscale="log", xticks=[dval[a] for a in have],
                  xticklabels=[("all" if a == "dall" else str(dval[a])) for a in have],
                  xlabel="dimensions modelled per step (d), of 12",
                  ylabel="best feasible settleTime (ns)",
                  title="end of the run (one dot per seed)")
        ax[0].minorticks_off()
        ax[0].legend(loc="upper right", fontsize=7.5)
        for i, arm in enumerate(have):
            rs = groups[(prob, arm)]
            _band(ax[1], _matrix(rs, "best"), cols[i], DASHES[i], f"{LABELS[arm]} (n = {len(rs)})",
                  scale=NS)
        ax[1].axvspan(-0.5, _survey_n(groups[(prob, have[0])]) - 0.5, color=mdf.BAND, alpha=0.2,
                      lw=0)
        ax[1].set(yscale="log", xlabel="trial (survey shaded)", title="best feasible so far")
        fig.legend(*ax[1].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7.5)
        fig.suptitle(f"bo.dropout.d on {prob} (fill: best, select: random)", y=0.995, fontsize=9)
        fig.tight_layout(rect=(0, 0.1, 1, 0.97))
        _save(fig, out, "strategy_dsweep", suffix)


def plot(runs_dir: Path, out: Path) -> int:
    import matplotlib

    matplotlib.use("Agg")
    out.mkdir(parents=True, exist_ok=True)
    groups = _load(runs_dir)
    print({k: len(v) for k, v in groups.items()})
    fig_strategies(groups, out)
    fig_kernel(groups, out)
    fig_dsweep(groups, out)
    for p in sorted(out.glob("strategy_*.png")):
        print(f"{p}  {p.stat().st_size / 1024:.0f} KB")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="simulate the campaigns (resumable)")
    r.add_argument("--out", type=Path, required=True, help="directory for the run directories")
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--threads", type=int, default=2, help="BoTorch threads per campaign")
    r.add_argument("--quick", action="store_true", help="1 seed, 30 trials (pipeline test)")
    r.add_argument("--study", action="append", default=[], choices=list(STUDIES))
    p = sub.add_parser("plot", help="draw the figures from the run directories")
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("docs/images"))
    a = ap.parse_args()
    if a.cmd == "run":
        return run(a.out, a.workers, a.threads, a.quick, a.study)
    return plot(a.runs, a.out)


if __name__ == "__main__":
    raise SystemExit(main())

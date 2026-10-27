#!/usr/bin/env python
"""Analyze a `synthetic_study.py` batch: why does MI dimension selection fail
in dropout BO, and why does random selection win -- now with known ground
truth (`bopac.problems.synthetic`'s `active_dims` / `relevant_dims` /
`optimum`) instead of a real circuit's guesswork.

Reads every finished run under `--results` (one or more directories, each
scanned the way `synthetic_study.py` itself does: a `study.json` +
`status.json` sidecar identifies (problem, arm, seed) -- not directory
names or timestamps), and reports, per (problem, arm), the median and IQR
over seeds of:

- **simple regret**: best feasible objective so far minus the problem's
  known `optimum`, at a few checkpoints and at the end. NaN (not imputed)
  wherever that seed has no feasible trial yet by that checkpoint; the
  reported feasible fraction says how many seeds that affects.
- **active-dim recall**: per dropout step, `|selected dims & active_dims| /
  d`, trend over the run (first half of the dropout steps vs the second).
  Chance level is `k/D` (k = `len(active_dims)`); the best any arm can do is
  `min(1, k/d)` -- `d < k` (e.g. `hartmann6_d12`: d=4 < k=6) caps recall
  below 1 even for a perfect ranking, while `d > k` (e.g. `hartmann6_d30`:
  d=10 > k=6) lets a perfect ranking reach 1. Both are reported alongside.
  Undefined (meaningless) on the dense problems, where every dim is
  active -- see the next metric.
- **importance-weighted selection score** (`importance_weighted_score`):
  defined for EVERY problem, sparse or dense, using the ground-truth
  `importance: dict[str, float]` every problem now exposes (normalized to
  sum 1). Per dropout step: `sum(importance[p] for p in selected) /
  sum(top-d importances)` -- 1.0 if the step picked the `d` most important
  dims, 0.0 if it picked the `d` least important. Chance level (a uniformly
  random size-d subset) is `(d/D) / sum(top-d importances)`, reported
  alongside (using the run's own median `d`). On the flat-importance sparse
  problems this closely tracks active-dim recall; it's the only one of the
  two that still means anything on `dense_geo_d30`/`dense_flat_d30`.
- **importance-aware MI ranking quality** (`mi_importance_correlation`):
  Spearman rank correlation between the recomputed/logged MI scores and the
  true `importance` vector, over time -- the importance-aware counterpart
  to "MI ranking precision@k" below, which needs a crisp active/inactive
  split that dense problems don't have.
- **subset diversity**: distinct selected subsets over the run
  (`dropout_summary`'s own count).
- **MI ranking precision@k** (k = `len(active_dims)`) against ground truth,
  over time: from the node's own logged MI (`dropout_frame`, MI arms only,
  split into the first/second half of its objective-ranked steps) and
  recomputed from each run's own data at every `posthoc_mi` checkpoint (any
  arm, including `plain`/`random`, which log no MI themselves but still
  *have* data to recompute it from).
- **feedback-loop test**: pairs same-seed `mi` and `random` runs of the same
  problem. The survey is identical across arms of the same seed (Sobol draw
  seeded the same way before either arm's dropout node ever runs), so the
  *first* `posthoc_mi` checkpoint (at `trial_index < survey_n`) is computed
  from literally the same rows in both runs -- asserted equal here, which
  doubles as the pairing check. `F0` = that shared checkpoint's top-k
  parameters: the anchor is **not** chosen on either arm's own later data,
  which is what makes the comparison that follows non-tautological (ranking
  a top-k chosen on dataset A against dataset A is 1..k by construction).
  Reports: `F0`'s mean rank at the *final* checkpoint on the `mi` run's own
  data vs. on the same-seed `random` run's data (self-reinforcement would
  show up as the `mi` run's own data ranking `F0` noticeably better); and,
  as the direct mechanism check, the BO-phase std of `F0`'s unit-normalized
  values vs. the complement's, in each arm -- the hypothesis is that the
  `mi` run's *un*selected (complement) dims collapse toward fill noise
  (sigma ~0.01) while `random`'s don't, because `random` keeps moving every
  dim with some probability every step.
- **pinned-dim selection share** (`hartmann6_d30_pinned` only): how often
  each arm selects the pinned dim, overall and restricted to
  incumbent-improving dropout steps, next to chance level `d/D`.
- **d sweep** (`d_sweep_table`): does the mi-vs-random gap depend on `d/D`?
  Groups `plain` (the `d = D` endpoint) and the `random`/`mi` arms (D=30's
  default resolved `d = 10`) and `random_dN`/`mi_dN` (`scripts/
  synthetic_study.py`'s explicit-`d` variants, `N` in `{5, 15, 20}`) by
  (problem, selector, `d`) -- the actual resolved `d` read back from each
  run's own dropout steps, not parsed from the arm name -- and reports
  `regret@100pct` and the importance-weighted selection score next to its
  own (`d`-dependent) chance level. A separate table per problem in
  `summary.md`, plus a `d_sweep.csv` and a `<problem>_d_sweep.png` figure
  (regret and importance-score vs `d`, one line per selector, median + IQR
  band; the chance level is drawn too, since it moves with `d`). Every
  other arm (`mi_local`, `mi_weighted`, `mi_feasible`, `paper`) sits outside
  this sweep -- it varies something other than `d`.

Writes `summary.md` and `summary.csv` under `--out`, plus a regret-curve and
a selection-share figure per problem (matplotlib, `--out/figures/`). Warns
(does not refuse) if runs discovered for the same (problem, arm) disagree on
`trials`/`survey` -- aggregating different budgets into one median would be
misleading, but a partial/mixed `--results` dir is still worth a look.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bopac.analysis import (
    dropout_frame,
    dropout_summary,
    load_run,
    posthoc_mi,
    unit_params,
)
from bopac.problems import PROBLEMS

CHECKPOINT_FRACS = (0.25, 0.5, 0.75, 1.0)

#: arms the `d` sweep (`scripts/synthetic_study.py`'s `random_dN`/`mi_dN`
#: variants, plus the plain `random`/`mi` -- D=30's default resolved d=10 --
#: and `plain` itself as the sweep's `d = D` endpoint) knows how to group by
#: selector. Every other arm (`mi_local`, `mi_weighted`, `mi_feasible`,
#: `paper`) is left out of the sweep view -- it varies something other than
#: `d`, so it doesn't belong on a "regret vs d" axis.
_D_SWEEP_ARM_RE = re.compile(r"^(?P<selector>random|mi)(?:_d\d+)?$")


def _sweep_selector(arm: str) -> str | None:
    """`"random_d5"` -> `"random"`, `"mi"` -> `"mi"`, `"plain"` -> `"plain"`
    (the sweep's `d = D` endpoint), anything else (`mi_local`, `paper`,
    ...) -> `None` -- not part of the `d` sweep."""
    if arm == "plain":
        return "plain"
    m = _D_SWEEP_ARM_RE.match(arm)
    return m.group("selector") if m else None


# -- discovery -----------------------------------------------------------------


def discover_runs(roots: list[Path]) -> dict[tuple[str, str, int], Path]:
    """(problem, arm, seed) -> run_dir, for every finished run under `roots`
    (same `study.json` + `status.json` convention `synthetic_study.py`
    writes and reads). A later root overrides an earlier one on a collision
    (lets `--results a b` mean "prefer b's copy"). Also prints a warning
    (not a refusal) if two runs for the same (problem, arm) disagree on
    `trials`/`survey` -- see `_budget_warning`."""
    index: dict[tuple[str, str, int], Path] = {}
    budgets: dict[tuple[str, str], set[tuple[int, int]]] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            study, status = d / "study.json", d / "status.json"
            if not (study.is_file() and status.is_file()):
                continue
            try:
                meta = json.loads(study.read_text())
                state = json.loads(status.read_text()).get("state")
            except (OSError, ValueError):
                continue
            if state != "finished":
                continue
            key = (meta["problem"], meta["arm"], int(meta["seed"]))
            index[key] = d
            budgets.setdefault((meta["problem"], meta["arm"]), set()).add(
                (int(meta["trials"]), int(meta["survey"]))
            )
    _warn_mixed_budgets(budgets)
    return index


def _warn_mixed_budgets(budgets: dict[tuple[str, str], set[tuple[int, int]]]) -> None:
    for (problem, arm), combos in sorted(budgets.items()):
        if len(combos) > 1:
            print(f"WARNING: {problem}/{arm} mixes (trials, survey) budgets {sorted(combos)} "
                  "-- medians below pool seeds across different budgets, treat with caution.")


def _problem_instance(name: str) -> Any:
    """A `bopac.problems.synthetic` instance, typed `Any`: this script only
    ever touches the ground-truth attributes those problems add on top of
    the plain `Problem` base (`active_dims`, `relevant_dims`, `optimum`,
    `pinned_dim`), which pyright has no way to know about from `PROBLEMS`'s
    `dict[str, type[Problem]]` typing."""
    cls = PROBLEMS.get(name)
    if cls is None:
        raise KeyError(f"unregistered problem {name!r} -- is it still in bopac.problems.synthetic?")
    return cls()


# -- per-run metrics ------------------------------------------------------------


def regret_at_checkpoints(run, optimum: float, fracs=CHECKPOINT_FRACS) -> dict[str, float]:
    """`{"regret@NNpct": regret}`, NN = % of the *BO-phase* budget elapsed
    (`trial_index` relative to `survey_n`, not absolute) -- the survey size
    varies by problem (`"4d"` -> 120/48/100/120 for D=30/12/25/30), so an
    absolute-trial-index checkpoint would land at a different fraction of
    the run, and often inside the survey itself, for each problem; labeling
    by that index would also make every problem's checkpoint columns named
    differently, so `summarize`'s per-problem table ends up almost all NaN
    except for whichever problem happens to have the longest run. NaN where
    nothing is feasible yet by that checkpoint (never imputed)."""
    ti = run.trials["trial_index"].astype(int)
    if ti.empty:
        return {}
    end = int(ti.max())
    survey_n = int(run.survey_n)
    bo_budget = max(0, end - survey_n)
    best = run.running_best()
    out: dict[str, float] = {}
    for f in fracs:
        cp = survey_n + round(f * bo_budget)
        label = f"regret@{round(f * 100)}pct"
        rows = run.trials.index[ti <= cp]
        if len(rows) == 0:
            out[label] = float("nan")
            continue
        val = best.loc[rows].iloc[-1]
        out[label] = float("nan") if pd.isna(val) else float(val - optimum)
    return out


def active_recall(run, active_dims: set[str], d_total: int) -> dict[str, float]:
    """Mean `|selected & active| / d` over all dropout steps, and over the
    first/second half of them (by position in the run) -- empty dict for a
    run with no dropout steps (e.g. `plain`). `chance` = k/D (k =
    `len(active_dims)`, D = `d_total`); `ceiling` = min(1, k/d) -- what even
    a perfect ranking tops out at when the dropout budget `d` is below k."""
    df = dropout_frame(run)
    if df.empty:
        return {}
    k = len(active_dims)
    recall = df["dims"].map(
        lambda dims: len(set(dims) & active_dims) / len(dims) if dims else np.nan
    )
    half = len(df) // 2
    d_med = float(df["d"].median())
    return {
        "recall_mean": float(recall.mean()),
        "recall_first_half": float(recall.iloc[:half].mean()) if half else float("nan"),
        "recall_second_half": float(recall.iloc[half:].mean()) if half else float("nan"),
        "d_median": d_med,
        "recall_chance": k / d_total,
        "recall_ceiling": min(1.0, k / d_med) if d_med else float("nan"),
    }


def importance_weighted_score(run, importance: dict[str, float], d_total: int) -> dict[str, float]:
    """Importance-weighted counterpart to `active_recall`, meaningful for
    EVERY problem including the dense ones (where "recall of active dims"
    is undefined -- every dim is active there). Per dropout step: `sum(
    importance[p] for p in selected) / sum(top-d importances)` -- 1.0 if
    the selector picked the `d` most important dims that step, 0.0 if it
    picked the `d` *least* important; the existing sparse problems' flat
    `1/k` importance makes this reduce to exactly `active_recall` there
    (every active dim contributes the same `1/k`, so "sum of selected
    importances / sum of top-d importances" is the same ratio as "|selected
    & active| / min(d, k)" -- not literally `active_recall`'s own `/d`
    denominator when `d > k`, so the two are not numerically identical in
    that regime, but both are 1.0 for a perfect ranking and both fall
    toward chance for an uninformed one).

    `chance`: since `sum(importance.values()) == 1`, a uniformly random
    size-d subset has expected importance sum `d/d_total`; chance's
    normalized score is therefore `(d/d_total) / top_d_sum` (using the
    run's own median `d`) -- NOT simply `d/d_total` the way
    `active_recall`'s chance is, because the normalization here is by the
    best achievable sum for that `d`, not by 1."""
    df = dropout_frame(run)
    if df.empty:
        return {}
    sorted_imp = sorted(importance.values(), reverse=True)

    def top_d_sum(d: int) -> float:
        return float(sum(sorted_imp[:d])) if d else 0.0

    def score(dims: tuple[str, ...]) -> float:
        d = len(dims)
        best = top_d_sum(d)
        if not d or best <= 0:
            return float("nan")
        return float(sum(importance.get(p, 0.0) for p in dims)) / best

    s = df["dims"].map(score)
    half = len(df) // 2
    d_med = round(df["d"].median()) if len(df) else 0
    best_med = top_d_sum(d_med)
    return {
        "imp_score_mean": float(s.mean()),
        "imp_score_first_half": float(s.iloc[:half].mean()) if half else float("nan"),
        "imp_score_second_half": float(s.iloc[half:].mean()) if half else float("nan"),
        "imp_score_chance": (
            (d_med / d_total) / best_med if best_med > 0 else float("nan")
        ),
    }


def mi_importance_correlation(run, importance: dict[str, float]) -> dict[str, float]:
    """Spearman rank correlation between MI scores and the true per-dim
    `importance`, over time -- the importance-aware counterpart to
    `mi_precision_at_k`'s precision@k, which needs a crisp "active vs not"
    split that dense problems don't have. 1.0 = the MI ranking's order
    exactly matches the true importance order (ties aside); 0.0 = no rank
    relationship; defined from the node's own logged MI (objective-ranked
    steps of an MI arm) and recomputed from the run's own data at every
    `posthoc_mi` checkpoint (any arm) -- same two sources as
    `mi_precision_at_k`, split the same way into first/second half."""
    out: dict[str, float] = {}
    df = dropout_frame(run)
    if not df.empty and run.obj_metric:
        obj_steps = df[(df["spec"] == run.obj_metric) & df["mi"].map(bool)]
        if not obj_steps.empty:
            corrs = []
            for mi in obj_steps["mi"]:
                params = list(mi)
                if len(params) >= 2:
                    s_mi = pd.Series({p: mi[p] for p in params})
                    s_imp = pd.Series({p: importance.get(p, 0.0) for p in params})
                    corrs.append(s_mi.corr(s_imp, method="spearman"))
            corrs = [c for c in corrs if pd.notna(c)]
            if corrs:
                half = len(corrs) // 2
                out["mi_imp_corr_logged_mean"] = float(np.mean(corrs))
                out["mi_imp_corr_logged_early"] = (
                    float(np.mean(corrs[:half])) if half else float("nan")
                )
                out["mi_imp_corr_logged_late"] = (
                    float(np.mean(corrs[half:])) if half else float("nan")
                )
    if run.obj_metric:
        pm = posthoc_mi(run, run.obj_metric)
        if not pm.empty:
            corrs = []
            for _cp, g in pm.groupby("checkpoint"):
                s_mi = g.set_index("param")["mi"]
                s_imp = pd.Series({p: importance.get(p, 0.0) for p in s_mi.index})
                c = s_mi.corr(s_imp, method="spearman")
                if pd.notna(c):
                    corrs.append(float(c))
            if corrs:
                half = len(corrs) // 2
                out["mi_imp_corr_recomputed_mean"] = float(np.mean(corrs))
                out["mi_imp_corr_recomputed_early"] = (
                    float(np.mean(corrs[:half])) if half else float("nan")
                )
                out["mi_imp_corr_recomputed_late"] = (
                    float(np.mean(corrs[half:])) if half else float("nan")
                )
                out["mi_imp_corr_recomputed_final"] = corrs[-1]
    return out


def mi_precision_at_k(run, active_dims: set[str], k: int) -> dict[str, float]:
    """Precision@k of MI ranking against ground truth, over time: from the
    node's own logged MI (objective-ranked steps of an MI arm only, split
    into the first/second half of those steps) and recomputed from this
    run's own data at every `posthoc_mi` checkpoint (any arm)."""
    out: dict[str, float] = {}
    df = dropout_frame(run)
    if not df.empty and run.obj_metric:
        obj_steps = df[(df["spec"] == run.obj_metric) & df["mi"].map(bool)]
        if not obj_steps.empty:
            precisions = []
            for mi in obj_steps["mi"]:
                topk = {p for p, _ in sorted(mi.items(), key=lambda kv: -kv[1])[:k]}
                precisions.append(len(topk & active_dims) / k)
            half = len(precisions) // 2
            out["precision_logged_mean"] = float(np.mean(precisions))
            out["precision_logged_early"] = (
                float(np.mean(precisions[:half])) if half else float("nan")
            )
            out["precision_logged_late"] = (
                float(np.mean(precisions[half:])) if half else float("nan")
            )
    if run.obj_metric:
        pm = posthoc_mi(run, run.obj_metric)
        if not pm.empty:
            precs = []
            for _cp, g in pm.groupby("checkpoint"):
                topk = set(g.sort_values("mi", ascending=False)["param"].head(k))
                precs.append(len(topk & active_dims) / k)
            half = len(precs) // 2
            out["precision_recomputed_mean"] = float(np.mean(precs))
            out["precision_recomputed_early"] = (
                float(np.mean(precs[:half])) if half else float("nan")
            )
            out["precision_recomputed_late"] = (
                float(np.mean(precs[half:])) if half else float("nan")
            )
            out["precision_recomputed_final"] = float(precs[-1]) if precs else float("nan")
    return out


def pinned_share(run, pinned_dim: str, d_total: int) -> dict[str, float]:
    df = dropout_frame(run)
    if df.empty:
        return {}
    d_med = float(df["d"].median())
    overall = float(df["dims"].map(lambda d: pinned_dim in d).mean())
    imp = df[df["improved"]]
    improving = (
        float(imp["dims"].map(lambda d: pinned_dim in d).mean()) if len(imp) else float("nan")
    )
    return {
        "pinned_share_overall": overall, "pinned_share_improving": improving,
        "pinned_share_chance": d_med / d_total if d_total else float("nan"),
    }


# -- feedback-loop test ---------------------------------------------------------


def _rank_at(pm: pd.DataFrame, checkpoint: int) -> pd.Series:
    """`param -> rank` (1 = highest MI) at one `posthoc_mi` checkpoint."""
    order = pm[pm["checkpoint"] == checkpoint].sort_values("mi", ascending=False)
    order = order.reset_index(drop=True)
    return pd.Series(order.index.to_numpy() + 1, index=order["param"])


def _mean_std(u: pd.DataFrame, mask: pd.Series, cols: list[str]) -> float:
    if not cols or not mask.any():
        return float("nan")
    return float(u.loc[mask.to_numpy(), cols].std().mean())


def feedback_loop_test(mi_run, random_run, k: int) -> dict | None:
    """Same-seed `mi` vs `random` run of the same problem -- see the module
    docstring for the full operationalization. `None` if either run logged
    too little data to recompute MI from, or the two runs' first checkpoint
    isn't actually the shared, pre-dropout survey (can happen if
    `survey_n < 10`: `posthoc_mi`'s own `start = max(survey_n, 10)` floor
    would then pull in some BO-phase trials, which differ between arms, so
    the anchor would no longer be shared data)."""
    if not mi_run.obj_metric or not random_run.obj_metric:
        return None
    pm_mi = posthoc_mi(mi_run, mi_run.obj_metric)
    pm_rand = posthoc_mi(random_run, random_run.obj_metric)
    if pm_mi.empty or pm_rand.empty:
        return None
    cp0_mi, cp0_rand = int(pm_mi["checkpoint"].min()), int(pm_rand["checkpoint"].min())
    if cp0_mi != mi_run.survey_n or cp0_rand != random_run.survey_n or cp0_mi != cp0_rand:
        return None

    base_mi = pm_mi[pm_mi["checkpoint"] == cp0_mi].set_index("param")["mi"]
    base_rand = pm_rand[pm_rand["checkpoint"] == cp0_rand].set_index("param")["mi"]
    # pairing check: survey-only MI must be (numerically) identical across
    # arms of the same seed -- same Sobol draw, same rows, same estimator.
    paired_survey = bool(np.allclose(
        base_mi.reindex(base_rand.index).to_numpy(), base_rand.to_numpy(), atol=1e-9,
    ))
    f0 = list(base_mi.sort_values(ascending=False).index[:k])  # anchor: NOT from either
    # arm's own later data, so ranking F0 on that later data isn't tautological.

    cp_end_mi, cp_end_rand = int(pm_mi["checkpoint"].max()), int(pm_rand["checkpoint"].max())
    rank_mi_final = _rank_at(pm_mi, cp_end_mi)
    rank_rand_final = _rank_at(pm_rand, cp_end_rand)

    u_mi, u_rand = unit_params(mi_run), unit_params(random_run)
    bo_mi = mi_run.trials["trial_index"].astype(int) >= mi_run.survey_n
    bo_rand = random_run.trials["trial_index"].astype(int) >= random_run.survey_n
    complement_mi = [p for p in u_mi.columns if p not in f0]
    complement_rand = [p for p in u_rand.columns if p not in f0]

    return {
        "F0": f0,
        "paired_survey_mi_identical": paired_survey,
        "F0_rank_final_mi_data": float(rank_mi_final.reindex(f0).mean()),
        "F0_rank_final_random_data": float(rank_rand_final.reindex(f0).mean()),
        "F0_bo_std_mi_run": _mean_std(u_mi, bo_mi, f0),
        "F0_bo_std_random_run": _mean_std(u_rand, bo_rand, f0),
        "complement_bo_std_mi_run": _mean_std(u_mi, bo_mi, complement_mi),
        "complement_bo_std_random_run": _mean_std(u_rand, bo_rand, complement_rand),
    }


# -- aggregation -----------------------------------------------------------------


def _iqr(s: pd.Series) -> tuple[float, float]:
    s = s.dropna()
    if s.empty:
        return float("nan"), float("nan")
    return float(s.quantile(0.25)), float(s.quantile(0.75))


def summarize(index: dict[tuple[str, str, int], Path]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (per-run long frame, per-(problem,arm) aggregate frame,
    feedback-loop results keyed by (problem, seed))."""
    problems = {name: _problem_instance(name) for name in {k[0] for k in index}}
    rows = []
    runs_by_key: dict[tuple[str, str, int], object] = {}
    for (problem_name, arm, seed), run_dir in sorted(index.items()):
        run = load_run(run_dir)
        runs_by_key[(problem_name, arm, seed)] = run
        problem = problems[problem_name]
        active = set(problem.active_dims)
        k = len(problem.active_dims)
        d_total = len(problem.parameters)
        row: dict = {"problem": problem_name, "arm": arm, "seed": seed}
        row.update(regret_at_checkpoints(run, problem.optimum))
        row.update(active_recall(run, active, d_total))
        s = dropout_summary(run)
        row["distinct_subsets"] = s.get("distinct_subsets", float("nan"))
        row.update(mi_precision_at_k(run, active, k))
        row.update(importance_weighted_score(run, problem.importance, d_total))
        row.update(mi_importance_correlation(run, problem.importance))
        # `d` sweep bookkeeping: `plain` never runs the dropout node (no
        # `d_median` from `active_recall`), so it's the sweep's own d = D
        # endpoint; every other arm's actual resolved `d` is read back from
        # its own dropout steps (not parsed from the arm name) -- the
        # ground truth for "what d did this run actually use".
        row["d"] = row.get("d_median", float(d_total))
        row["selector"] = _sweep_selector(arm)
        if problem_name == "hartmann6_d30_pinned":
            row.update(pinned_share(run, problem.pinned_dim, d_total))
        rows.append(row)
    long_df = pd.DataFrame(rows)

    feedback: dict[tuple[str, int], dict] = {}
    for problem_name in {k[0] for k in index}:
        k = len(problems[problem_name].active_dims)
        seeds = {s for (p, a, s) in index if p == problem_name and a == "mi"} & {
            s for (p, a, s) in index if p == problem_name and a == "random"
        }
        for seed in seeds:
            mi_run = runs_by_key[(problem_name, "mi", seed)]
            rand_run = runs_by_key[(problem_name, "random", seed)]
            res = feedback_loop_test(mi_run, rand_run, k)
            if res is not None:
                feedback[(problem_name, seed)] = res

    if long_df.empty:
        return long_df, long_df, feedback
    # "selector" is a string (the d-sweep's own grouping key, used by
    # `d_sweep_table` straight off `long_df`, not through this median/IQR
    # aggregation) -- excluded here, or `g[c].median()` below would raise.
    value_cols = [c for c in long_df.columns if c not in ("problem", "arm", "seed", "selector")]
    agg_rows = []
    for (problem_name, arm), g in long_df.groupby(["problem", "arm"]):
        row = {"problem": problem_name, "arm": arm, "n_seeds": len(g)}
        for c in value_cols:
            med = g[c].median()
            lo, hi = _iqr(g[c])
            row[f"{c}_median"] = med
            row[f"{c}_iqr_lo"] = lo
            row[f"{c}_iqr_hi"] = hi
        agg_rows.append(row)
    agg_df = pd.DataFrame(agg_rows)
    return long_df, agg_df, feedback


def d_sweep_table(long_df: pd.DataFrame) -> pd.DataFrame:
    """Per (problem, selector, d): median + IQR of `regret@100pct` and the
    importance-weighted selection score (`imp_score_mean`, chance level
    `imp_score_chance`) -- "does the mi-vs-random gap depend on d/D"
    across `plain` (d = D) and the `random`/`mi` (d = 10 for D=30) and
    `random_dN`/`mi_dN` arms (see `_sweep_selector`; every other arm is
    excluded). `imp_score_chance`'s own median is reported alongside its
    score, not folded into one column, because chance itself changes with
    `d` -- a given raw `imp_score_mean` means something different at d=5
    than at d=20, and the table should make that visible rather than hide
    it behind a single number."""
    if long_df.empty or "selector" not in long_df.columns:
        return pd.DataFrame()
    df = long_df[long_df["selector"].notna()]
    if df.empty:
        return pd.DataFrame()
    cols = [c for c in ("regret@100pct", "imp_score_mean", "imp_score_chance") if c in df.columns]
    rows = []
    for (problem, selector, d), g in df.groupby(["problem", "selector", "d"]):
        row: dict[str, Any] = {
            "problem": problem, "selector": selector, "d": d, "n_seeds": len(g),
        }
        for c in cols:
            lo, hi = _iqr(g[c])
            row[f"{c}_median"] = g[c].median()
            row[f"{c}_iqr_lo"] = lo
            row[f"{c}_iqr_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["problem", "selector", "d"]).reset_index(drop=True)


# -- report ----------------------------------------------------------------------


def _markdown_table(df: pd.DataFrame) -> str:
    """A plain `| a | b |` markdown table -- no `tabulate` dependency."""
    if df.empty:
        return "(no rows)"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_markdown(
    agg: pd.DataFrame, feedback: dict, problems_seen: list[str], out: Path,
    d_sweep: pd.DataFrame | None = None,
) -> None:
    lines = ["# Synthetic dropout-BO MI-selection study\n"]
    for problem_name in problems_seen:
        problem = _problem_instance(problem_name)
        d_active = len(problem.active_dims)
        sub = agg[agg["problem"] == problem_name]
        if sub.empty:
            continue
        lines.append(f"## {problem_name}  (D={len(problem.parameters)}, "
                     f"|active_dims|={d_active}, optimum={problem.optimum:.4f})\n")
        cols = ["arm", "n_seeds", "regret@100pct_median",
                "recall_mean_median", "recall_chance_median", "recall_ceiling_median",
                "distinct_subsets_median", "precision_recomputed_final_median",
                "imp_score_mean_median", "imp_score_chance_median",
                "mi_imp_corr_recomputed_final_median"]
        if problem_name == "hartmann6_d30_pinned":
            cols += ["pinned_share_overall_median", "pinned_share_improving_median",
                     "pinned_share_chance_median"]
        cols = [c for c in cols if c in sub.columns]
        lines.append(_markdown_table(sub[cols].round(4)))
        lines.append("")
        if d_sweep is not None and not d_sweep.empty:
            dsub = d_sweep[d_sweep["problem"] == problem_name]
            if not dsub.empty:
                lines.append(
                    f"### {problem_name}: d sweep (does the mi-vs-random gap "
                    "depend on d/D?)\n"
                )
                lines.append(
                    "`imp_score_chance` is the importance-weighted score's own "
                    "chance level at that `d` -- it moves with `d`, so compare "
                    "`imp_score_mean_median` against the *same row's* chance, "
                    "not across rows.\n"
                )
                dcols = [c for c in dsub.columns if c != "problem"]
                lines.append(_markdown_table(dsub[dcols].round(4)))
                lines.append("")
    if feedback:
        lines.append("## Feedback-loop test (same-seed mi vs random)\n")
        lines.append("`F0` is anchored on the shared survey-only MI checkpoint (see the "
                     "module docstring); `paired_survey_mi_identical` confirms the pairing.\n")
        rows = [{"problem": p, "seed": s, **v} for (p, s), v in feedback.items()]
        fb = pd.DataFrame(rows).drop(columns=["F0"])
        lines.append(_markdown_table(fb.round(4)))
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines))


def _checkpoint_pct(col: str) -> int:
    return int(col.split("@")[1].removesuffix("pct"))


def _plot_d_sweep(sub: pd.DataFrame, problem_name: str, fig_dir: Path, plt) -> None:
    """`sub` = this problem's rows of `long_df`. One or two panels (whichever
    of `regret@100pct`/`imp_score_mean` are present): the metric vs `d`,
    one line (median + IQR band) per selector (`random`/`mi`/`plain`, from
    the `selector` column -- see `_sweep_selector`). `imp_score_mean`'s
    panel also draws its own chance level vs `d` as a dashed reference,
    since that chance level moves with `d` (the metric's normalization
    changes what a given raw score means at different `d`) -- without it,
    "the score went up from d=5 to d=15" could just be "chance went up".
    No-op if this problem has no d-sweep rows (`selector` all `None`, e.g.
    `hartmann6_d12`/`ackley4_d25`/`hartmann6_d30_pinned`, which the sweep
    doesn't cover) or no matching metric columns at all."""
    if "selector" not in sub.columns:
        return
    dsub = sub[sub["selector"].notna()]
    if dsub.empty:
        return
    panels = [c for c in ("regret@100pct", "imp_score_mean") if c in dsub.columns]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4), squeeze=False)
    for ax, col in zip(axes[0], panels, strict=True):
        for selector, g in sorted(dsub.groupby("selector"), key=lambda kv: kv[0]):
            ds = sorted(g["d"].dropna().unique())
            meds = [g.loc[g["d"] == d, col].median() for d in ds]
            los = [g.loc[g["d"] == d, col].quantile(0.25) for d in ds]
            his = [g.loc[g["d"] == d, col].quantile(0.75) for d in ds]
            ax.plot(ds, meds, marker="o", label=selector)
            ax.fill_between(ds, los, his, alpha=0.15)
        if col == "imp_score_mean" and "imp_score_chance" in dsub.columns:
            ds = sorted(dsub["d"].dropna().unique())
            chance = [dsub.loc[dsub["d"] == d, "imp_score_chance"].median() for d in ds]
            ax.plot(ds, chance, linestyle="--", color="grey", label="chance")
        ax.set_xlabel("d (dims optimized per dropout step)")
        ax.set_ylabel(col)
        ax.set_title(f"{problem_name}: {col} vs d")
        if col == "regret@100pct":
            ax.set_yscale("log")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{problem_name}_d_sweep.png", dpi=120)
    plt.close(fig)


def plot_figures(long_df: pd.DataFrame, problems_seen: list[str], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    regret_cols = sorted(
        (c for c in long_df.columns if c.startswith("regret@")), key=_checkpoint_pct,
    )
    if not regret_cols:
        return
    checkpoints = [_checkpoint_pct(c) for c in regret_cols]
    for problem_name in problems_seen:
        sub = long_df[long_df["problem"] == problem_name]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        for arm, g in sub.groupby("arm"):
            meds = [g[c].median() for c in regret_cols]
            lo = [g[c].quantile(0.25) for c in regret_cols]
            hi = [g[c].quantile(0.75) for c in regret_cols]
            ax.plot(checkpoints, meds, marker="o", label=arm)
            ax.fill_between(checkpoints, lo, hi, alpha=0.15)
        ax.set_xlabel("% of BO-phase trials elapsed")
        ax.set_ylabel("simple regret (best feasible f - optimum)")
        ax.set_title(f"{problem_name}: regret vs trials")
        ax.set_yscale("log")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{problem_name}_regret.png", dpi=120)
        plt.close(fig)

        _plot_d_sweep(sub, problem_name, fig_dir, plt)

        if "recall_mean" in sub.columns and sub["recall_mean"].notna().any():
            fig, ax = plt.subplots(figsize=(6, 4))
            arms = sorted(sub["arm"].dropna().unique())
            means = [sub[sub["arm"] == a]["recall_mean"].median() for a in arms]
            ax.bar(arms, means)
            ax.set_ylabel("mean active-dim recall of selection")
            ax.set_title(f"{problem_name}: selection recall by arm")
            ax.tick_params(axis="x", rotation=30)
            fig.tight_layout()
            fig.savefig(fig_dir / f"{problem_name}_recall.png", dpi=120)
            plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", nargs="+", type=Path, default=[Path("results_synthetic")])
    parser.add_argument("--out", type=Path, default=None,
                        help="default: first --results dir / 'analysis'")
    args = parser.parse_args()
    out = args.out or (args.results[0] / "analysis")
    out.mkdir(parents=True, exist_ok=True)

    index = discover_runs(args.results)
    print(f"found {len(index)} finished run(s) across "
          f"{len({k[0] for k in index})} problem(s), {len({k[1] for k in index})} arm(s)")
    if not index:
        print("nothing to analyze")
        return 1

    long_df, agg_df, feedback = summarize(index)
    long_df.to_csv(out / "runs.csv", index=False)
    agg_df.to_csv(out / "summary.csv", index=False)
    problems_seen = sorted({k[0] for k in index})
    d_sweep = d_sweep_table(long_df)
    if not d_sweep.empty:
        d_sweep.to_csv(out / "d_sweep.csv", index=False)
    write_markdown(agg_df, feedback, problems_seen, out, d_sweep)
    plot_figures(long_df, problems_seen, out)
    print(f"wrote {out / 'summary.md'}, {out / 'summary.csv'}, {out / 'runs.csv'}, "
          f"and figures under {out / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Regenerate the figures of docs/configs.md (docs/images/*.png) from finished runs.

    python scripts/make_doc_figures.py --dropout results/<a dropout run> \\
        --synthetic results/<a booth run> [--out docs/images]

`--dropout` supplies the convergence signals and the lengthscale heat map (any run with the
`conv_*` columns; a long one reads best), `--synthetic` the model-calibration columns (only a
`cheap_truth` problem such as `booth` has them). The dropout-step sketch needs no data.
Every figure is written twice (`name.png` for the light docs theme, `name-dark.png` for the
dark one; transparent backgrounds).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bopac.optim.viz import objective_metric, parse_constraints

THEMES = {
    "light": {"ink": "#44475a", "grid": "#d8dbe3", "grey": "#9aa1b2", "band": "#9aa1b2",
              "bad": "#ececf1", "fill_a": "#e3f3f6", "fill_b": "#fbeedb", "fill_c": "#eef1f6"},
    "dark": {"ink": "#d7dae3", "grid": "#3a3f4d", "grey": "#7d8497", "band": "#7d8497",
             "bad": "#2a2e3a", "fill_a": "#173a42", "fill_b": "#4a3516", "fill_c": "#262b38"},
}
TEAL, ORANGE, BLUE = "#1c9aad", "#e08a1e", "#4f86d6"
INK = GRID = GREY = BAND = BAD = FILL_A = FILL_B = FILL_C = ""


def set_theme(name: str) -> str:
    """Pick the palette (light / dark docs theme); returns the file-name suffix."""
    global INK, GRID, GREY, BAND, BAD, FILL_A, FILL_B, FILL_C
    t = THEMES[name]
    INK, GRID, GREY, BAND, BAD = t["ink"], t["grid"], t["grey"], t["band"], t["bad"]
    FILL_A, FILL_B, FILL_C = t["fill_a"], t["fill_b"], t["fill_c"]
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.edgecolor": GRID,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
    })
    return "" if name == "light" else "-dark"


_STATE = {"suffix": ""}


def _file(stem: str) -> str:
    return f"{stem}{_STATE['suffix']}.png"


def load(run: Path) -> tuple[list[dict], dict]:
    rows = [json.loads(ln) for ln in (run / "trials.jsonl").read_text().splitlines() if ln]
    return rows, json.loads((run / "status.json").read_text())


def best_so_far(rows: list[dict], status: dict) -> tuple[np.ndarray, str, bool]:
    """Running best *feasible* objective value per trial (NaN until one is feasible)."""
    metric, maximize = objective_metric(status["objective"])
    cons = [c for cs in parse_constraints(status.get("outcome_constraints")).values() for c in cs]
    best, out = None, []
    for r in rows:
        v = r.get(metric)
        ok = v is not None and all(
            r.get(c.metric) is not None and c.satisfied_by(r[c.metric]) for c in cons
        )
        if ok and (best is None or (v > best if maximize else v < best)):
            best = v
        out.append(np.nan if best is None else best)
    return np.array(out, dtype=float), metric, maximize


def survey_end(rows: list[dict]) -> int:
    return sum(1 for r in rows if r.get("generation_node") == "survey")


def column(rows: list[dict], key: str) -> np.ndarray:
    return np.array([np.nan if r.get(key) is None else float(r[key]) for r in rows])


def signals(run: Path, out: Path) -> None:
    rows, status = load(run)
    n0 = survey_end(rows)
    x = np.arange(len(rows))
    fig, ax = plt.subplots(2, 2, figsize=(9, 5.4), sharex=True)
    best, metric, _ = best_so_far(rows, status)
    ax[0, 0].plot(x, best, color=TEAL, lw=1.8)
    ax[0, 0].set(title=f"best feasible {metric} so far", ylabel=metric, yscale="log")
    acq = column(rows, "conv_acq")
    ax[0, 1].plot(x, acq, color=GREY, lw=0.8, marker=".", ms=3, label="each step")
    ax[0, 1].plot(x, _rolling(acq, 9), color=ORANGE, lw=1.8, label="rolling median (9)")
    ax[0, 1].set(title="conv_acq: acquisition value at the chosen point", ylabel="log acquisition")
    ax[0, 1].legend(loc="upper right")
    ax[1, 0].plot(x, column(rows, "conv_sd_cand"), color=BLUE, lw=1.0, label="conv_sd_cand")
    ax[1, 0].plot(x, column(rows, "conv_sd_mean"), color=TEAL, lw=1.8, label="conv_sd_mean")
    ax[1, 0].set(title="objective-GP posterior sd (standardised)", ylabel="sd", xlabel="trial")
    ax[1, 0].legend(loc="lower left")
    ax[1, 1].plot(x, column(rows, "conv_eff_dim"), color=ORANGE, lw=1.6)
    dim = len(status.get("parameters", []))
    ax[1, 1].set(title=f"conv_eff_dim: effective dimension (of {dim})", xlabel="trial",
                 ylabel="participation ratio")
    for a in ax.ravel():
        a.axvspan(-0.5, n0 - 0.5, color=BAND, alpha=0.2, lw=0)
    for a in ax[1]:
        a.text(n0 / 2, 0.97, "survey", ha="center", va="top", color=INK, fontsize=8,
               transform=a.get_xaxis_transform())
    fig.suptitle(f"Convergence signals of one dropout campaign ({run.name})", y=0.995)
    fig.tight_layout()
    fig.savefig(out / _file("convergence_signals"))
    plt.close(fig)


def _rolling(v: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(v, np.nan)
    for i in range(len(v)):
        w = v[max(0, i - k + 1): i + 1]
        w = w[np.isfinite(w)]
        if w.size:
            out[i] = np.median(w)
    return out


def lengthscales(run: Path, out: Path) -> None:
    rows, status = load(run)
    names = [p["name"] for p in status["parameters"]]
    rel = np.full((len(names), len(rows)), np.nan)
    for j, r in enumerate(rows):
        raw = r.get("conv_lengthscales")
        if not raw:
            continue
        ls = json.loads(raw) if isinstance(raw, str) else raw
        for i, n in enumerate(names):
            if ls.get(n):
                rel[i, j] = 1.0 / float(ls[n]) ** 2
    with np.errstate(all="ignore"):
        rel = rel / np.nanmax(rel, axis=0, keepdims=True)  # 1 = the step's most relevant dim
    order = np.argsort(-np.nan_to_num(np.nanmean(rel, axis=1), nan=-1))
    fig, ax = plt.subplots(figsize=(9, 0.22 * len(names) + 1.6))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(BAD)
    im = ax.imshow(np.ma.masked_invalid(rel[order]), aspect="auto", cmap=cmap, vmin=0, vmax=1,
                   interpolation="nearest")
    ax.set_yticks(range(len(names)), [names[i] for i in order], fontsize=7)
    ax.set_xlabel("trial")
    ax.grid(False)
    ax.set_title("conv_lengthscales as relevance 1/lengthscale² "
                 "(scaled per step; grey = dimension not modelled that step)")
    fig.colorbar(im, ax=ax, pad=0.01, label="relative relevance")
    fig.tight_layout()
    fig.savefig(out / _file("convergence_lengthscales"))
    plt.close(fig)


def calibration(run: Path, out: Path) -> None:
    rows, status = load(run)
    x = np.arange(len(rows))
    n0 = survey_end(rows)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharex=True)
    ax[0].plot(x, column(rows, "conv_rmse_true"), color=TEAL, lw=1.8, label="all points")
    ax[0].plot(x, column(rows, "conv_rmse_true_near"), color=ORANGE, lw=1.8,
               label="best 10 % of the points")
    ax[0].set(title="conv_rmse_true: model error vs the true objective", xlabel="trial",
              ylabel="RMSE (standardised)", yscale="log")
    ax[0].legend()
    ax[1].plot(x, column(rows, "conv_cover95"), color=TEAL, lw=1.8, label="all points")
    ax[1].plot(x, column(rows, "conv_cover95_near"), color=ORANGE, lw=1.8,
               label="best 10 % of the points")
    ax[1].axhline(0.95, color=INK, ls="--", lw=1.0)
    ax[1].text(len(rows) - 1, 0.93, "calibrated: 0.95", ha="right", va="top", fontsize=8)
    ax[1].set(title="conv_cover95: truth inside the 95 % interval", xlabel="trial",
              ylim=(0, 1.03))
    ax[1].legend(loc="lower right")
    for a in ax:
        a.axvspan(-0.5, n0 - 0.5, color=BAND, alpha=0.2, lw=0)
    fig.suptitle(f"Model calibration on a synthetic benchmark ({status['problem']}, "
                 "cheap_truth)", y=0.995)
    fig.tight_layout()
    fig.savefig(out / _file("convergence_calibration"))
    plt.close(fig)


def dropout_step(out: Path) -> None:
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(9, 3.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec=GREY, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5,
                fontweight="bold" if bold else "normal", color=INK)

    def arrow(x0, y0, x1, y1, color=INK):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.2})

    box(1, 13, 18, 10, "completed trials\n(D parameters, objective\n+ constraints)", FILL_C)
    box(27, 20, 23, 10, "pick one spec, rank the D\nparameters by mutual\ninformation (select)",
        FILL_A, TEAL)
    box(58, 20, 23, 10,
        "fit one GP per metric on the\ntop d parameters, maximise\nconstrained logEI (d, acqf)",
        FILL_A, TEAL)
    box(27, 3, 23, 10,
        "fill-in point for the other\nD - d parameters\n(fill: pareto | best | random)",
        FILL_B, ORANGE)
    box(58, 3, 23, 10, "candidate = d optimised\n+ D - d copied from the\nfill-in (+ fill_noise)",
        FILL_B, ORANGE)
    box(88, 13, 11, 10, "simulate\nit", FILL_C, INK, bold=True)
    arrow(20, 19, 26, 24.5, TEAL)
    arrow(20, 17, 26, 8.5, ORANGE)
    arrow(51, 25, 57, 25, TEAL)
    arrow(51, 8, 57, 8, ORANGE)
    arrow(69.5, 19, 69.5, 14.2, TEAL)
    arrow(82, 8, 87, 15, INK)
    ax.set_title("One dropout step (bo.strategy: dropout); d = all is plain constrained BO", y=1.0)
    fig.tight_layout()
    fig.savefig(out / _file("dropout_step"))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dropout", type=Path, help="a finished run with conv_* columns")
    ap.add_argument("--synthetic", type=Path, help="a finished cheap_truth run (booth)")
    ap.add_argument("--out", type=Path, default=Path("docs/images"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        _STATE["suffix"] = set_theme(theme)
        if a.dropout:
            signals(a.dropout, a.out)
            lengthscales(a.dropout, a.out)
        if a.synthetic:
            calibration(a.synthetic, a.out)
        dropout_step(a.out)

if __name__ == "__main__":
    main()

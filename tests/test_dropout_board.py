"""Dropout-node views: `analysis.dropout_*` and the board's Dropout tab /
compare section, on synthetic finished runs (Ax's `trials.parquet` without the
provenance columns + the journal that has them)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

import bopac.board.app as board_app  # builds the Dash app, registers pages
from bopac import analysis
from bopac.board import data
from bopac.board.pages import compare, run

PARAMS = [f"p{i}" for i in range(6)]
SURVEY = 20
N = 80


def _objective(x: dict[str, float]) -> float:
    return math.log(x["p0"]) ** 2 + 0.01 * math.log(x["p1"]) ** 2


def _make_rows(arm: str, seed: int = 0) -> list[dict]:
    """A survey, then dropout steps that copy the incumbent and redraw only
    their d selected parameters -- so `moved` must equal `dims`."""
    rng = np.random.default_rng(seed)
    d = len(PARAMS) if arm == "control" else 2
    rows: list[dict] = []
    best_i, best_y = None, math.inf
    for i in range(N):
        if i < SURVEY or best_i is None:
            x = {p: float(np.exp(rng.uniform(math.log(0.1), math.log(10)))) for p in PARAMS}
            prov = {}
        else:
            if arm == "mi":
                dims = ["p0", "p2"] if i % 2 else ["p0", "p3"]
                mi = ",".join(f"{p}={0.4 if p in dims else 0.02:.4f}" for p in PARAMS)
            else:
                dims = list(rng.choice(PARAMS, size=d, replace=False))
                mi = ""
            src = rows[best_i]
            x = {p: src[p] for p in PARAMS}
            for p in dims:
                x[p] = float(np.exp(rng.uniform(math.log(0.1), math.log(10))))
            prov = {
                "dropout_spec": "y" if i % 3 else "c", "dropout_d": d,
                "dropout_dims": ",".join(dims), "dropout_mi": mi,
                "dropout_fill": "none" if arm == "control" else "best",
                "dropout_fill_src": -1 if arm == "control" else best_i,
                "dropout_select": "mi" if arm != "random" else "random",
                "dropout_acqf": "ei",
            }
        y = _objective(x)
        row = {"trial_index": i, "trial_status": "COMPLETED",
               "generation_node": None if i < SURVEY else "Dropout",
               **x, "y": y, "c": 0.5 * y, **prov}
        rows.append(row)
        if y < best_y:
            best_i, best_y = i, y
    return rows


def _finished_run(root: Path, name: str, arm: str) -> Path:
    d = root / name
    d.mkdir(parents=True)
    rows = _make_rows(arm)
    (d / "trials.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    parquet = pd.DataFrame(rows).drop(columns=list(analysis._DROPOUT_COLS))
    parquet.to_parquet(d / "trials.parquet")
    (d / "manifest.json").write_text(json.dumps({
        "run_name": name, "problem": "synthetic", "objective": "-y", "objective_metric": "y",
        "maximize": False, "outcome_constraints": ["c <= 100"],
        "parameters": [{"name": p, "bounds": [0.1, 10.0], "scaling": "log"} for p in PARAMS],
        "survey_n": SURVEY,
    }))
    (d / "status.json").write_text(json.dumps({"state": "finished"}))
    return d


@pytest.fixture(autouse=True)
def _clear_caches():
    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()
    data._RUN_CACHE.clear()
    data._FIG_CACHE.clear()


@pytest.fixture
def runs(tmp_path: Path) -> dict[str, analysis.Run]:
    out = {}
    for arm in ("mi", "random", "control"):
        out[arm] = analysis.load_run(_finished_run(tmp_path, f"r_{arm}", arm))
    plain = tmp_path / "r_plain"
    _finished_run(tmp_path, "r_plain", "random")
    rows = [{k: v for k, v in r.items() if not k.startswith("dropout_")}
            for r in _make_rows("random")]
    (plain / "trials.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out["plain"] = analysis.load_run(plain)
    return out


def _is_note(fig: go.Figure) -> bool:
    return not fig.data and bool(fig.layout.annotations)


# ------------------------------------------------------------------- analysis


def test_load_run_merges_provenance_from_the_journal(runs) -> None:
    t = runs["mi"].trials
    assert "dropout_dims" in t.columns
    assert t["dropout_dims"].notna().sum() == N - SURVEY
    assert "dropout_dims" not in runs["plain"].trials.columns


def test_arm_is_derived_from_the_rows(runs) -> None:
    # the control arm's config says select=mi, but it ranks nothing
    assert analysis.dropout_arm(runs["mi"]) == analysis.ARM_MI
    assert analysis.dropout_arm(runs["random"]) == analysis.ARM_RANDOM
    assert analysis.dropout_arm(runs["control"]) == analysis.ARM_CONTROL
    assert analysis.dropout_arm(runs["plain"]) is None


def test_dropout_frame_fields(runs) -> None:
    df = analysis.dropout_frame(runs["random"])
    assert len(df) == N - SURVEY
    # redrawn dims move from the fill source, copied ones don't
    assert (df["moved"].map(set) <= df["dims"].map(set)).all()
    assert df["moved"].map(len).mean() > 1.5
    # `improved` agrees with the running best
    rb = runs["random"].running_best()
    changed = {int(i) for i in runs["random"].trials.loc[rb.ne(rb.shift(1)) & rb.shift(1).notna(),
                                                         "trial_index"]}
    assert set(df.loc[df["improved"], "trial_index"]) <= changed
    s = analysis.dropout_summary(runs["random"])
    assert (s["d"], s["D"], s["fill"], s["trials"]) == (2, 6, "best", N - SURVEY)
    assert analysis.dropout_summary(runs["mi"])["distinct_subsets"] == 2


def test_unit_params_is_log_aware(runs) -> None:
    u = analysis.unit_params(runs["mi"])
    t = runs["mi"].trials
    expect = (np.log(t["p0"]) - math.log(0.1)) / (math.log(10) - math.log(0.1))
    assert np.allclose(u["p0"], expect)


def test_posthoc_mi_finds_the_active_parameter(runs) -> None:
    pm = analysis.posthoc_mi(runs["random"], "y", last_only=True)
    ranked = pm.sort_values("mi", ascending=False)["param"].tolist()
    assert ranked[0] == "p0"
    assert pm["n"].iloc[0] == N
    local = analysis.posthoc_mi(runs["random"], "y", local_k=30, last_only=True)
    assert local["n"].iloc[0] == 30
    series = analysis.posthoc_mi(runs["random"], "y", every=20)
    assert series["checkpoint"].nunique() >= 3


@pytest.mark.parametrize("fn", ["dropout_selection", "dropout_attribution", "dropout_steps"])
def test_single_run_figures(runs, fn) -> None:
    assert not _is_note(getattr(analysis, fn)(runs["mi"]))
    assert not _is_note(getattr(analysis, fn)(runs["random"]))
    assert _is_note(getattr(analysis, fn)(runs["control"]))
    assert _is_note(getattr(analysis, fn)(runs["plain"]))


def test_mi_figure_sources(runs) -> None:
    assert not _is_note(analysis.dropout_mi(runs["mi"], "y", "logged"))
    assert _is_note(analysis.dropout_mi(runs["random"], "y", "logged"))
    assert not _is_note(analysis.dropout_mi(runs["random"], "y", "recomputed"))
    assert not _is_note(analysis.dropout_mi(runs["control"], "y", "recomputed", local_k=30))


def test_compare_figures(runs) -> None:
    rs = [runs["mi"], runs["random"], runs["control"], runs["plain"]]
    for fn in ("dropout_selection_compare", "dropout_lift_compare",
               "dropout_diversity_compare", "dropout_mi_compare"):
        fig = getattr(analysis, fn)(rs)
        assert not _is_note(fig), fn
    # only the two runs with a selection get selection bars
    assert len(analysis.dropout_selection_compare(rs).data) == 2


def test_share_axes_keep_their_own_tick_format(runs) -> None:
    fig = analysis.dropout_attribution(runs["random"])
    assert fig.layout.xaxis.tickformat == ".0f"
    assert fig.layout.xaxis.ticksuffix == "%"
    # everything else still gets the engineering format
    assert analysis.sensitivity(runs["random"]).layout.yaxis.tickformat == "~s"


# ---------------------------------------------------------------------- board


def test_dropout_tab_only_for_dropout_runs(tmp_path: Path, runs) -> None:
    assert run.DROPOUT_TAB in run._visible_tabs(runs["random"])
    assert run.DROPOUT_TAB in run._visible_tabs(runs["control"])
    assert run.DROPOUT_TAB not in run._visible_tabs(runs["plain"])
    board_app.set_results_dir(tmp_path)
    lay = str(run.layout(name="r_plain", tab="dropout"))
    assert "tab_id='dropout'" not in lay and "active_tab='overview'" in lay
    assert "active_tab='dropout'" in str(run.layout(name="r_mi", tab="dropout"))


def test_build_dropout_tab(tmp_path: Path, runs) -> None:
    content = str(run.build_dropout_tab("r_mi", tmp_path))
    assert "do-mi-fig" in content and "Alert" not in content
    assert "control arm" in str(run.build_dropout_tab("r_control", tmp_path))
    board_app.set_results_dir(tmp_path)
    fig = run._do_mi("y", "recomputed", "nearest 50 to incumbent", "r_random")
    assert "50 trials nearest" in fig.layout.title.text


def test_compare_dropout_section(tmp_path: Path, runs) -> None:
    section = compare._dropout_section(["r_mi", "r_random", "r_plain"], tmp_path)
    assert "Dropout selection" in str(section) and "Alert" not in str(section)
    assert compare._dropout_section(["r_plain", "r_control"], tmp_path) == []


def test_compare_figures_mark_the_survey(runs) -> None:
    rs = [runs["mi"], runs["random"]]
    for fig in (analysis.convergence(rs), analysis.feasibility(rs),
                analysis.metric_over_trials_compare(rs, "c")):
        xs = [sh.x0 for sh in fig.layout.shapes]
        assert xs == [SURVEY - 0.5]
    # differing survey sizes: one line each, labelled with its run count
    runs["random"].manifest["survey_n"] = 30
    fig = analysis.convergence(rs)
    assert sorted(sh.x0 for sh in fig.layout.shapes) == [SURVEY - 0.5, 29.5]
    assert {a.text for a in fig.layout.annotations} >= {"survey (20, 1 run)", "survey (30, 1 run)"}


def test_compare_figures_style_each_batch(runs) -> None:
    rs = [runs["mi"], runs["random"]]
    # one batch (none recorded): plain styling everywhere
    assert {t.marker.pattern.shape for t in analysis.dropout_selection_compare(rs).data} == {""}
    runs["mi"].manifest["batch_id"] = "A"
    runs["random"].manifest["batch_id"] = "B"
    sel = analysis.dropout_selection_compare(rs).data
    assert [t.marker.pattern.shape for t in sel] == ["", "/"]
    mi = analysis.dropout_mi_compare(rs, "y").data
    assert [t.marker.pattern.shape for t in mi] == ["", "/"]
    lift = [t for t in analysis.dropout_lift_compare(rs).data if t.mode == "markers+text"]
    assert [t.marker.symbol for t in lift] == ["circle", "diamond"]
    div = [t for t in analysis.dropout_diversity_compare(rs).data if "expected" not in t.name]
    assert [t.line.dash for t in div] == ["solid", "dash"]


def test_mi_variant_arm_is_named_after_its_select(tmp_path: Path) -> None:
    d = _finished_run(tmp_path, "r_local", "mi")
    rows = [json.loads(x) for x in (d / "trials.jsonl").read_text().splitlines()]
    for r in rows:
        if r.get("dropout_select"):
            r["dropout_select"] = "mi_local"
    (d / "trials.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    r = analysis.load_run(d)
    assert analysis.dropout_arm(r) == "mi_local"
    assert not _is_note(analysis.dropout_selection(r))


def _batch(root: Path, batch: str, arm: str, seeds: int = 3) -> list[str]:
    names = []
    for s in range(seeds):
        name = f"{batch}_s{s}"
        d = _finished_run(root, name, arm)
        m = json.loads((d / "manifest.json").read_text())
        m.update(batch_id=batch, generation_strategy=f"Sobol+Dropout:{arm}")
        (d / "manifest.json").write_text(json.dumps(m))
        names.append(name)
    return names


def test_batch_summary_aggregates_runs_per_batch(tmp_path: Path) -> None:
    names = _batch(tmp_path, "A", "random") + _batch(tmp_path, "B", "mi", seeds=2)
    runs_ = [analysis.load_run(tmp_path / n) for n in names]
    df = analysis.batch_summary(runs_)
    assert list(df["batch"].sort_values()) == ["A", "B"]
    a = df.set_index("batch").loc["A"]
    assert a["runs"] == 3 and a["bo_trials"] == N - SURVEY
    assert a["dropout_arm"] == "random" and a["strategy"] == "Sobol+Dropout:random"
    finals = [r.running_best().iloc[-1] for r in runs_[:3]]
    assert a["best_median"] == pytest.approx(float(np.median(finals)))
    assert a["best_min"] == pytest.approx(min(finals))
    # minimize: best batch first
    assert df["best_median"].is_monotonic_increasing
    fig = analysis.convergence_by_batch(runs_)
    lines = [t for t in fig.data if t.mode == "lines"]
    assert [t.name for t in lines] == ["A  (n = 3)", "B  (n = 2)"]
    assert len(fig.data) == 4   # a band per multi-run batch + its median line


def test_compare_batch_section_only_when_there_is_something_to_aggregate(tmp_path) -> None:
    names = _batch(tmp_path, "A", "random") + _batch(tmp_path, "B", "mi", seeds=2)
    recs = compare.batch_records(names, tmp_path)
    assert {r["batch"] for r in recs} == {"A", "B"}
    assert "[" in recs[0]["best (median [min..max])"]
    assert "compare-batches" in str(compare._batch_section(names, tmp_path))
    # one batch only / all singletons -> nothing
    assert compare.batch_records(names[:3], tmp_path) == []


def test_two_sided_constraint_feasibility_and_shading(tmp_path: Path) -> None:
    """Both sides of a band count for feasibility, and constraint_traces
    shades both forbidden regions (was: only the last bound survived)."""
    d = _finished_run(tmp_path, "r_band", "random")
    m = json.loads((d / "manifest.json").read_text())
    m["outcome_constraints"] = ["c >= 0.2", "c <= 1"]
    (d / "manifest.json").write_text(json.dumps(m))
    r = analysis.load_run(d)
    c = r.trials["c"]
    assert r.feasible_mask().tolist() == ((c >= 0.2) & (c <= 1)).tolist()
    assert (c < 0.2).any() and (c > 1).any()     # the fixture really hits both sides
    fig = analysis.constraint_traces(r)
    rects = [s for s in fig.layout.shapes if s.type == "rect"]
    lines = [s for s in fig.layout.shapes if s.type == "line" and s.xref == "x domain"]
    assert len(rects) == 2 and len(lines) == 2   # one panel, both sides shaded
    assert {round(s.y0, 6) for s in lines} == {0.2, 1.0}
    title = fig.layout.annotations[0].text             # "c  >= 200m, <= 1"
    assert ">= 200m" in title and "<= 1" in title

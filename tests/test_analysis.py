import json
import math
import os
import socket
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest
import yaml

from bopac import analysis


@pytest.fixture(autouse=True)
def _default_stamp_runs():
    """The PNG stamp is a `ContextVar` now (default on) that only `no_stamp()`
    flips, scoped to its `with` block -- importing `bopac.board` no longer
    mutates the figure library. Belt-and-braces: each test starts stamped."""
    assert analysis.stamp_enabled()


def _make_run(dir_: Path, *, name: str = "ota5t_gbw_20260101-000000") -> Path:
    run_dir = dir_ / name
    run_dir.mkdir(parents=True)
    trials = pd.DataFrame(
        {
            "trial_index": range(10),
            "arm_name": [f"{i}_0" for i in range(10)],
            "trial_status": ["COMPLETED"] * 9 + ["ABANDONED"],
            "generation_node": [None] * 5 + ["MBM"] * 5,
            "gbw": [1e7 * (i + 1) for i in range(9)] + [None],
            "gain": [36 + i for i in range(9)] + [None],       # reaches 40 at trial 4
            "power": [1e-4 * (i + 1) for i in range(9)] + [None],  # varies, all <= 1e-3
            "w_dp": [1.0 + i for i in range(10)],
            "l_dp": [0.2 + 0.1 * i for i in range(10)],
        }
    )
    trials.to_parquet(run_dir / "trials.parquet")
    (run_dir / "manifest.json").write_text(json.dumps({
        "run_name": name,
        "objective": "gbw",
        "objective_metric": "gbw",
        "maximize": True,
        "outcome_constraints": ["power <= 1e-3", "gain >= 40"],
        "parameters": [
            {"name": "w_dp", "bounds": [0.1, 100.0], "scaling": "log"},
            {"name": "l_dp", "bounds": [0.02, 9.0], "scaling": "log"},
        ],
        "survey_n": 5,
        "generation_strategy": "Sobol+MBM:logei",
        "timing_seconds": {"loop": 123.4, "sim": 40.0, "bo": 83.4},
    }))
    (run_dir / "best.yaml").write_text(yaml.safe_dump({
        "parameters": {"w_dp": 9.0, "l_dp": 0.5},
        "metrics": {"gbw": [9e7, 1e12], "gain": [46.0, 0.1], "power": [5e-4, 1e-9]},
    }))
    return run_dir


def test_discover_and_load(tmp_path: Path) -> None:
    _make_run(tmp_path, name="ota5t_gbw_20260101-000001")
    _make_run(tmp_path, name="ota5t_gbw_20260101-000002")
    found = analysis.discover_runs(tmp_path)
    assert {p.name for p in found} == {"ota5t_gbw_20260101-000001", "ota5t_gbw_20260101-000002"}

    run = analysis.load_run(found[0])
    assert run.obj_metric == "gbw" and run.maximize
    assert run.param_names == ["w_dp", "l_dp"]
    assert set(run.constraints) == {"power", "gain"}


def test_feasibility_and_running_best(tmp_path: Path) -> None:
    run = analysis.load_run(_make_run(tmp_path))
    feas = run.feasible_mask()
    assert feas.tolist() == [g >= 40 for g in run.trials["gain"].fillna(-1)]  # gain>=40 gate
    rb = run.running_best().dropna()
    assert rb.is_monotonic_increasing  # maximize


def test_load_run_objective_override(tmp_path: Path) -> None:
    d = _make_run(tmp_path, name="ota5t_20260101-000000")  # no objective in name
    (d / "manifest.json").unlink()
    bare = analysis.load_run(d)
    assert bare.obj_metric == "" and not bare.objective_known  # unknown, doesn't raise
    run = analysis.load_run(d, objective="gbw", outcome_constraints=["gain >= 40"])
    assert run.obj_metric == "gbw" and run.objective_known


def test_metric_and_param_names_fall_back_to_best_yaml(tmp_path: Path) -> None:
    """A pre-manifest run still has a best.yaml (the runner always writes it),
    so metric/param columns are recoverable without a manifest."""
    d = _make_run(tmp_path, name="ota5t_20260101-000000")
    (d / "manifest.json").unlink()
    run = analysis.load_run(d)  # no objective override
    assert set(run.metric_names) == {"gbw", "gain", "power"}
    assert set(run.param_names) == {"w_dp", "l_dp"}
    # objective still unknown until told, but figures must render, not crash
    run2 = analysis.load_run(d, objective="gbw", outcome_constraints=["gain >= 40"])
    assert isinstance(analysis.parameter_effects(run2), go.Figure)
    assert isinstance(analysis.incumbent_path(run2), go.Figure)


def test_obj_metric_inferred_from_run_name(tmp_path: Path) -> None:
    d = _make_run(tmp_path, name="ota5t_gbw_20260101-000000")
    (d / "manifest.json").unlink()
    assert analysis.load_run(d).obj_metric == "gbw"  # <problem>_<metric>_<ts>


def test_summary(tmp_path: Path) -> None:
    s = analysis.load_run(_make_run(tmp_path)).summary()
    assert s["trials"] == 10 and s["completed"] == 9 and s["abandoned"] == 1
    assert s["best_metrics"]["gbw"] == 9e7
    assert s["wall_seconds"] == pytest.approx(123.4)


SINGLE_RUN_FIGURES = [
    analysis.objective_over_time,
    analysis.feasibility,
    analysis.parameter_traces,
    analysis.parameter_effects,
    analysis.sensitivity,
    analysis.timing,
    analysis.objective_distribution,
    analysis.generation_comparison,
    analysis.constraint_activity,
    analysis.constraint_traces,
    analysis.parallel_coordinates,
    analysis.incumbent_path,
    analysis.diagnostics_over_trials,
]


@pytest.mark.parametrize("fn", SINGLE_RUN_FIGURES, ids=lambda f: f.__name__)
def test_single_run_figures(tmp_path: Path, fn) -> None:
    assert isinstance(fn(analysis.load_run(_make_run(tmp_path))), go.Figure)


def test_metric_axes_use_engineering_notation(tmp_path: Path) -> None:
    """GBW etc. render as 1G / 100µ, not 1e9 / plotly's '1B'."""
    run = analysis.load_run(_make_run(tmp_path))
    fig = analysis.objective_over_time(run)
    assert fig.layout.yaxis.tickformat == "~s"
    assert fig.layout.xaxis.tickformat == "~s"


def test_figures_are_stamped_with_run_name_objective_and_constraints(tmp_path: Path) -> None:
    """A downloaded PNG must identify itself: run name top-right, objective +
    constraints as a subtitle."""
    run = analysis.load_run(_make_run(tmp_path))  # ota5t_gbw_...; power<=1e-3, gain>=40
    fig = analysis.objective_over_time(run)

    assert any(a.text == run.name for a in fig.layout.annotations)
    assert fig.layout.title.x == 0                       # left-aligned so it clears the stamp
    sub = fig.layout.title.subtitle.text
    assert sub.startswith("max gbw") and "power ≤ 1m" in sub and "gain ≥ 40" in sub

    # multi-run: just a count, no per-run subtitle
    conv = analysis.convergence([run, analysis.load_run(_make_run(tmp_path, name="ota5t_gbw_x"))])
    assert any(a.text == "2 runs" for a in conv.layout.annotations)


def test_no_stamp_context_suppresses_png_chrome(tmp_path: Path) -> None:
    """`analysis.no_stamp()` (used by the board via `board.data.figure`) removes
    the run-name annotation + title rewrite; outside it the default keeps them,
    and the context is scoped -- stamping is restored on exit."""
    run = analysis.load_run(_make_run(tmp_path))
    assert any(a.text == run.name for a in analysis.objective_over_time(run).layout.annotations)

    with analysis.no_stamp():
        fig = analysis.objective_over_time(run)
        assert not analysis.stamp_enabled()
    assert not any(a.text == run.name for a in fig.layout.annotations)
    assert fig.layout.title.subtitle.text is None
    assert fig.layout.yaxis.tickformat == "~s"  # theme still applied

    assert analysis.stamp_enabled()
    assert any(a.text == run.name for a in analysis.objective_over_time(run).layout.annotations)


def test_clip_outliers_tightens_axes(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    tr = pd.read_parquet(d / "trials.parquet")
    tr.loc[4, "gbw"] = 5e13          # one wild trial
    tr.to_parquet(d / "trials.parquet")
    run = analysis.load_run(d)

    fig = analysis.objective_over_time(run)
    assert not fig.layout.yaxis.range          # autorange, spans the outlier
    analysis.clip_outliers(fig)
    hi = fig.layout.yaxis.range[1]
    top = 10 ** hi if fig.layout.yaxis.type == "log" else hi
    assert top < 1e10                          # the 5e13 point is now off-axis

    # a parcoords figure has no cartesian axes -> untouched
    pc = analysis.parallel_coordinates(run)
    analysis.clip_outliers(pc)
    assert not pc.layout.xaxis.range

    # constraint_activity has a categorical x-axis ("power", "gain") -> no crash
    analysis.clip_outliers(analysis.constraint_activity(run))


def test_constraint_bound_is_engineering_formatted(tmp_path: Path) -> None:
    """A panel title reads `power <= 1m`, not the raw `0.001` / `1e-03`."""
    run = analysis.load_run(_make_run(tmp_path))  # manifest: power <= 1e-3
    for fig in (analysis.constraint_traces(run), analysis.constraint_activity(run)):
        titles = " ".join(a.text for a in fig.layout.annotations if a.text)
        assert "power" in titles and "1m" in titles
        assert "0.001" not in titles and "1e-03" not in titles


def test_decade_spanning_metrics_get_a_log_axis(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    tr = pd.read_parquet(d / "trials.parquet")
    tr["gbw"] = [1e5 * 3 ** i for i in range(len(tr))]        # ~5 decades
    tr["power"] = [1e-9 * 4 ** i for i in range(len(tr))]     # ~5 decades
    tr.to_parquet(d / "trials.parquet")
    run = analysis.load_run(d)

    assert analysis.objective_over_time(run).layout.yaxis.type == "log"  # gbw
    ct = analysis.constraint_traces(run)
    assert ct.layout.yaxis.type == "log"       # power <= 1e-3
    assert ct.layout.yaxis2.type != "log"      # gain >= 40 stays linear (dB)


@pytest.mark.parametrize("power", [
    [3e-4 + 1e-5 * i for i in range(10)],     # all feasible, narrow (linear)
    [1e-6 * 3 ** i for i in range(10)],       # spans decades -> log axis
    [2e-4 + 2e-4 * i for i in range(10)],     # some cross the bound
])
def test_constraint_traces_forbidden_band_is_visible(tmp_path: Path, power) -> None:
    d = _make_run(tmp_path)
    tr = pd.read_parquet(d / "trials.parquet")
    tr["power"] = power[: len(tr)]
    tr.to_parquet(d / "trials.parquet")
    run = analysis.load_run(d)  # manifest: power <= 1e-3

    fig = analysis.constraint_traces(run)
    rect = next(s for s in fig.layout.shapes
                if s.type == "rect" and s.yref in ("y", "y domain"))
    lo, hi = fig.layout.yaxis.range
    # `yaxis.range` on a log axis is log10-space (a documented Plotly quirk),
    # but shape y0/y1 are real data values even there -- log10 them back to
    # compare apples to apples, the same conversion Plotly itself does when
    # placing the rect against the axis.
    y0, y1 = (math.log10(rect.y0), math.log10(rect.y1)) \
        if fig.layout.yaxis.type == "log" else (rect.y0, rect.y1)
    covered = (min(y1, hi) - max(y0, lo)) / (hi - lo)
    assert covered > 0.1, f"forbidden band covers only {covered:.0%} of the power axis"

    # the bound line/rect must sit at a *real* value near 1e-3, not its log10
    # (~-3) -- the give-away for the shapes-need-real-values regression.
    hline = next(s for s in fig.layout.shapes if s.type == "line" and s.y0 == s.y1)
    assert hline.y0 == pytest.approx(1e-3, rel=1e-6)


def _write_diagnostics_parquet(run_dir: Path, rows: dict) -> None:
    """Write a `diagnostics.parquet` (trial_index + one column per metric)."""
    frame = pd.DataFrame(
        [{"trial_index": ti, **metrics} for ti, metrics in sorted(rows.items())]
    )
    frame.to_parquet(run_dir / "diagnostics.parquet")


def test_incumbent_diagnostics_prefers_the_parquet(tmp_path: Path) -> None:
    """With a diagnostics.parquet present it's read directly -- no TB dir."""
    d = _make_run(tmp_path)
    _write_diagnostics_parquet(d, {
        i: {
            "gbw": 1e7 * (i + 1), "gain": 36 + i, "power": 1e-4,   # obj + constraints
            "n_saturated": 4 + (i == 8),
            "region_I0_MN1": 2, "satmargin_I0_MN1": 0.05, "gmid_I0_MN1": 15.0,
        }
        for i in range(9)
    })
    assert not (tmp_path / "tb").exists()
    diag = analysis.load_run(d).incumbent_diagnostics()  # incumbent = trial 8
    assert not ({"gbw", "gain", "power"} & set(diag))
    assert diag["n_saturated"] == 5
    assert diag["gmid_I0_MN1"] == pytest.approx(15.0)


def test_diagnostics_frame_from_parquet(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    _write_diagnostics_parquet(d, {
        i: {"gbw": 1e7, "gain": 40.0, "power": 1e-4,
            "n_saturated": i, "gmid_I0_MN1": 15.0 + i, "satmargin_I0_MN1": 0.01 * i}
        for i in range(9)
    })
    df = analysis.load_run(d).diagnostics_frame()
    assert "trial_index" in df.columns
    assert not ({"gbw", "gain", "power"} & set(df.columns))   # obj/constraints dropped
    assert {"n_saturated", "gmid_I0_MN1", "satmargin_I0_MN1"} <= set(df.columns)
    assert len(df) == 9


def test_diagnostics_frame_empty_safe(tmp_path: Path) -> None:
    df = analysis.load_run(_make_run(tmp_path)).diagnostics_frame()
    assert list(df.columns) == ["trial_index"] and df.empty


def test_has_diagnostics(tmp_path: Path) -> None:
    plain = analysis.load_run(_make_run(tmp_path, name="ota5t_gbw_x1"))
    assert not plain.has_diagnostics

    d_pq = _make_run(tmp_path, name="ota5t_gbw_x2")
    _write_diagnostics_parquet(d_pq, {0: {"gbw": 1e7}})
    assert analysis.load_run(d_pq).has_diagnostics


def test_diagnostics_over_trials_figure(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    _write_diagnostics_parquet(d, {
        i: {
            "gbw": 1e7, "gain": 40.0, "power": 1e-4, "n_saturated": i % 3,
            "gmid_I0_MN1": 15.0 + i, "satmargin_I0_MN1": 0.01 * i - 0.03,
            "gmid_I0_MN5": 9.0, "satmargin_I0_MN5": 0.1,
        }
        for i in range(9)
    })
    fig = analysis.diagnostics_over_trials(analysis.load_run(d))
    assert isinstance(fig, go.Figure)
    # 2 devices x (gm/ID + sat margin) + n_saturated
    assert len(fig.data) == 2 * 2 + 1
    # 3 subplots -> 3 y-axes
    yaxes = [k for k in fig.layout.to_plotly_json() if k.startswith("yaxis")]
    assert set(yaxes) == {"yaxis", "yaxis2", "yaxis3"}
    dev_names = {tr.name for tr in fig.data if tr.name != "n_saturated"}
    assert dev_names == {"I0.MN1", "I0.MN5"}
    # x unified + an across-spike -- hovering the gm/ID panel shows every
    # device's gm/ID at that trial in one label, not just the nearest point
    assert fig.layout.hovermode == "x unified"
    assert fig.layout.xaxis.spikemode == "across"


def test_diagnostics_over_trials_note_without_data(tmp_path: Path) -> None:
    fig = analysis.diagnostics_over_trials(analysis.load_run(_make_run(tmp_path)))
    assert isinstance(fig, go.Figure)
    assert any(a.text == "no diagnostics logged for this run" for a in fig.layout.annotations)


def _write_extra_diagnostics(d: Path) -> None:
    """Like the `miller` aux metrics: scalar extras
    (`cmrr_db`, `sr_rise`) alongside structured per-device/pz families that
    already have their own dedicated view."""
    _write_diagnostics_parquet(d, {
        i: {
            "gbw": 1e7, "gain": 40.0, "power": 1e-4,   # obj + constraints
            "n_saturated": i % 3,
            "cmrr_db": 55.0 + i, "sr_rise": 4e4 * (i + 1),
            "region_I0_N1": 2, "satmargin_I0_N1": 0.05, "gmid_I0_N1": 15.0,
            "pole_1_re_hz": -2e5 * (i + 1), "pole_1_im_hz": 0.0,
        }
        for i in range(9)
    })


def test_extra_metric_names_excludes_structured_diagnostic_families(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    _write_extra_diagnostics(d)
    run = analysis.load_run(d)
    assert set(run.extra_metric_names) == {"n_saturated", "cmrr_db", "sr_rise"}
    # obj/constraints (metric_names) and structured families stay out
    assert not ({"gbw", "gain", "power"} & set(run.extra_metric_names))
    assert not any(
        c.startswith(("region_", "satmargin_", "gmid_", "pole_", "zero_"))
        for c in run.extra_metric_names
    )


def test_trials_with_diagnostics_merges_extras_that_trials_parquet_dropped(
    tmp_path: Path,
) -> None:
    """`trials.parquet` (Ax's own `client.summarize()`) never had `cmrr_db` --
    `trials_with_diagnostics()` is what puts it back, keyed by trial_index,
    without mutating `run.trials` itself."""
    d = _make_run(tmp_path)
    _write_extra_diagnostics(d)
    run = analysis.load_run(d)
    assert "cmrr_db" not in run.trials.columns          # dropped by summarize()
    merged = run.trials_with_diagnostics()
    assert "cmrr_db" in merged.columns
    assert merged.loc[merged["trial_index"] == 3, "cmrr_db"].iloc[0] == pytest.approx(58.0)
    assert len(merged) == len(run.trials)                # no row fan-out
    assert "cmrr_db" not in run.trials.columns           # still untouched


def test_trials_with_diagnostics_is_a_noop_without_extras(tmp_path: Path) -> None:
    run = analysis.load_run(_make_run(tmp_path))  # no diagnostics.parquet at all
    assert run.trials_with_diagnostics() is run.trials


def test_tradeoffs_and_pareto_can_plot_an_extra_diagnostic_metric(tmp_path: Path) -> None:
    """`x`/`y` need not be the objective or a constraint -- a scalar
    diagnostic like `cmrr_db` (invisible in `run.trials` post-finalize) works
    the same way once `trials_with_diagnostics()` backs these figures."""
    d = _make_run(tmp_path)
    _write_extra_diagnostics(d)
    run = analysis.load_run(d)
    fig = analysis.tradeoffs(run, "gbw", "cmrr_db")
    assert isinstance(fig, go.Figure)
    ys = [y for tr in fig.data if tr.y is not None for y in tr.y]
    assert any(y is not None for y in ys)  # real cmrr_db values plotted, not all-missing

    fig2 = analysis.pareto(run, "gbw", "cmrr_db")
    assert isinstance(fig2, go.Figure)


def test_diagnostics_over_trials_adds_a_panel_per_extra_scalar_diagnostic(
    tmp_path: Path,
) -> None:
    d = _make_run(tmp_path)
    _write_extra_diagnostics(d)
    fig = analysis.diagnostics_over_trials(analysis.load_run(d))
    # subplot-title annotations come first (make_subplots), before any
    # survey-marker/trial-highlight annotations _survey_marker/_mark_trial
    # append afterwards -- slice to just the titles.
    titles = [a.text for a in fig.layout.annotations[:5]]
    assert titles == [
        "gm/ID per device", "saturation margin per device", "n_saturated",
        "cmrr_db", "sr_rise",
    ]
    yaxes = {k for k in fig.layout.to_plotly_json() if k.startswith("yaxis")}
    assert len(yaxes) == 5
    assert {"cmrr_db", "sr_rise"} <= {tr.name for tr in fig.data}


def test_best_trial_index_is_the_feasible_optimum(tmp_path: Path) -> None:
    run = analysis.load_run(_make_run(tmp_path))
    # feasible = gain >= 40 (trials 4..8), maximise gbw -> trial 8 (gbw 9e7)
    assert run.best_trial_index == 8


def test_incumbent_diagnostics_skips_obj_and_constraints(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    _write_diagnostics_parquet(d, {
        i: {
            "gbw": 1e7 * (i + 1), "gain": 36 + i, "power": 1e-4,   # obj + constraints
            "n_saturated": 4 + (i == 8), "gain_margin": 12.0,
            "region_I0_MN1": 2, "satmargin_I0_MN1": 0.05, "gmid_I0_MN1": 15.0,
            "region_I0_MN5": 1, "satmargin_I0_MN5": -0.02, "gmid_I0_MN5": 9.0,
        }
        for i in range(9)
    })
    diag = analysis.load_run(d).incumbent_diagnostics()  # incumbent = trial 8
    assert not ({"gbw", "gain", "power"} & set(diag))
    assert diag["n_saturated"] == 5 and diag["gain_margin"] == 12.0


def test_device_diagnostics_table(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    _write_diagnostics_parquet(d, {
        i: {
            "region_I0_MN1": 2, "satmargin_I0_MN1": 0.05, "gmid_I0_MN1": 15.0,
            "region_I0_MN5": 1, "satmargin_I0_MN5": -0.02, "gmid_I0_MN5": 9.0,
        }
        for i in range(9)
    })
    dd = analysis.load_run(d).device_diagnostics().set_index("device")
    assert list(dd.index) == ["I0.MN1", "I0.MN5"]            # underscores -> dots
    assert dd.loc["I0.MN1", "region"] == "sat"
    assert dd.loc["I0.MN5", "region"] == "triode"
    assert dd.loc["I0.MN5", "sat_margin"] == pytest.approx(-0.02)
    assert dd.loc["I0.MN1", "gm/ID"] == pytest.approx(15.0)


def test_pz_plot_figure(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    _write_diagnostics_parquet(d, {
        i: {
            "gbw": 1e7, "gain": 40.0, "power": 1e-4,
            "pole_1_re_hz": -3.0e7, "pole_1_im_hz": 0.0,
            "pole_2_re_hz": -7.5e8, "pole_2_im_hz": 0.0,
            "pole_3_re_hz": -3.1e11, "pole_3_im_hz": 5.0e10,
            "zero_1_re_hz": -1.5e8, "zero_1_im_hz": 0.0,
            "zero_2_re_hz": -8.2e8, "zero_2_im_hz": 0.0,
        }
        for i in range(9)
    })
    fig = analysis.pz_plot(analysis.load_run(d))
    assert isinstance(fig, go.Figure)
    names = [tr.name for tr in fig.data]
    # every pole/zero gets its own trace, named by index; only pole 2 / zero 1
    # (the compensating pair) carry the "(compensating)" suffix
    assert names == ["pole 1", "pole 2 (compensating)", "pole 3", "zero 1 (compensating)", "zero 2"]
    # a trace's color always matches pz_color(its own index) -- checkbox parity
    by_name = {tr.name: tr for tr in fig.data}
    assert by_name["pole 1"].marker.color == analysis.pz_color(1)
    assert by_name["pole 2 (compensating)"].marker.color == analysis.pz_color(2)
    assert by_name["zero 1 (compensating)"].marker.color == analysis.pz_color(1)
    # poles (`x-thin`) and zeros (`circle-open`) are both stroke-only symbols
    # with no fill area -- what's actually visible is `marker.line.color`,
    # not `marker.color`. Left unset, every pole renders as the same neutral
    # gray X regardless of `pz_color` (confirmed on the live dashboard) --
    # `marker.color` alone being right, as asserted above, isn't enough.
    assert by_name["pole 1"].marker.line.color == analysis.pz_color(1)
    assert by_name["pole 3"].marker.line.color == analysis.pz_color(3)
    assert by_name["zero 2"].marker.line.color == analysis.pz_color(2)
    # the selected pair's marker is visually bigger, same color family though
    assert by_name["pole 2 (compensating)"].marker.size > by_name["pole 1"].marker.size
    # gap recomputed from the plotted points, matches pz_metrics' own formula
    assert "pz_gap_pct = " in fig.layout.title.text
    expected_gap = 100.0 * abs(1.5e8 - 7.5e8) / 7.5e8
    assert f"{expected_gap:.1f}%" in fig.layout.title.text

    # axis positions are signed-log (real Hz spans ~1e7..1e11, 4 decades --
    # a linear axis would crush pole 1/pole 2/zero 1/zero 2 into one pixel
    # next to pole 3); the real Hz value survives in customdata for hover
    p1 = by_name["pole 1"]
    assert p1.x[0] == pytest.approx(analysis._symlog(-3.0e7))
    assert p1.customdata[0] == pytest.approx([-3.0e7, 0.0])
    p3 = by_name["pole 3"]  # the one with a large imaginary part too
    assert p3.y[0] == pytest.approx(analysis._symlog(5.0e10))
    assert p3.customdata[0] == pytest.approx([-3.1e11, 5.0e10])
    # symlog ticks are present and labelled with real (not transformed) Hz values
    assert fig.layout.xaxis.tickmode == "array"
    assert any("M" in lbl or "G" in lbl for lbl in fig.layout.xaxis.ticktext)


def test_symlog_preserves_sign_and_is_continuous_at_the_seam() -> None:
    # sign preserved (LHP vs RHP matters -- the whole point of the Rz-Cc zero)
    assert analysis._symlog(5e8) > 0
    assert analysis._symlog(-5e8) < 0
    assert analysis._symlog(0.0) == 0.0
    # monotonic: a bigger magnitude is farther from the origin, same sign
    assert analysis._symlog(-5e8) < analysis._symlog(-5e7) < analysis._symlog(-5e6)
    # continuous at the linear/log seam (no jump right at the threshold)
    thr = analysis._SYMLOG_LINTHRESH
    assert analysis._symlog(thr) == pytest.approx(analysis._symlog(thr * 1.0000001), abs=1e-4)


def test_symlog_ticks_span_the_data_and_label_with_real_hz() -> None:
    tickvals, ticktext = analysis._symlog_ticks([-3.0e7, 7.5e8, -3.1e11])
    assert tickvals == sorted(tickvals)  # strictly increasing, as Plotly requires
    assert len(tickvals) == len(ticktext)
    assert "0" in ticktext
    # covers up to (at least) the top decade the data actually reaches, symmetric
    assert any(v > 0 for v in tickvals) and any(v < 0 for v in tickvals)
    assert max(tickvals) == pytest.approx(-min(tickvals))
    by_val = dict(zip(tickvals, ticktext, strict=True))
    assert by_val[max(tickvals)].lstrip("-") == by_val[min(tickvals)].lstrip("-")

    # an empty/degenerate input still returns a minimal usable axis, not a crash
    tv0, tt0 = analysis._symlog_ticks([])
    assert 0.0 in tv0 and len(tv0) == len(tt0)


def test_pz_plot_note_without_data(tmp_path: Path) -> None:
    fig = analysis.pz_plot(analysis.load_run(_make_run(tmp_path)))
    assert isinstance(fig, go.Figure)
    assert any(a.text == "no pz diagnostics logged for this run" for a in fig.layout.annotations)


def test_pz_plot_poles_zeros_filter_to_the_requested_indices(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    _write_diagnostics_parquet(d, {
        i: {
            "gbw": 1e7, "gain": 40.0, "power": 1e-4,
            "pole_1_re_hz": -3.0e7, "pole_1_im_hz": 0.0,
            "pole_2_re_hz": -7.5e8, "pole_2_im_hz": 0.0,
            "pole_3_re_hz": -3.1e11, "pole_3_im_hz": 5.0e10,
            "zero_1_re_hz": -1.5e8, "zero_1_im_hz": 0.0,
            "zero_2_re_hz": -8.2e8, "zero_2_im_hz": 0.0,
        }
        for i in range(9)
    })
    run = analysis.load_run(d)
    # the board's default view: just the selected pair
    fig = analysis.pz_plot(run, poles=[2], zeros=[1])
    assert [tr.name for tr in fig.data] == ["pole 2 (compensating)", "zero 1 (compensating)"]
    # the gap is still reported even when the selected pair isn't the only
    # thing shown, and even when it's excluded from what's shown entirely
    fig2 = analysis.pz_plot(run, poles=[1, 3], zeros=[2])
    assert [tr.name for tr in fig2.data] == ["pole 1", "pole 3", "zero 2"]
    assert "pz_gap_pct = " in fig2.layout.title.text  # unaffected by the filter


def test_pz_color_is_stable_and_cycles() -> None:
    assert analysis.pz_color(1) == analysis.pz_color(1)  # deterministic
    assert analysis.pz_color(1) != analysis.pz_color(2)
    # cycles through COLORWAY rather than raising once indices exceed its length
    assert analysis.pz_color(1) == analysis.pz_color(1 + len(analysis.COLORWAY))


def test_pz_over_trials_figure(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    _write_diagnostics_parquet(d, {
        i: {
            "gbw": 1e7, "gain": 40.0, "power": 1e-4,
            "pole_1_re_hz": -3.0e7 * (i + 1), "pole_1_im_hz": 0.0,
            "pole_2_re_hz": -7.5e8, "pole_2_im_hz": 0.0,
            "zero_1_re_hz": -1.5e8, "zero_1_im_hz": 0.0,
        }
        for i in range(9)
    })
    run = analysis.load_run(d)
    fig = analysis.pz_over_trials(run)  # default -- pole 2, zero 1
    assert isinstance(fig, go.Figure)
    # the compensating pair (pole 2 / zero 1) is marked even as the default,
    # matching pz_plot's "(compensating)" convention
    assert [tr.name for tr in fig.data] == ["pole 2 (compensating)", "zero 1 (compensating)"]
    assert fig.layout.yaxis.type == "log"
    by_name = {tr.name: tr for tr in fig.data}
    assert by_name["pole 2 (compensating)"].line.color == analysis.pz_color(2)
    assert by_name["zero 1 (compensating)"].line.color == analysis.pz_color(1)
    assert by_name["zero 1 (compensating)"].line.dash == "dot"  # zeros dashed, poles solid
    assert by_name["pole 2 (compensating)"].line.width > 2  # extra emphasis

    # pole 1 isn't the compensating index -- no marking, whether default or explicit
    fig2 = analysis.pz_over_trials(run, poles=[1], zeros=[])
    assert [tr.name for tr in fig2.data] == ["pole 1"]
    trace = fig2.data[0]
    assert list(trace.y) == [3.0e7 * (i + 1) for i in range(9)]  # magnitude, real-only here
    assert trace.line.width == 2


def test_pz_over_trials_note_without_data(tmp_path: Path) -> None:
    fig = analysis.pz_over_trials(analysis.load_run(_make_run(tmp_path)))
    assert isinstance(fig, go.Figure)
    assert any(a.text == "no pz diagnostics logged for this run" for a in fig.layout.annotations)


def test_pz_over_trials_all_unchecked_is_an_empty_figure_not_the_note(tmp_path: Path) -> None:
    """Unchecking every pole/zero box (poles=[], zeros=[]) must not be
    confused with a run that logged no pz data at all -- the note is
    specifically about the run, not the current selection."""
    d = _make_run(tmp_path)
    _write_diagnostics_parquet(d, {
        i: {
            "gbw": 1e7, "gain": 40.0, "power": 1e-4,
            "pole_1_re_hz": -3.0e7, "pole_1_im_hz": 0.0,
            "pole_2_re_hz": -7.5e8, "pole_2_im_hz": 0.0,
            "zero_1_re_hz": -1.5e8, "zero_1_im_hz": 0.0,
        }
        for i in range(3)
    })
    run = analysis.load_run(d)
    fig = analysis.pz_over_trials(run, poles=[], zeros=[])
    assert isinstance(fig, go.Figure)
    assert fig.data == ()
    assert not any(a.text == "no pz diagnostics logged for this run"
                   for a in fig.layout.annotations)
    assert fig.layout.title.text == "Pole/zero magnitude over trials"


def test_pz_points_stops_at_first_gap_and_reads_both_fields() -> None:
    diag = {
        "pole_1_re_hz": -1.0, "pole_1_im_hz": 2.0,
        "pole_2_re_hz": -3.0, "pole_2_im_hz": 4.0,
        "pole_4_re_hz": -9.0, "pole_4_im_hz": 9.0,  # unreachable -- gap at index 3
        "zero_1_re_hz": 5.0, "zero_1_im_hz": -6.0,
    }
    assert analysis._pz_points(diag, "pole") == [(1, -1.0, 2.0), (2, -3.0, 4.0)]
    assert analysis._pz_points(diag, "zero") == [(1, 5.0, -6.0)]


def test_pz_synthesize_bode_matches_a_known_single_pole_response() -> None:
    """A single real pole at -1e6 Hz (no zeros) is textbook: |H(jw)| is flat
    at the DC gain up to the pole, -3dB at the pole, -20dB/decade past it;
    phase is -45deg exactly at the pole, approaching -90deg well past it."""
    poles = [(1, -1.0e6, 0.0)]
    zeros: list[tuple[int, float, float]] = []
    dc_gain_db = 40.0
    result = analysis._pz_synthesize_bode(poles, zeros, dc_gain_db, [1.0e6])
    assert result is not None
    mag_db, phase_deg = result
    assert mag_db[0] == pytest.approx(dc_gain_db - 20.0 * math.log10(2**0.5), abs=1e-6)
    assert phase_deg[0] == pytest.approx(-45.0, abs=1e-6)

    result = analysis._pz_synthesize_bode(poles, zeros, dc_gain_db, [1.0])
    assert result is not None
    mag_lo, _ = result
    assert mag_lo[0] == pytest.approx(dc_gain_db, abs=1e-3)  # flat well below the pole

    result = analysis._pz_synthesize_bode(poles, zeros, dc_gain_db, [1.0e9])
    assert result is not None
    mag_hi, phase_hi = result
    # 3 decades past the pole (|H| ~ |p|/f there): -60dB down from DC, phase -> -90
    assert mag_hi[0] == pytest.approx(dc_gain_db - 60.0, abs=0.1)
    assert phase_hi[0] == pytest.approx(-90.0, abs=0.2)


def test_pz_synthesize_bode_none_without_poles_or_at_a_dc_cancellation() -> None:
    assert analysis._pz_synthesize_bode([], [], 40.0, [1e6]) is None
    # a zero sitting exactly at s=0 cancels the DC response -- nothing to scale
    poles = [(1, -1.0e6, 0.0)]
    zeros = [(1, 0.0, 0.0)]
    assert analysis._pz_synthesize_bode(poles, zeros, 40.0, [1e6]) is None


def test_pz_bode_freqs_spans_two_decades_below_to_one_above() -> None:
    points = [(1, -1.0e6, 0.0), (2, -1.0e9, 0.0)]
    freqs = analysis._pz_bode_freqs(points)
    assert freqs == sorted(freqs)
    assert freqs[0] <= 1.0e6 / 100.0 * 1.01  # ~2 decades below the smallest
    assert freqs[-1] >= 1.0e9 * 10.0 * 0.99  # ~1 decade above the largest
    assert analysis._pz_bode_freqs([]) == []  # no poles/zeros -> no sweep


def test_pz_bode_reconstructed_figure(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    # `_make_run`'s own trials data (gbw rising, gain >= 40 from trial 4 on,
    # power always feasible) makes trial 8 the incumbent -- max gbw among the
    # feasible ones -- with gain=44 there; a "gain" column in the diagnostics
    # rows below would be stripped by `diagnostics_frame()` anyway (it's an
    # outcome_constraint name), so the real trials-table value is what counts.
    _write_diagnostics_parquet(d, {
        i: {
            "pole_1_re_hz": -3.0e7, "pole_1_im_hz": 0.0,
            "pole_2_re_hz": -7.5e8, "pole_2_im_hz": 0.0,
            "zero_1_re_hz": -1.5e8, "zero_1_im_hz": 0.0,
        }
        for i in range(9)
    })
    run = analysis.load_run(d)
    assert run.best_trial_index == 8
    fig = analysis.pz_bode_reconstructed(run)
    assert isinstance(fig, go.Figure)
    names = [tr.name for tr in fig.data]
    assert names == ["|H(jw)|", "angle H(jw)"]
    mag, phase = fig.data
    assert len(mag.x) == len(mag.y) == len(phase.y) > 0
    # DC end of the sweep reads back near the incumbent's own `gain` (44 dB)
    assert mag.y[0] == pytest.approx(44.0, abs=1.0)
    assert fig.layout.xaxis.type == "log" and fig.layout.xaxis2.type == "log"


def test_pz_bode_reconstructed_note_without_incumbent_or_pz_data(tmp_path: Path) -> None:
    # no pz diagnostics at all
    fig = analysis.pz_bode_reconstructed(analysis.load_run(_make_run(tmp_path)))
    assert any(a.text == "no pz diagnostics logged for this run" for a in fig.layout.annotations)

    # pz data present, but every trial is infeasible -- no incumbent to anchor to
    d = _make_run(tmp_path, name="ota5t_gbw_20260101-000099")
    trials = pd.read_parquet(d / "trials.parquet")
    trials["gain"] = 10.0  # manifest requires gain >= 40 -- nothing is feasible
    trials.to_parquet(d / "trials.parquet")
    _write_diagnostics_parquet(d, {
        i: {
            "gbw": 1e7, "gain": 10.0, "power": 1e-4,
            "pole_1_re_hz": -3.0e7, "pole_1_im_hz": 0.0,
            "pole_2_re_hz": -7.5e8, "pole_2_im_hz": 0.0,
            "zero_1_re_hz": -1.5e8, "zero_1_im_hz": 0.0,
        }
        for i in range(9)
    })
    fig2 = analysis.pz_bode_reconstructed(analysis.load_run(d))
    assert any(a.text == "no feasible incumbent yet" for a in fig2.layout.annotations)


def test_diagnostics_graceful_without_tb(tmp_path: Path) -> None:
    run = analysis.load_run(_make_run(tmp_path))
    assert run.incumbent_diagnostics() == {}
    assert run.device_diagnostics().empty
    assert list(run.device_diagnostics().columns) == ["device", "region", "sat_margin", "gm/ID"]


def test_best_table(tmp_path: Path) -> None:
    bt = analysis.load_run(_make_run(tmp_path)).best_table()
    assert set(bt["name"]) == {"w_dp", "l_dp", "gbw", "gain", "power"}
    assert bt.loc[bt["name"] == "gbw", "kind"].item() == "obj"     # the objective row
    assert bt.loc[bt["name"] == "w_dp", "value"].item() == 9.0
    assert list(bt.columns) == ["kind", "name", "value"]


def test_best_table_includes_netlist_sizing_and_measured(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    best = yaml.safe_load((d / "best.yaml").read_text())
    best["netlist_parameters"] = {"n_dp": 9, "w_dp": 1.0, "l_dp": 0.5}
    best["measured"] = {"gbw": 8.4e7, "gain": 44.0, "power": 6e-4, "n_saturated": 4.0}
    (d / "best.yaml").write_text(yaml.safe_dump(best))

    bt = analysis.load_run(d).best_table()
    assert set(bt.loc[bt["kind"] == "netlist", "name"]) == {"n_dp", "w_dp", "l_dp"}
    # `measured` rows are the obj + constraints only, not every diagnostic
    assert set(bt.loc[bt["kind"] == "measured", "name"]) == {"gbw", "gain", "power"}
    assert bt.loc[(bt["kind"] == "measured") & (bt["name"] == "gbw"), "value"].item() == 8.4e7


def test_best_table_include_diagnostics_widens_the_measured_rows(tmp_path: Path) -> None:
    """`include_diagnostics=True` (compare.py's own use) also keeps
    `extra_metric_names` (n_saturated here) in the `measured` rows -- the
    default (tested above) stays obj+constraints-only so a single-run view
    isn't flooded."""
    d = _make_run(tmp_path)
    # extra_metric_names reads diagnostics.parquet (or trials.jsonl live),
    # not trials.parquet -- see diagnostics_frame's own docstring.
    pd.DataFrame({"trial_index": range(10), "n_saturated": [4.0] * 9 + [None]}).to_parquet(
        d / "diagnostics.parquet"
    )
    best = yaml.safe_load((d / "best.yaml").read_text())
    best["measured"] = {"gbw": 8.4e7, "gain": 44.0, "power": 6e-4, "n_saturated": 4.0}
    (d / "best.yaml").write_text(yaml.safe_dump(best))

    run = analysis.load_run(d)
    assert "n_saturated" in run.extra_metric_names  # precondition for this test to mean anything

    bt = run.best_table(include_diagnostics=True)
    assert set(bt.loc[bt["kind"] == "measured", "name"]) == {"gbw", "gain", "power", "n_saturated"}
    assert bt.loc[(bt["kind"] == "measured") & (bt["name"] == "n_saturated"), "value"].item() == 4.0


def test_multi_objective_run_pareto_table(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    (d / "manifest.json").write_text(json.dumps({
        "run_name": d.name, "objective": "gbw, -1 * power", "multi_objective": True,
        "objectives": [{"metric": "gbw", "maximize": True},
                       {"metric": "power", "maximize": False}],
        "outcome_constraints": ["gain >= 40"],
    }))
    (d / "best.yaml").write_text(yaml.safe_dump({
        "objectives": ["gbw", "power"],
        "pareto": [
            {"parameters": {"w_dp": 3.0}, "metrics": {"gbw": [5e7, 0], "power": [2e-4, 0]},
             "measured": {"gbw": 4.9e7, "power": 2.1e-4}},
            {"parameters": {"w_dp": 9.0}, "metrics": {"gbw": [9e7, 0], "power": [8e-4, 0]}},
        ],
    }))
    run = analysis.load_run(d)

    assert run.is_moo and run.obj_metrics == ["gbw", "power"]
    assert run.obj_metric == "gbw"                       # first, for the legacy path
    assert run.best_table().empty                        # single-best table N/A for MOO

    pt = run.pareto_table()
    assert list(pt.columns) == ["point", "gbw", "power"] and len(pt) == 2
    assert pt.loc[0, "gbw"] == 4.9e7                     # measured wins over the GP mean
    assert pt.loc[1, "gbw"] == 9e7                       # falls back to the prediction


def test_progress_figures_cover_every_objective_for_a_moo_run(tmp_path: Path) -> None:
    """`objective_over_time` / `convergence` show one panel/line per objective
    on a multi-objective run -- not just the first."""
    d = _make_run(tmp_path)
    (d / "manifest.json").write_text(json.dumps({
        "run_name": d.name, "objective": "gbw, -1 * power", "multi_objective": True,
        "objectives": [{"metric": "gbw", "maximize": True},
                       {"metric": "power", "maximize": False}],
        "outcome_constraints": ["gain >= 40"], "survey_n": 5,
    }))
    run = analysis.load_run(d)

    ot = analysis.objective_over_time(run)
    titles = [a.text for a in ot.layout.annotations if a.text]
    assert any("gbw" in x for x in titles) and any("power" in x for x in titles)
    yaxes = [k for k in ot.layout.to_plotly_json() if k.startswith("yaxis")]
    assert len(yaxes) == 2  # one panel per objective

    cv = analysis.convergence(run)
    assert {tr.name for tr in cv.data} == {"gbw", "power"}

    # a single single-objective run shows the raw feasible/infeasible points
    # too, not just the run name as one bare line (that's the multi-run form)
    solo = analysis.load_run(_make_run(tmp_path, name="ota5t_gbw_solo"))
    assert {tr.name for tr in analysis.convergence(solo).data} == {
        "feasible", "infeasible", "best feasible",
    }
    assert {tr.name for tr in analysis.convergence([solo, run]).data} == {
        "ota5t_gbw_solo", run.name,
    }


def test_parallel_coordinates_is_parcoords_with_fade(tmp_path: Path) -> None:
    run = analysis.load_run(_make_run(tmp_path))
    fig = analysis.parallel_coordinates(run)
    (trace,) = fig.data
    assert trace.type == "parcoords"
    labels = [d.label for d in trace.dimensions]
    assert "w_dp" in labels and run.obj_metric in labels
    assert trace.unselected.line.color == analysis.NEUTRAL  # brushed-out lines fade


def test_acqf_slices_concats_snapshots(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    sl = d / "acqf" / "slices"
    sl.mkdir(parents=True)
    for snap in (5, 12):
        pd.DataFrame({
            "param": ["w_dp"] * 3, "metric": ["gbw"] * 3, "grid_i": [0, 1, 2],
            "x": [1.0, 2.0, 3.0], "mean": [1e7, 2e7, 3e7],
            "sigma": [1e6, 1e6, 1e6], "acqf": [0.1, 0.2, 0.3],
        }).to_parquet(sl / f"{snap:04d}.parquet")
    (d / "acqf" / "contour" / "w_dp__l_dp").mkdir(parents=True)
    pd.DataFrame(
        {"cell": [0], "x": [0.0], "y": [0.0], "mean": [1e7], "feas_prob": [0.9]}
    ).to_parquet(d / "acqf" / "contour" / "w_dp__l_dp" / "0012.parquet")
    (d / "acqf" / "meta.json").write_text(
        json.dumps({"obj_metric": "gbw", "contours": [["w_dp", "l_dp"]]})
    )

    run = analysis.load_run(d)
    df = run.acqf_slices()
    assert sorted(df["snapshot"].unique()) == [5, 12]
    assert len(df) == 6
    cf = run.acqf_contour_frames()
    assert cf["snapshot"].tolist() == [12] and cf["xp"].tolist() == ["w_dp"]
    assert run.acqf_contour_pairs() == [("w_dp", "l_dp")]
    assert run.acqf_meta["obj_metric"] == "gbw"

    empty = analysis.load_run(_make_run(tmp_path, name="ota5t_gbw_x"))
    assert empty.acqf_slices().empty and empty.acqf_meta == {}


def test_load_run_from_jsonl(tmp_path: Path) -> None:
    d = tmp_path / "booth_booth_20260101-000000"
    d.mkdir()
    rows = [
        {"trial_index": i, "trial_status": "COMPLETED", "generation_node": "MBM",
         "x1": float(i), "x2": float(-i), "booth": float(i * i), "g": 1.0,
         "sim_s": 0.1, "bo_s": 0.2, "ask_s": 0.15, "tell_s": 0.05}
        for i in range(4)
    ]
    (d / "trials.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + '\n{"trial_index": 4, "trunc'  # truncated
    )
    # No manifest.json -- it is finalize-only. status.json alone must let the
    # analysis layer resolve the (here negated -> minimize) objective, the
    # constraints, the searched parameters, and the survey split.
    (d / "status.json").write_text(json.dumps({
        "state": "running", "trials_planned": 10, "survey_n": 2,
        "objective": "-1 * booth", "outcome_constraints": ["g >= 0.0"],
        "parameters": [
            {"name": "x1", "bounds": [-10.0, 10.0], "scaling": None},
            {"name": "x2", "bounds": [-10.0, 10.0], "scaling": None},
        ],
    }))

    assert not (d / "manifest.json").exists()  # genuinely finalize-less
    run = analysis.load_run(d)
    assert run.state == "running"
    assert run.obj_metric == "booth" and run.maximize is False
    assert run.survey_n == 2
    assert list(run.constraints) == ["g"]
    assert run.param_names == ["x1", "x2"]
    assert set(run.metric_names) == {"booth", "g"}
    assert run.feasible_mask().tolist() == [True, True, True, True]
    assert run.running_best().tolist() == [0.0, 0.0, 0.0, 0.0]  # cummin of i*i
    assert len(run.trials) == 4 and run.trials["trial_index"].tolist() == [0, 1, 2, 3]
    assert list(run.timing_frame().columns) == ["trial_index", "sim_s", "bo_s", "ask_s", "tell_s"]
    assert isinstance(analysis.convergence([run]), go.Figure)
    assert isinstance(analysis.objective_over_time(run), go.Figure)
    assert isinstance(analysis.timing(run), go.Figure)


def test_timing_frame_reads_the_journal_even_for_a_finalized_run(tmp_path: Path) -> None:
    """Ax's `client.summarize()` parquet has no per-trial timings -- once a run
    finalizes, `timing_frame` must still find them in `trials.jsonl`."""
    d = _make_run(tmp_path)  # writes trials.parquet (no *_s columns)
    (d / "trials.jsonl").write_text("\n".join(
        json.dumps({"trial_index": i, "trial_status": "COMPLETED", "generation_node": "MBM",
                    "gbw": 1e7, "sim_s": 5.0 + i, "bo_s": 2.0, "ask_s": 1.5, "tell_s": 0.1})
        for i in range(9)
    ) + "\n")
    run = analysis.load_run(d)
    assert "sim_s" not in run.trials.columns          # loaded from parquet
    tf = run.timing_frame()
    assert list(tf.columns) == ["trial_index", "sim_s", "bo_s", "ask_s", "tell_s"]
    assert len(tf) == 9 and tf["sim_s"].iloc[3] == 8.0
    assert len(analysis.timing(run).data) == 3        # sim / BO / ask traces


def test_timing_includes_journaled_stage_columns(tmp_path: Path) -> None:
    """Per-stage columns (spectre_s, psf_parse_s, ...) ride along in
    timing_frame and get their own traces; stay out of the metric list."""
    d = _make_run(tmp_path)
    (d / "trials.jsonl").write_text("\n".join(
        json.dumps({"trial_index": i, "trial_status": "COMPLETED", "generation_node": "MBM",
                    "gbw": 1e7, "sim_s": 5.0, "bo_s": 2.0, "ask_s": 1.5, "tell_s": 0.1,
                    "spectre_s": 18.0, "psf_parse_s": 0.4, "extract_s": 0.001})
        for i in range(9)
    ) + "\n")
    run = analysis.load_run(d)
    tf = run.timing_frame()
    assert {"spectre_s", "psf_parse_s", "extract_s"} <= set(tf.columns)
    assert len(analysis.timing(run).data) == 6        # sim / BO / ask + 3 stages
    assert "spectre_s" not in run.metric_names


def test_survey_marker(tmp_path: Path) -> None:
    """Trial-indexed figures get a vertical line at the survey -> BO handoff
    (fixture has survey_n=5); none when the run had no survey."""
    run = analysis.load_run(_make_run(tmp_path))  # survey_n = 5
    assert run.survey_n == 5
    for fn in (analysis.objective_over_time, analysis.feasibility,
               analysis.parameter_traces, analysis.incumbent_path):
        vlines = [s for s in fn(run).layout.shapes if s.x0 == s.x1]
        assert vlines and vlines[0].x0 == 4.5, fn.__name__

    d = _make_run(tmp_path, name="ota5t_gbw_20260101-000009")
    d.joinpath("manifest.json").write_text(json.dumps({"objective": "gbw", "survey_n": 0}))
    no_survey = analysis.load_run(d)
    assert not [s for s in analysis.objective_over_time(no_survey).layout.shapes if s.x0 == s.x1]


def test_parameter_traces_is_readable_small_multiples(tmp_path: Path) -> None:
    """Each searched parameter gets its own panel on its own real y-axis (log
    where the param is log-scaled) -- not one normalised spaghetti overlay --
    plus one invisible full-height trace whose hover lists every value."""
    run = analysis.load_run(_make_run(tmp_path))  # w_dp, l_dp -- both log-scaled
    fig = analysis.parameter_traces(run)

    assert len(fig.data) == 2                                   # one panel per param
    assert fig.data[0].yaxis == "y" and fig.data[1].yaxis == "y2"
    assert fig.layout.yaxis.type == "log" and fig.layout.yaxis2.type == "log"
    assert "fraction of search range" not in (fig.layout.yaxis.title.text or "")
    # every panel's trace lists every parameter (col 0 of customdata = trial
    # index), each row chipped in that parameter's own line colour
    for tr in fig.data:
        assert "w_dp = %{customdata[1]" in tr.hovertemplate
        assert "l_dp = %{customdata[2]" in tr.hovertemplate
        assert f'<span style="color:{analysis.COLORWAY[0]}">' in tr.hovertemplate
        assert tr.customdata[0][0] == 0 and tr.customdata[3][0] == 3
    assert fig.data[0].line.color == analysis.COLORWAY[0]
    assert fig.data[1].line.color == analysis.COLORWAY[1]
    assert fig.layout.hovermode == "x"                          # no auto swatch line

    # the survey rule spans the whole figure (paper-referenced), not just w_dp
    (survey,) = [s for s in fig.layout.shapes if s.x0 == s.x1 and s.yref == "paper"]
    assert survey.x0 == run.survey_n - 0.5
    # a shared x with an across-spike lines every panel up on hover
    assert fig.layout.xaxis.spikemode == "across"
    assert fig.layout.height == analysis._PARAM_ROW_H * 2 + 70

    # incumbent_path shares the layout, drawn as step lines
    inc = analysis.incumbent_path(run)
    assert len(inc.data) == 2 and inc.data[0].mode == "lines"


@pytest.mark.parametrize("fn", SINGLE_RUN_FIGURES, ids=lambda f: f.__name__)
def test_figures_degrade_without_objective(tmp_path: Path, fn) -> None:
    """A pre-manifest run with no objective override must give placeholder
    figures, never a traceback."""
    d = _make_run(tmp_path, name="ota5t_20260101-000000")
    (d / "manifest.json").unlink()
    (d / "best.yaml").unlink()
    run = analysis.load_run(d)
    assert not run.objective_known
    assert isinstance(fn(run), go.Figure)  # no exception


def test_convergence_shows_the_raw_feasible_and_infeasible_points(tmp_path: Path) -> None:
    """A single, single-objective run's Convergence panel plots every trial
    (feasible / infeasible), not just the running-best line -- so it doubles
    as "convergence over feasible and infeasible points"."""
    run = analysis.load_run(_make_run(tmp_path))
    fig = analysis.convergence(run)
    by_name = {tr.name: tr for tr in fig.data}
    assert set(by_name) == {"feasible", "infeasible", "best feasible"}

    feas = run.feasible_mask()
    m = run.obj_metric
    assert len(by_name["feasible"].x) == int(feas.sum())
    assert len(by_name["infeasible"].x) == int((~feas & run.trials[m].notna()).sum())
    assert by_name["best feasible"].line.color == analysis.INCUMBENT
    assert by_name["feasible"].marker.color == analysis.FEASIBLE


def test_convergence_x_is_trial_index_not_a_completed_evaluation_count(tmp_path: Path) -> None:
    """An abandoned trial (fixture's trial_index 9 -- see `_make_run`) must
    leave a gap at its own slot, not compress every later trial's x
    leftward -- otherwise two runs with different abandon rates land at
    different real trial positions for the same x, which is exactly what
    skews multi-run comparison."""
    run = analysis.load_run(_make_run(tmp_path))
    fig = analysis.convergence(run)
    by_name = {tr.name: tr for tr in fig.data}

    assert list(by_name["best feasible"].x) == list(range(10))  # spans the full budget
    assert 9 not in by_name["feasible"].x and 9 not in by_name["infeasible"].x


def test_multi_run_and_tradeoffs(tmp_path: Path) -> None:
    runs = [
        analysis.load_run(_make_run(tmp_path, name=f"ota5t_gbw_2026010{i}-000000"))
        for i in (1, 2)
    ]
    assert isinstance(analysis.convergence(runs), go.Figure)
    fig = analysis.tradeoffs(runs[0], "gain", "gbw", "power")
    assert isinstance(fig, go.Figure) and len(fig.data) >= 1


def test_batch_dash_differentiates_runs_by_batch(tmp_path: Path) -> None:
    """Comparing across a `--repeat N` batch -- or two -- gives each batch's
    runs their own line dash (batch 1 solid, batch 2 dashed, ...) so
    overlapping lines stay tellable apart once color alone gets crowded.
    Runs sharing a `batch_id` draw with the same dash; a run with no
    `batch_id` is its own singleton group. Only one group present (a single
    batch, or every run standalone) -> everything stays solid, same as
    before this existed."""

    def _batched(name: str, batch_id: str | None) -> Path:
        d = _make_run(tmp_path, name=name)
        if batch_id is not None:
            manifest = json.loads((d / "manifest.json").read_text())
            manifest["batch_id"] = batch_id
            (d / "manifest.json").write_text(json.dumps(manifest))
        return d

    a1 = analysis.load_run(_batched("ota5t_gbw_20260101-000001", "batch-1"))
    a2 = analysis.load_run(_batched("ota5t_gbw_20260101-000002", "batch-1"))
    b1 = analysis.load_run(_batched("ota5t_gbw_20260101-000003", "batch-2"))
    solo = analysis.load_run(_batched("ota5t_gbw_20260101-000004", None))

    assert a1.batch_id == "batch-1"
    assert solo.batch_id is None

    dash = analysis._batch_dash([a1, a2, b1, solo])
    assert dash[a1.name] == dash[a2.name] == "solid"  # first-seen batch
    assert dash[b1.name] == "dash"                    # second-seen batch
    assert dash[solo.name] == "dot"                   # third group: no batch_id

    # exercised end-to-end on an actual multi-run figure, not just the helper
    fig = analysis.convergence([a1, a2, b1, solo])
    by_name = {tr.name: tr for tr in fig.data}
    assert by_name[a1.name].line.dash == by_name[a2.name].line.dash == "solid"
    assert by_name[b1.name].line.dash == "dash"

    # a single batch (or none at all) -> no dash differentiation
    assert set(analysis._batch_dash([a1, a2]).values()) == {"solid"}
    assert set(analysis._batch_dash([solo, solo]).values()) == {"solid"}


def test_incumbent_metric_of_tracks_the_running_best_objectives_own_reading(
    tmp_path: Path,
) -> None:
    """`_incumbent_metric_of` -- what a chosen metric read at whichever
    trial was the running-best-feasible-objective so far. Fixture: `gbw`
    (the objective, maximized) rises monotonically with trial_index, and
    `gain >= 40` only from trial 4 on -- so the incumbent is undefined for
    trials 0-3 (never yet feasible), then updates every trial from 4 to 8
    (gbw keeps climbing), then holds at trial 8's value for the abandoned
    trial 9."""
    run = analysis.load_run(_make_run(tmp_path))
    inc = analysis._incumbent_metric_of(run, "gain")
    assert inc is not None
    assert list(inc[:4].isna()) == [True] * 4
    assert list(inc[4:]) == [40.0, 41.0, 42.0, 43.0, 44.0, 44.0]

    assert analysis._incumbent_metric_of(run, "does_not_exist") is None


def test_metric_over_trials_compare(tmp_path: Path) -> None:
    """The constraint/diagnostic sibling of `convergence` -- a chosen
    metric's raw value against trial_index plus its incumbent path, one
    pair of traces per run, skipping any run that never measured it rather
    than erroring or drawing a broken trace."""
    runs = [
        analysis.load_run(_make_run(tmp_path, name=f"ota5t_gbw_2026010{i}-000000"))
        for i in (1, 2)
    ]
    fig = analysis.metric_over_trials_compare(runs, "gain")
    names = {tr.name for tr in fig.data}
    assert names == {r.name for r in runs} | {f"{r.name} (incumbent)" for r in runs}
    # raw trace (added first per run) is unchanged: every trial's own reading
    raw = next(tr for tr in fig.data if tr.name == runs[0].name)
    assert list(raw.x) == list(range(10))
    assert list(raw.y)[:-1] == runs[0].trials["gain"].tolist()[:-1]  # last is NaN
    # incumbent trace shares the raw trace's color and legend group, so
    # toggling one run's legend entry hides both
    inc = next(tr for tr in fig.data if tr.name == f"{runs[0].name} (incumbent)")
    assert inc.legendgroup == raw.legendgroup == runs[0].name
    assert inc.line.color == raw.marker.color
    assert inc.showlegend is False

    # a metric neither run measured -> a "no data" note, not an empty/broken figure
    none_fig = analysis.metric_over_trials_compare(runs, "does_not_exist")
    assert not none_fig.data
    assert none_fig.layout.annotations[0].text

    # add a diagnostic to only one of the two runs
    pd.DataFrame({"trial_index": range(10), "cmrr_db": 30.0}).to_parquet(
        runs[1].dir / "diagnostics.parquet"
    )
    only_one = analysis.load_run(runs[1].dir)
    mixed_fig = analysis.metric_over_trials_compare([runs[0], only_one], "cmrr_db")
    mixed_names = {tr.name for tr in mixed_fig.data}
    assert mixed_names == {only_one.name, f"{only_one.name} (incumbent)"}  # runs[0] skipped


def test_objective_distribution_and_sensitivity_compare(tmp_path: Path) -> None:
    """The compare page's "further analysis" figures: a feasible-objective
    box per run, and a grouped |Spearman rho| bar per run."""
    runs = [
        analysis.load_run(_make_run(tmp_path, name=f"ota5t_gbw_2026010{i}-000000"))
        for i in (1, 2)
    ]

    od = analysis.objective_distribution_compare(runs)
    assert {tr.name for tr in od.data} == {r.name for r in runs}
    assert all(tr.type == "box" for tr in od.data)
    assert len(od.data[0].y) == int(runs[0].feasible_mask().sum())

    sc = analysis.sensitivity_compare(runs)
    assert {tr.name for tr in sc.data} == {r.name for r in runs}
    assert all(tr.type == "bar" for tr in sc.data)
    assert set(sc.data[0].x) == set(runs[0].param_names)

    # single-run form works too (used nowhere on the board, but shouldn't raise)
    assert isinstance(analysis.objective_distribution_compare(runs[0]), go.Figure)
    assert isinstance(analysis.sensitivity_compare(runs[0]), go.Figure)

    # mixed objectives across the compared runs -> box names spell out which
    # metric each run is on, rather than implying one shared axis
    other = analysis.load_run(_make_run(tmp_path, name="ota5t_power"), objective="power")
    mixed = analysis.objective_distribution_compare([runs[0], other])
    assert {tr.name for tr in mixed.data} == {
        f"{runs[0].name} ({runs[0].obj_metric})", f"{other.name} ({other.obj_metric})",
    }

    # a run whose declared objective metric was never actually recorded (e.g.
    # a zero-trial run) must not crash the concat that decides log/linear
    ghost = analysis.load_run(_make_run(tmp_path, name="ota5t_ghost"), objective="no_such_metric")
    fig = analysis.objective_distribution_compare([ghost])
    assert isinstance(fig, go.Figure) and not fig.data


def test_highlight_marks_selected_trial(tmp_path: Path) -> None:
    """The optional `highlight=<trial_index>` kwarg marks that trial: a dashed
    vertical rule on trial-indexed figures, an open ring on metric-space
    scatters. Absent / unknown -> no extra mark."""
    run = analysis.load_run(_make_run(tmp_path))

    base = analysis.objective_over_time(run)
    marked = analysis.objective_over_time(run, highlight=3)
    base_vlines = [s for s in base.layout.shapes if s.x0 == s.x1]
    hl_vlines = [s for s in marked.layout.shapes if s.x0 == s.x1]
    assert len(hl_vlines) == len(base_vlines) + 1
    assert any(s.x0 == 3 for s in hl_vlines)

    # unknown trial index -> silently no-op
    unknown = analysis.objective_over_time(run, highlight=999)
    assert len(unknown.layout.shapes) == len(base.layout.shapes)

    # metric-space scatter -> an extra ring trace, not a vline
    tr_base = analysis.tradeoffs(run, "gain", "gbw")
    tr_hl = analysis.tradeoffs(run, "gain", "gbw", highlight=6)
    assert len(tr_hl.data) == len(tr_base.data) + 1
    ring = tr_hl.data[-1]
    assert ring.marker.symbol == "circle-open"

    # subplot figure (parameter_effects) accepts it without raising
    assert isinstance(analysis.parameter_effects(run, highlight=6), go.Figure)
    for fn in (analysis.timing, analysis.parameter_traces, analysis.incumbent_path,
               analysis.constraint_traces, analysis.diagnostics_over_trials):
        assert isinstance(fn(run, highlight=4), go.Figure)


def test_pareto_infers_direction(tmp_path: Path) -> None:
    run = analysis.load_run(_make_run(tmp_path))
    # gbw objective (maximise), power `<=` constraint (minimise)
    fig = analysis.pareto(run, "gbw", "power")
    assert isinstance(fig, go.Figure)
    front = next(tr for tr in fig.data if tr.name == "Pareto front")
    xs, ys = list(front.x), list(front.y)
    # gbw and power rise together in the fixture, so every feasible point is
    # non-dominated for (max gbw, min power) and the front is monotone
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    assert len(xs) == 5  # trials 4-8 clear gain >= 40
    assert all(ys[order[i]] <= ys[order[i + 1]] for i in range(len(order) - 1))


# ============================== plotly theme ==============================


def test_apply_theme_sets_the_bopac_template(tmp_path: Path) -> None:
    """`_engfmt` (via `apply_theme`) stamps the registered `bopac` template
    onto every figure -- the system-ui font stack, the validated dark colorway,
    and the dark-slate paper / plot grounds."""
    import plotly.io as pio

    assert "bopac" in pio.templates
    fig = analysis.objective_over_time(analysis.load_run(_make_run(tmp_path)))
    assert fig.layout.template.layout.font.family.startswith("system-ui")
    assert fig.layout.template.layout.colorway[0] == analysis.COLORWAY[0]
    # dark ground: paper is the slate shell, the plot area sits a touch above it
    assert fig.layout.template.layout.paper_bgcolor == analysis._PAPER
    assert fig.layout.template.layout.plot_bgcolor == analysis._SURFACE
    assert fig.layout.template.layout.hovermode == "closest"   # safe default
    assert fig.layout.hovermode == "x unified"                 # trial-indexed opt-in
    # a constant dark tooltip, so it doesn't flicker with the hovered trace colour
    assert fig.layout.template.layout.hoverlabel.bgcolor == analysis._PAPER
    assert analysis.tradeoffs(  # a metric-vs-metric scatter keeps "closest"
        analysis.load_run(_make_run(tmp_path, name="ota5t_gbw_t")), "gbw", "gain"
    ).layout.hovermode is None
    # applied per-figure, never as the global default
    assert pio.templates.default != "bopac"

    plain = analysis.apply_theme(go.Figure())
    assert plain.layout.template.layout.paper_bgcolor
    assert plain.layout.xaxis.tickformat == "~s"


# ============================== run_index =================================


def _fake_run_dir(
    root: Path, name: str, *, status: dict | None = None,
    manifest: dict | None = None, best: dict | None = None, jsonl: bool = False,
) -> Path:
    d = root / name
    d.mkdir(parents=True)
    if status is not None:
        (d / "status.json").write_text(json.dumps(status))
    if manifest is not None:
        (d / "manifest.json").write_text(json.dumps(manifest))
    if best is not None:
        (d / "best.yaml").write_text(yaml.safe_dump(best))
    if jsonl:
        (d / "trials.jsonl").write_text('{"trial_index": 0, "trial_status": "COMPLETED"}\n')
    return d


def test_run_index_columns_states_and_ordering(tmp_path: Path) -> None:
    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()
    res = tmp_path / "results"

    _fake_run_dir(
        res, "ota5t_gbw_20260101-000000",
        status={"state": "running", "started_at": "2026-01-01T00:00:00+00:00",
                "trials_planned": 40, "objective": "gbw", "problem": "ota5t"},
        jsonl=True,
    )
    _fake_run_dir(
        res, "ota5t_gbw_20260102-000000",
        status={"state": "finished", "started_at": "2026-01-02T00:00:00+00:00",
                "finished_at": "2026-01-02T01:00:00+00:00",
                "counts": {"completed": 18, "abandoned": 2},
                "timing_seconds": {"loop": 3600.0}},
        manifest={"problem": "ota5t", "objective": "-1 * power", "objective_metric": "power",
                  "maximize": False, "generation_strategy": "Sobol+MBM:logei", "trials": 20},
        best={"parameters": {"w": 1.0}, "metrics": {"power": [5e-4, 1e-9]}},
    )
    # under .trash/ -> must be skipped
    _fake_run_dir(res / ".trash", "ota5t_gbw_20251231-000000__x",
                  status={"state": "finished"}, manifest={"problem": "ota5t"})

    df = analysis.run_index(res)
    assert list(df.columns) == analysis._RUN_INDEX_COLS
    assert list(df["name"]) == [                      # newest started_at first
        "ota5t_gbw_20260102-000000", "ota5t_gbw_20260101-000000",
    ]
    assert set(df["state"]) == {"running", "finished"}

    fin = df[df["name"] == "ota5t_gbw_20260102-000000"].iloc[0]
    assert fin["goal"] == "min" and fin["trials_done"] == 20
    assert fin["wall_s"] == 3600.0
    assert fin["best_value"] == 5e-4          # [mean, sem] -> mean
    assert bool(fin["feasible"]) is True
    assert fin["gen_strategy"] == "Sobol+MBM:logei"

    run = df[df["name"] == "ota5t_gbw_20260101-000000"].iloc[0]
    assert run["trials_planned"] == 40
    assert pd.isna(run["best_value"]) and pd.isna(run["feasible"])
    assert run["trials_done"] == 1  # no counts yet -> counted from trials.jsonl


def test_run_index_surfaces_batch_id_from_status_and_manifest(tmp_path: Path) -> None:
    """`cli.py`'s `--repeat N` stamps `batch_id` into `status.json` (running)
    and `manifest.json` (finished) -- `run_index` needs to surface it either
    way so the board can group rows regardless of state. A standalone run
    (neither file has the key) reads back `NA`, not a crash."""
    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()
    res = tmp_path / "results"
    _fake_run_dir(
        res, "miller_fMax_a",
        status={"state": "running", "batch_id": "repeat_20260101-000000"},
        jsonl=True,
    )
    _fake_run_dir(
        res, "miller_fMax_b",
        status={"state": "finished"},
        manifest={"problem": "miller", "batch_id": "repeat_20260101-000000"},
    )
    _fake_run_dir(res, "miller_fMax_solo", status={"state": "finished"})

    df = analysis.run_index(res).set_index("name")
    assert df.loc["miller_fMax_a", "batch_id"] == "repeat_20260101-000000"
    assert df.loc["miller_fMax_b", "batch_id"] == "repeat_20260101-000000"
    assert pd.isna(df.loc["miller_fMax_solo", "batch_id"])


def test_run_index_best_value_prefers_the_real_measurement(tmp_path: Path) -> None:
    """`best.yaml`'s `metrics` is Ax's model-predicted mean/sem at the
    incumbent -- it can read meaningfully different from anything the run
    actually measured. `measured` (the incumbent trial's raw sim reading, only
    present since the diagnostics schema) is the real number and should win
    when both exist; a pre-diagnostics run with no `measured` block still
    falls back to the model mean."""
    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()
    res = tmp_path / "results"

    _fake_run_dir(
        res, "miller_gbw_new",
        status={"state": "finished", "started_at": "2026-01-02T00:00:00+00:00",
                "counts": {"completed": 1, "abandoned": 0}},
        manifest={"problem": "miller", "objective": "gbw", "objective_metric": "gbw",
                  "maximize": True},
        best={
            "parameters": {"w": 1.0},
            "metrics": {"gbw": [5.003e8, 4.4e14]},          # GP mean/sem: ~500M
            "measured": {"gbw": 5.402e8, "power": 4.5e-5},  # raw sim: ~540M
        },
    )
    _fake_run_dir(
        res, "miller_gbw_old",
        status={"state": "finished", "started_at": "2026-01-01T00:00:00+00:00",
                "counts": {"completed": 1, "abandoned": 0}},
        manifest={"problem": "miller", "objective": "gbw", "objective_metric": "gbw",
                  "maximize": True},
        best={"parameters": {"w": 1.0}, "metrics": {"gbw": [5.003e8, 4.4e14]}},
    )

    df = analysis.run_index(res).set_index("name")
    assert df.loc["miller_gbw_new", "best_value"] == pytest.approx(5.402e8)
    assert df.loc["miller_gbw_old", "best_value"] == pytest.approx(5.003e8)


def test_run_index_no_status_is_unknown_and_moo_best_value_na(tmp_path: Path) -> None:
    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()
    res = tmp_path / "results"
    _fake_run_dir(res, "booth_booth_x", jsonl=True)  # trials.jsonl only, no status
    _fake_run_dir(
        res, "ota5t_moo_x",
        status={"state": "finished", "started_at": "2026-03-01T00:00:00+00:00"},
        manifest={"problem": "ota5t", "objective": "gbw, -1 * power", "multi_objective": True},
        best={"pareto": [{"parameters": {"w": 1.0}, "metrics": {"gbw": [9e7, 0]}}]},
    )
    df = analysis.run_index(res).set_index("name")
    assert df.loc["booth_booth_x", "state"] == "unknown"
    assert bool(df.loc["ota5t_moo_x", "is_moo"])
    assert pd.isna(df.loc["ota5t_moo_x", "best_value"])   # Pareto run -> NA
    assert bool(df.loc["ota5t_moo_x", "feasible"]) is True  # non-empty pareto set


def test_run_index_is_mtime_cached(tmp_path: Path) -> None:
    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()
    res = tmp_path / "results"
    _fake_run_dir(res, "ota5t_gbw_x", status={"state": "running"}, jsonl=True)

    first = analysis.run_index(res)
    first["injected"] = 1                       # a caller mutating its copy
    again = analysis.run_index(res)
    assert "injected" not in again.columns      # cache handed back a fresh copy
    assert again.equals(analysis.run_index(res))
    assert analysis._RUN_INDEX_CACHE           # the per-dir row cache is populated


def _live_run(root: Path, name: str, *, pid: int | None = None, host: str | None = None,
              heartbeat_age_s: float | None = None, jsonl_age_s: float | None = 0.0,
              started: str = "2026-10-14T10:00:00+00:00") -> Path:
    """A `running` run directory with the signs of life given: a recorded pid / host, a
    heartbeat file and a journal of the given ages (None = the file does not exist)."""
    status: dict = {"state": "running", "started_at": started, "trials_planned": 40,
                    "objective": "gbw", "problem": "ota5t"}
    if pid is not None:
        status["pid"] = pid
        status["host"] = host if host is not None else socket.gethostname()
    d = _fake_run_dir(root, name, status=status, jsonl=jsonl_age_s is not None)
    for fname, age in (("heartbeat", heartbeat_age_s), ("trials.jsonl", jsonl_age_s)):
        if age is None:
            continue
        f = d / fname
        f.touch()
        os.utime(f, (time.time() - age, time.time() - age))
    return d


def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_run_index_calls_a_run_whose_process_is_gone_stale(tmp_path: Path) -> None:
    """A campaign killed hard never rewrites its `status.json`, which says `running` for ever
    (`results/miller_go_SettlingTime_20261014-135906`: pid dead, heartbeat a day old). The index
    must not list it as running. The run directory is only read."""
    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()
    res = tmp_path / "results"
    h = 3600.0
    _live_run(res, "dead_pid_same_host", pid=2_000_000_000, heartbeat_age_s=5.0)
    _live_run(res, "alive_pid_quiet_for_hours", pid=os.getpid(), heartbeat_age_s=30 * h)
    _live_run(res, "other_host_heartbeat_fresh", pid=4242, host="some-other-box",
              heartbeat_age_s=20.0)
    _live_run(res, "other_host_heartbeat_old", pid=4242, host="some-other-box",
              heartbeat_age_s=24 * h, jsonl_age_s=24 * h)
    _live_run(res, "no_pid_heartbeat_old", heartbeat_age_s=2 * h, jsonl_age_s=2 * h)
    _live_run(res, "no_pid_heartbeat_fresh", heartbeat_age_s=30.0)
    _live_run(res, "legacy_journal_30min", pid=1, host="some-other-box", jsonl_age_s=0.5 * h)
    _live_run(res, "legacy_journal_2h", pid=1, host="some-other-box", jsonl_age_s=2 * h)
    _live_run(res, "just_started", pid=1, host="some-other-box", jsonl_age_s=None)
    _fake_run_dir(res, "done", status={"state": "finished"}, manifest={"problem": "ota5t"})
    before = _snapshot(res)

    df = analysis.run_index(res).set_index("name")
    assert before == _snapshot(res)               # read-only: not a byte, not an mtime changed
    states = df["state"].to_dict()
    assert states == {
        "dead_pid_same_host": "stale",
        "alive_pid_quiet_for_hours": "running",   # a live pid on this host is authoritative
        "other_host_heartbeat_fresh": "running",
        "other_host_heartbeat_old": "stale",
        "no_pid_heartbeat_old": "stale",
        "no_pid_heartbeat_fresh": "running",
        "legacy_journal_30min": "running",        # no heartbeat file: an hour of allowance
        "legacy_journal_2h": "stale",
        "just_started": "running",                # neither file yet
        "done": "finished",
    }
    # a dead run's elapsed time is how long it lived, not how long ago it started
    row = df.loc["other_host_heartbeat_old"]
    start = pd.Timestamp("2026-10-14T10:00:00+00:00").timestamp()
    assert row["wall_s"] == pytest.approx(time.time() - 24 * h - start, abs=60)


def test_run_index_stale_check_is_not_stuck_in_the_row_cache(tmp_path: Path) -> None:
    """The row cache is keyed on the mtimes of status / manifest / best / trials; the
    heartbeat is none of them, and a dead run's files stop changing -- so the stale check
    has to run on every call, also when both caches hit."""
    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()
    res = tmp_path / "results"
    d = _live_run(res, "r", pid=4242, host="some-other-box", heartbeat_age_s=5.0,
                  jsonl_age_s=None)
    assert analysis.run_index(res)["state"].tolist() == ["running"]
    assert analysis._RUN_INDEX_DF_CACHE
    old = time.time() - 1200
    os.utime(d / "heartbeat", (old, old))           # the heartbeat stops
    assert analysis.run_index(res)["state"].tolist() == ["stale"]
    os.utime(d / "heartbeat", None)                 # it was only a long pause
    assert analysis.run_index(res)["state"].tolist() == ["running"]


def test_board_run_state_and_run_index_agree(tmp_path: Path) -> None:
    from bopac.board import data

    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()
    res = tmp_path / "results"
    _live_run(res, "a", pid=2_000_000_000, heartbeat_age_s=5.0)
    _live_run(res, "b", pid=os.getpid(), heartbeat_age_s=5.0)
    _live_run(res, "c", pid=1, host="some-other-box", heartbeat_age_s=3600.0, jsonl_age_s=3600.0)
    _live_run(res, "d", pid=1, host="some-other-box", heartbeat_age_s=1.0, jsonl_age_s=3600.0)
    df = analysis.run_index(res)
    assert {r.name: r.state for r in df.itertuples()} == {
        n: data.run_state(n, res) for n in "abcd"} == {
        "a": "stale", "b": "running", "c": "stale", "d": "running"}


# ============================== acqf figures ==============================


def _write_acqf(run_dir: Path, *, snaps=(3, 6), contour: bool = True) -> None:
    import numpy as np

    metrics = ["gbw", "gain", "power"]
    sl = run_dir / "acqf" / "slices"
    sl.mkdir(parents=True)
    for snap in snaps:
        rows = []
        for p in ("w_dp", "l_dp"):
            for i, x in enumerate(np.linspace(1.0, 10.0, 11)):
                ei = float(np.exp(-((x - 5) ** 2) / 4))
                rows += [
                    {"param": p, "metric": m, "grid_i": i, "x": float(x),
                     "mean": 1e7 * x, "sigma": 1e6, "acqf": ei}
                    for m in metrics
                ]
        pd.DataFrame(rows).to_parquet(sl / f"{snap:04d}.parquet")
    if contour:
        cd = run_dir / "acqf" / "contour" / "w_dp__l_dp"
        cd.mkdir(parents=True)
        gx, gy = np.meshgrid(np.linspace(1, 10, 11), np.linspace(0.2, 2, 11))
        for snap in snaps:
            pd.DataFrame({
                "cell": np.arange(gx.size, dtype="int32"),
                "x": gx.ravel(), "y": gy.ravel(),
                "mean": (gx * 1e7).ravel(), "feas_prob": np.clip((gx / 10).ravel(), 0, 1),
            }).to_parquet(cd / f"{snap:04d}.parquet")
    (run_dir / "acqf" / "meta.json").write_text(json.dumps({
        "grid": {"w_dp": {"lo": 1, "hi": 10, "log": False, "n": 11},
                 "l_dp": {"lo": 0.2, "hi": 2, "log": False, "n": 11}},
        "metrics": ["gbw", "gain", "power"],
        "constraints": [{"metric": "power", "op": "<=", "bound": 1e-3},
                        {"metric": "gain", "op": ">=", "bound": 40}],
        "obj_metric": "gbw", "maximize": True, "contours": [["w_dp", "l_dp"]],
    }))


def test_acqf_slice_static_and_animated(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    _write_acqf(d, snaps=(3, 6))
    run = analysis.load_run(d)

    static = analysis.acqf_slice(run, "w_dp", snapshot=6)
    assert isinstance(static, go.Figure)
    # 3 metric rows + the constrained-EI proxy row
    yaxes = [k for k in static.layout.to_plotly_json() if k.startswith("yaxis")]
    assert set(yaxes) == {"yaxis", "yaxis2", "yaxis3", "yaxis4"}
    assert not static.frames

    animated = analysis.acqf_slice(run, "w_dp")  # snapshot=None
    assert [f.name for f in animated.frames] == ["3", "6"]
    assert animated.layout.sliders and animated.layout.updatemenus

    note = analysis.acqf_slice(run, "not_a_param")
    assert any("no recorded GP-slice" in a.text for a in note.layout.annotations)


def test_acqf_contour_static_and_animated(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    _write_acqf(d, snaps=(3, 6))
    run = analysis.load_run(d)

    static = analysis.acqf_contour(run, snapshot=3)
    assert [t.type for t in static.data] == ["contour", "heatmap", "scatter", "scatter"]
    assert not static.frames

    animated = analysis.acqf_contour(run)
    assert [f.name for f in animated.frames] == ["3", "6"]
    assert animated.layout.sliders

    # an explicit pair selects the recorded pair; an unrecorded one -> a note
    assert isinstance(analysis.acqf_contour(run, pair=("w_dp", "l_dp")), go.Figure)
    miss = analysis.acqf_contour(run, pair=("w_dp", "nope"))
    assert any("no recorded contour" in a.text for a in miss.layout.annotations)


def test_acqf_figures_note_when_empty(tmp_path: Path) -> None:
    run = analysis.load_run(_make_run(tmp_path, name="ota5t_gbw_noacqf"))
    assert isinstance(analysis.acqf_slice(run, "w_dp"), go.Figure)
    assert any("no recorded" in a.text for a in analysis.acqf_slice(run, "w_dp").layout.annotations)
    assert any("no recorded contour" in a.text
               for a in analysis.acqf_contour(run).layout.annotations)


def test_acqf_contour_pairs_fall_back_to_the_dir_names(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    _write_acqf(d, snaps=(3,))
    meta = json.loads((d / "acqf" / "meta.json").read_text())
    del meta["contours"]  # meta gone -> still discoverable from acqf/contour/<x>__<y>/
    (d / "acqf" / "meta.json").write_text(json.dumps(meta))
    run = analysis.load_run(d)
    assert run.acqf_contour_pairs() == [("w_dp", "l_dp")]
    assert isinstance(analysis.acqf_contour(run, snapshot=3), go.Figure)


# -- floored placeholder ("unreliable") metrics --------------------------------

def _write_jsonl(run_dir: Path, rows: list[dict]) -> None:
    (run_dir / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_journalled_unreliable_metrics_are_masked_out_of_trials(tmp_path: Path) -> None:
    """A live run whose journal flags `fom` as a floor on trial 1 -> that
    cell reads NaN (not the placeholder 0.0), everything else is untouched."""
    d = tmp_path / "toy_osc_fom_20260101-000000"
    d.mkdir()
    _write_jsonl(d, [
        {"trial_index": 0, "trial_status": "COMPLETED", "fom": -180.0, "power": 1e-3},
        {"trial_index": 1, "trial_status": "COMPLETED", "fom": 0.0, "power": 2e-3,
         "unreliable_metrics": ["fom"]},
    ])
    run = analysis.load_run(d, objective="-1 * fom")
    assert run.unreliable == {1: {"fom"}}
    assert run.trials["fom"].iloc[0] == -180.0
    assert math.isnan(run.trials["fom"].iloc[1])
    assert run.trials["power"].tolist() == [1e-3, 2e-3]
    assert "unreliable_metrics" not in run.param_names
    assert run.best_trial_index == 0


def test_unreliable_mask_applies_to_finalized_parquet_and_diagnostics(tmp_path: Path) -> None:
    """Post-finalize the trial table is Ax's parquet (no flag column) and
    the extra metrics live in diagnostics.parquet -- both get masked from
    the journal's flags."""
    d = _make_run(tmp_path)
    _write_jsonl(d, [{"trial_index": 3, "trial_status": "COMPLETED",
                      "unreliable_metrics": ["gbw", "cmrr_db"]}])
    _write_diagnostics_parquet(d, {i: {"cmrr_db": float(i)} for i in range(10)})
    run = analysis.load_run(d)
    assert math.isnan(run.trials.loc[run.trials.trial_index == 3, "gbw"].iloc[0])
    assert run.trials["gbw"].notna().sum() == 8  # 9 completed, 1 masked
    diag = run.diagnostics_frame()
    assert math.isnan(diag.loc[diag.trial_index == 3, "cmrr_db"].iloc[0])
    assert diag["cmrr_db"].notna().sum() == 9


def test_unreliable_mask_rederived_for_runs_that_predate_the_journal_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An older run never journalled the flags -> they are re-derived from the
    registered problem class's `unreliable_metrics` (here a toy oscillator whose
    figure of merit is a floor whenever it did not oscillate)."""
    from bopac.problems import PROBLEMS
    from bopac.problems.booth import Booth

    class ToyOscillator(Booth):
        def unreliable_metrics(self, outputs: dict[str, float]) -> set[str]:
            return {"fom_10m_dbchz", "f_osc"} if outputs.get("osc_ok") == 0.0 else set()

    monkeypatch.setitem(PROBLEMS, "toy_osc", ToyOscillator)
    d = tmp_path / "toy_osc_fom_10m_dbchz_20260101-000000"
    d.mkdir()
    (d / "status.json").write_text(json.dumps({
        "state": "finished", "problem": "toy_osc", "objective": "-1 * fom_10m_dbchz",
    }))
    _write_jsonl(d, [
        {"trial_index": 0, "trial_status": "COMPLETED", "osc_ok": 1.0,
         "fom_10m_dbchz": -185.0, "log_f_osc": 23.2, "power_w": 1e-3},
        {"trial_index": 1, "trial_status": "COMPLETED", "osc_ok": 0.0,
         "fom_10m_dbchz": 0.0, "log_f_osc": 0.0, "power_w": 2e-3},
    ])
    run = analysis.load_run(d)
    assert run.unreliable[1] >= {"fom_10m_dbchz", "f_osc"}
    assert run.trials["fom_10m_dbchz"].isna().tolist() == [False, True]
    assert run.trials["power_w"].tolist() == [1e-3, 2e-3]


# -- model_uncertainty / lengthscales (bopac.optim.convergence columns) ------


def test_load_run_brings_back_conv_columns_for_a_finished_run(tmp_path: Path) -> None:
    """Ax's `client.summarize()` parquet has no `conv_*` columns -- `load_run`
    merges them back from `trials.jsonl`, same mechanism as `_DROPOUT_COLS`."""
    d = _make_run(tmp_path)  # writes trials.parquet with no conv_* columns
    _write_jsonl(d, [
        {"trial_index": i, "trial_status": "COMPLETED", "generation_node": "MBM",
         "gbw": 1e7, "conv_acq": -1.0 - 0.1 * i, "conv_sd_cand": 0.5, "conv_sd_mean": 0.6,
         "conv_space": "full", "conv_lengthscales": json.dumps({"w_dp": 0.3, "l_dp": 0.4}),
         "conv_eff_dim": 1.8}
        for i in range(9)
    ])
    run = analysis.load_run(d)
    assert "conv_acq" not in pd.read_parquet(d / "trials.parquet").columns
    for col in ("conv_acq", "conv_sd_cand", "conv_sd_mean", "conv_space",
                "conv_lengthscales", "conv_eff_dim"):
        assert col in run.trials.columns
    assert run.trials["conv_space"].iloc[0] == "full"
    assert json.loads(run.trials["conv_lengthscales"].iloc[0]) == {"w_dp": 0.3, "l_dp": 0.4}
    # conv_* never leaks into the generic diagnostics / extra-metric pickers
    assert not any(c.startswith("conv_") for c in run.diagnostics_frame().columns)
    assert not any(c.startswith("conv_") for c in run.extra_metric_names)


def test_model_uncertainty_renders_with_conv_columns(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    _write_jsonl(d, [
        {"trial_index": i, "trial_status": "COMPLETED", "generation_node": "MBM",
         "gbw": 1e7, "conv_acq": -1.0 - 0.1 * i, "conv_sd_cand": 0.5 / (i + 1),
         "conv_sd_mean": 0.6 / (i + 1), "conv_space": "full"}
        for i in range(9)
    ])
    run = analysis.load_run(d)
    fig = analysis.model_uncertainty(run)
    assert isinstance(fig, go.Figure) and len(fig.data) > 0
    assert "subspace" not in fig.layout.title.text


def test_model_uncertainty_notes_subspace_and_shows_truth_panels(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    _write_jsonl(d, [
        {"trial_index": i, "trial_status": "COMPLETED", "generation_node": "Dropout",
         "gbw": 1e7, "conv_acq": -1.0, "conv_sd_cand": 0.5, "conv_sd_mean": 0.6,
         "conv_space": "subspace", "conv_rmse_true": 0.2 + 0.01 * i, "conv_cover95": 0.9,
         "conv_rmse_true_near": 0.1, "conv_cover95_near": 0.95}
        for i in range(9)
    ])
    run = analysis.load_run(d)
    fig = analysis.model_uncertainty(run)
    assert "subspace" in fig.layout.title.text
    # 4 rows when truth columns are present: acq, sd, rmse, coverage
    rows = {tr.yaxis for tr in fig.data if tr.yaxis}
    assert len(rows) >= 3


def test_model_uncertainty_notes_missing_data_for_an_old_run(tmp_path: Path) -> None:
    d = _make_run(tmp_path)  # no trials.jsonl at all -> no conv_* columns anywhere
    run = analysis.load_run(d)
    fig = analysis.model_uncertainty(run)
    assert fig.layout.annotations and "no conv_*" in fig.layout.annotations[0].text


def test_lengthscales_renders_and_notes_missing_data(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    _write_jsonl(d, [
        {"trial_index": i, "trial_status": "COMPLETED", "generation_node": "MBM",
         "gbw": 1e7, "conv_lengthscales": json.dumps({"w_dp": 0.2 + 0.01 * i, "l_dp": 1.5}),
         "conv_eff_dim": 1.2}
        for i in range(9)
    ])
    run = analysis.load_run(d)
    fig = analysis.lengthscales(run)
    assert isinstance(fig, go.Figure) and len(fig.data) > 0

    d2 = _make_run(tmp_path, name="ota5t_gbw_20260101-000099")
    run2 = analysis.load_run(d2)
    fig2 = analysis.lengthscales(run2)
    assert fig2.layout.annotations and "no conv_lengthscales" in fig2.layout.annotations[0].text


def test_model_uncertainty_compare_aggregates_by_batch(tmp_path: Path) -> None:
    runs = []
    for batch in ("a", "b"):
        for seed in (0, 1):
            name = f"ota5t_gbw_2026010{seed}-{batch}00000"
            d = _make_run(tmp_path, name=name)
            (d / "manifest.json").write_text(json.dumps({
                **json.loads((d / "manifest.json").read_text()), "batch_id": batch,
            }))
            _write_jsonl(d, [
                {"trial_index": i, "trial_status": "COMPLETED", "generation_node": "MBM",
                 "gbw": 1e7, "conv_sd_mean": 0.5 / (i + 1), "conv_acq": -1.0 - i}
                for i in range(9)
            ])
            runs.append(analysis.load_run(d))
    fig = analysis.model_uncertainty_compare(runs)
    assert isinstance(fig, go.Figure) and len(fig.data) > 0


def test_model_uncertainty_compare_notes_missing_data(tmp_path: Path) -> None:
    run = analysis.load_run(_make_run(tmp_path))  # no conv_* columns
    fig = analysis.model_uncertainty_compare([run])
    assert fig.layout.annotations and "no conv_*" in fig.layout.annotations[0].text


def test_unlog_run_shows_log_metrics_on_raw_scale():
    import math

    import pandas as pd

    from bopac.analysis import unlog_run

    t = pd.DataFrame({"trial_index": [0, 1], "log_power": [math.log(1e-6), math.log(2e-5)],
                      "gain": [10.0, 40.0]})
    man = {"objective": "-1 * log_power", "objective_metric": "log_power",
           "outcome_constraints": ["log_power <= -11.512925", "gain >= 30"]}
    best = {"metrics": {"log_power": math.log(1e-6)}}
    t2, m2, b2, u2 = unlog_run(t, man, best, {0: {"log_power"}})
    assert list(t2.columns) == ["trial_index", "power", "gain"]
    assert abs(t2["power"][1] - 2e-5) < 1e-12
    assert m2["objective"] == "-1 * power" and m2["objective_metric"] == "power"
    assert m2["outcome_constraints"][0].startswith("power <= 1e-05")
    assert m2["outcome_constraints"][1] == "gain >= 30"
    assert b2 is not None
    assert abs(b2["metrics"]["power"] - 1e-6) < 1e-12 and u2 == {0: {"power"}}
    assert "log_power" in t.columns


# -- one-step prediction error (conv_pred) -----------------------------------


def _write_pred_run(tmp_path: Path, offset: float = 0.0) -> Path:
    """gbw = 1e7 * (i + 1), power = 1e-4 * (i + 1); the model "predicts" gbw exactly (+ `offset`
    in running-sd units is added by the caller) and log_power exactly."""
    import numpy as np

    d = _make_run(tmp_path)
    t = pd.read_parquet(d / "trials.parquet")
    _write_jsonl(d, [{
        "trial_index": i, "trial_status": "COMPLETED", "generation_node": "MBM",
        "conv_acq": -1.0, "conv_sd_cand": 0.5, "conv_sd_mean": 0.6, "conv_space": "full",
        "conv_pred": json.dumps({
            "gbw": [float(t["gbw"].iloc[i]) + offset, 1e6],
            "log_power": [float(np.log(t["power"].iloc[i])), 0.1],
        }),
    } for i in range(9)])
    return d


def test_prediction_error_frame_perfect_model_and_history(tmp_path: Path) -> None:
    run = analysis.load_run(_write_pred_run(tmp_path))
    pf = analysis.prediction_error_frame(run)
    assert {"gbw|nerr", "gbw|z", "log_power|nerr", "log_power|z"} <= set(pf.columns)
    late = pf[pf["trial_index"] >= 5]
    assert len(late) == 4 and late[["gbw|nerr", "log_power|nerr"]].abs().max().max() < 1e-9
    assert late[["gbw|z", "log_power|z"]].abs().max().max() < 1e-9
    early = pf[pf["trial_index"] < 5]
    assert early["gbw|nerr"].isna().all()           # fewer than 5 earlier observations


def test_prediction_error_frame_scales_the_error_by_the_running_sd(tmp_path: Path) -> None:
    import numpy as np

    off = 3e7
    run = analysis.load_run(_write_pred_run(tmp_path, offset=off))
    pf = analysis.prediction_error_frame(run).set_index("trial_index")
    obs = np.array([1e7 * (i + 1) for i in range(9)])
    i = 7
    assert pf.loc[i, "gbw|nerr"] == pytest.approx(-off / obs[:i].std())
    assert pf.loc[i, "gbw|z"] == pytest.approx(-off / 1e6)


def test_prediction_error_frame_empty_without_conv_pred(tmp_path: Path) -> None:
    run = analysis.load_run(_make_run(tmp_path))
    assert analysis.prediction_error_frame(run).empty


def test_model_uncertainty_adds_prediction_panels(tmp_path: Path) -> None:
    run = analysis.load_run(_write_pred_run(tmp_path, offset=1e7))
    fig = analysis.model_uncertainty(run)
    names = {tr.name for tr in fig.data}
    assert {"gbw", "log_power"} <= names
    titles = [a.text for a in fig.layout.annotations]
    assert any("one-step prediction RMSE" in t for t in titles)
    assert any("one-step coverage" in t for t in titles)

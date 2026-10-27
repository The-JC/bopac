"""Slice C board tests -- pure helpers + a Flask smoke test, no Selenium."""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path

import dash
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
import pytest
import yaml
from dash import dash_table, dcc, html

import bopac.board.app as board_app  # importing builds the one Dash app + registers pages
from bopac import analysis
from bopac.board import components, data
from bopac.board.pages import home, run

# --------------------------------------------------------------- fixtures

def _trials_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trial_index": range(6),
            "trial_status": ["COMPLETED"] * 6,
            "generation_node": [None] * 3 + ["MBM"] * 3,
            "gbw": [1e7 * (i + 1) for i in range(6)],
            "gain": [38 + i for i in range(6)],
            "power": [1e-4] * 6,
            "w_dp": [1.0 + i for i in range(6)],
            "l_dp": [0.2 + 0.1 * i for i in range(6)],
        }
    )


_MANIFEST = {
    "run_name": "x", "problem": "ota5t", "objective": "gbw", "objective_metric": "gbw",
    "maximize": True, "outcome_constraints": ["power <= 1e-3", "gain >= 40"],
    "parameters": [{"name": "w_dp", "bounds": [0.1, 100.0], "scaling": "log"},
                   {"name": "l_dp", "bounds": [0.02, 9.0], "scaling": "log"}],
    "survey_n": 3, "generation_strategy": "Sobol+MBM:logei",
    "timing_seconds": {"loop": 123.4},
}


def _finished_run(root: Path, name: str, *, batch_id: str | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    _trials_df().to_parquet(d / "trials.parquet")
    manifest = {**_MANIFEST, "run_name": name}
    if batch_id:
        manifest["batch_id"] = batch_id
    (d / "manifest.json").write_text(json.dumps(manifest))
    (d / "status.json").write_text(json.dumps({
        "state": "finished", "problem": "ota5t", "objective": "gbw",
        "started_at": "2026-01-02T00:00:00+00:00", "finished_at": "2026-01-02T01:00:00+00:00",
        "counts": {"completed": 6, "abandoned": 0}, "timing_seconds": {"loop": 123.4},
        "trials_planned": 6,
    }))
    (d / "best.yaml").write_text(yaml.safe_dump({
        "parameters": {"w_dp": 5.0, "l_dp": 0.5},
        "metrics": {"gbw": [6e7, 1e6], "gain": [43.0, 0.1], "power": [1e-4, 1e-9]},
    }))
    return d


def _running_run(root: Path, name: str, *, pid: int | None = None,
                 host: str | None = None, jsonl_age_s: float = 0.0,
                 batch_id: str | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    rows = [
        {"trial_index": i, "trial_status": "COMPLETED", "generation_node": "MBM",
         "gbw": 1e7 * (i + 1), "gain": 41 + i, "power": 1e-4,
         "w_dp": 1.0 + i, "l_dp": 0.3, "sim_s": 0.1, "bo_s": 0.2, "ask_s": 0.05, "tell_s": 0.05}
        for i in range(4)
    ]
    (d / "trials.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    status = {
        "state": "running", "problem": "ota5t", "objective": "gbw",
        "started_at": "2026-03-01T00:00:00+00:00", "trials_planned": 20, "survey_n": 2,
        "outcome_constraints": ["gain >= 40"],
        "parameters": [{"name": "w_dp", "bounds": [0.1, 100.0], "scaling": "log"},
                       {"name": "l_dp", "bounds": [0.02, 9.0], "scaling": None}],
        "pid": pid if pid is not None else os.getpid(),
        "host": host if host is not None else socket.gethostname(),
    }
    if batch_id:
        status["batch_id"] = batch_id
    (d / "status.json").write_text(json.dumps(status))
    if jsonl_age_s:
        old = time.time() - jsonl_age_s
        os.utime(d / "trials.jsonl", (old, old))
    return d


@pytest.fixture(autouse=True)
def _clear_caches():
    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()
    data._RUN_CACHE.clear()
    data._FIG_CACHE.clear()


# --------------------------------------------------------------- index / split

def test_index_and_running_finished_split(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "ota5t_gbw_20260102-000000")
    _running_run(res, "ota5t_gbw_20260301-000000")

    idx = home.annotate_state(data.get_index(res), res)
    running, finished = home.split_index(idx)
    assert list(running["name"]) == ["ota5t_gbw_20260301-000000"]
    assert list(finished["name"]) == ["ota5t_gbw_20260102-000000"]

    records = home.finished_table_records(finished)
    assert records and records[0]["name"] == "ota5t_gbw_20260102-000000"
    assert records[0]["wall_s"] == "0:02"            # 123.4 s -> h:mm
    assert records[0]["best_value"] == "60M"         # eng-formatted


def test_trash_excluded_from_index(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "keep_me")
    data.trash_run("keep_me", res)  # -> results/.trash/keep_me__<ts>
    _finished_run(res, "still_here")
    assert list(data.get_index(res)["name"]) == ["still_here"]


def test_search_filter(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "ota5t_gbw_a")
    m = _finished_run(res, "miller_pm_b")
    (m / "manifest.json").write_text(json.dumps({**_MANIFEST, "problem": "miller"}))
    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()

    idx = data.get_index(res)
    assert set(home.filter_index(idx, "miller")["name"]) == {"miller_pm_b"}
    assert set(home.filter_index(idx, "OTA5T")["name"]) == {"ota5t_gbw_a"}
    assert len(home.filter_index(idx, None)) == 2


# --------------------------------------------------------------- batch grouping

def test_group_by_batch_splits_grouped_and_solo_rows() -> None:
    df = pd.DataFrame({
        "name": ["a", "b", "c", "d"],
        "state": ["running"] * 4,
        "batch_id": ["repeat_1", "repeat_1", None, "repeat_2"],
    })
    batches, solo = home.group_by_batch(df)
    assert set(batches) == {"repeat_1", "repeat_2"}
    assert list(batches["repeat_1"]["name"]) == ["a", "b"]
    assert list(batches["repeat_2"]["name"]) == ["d"]
    assert list(solo["name"]) == ["c"]


def test_group_by_batch_is_a_no_op_without_the_column() -> None:
    """A run index built before `batch_id` existed (or an empty frame) --
    everything is `solo`, nothing raises."""
    df = pd.DataFrame({"name": ["a"], "state": ["running"]})
    batches, solo = home.group_by_batch(df)
    assert batches == {} and list(solo["name"]) == ["a"]


def test_build_running_section_nests_a_repeat_batch_under_one_header(tmp_path: Path) -> None:
    """Two `--repeat`-launched runs sharing a `batch_id` render as one
    collapsible group, not two flat cards -- a standalone run stays flat."""
    res = tmp_path / "results"
    _running_run(res, "miller_fMax_a", batch_id="repeat_20260101-000000")
    _running_run(res, "miller_fMax_b", batch_id="repeat_20260101-000000")
    _running_run(res, "miller_fMax_solo")

    idx = home.annotate_state(data.get_index(res), res)
    running, _finished = home.split_index(idx)
    section = home.build_running_section(running)

    assert section is not None
    assert section.children is not None
    details = [c for c in section.children if isinstance(c, html.Details)]
    cards = [c for c in section.children if isinstance(c, dbc.Card)]
    assert len(details) == 1
    assert len(cards) == 1  # the solo run, flat, same as before this feature
    summary = details[0].children[0]
    assert isinstance(summary, html.Summary)
    assert "repeat_20260101-000000" in summary.children
    assert "2 run(s)" in summary.children
    group_cards = details[0].children[1].children
    assert len(group_cards) == 2 and all(isinstance(c, dbc.Card) for c in group_cards)


def test_build_finished_section_nests_a_repeat_batch_under_one_collapsed_header(
    tmp_path: Path,
) -> None:
    """Two `--repeat`-launched finished runs sharing a `batch_id` render as
    one *collapsed* `html.Details` (unlike Running's open=True -- Finished
    history accumulates, so it starts closed) wrapping their own table, with
    the batch's overall best value in the header; a standalone finished run
    stays in the flat solo table."""
    res = tmp_path / "results"
    _finished_run(res, "miller_fMax_a", batch_id="repeat_20260101-000000")
    _finished_run(res, "miller_fMax_b", batch_id="repeat_20260101-000000")
    _finished_run(res, "miller_fMax_solo")

    idx = home.annotate_state(data.get_index(res), res)
    _running, finished = home.split_index(idx)
    section = home.build_finished_section(finished)

    details = [c for c in section.children if isinstance(c, html.Details)]
    tables = [c for c in section.children if isinstance(c, dash_table.DataTable)]
    assert len(details) == 1
    assert details[0].open is False
    assert len(tables) == 1  # the solo run's own flat catch-all table
    assert tables[0].id == {"kind": "finished-table", "group": ""}
    assert [r["name"] for r in tables[0].data] == ["miller_fMax_solo"]

    summary = details[0].children[0]
    assert isinstance(summary, html.Summary)
    assert "repeat_20260101-000000" in summary.children
    assert "2 run(s)" in summary.children
    assert "best" in summary.children  # gbw (maximize) -- every _finished_run's own best.yaml

    # a "view batch" link sits *outside* <summary> (a click inside it would
    # also toggle the native expand/collapse) -- straight to /compare since
    # this batch has 2 runs
    view_link = details[0].children[1]
    assert isinstance(view_link, html.A) and view_link.children == "view batch"
    assert view_link.href.startswith("/compare?runs=")
    assert set(view_link.href.removeprefix("/compare?runs=").split(",")) == {
        "miller_fMax_a", "miller_fMax_b",
    }


def test_batch_view_href_links_straight_to_the_run_for_a_single_run_batch() -> None:
    """`/compare` needs 2+ runs to mean anything -- a lone-run batch's "view
    batch" link goes straight to that run's own page instead."""
    one = pd.DataFrame({"name": ["solo_seed"], "state": ["finished"]})
    assert home._batch_view_href(one) == "/run/solo_seed"
    two = pd.DataFrame({"name": ["a", "b"], "state": ["finished", "finished"]})
    assert home._batch_view_href(two) == "/compare?runs=a,b"


def test_build_finished_section_reopens_a_batch_from_the_open_batches_store(
    tmp_path: Path,
) -> None:
    """Every batch defaults closed on a fresh build, but a batch id present
    in `open_batches` (mirrored from a user's own click via
    `_sync_open_batches`) stays open across the rebuild a periodic
    `_refresh` triggers -- otherwise an in-progress batch silently
    collapses itself shut every 5-30s."""
    res = tmp_path / "results"
    _finished_run(res, "miller_fMax_a", batch_id="repeat_20260101-000000")
    _finished_run(res, "miller_fMax_b", batch_id="repeat_20260101-000000")
    idx = home.annotate_state(data.get_index(res), res)
    _running, finished = home.split_index(idx)

    closed = home.build_finished_section(finished)
    assert closed.children[1].open is False

    reopened = home.build_finished_section(finished, open_batches=frozenset({
        "repeat_20260101-000000",
    }))
    assert reopened.children[1].open is True


def test_open_batches_from_all_unions_open_flags_by_group_id() -> None:
    ids = [{"kind": "finished-batch-details", "group": "b1"},
           {"kind": "finished-batch-details", "group": "b2"}]
    assert home.open_batches_from_all([True, False], ids) == {"b1"}
    assert home.open_batches_from_all([True, True], ids) == {"b1", "b2"}
    assert home.open_batches_from_all([], []) == frozenset()
    assert home.open_batches_from_all(None, None) == frozenset()


# --------------------------------------------------------------- run_state

def test_index_shows_live_best_and_elapsed_for_a_running_run(tmp_path: Path) -> None:
    """A running run has no best.yaml / timing yet -- the index still surfaces
    the best feasible from the journal and the elapsed time since started_at."""
    res = tmp_path / "results"
    _running_run(res, "live")  # gbw 1e7..4e7, gain 41..44 (all clear gain>=40)
    row = data.get_index(res).set_index("name").loc["live"]

    assert row["best_value"] == pytest.approx(4e7)   # max feasible gbw so far
    assert row["wall_s"] and row["wall_s"] > 0       # now - 2026-03-01 start
    assert bool(row["feasible"]) is True


def test_live_incumbent_table_from_the_journal(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _running_run(res, "live")
    r = data.get_run("live", res)

    tbl = run._live_incumbent_table(r)
    kinds = dict(zip(tbl["name"], tbl["kind"], strict=True))
    assert kinds["trial_index"] == "trial"
    assert kinds["w_dp"] == "param" and kinds["gbw"] == "obj"
    idx = tbl.set_index("name")
    assert idx.loc["trial_index", "value"] == 3   # last (best) trial


def _just_started_run(root: Path, name: str) -> Path:
    """A campaign past `open_run` but still in the Sobol survey: `status.json`
    only, no `trials.jsonl` / `trials.parquet` yet."""
    d = root / name
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({
        "state": "running", "problem": "lc_vco", "objective": "tune_pct",
        "started_at": "2026-03-01T00:00:00+00:00", "trials_planned": 80, "survey_n": 20,
        "outcome_constraints": [],
        "parameters": [{"name": "ind_din", "bounds": [1.0, 10.0], "scaling": None}],
        "pid": os.getpid(), "host": socket.gethostname(),
    }))
    return d


def test_a_just_started_run_opens_without_a_trials_file(tmp_path: Path) -> None:
    """A second campaign kicked off while another runs has no trials.jsonl yet;
    opening its run page must not 500 (regression: FileNotFoundError in
    `load_run`)."""
    res = tmp_path / "results"
    _running_run(res, "already_going")
    _just_started_run(res, "fresh")
    board_app.set_results_dir(res)

    r = data.get_run("fresh", res)
    assert r.trials.empty and list(r.feasible_mask()) == []

    idx = data.get_index(res).set_index("name")
    assert "fresh" in idx.index and idx.loc["fresh", "trials_planned"] == 100  # 80 + survey 20

    run.layout(name="fresh", tab="progress")  # must not raise (was FileNotFoundError)
    for tab in ("progress", "analysis", "diagnostics", "acqf"):
        assert "just started" in str(run.build_tab(tab, "fresh", res, False))
    assert run.build_overview_tab("fresh", res) is not None  # renders, no figures


def test_run_state_finished(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "r")
    assert data.run_state("r", res) == "finished"


def test_run_state_running_live_pid(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _running_run(res, "r")  # our own pid, fresh jsonl
    assert data.run_state("r", res) == "running"


def test_run_state_stale_dead_pid(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _running_run(res, "r", pid=2_000_000_000)  # not a live pid, our host
    assert data.run_state("r", res) == "stale"


def test_run_state_stale_old_journal(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _running_run(res, "r", host="some-other-box", jsonl_age_s=4000)  # > 1 h, no heartbeat
    assert data.run_state("r", res) == "stale"


def test_run_state_slow_round_is_not_stale(tmp_path: Path) -> None:
    """Regression (2026-09-22): a SAAS/NUTS round can leave trials.jsonl silent
    for >10 min; that must not read as stale -- neither on the campaign's host
    (live pid is authoritative), nor elsewhere (fresh heartbeat / legacy 1 h)."""
    res = tmp_path / "results"
    _running_run(res, "same_host", jsonl_age_s=1500)
    assert data.run_state("same_host", res) == "running"

    _running_run(res, "legacy_other", host="some-other-box", jsonl_age_s=1500)
    assert data.run_state("legacy_other", res) == "running"

    d = _running_run(res, "hb_other", host="some-other-box", jsonl_age_s=5000)
    (d / "heartbeat").touch()
    assert data.run_state("hb_other", res) == "running"

    old = time.time() - 1200  # heartbeat itself stopped -> genuinely dead
    os.utime(d / "heartbeat", (old, old))
    assert data.run_state("hb_other", res) == "stale"


def test_trash_refuses_mislabelled_stale_run(tmp_path: Path, monkeypatch) -> None:
    res = tmp_path / "results"
    _running_run(res, "live")
    monkeypatch.setattr(data, "run_state", lambda *a, **k: "stale")  # wrong label
    with pytest.raises(data.RunBusyError):
        data.trash_run("live", res)
    assert (res / "live").is_dir()


# --------------------------------------------------------------- trash ops

def test_trash_and_restore_roundtrip(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "ota5t_gbw_x")
    dest = data.trash_run("ota5t_gbw_x", res)
    assert dest.is_dir() and not (res / "ota5t_gbw_x").exists()

    entries = data.list_trash(res)
    assert len(entries) == 1 and entries[0]["original"] == "ota5t_gbw_x"

    data.restore_run(entries[0]["name"], res)
    assert (res / "ota5t_gbw_x" / "trials.parquet").is_file()
    assert data.list_trash(res) == []


def test_trash_refuses_running_run(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _running_run(res, "live")  # our pid, fresh journal -> genuinely running
    with pytest.raises(data.RunBusyError):
        data.trash_run("live", res)
    assert (res / "live").is_dir()


def test_trash_allows_stale_run(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _running_run(res, "zombie", pid=2_000_000_000)
    data.trash_run("zombie", res)  # stale != running -> allowed
    assert not (res / "zombie").exists()


# --------------------------------------------------------------- mark finished

def test_mark_finished_flips_a_stale_run_to_interrupted(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _running_run(res, "zombie", pid=2_000_000_000)  # dead pid, our host -> stale
    assert data.run_state("zombie", res) == "stale"

    assert data.mark_finished("zombie", res) == "interrupted"

    status = json.loads((res / "zombie" / "status.json").read_text())
    assert status["state"] == "interrupted" and status["finished_at"]
    assert data.run_state("zombie", res) == "interrupted"


def test_mark_finished_refuses_a_live_run(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _running_run(res, "live")  # our pid, fresh journal
    with pytest.raises(data.RunBusyError):
        data.mark_finished("live", res)


def test_mark_finished_refuses_an_already_terminal_run(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "done")
    with pytest.raises(ValueError, match="already"):
        data.mark_finished("done", res)


def test_run_dir_rejects_traversal(tmp_path: Path) -> None:
    for bad in ("../evil", "a/b", ".hidden", ""):
        with pytest.raises(ValueError, match="unsafe run name"):
            data.run_dir(bad, tmp_path)


# --------------------------------------------------------------- figures

def test_figure_memo_invalidates_on_mtime_bump(tmp_path: Path) -> None:
    res = tmp_path / "results"
    d = _finished_run(res, "r")
    f1 = data.figure("r", res, "objective_over_time")
    assert data.figure("r", res, "objective_over_time") is f1  # cached

    time.sleep(0.01)
    df = pd.read_parquet(d / "trials.parquet")
    df.to_parquet(d / "trials.parquet")  # rewrite -> mtime bump
    f2 = data.figure("r", res, "objective_over_time")
    assert f2 is not f1


def test_graph_error_boundary_catches_raising_builder() -> None:
    def boom() -> go.Figure:
        raise RuntimeError("kaboom")

    out = components.graph(boom, id="convergence")
    assert isinstance(out, dbc.Alert)
    assert "couldn't render convergence" in out.children and "kaboom" in out.children


def test_progress_and_overview_tabs_build(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "r")
    board_app.set_results_dir(res)
    assert run.build_progress_tab("r", res, ignore_outliers=False) is not None
    assert run.build_overview_tab("r", res) is not None
    assert run.build_progress_tab("r", res, ignore_outliers=True) is not None


def test_progress_tab_includes_model_uncertainty_and_lengthscales(tmp_path: Path) -> None:
    """`model_uncertainty` / `lengthscales` are on the Progress tab (see
    `PROGRESS_WIDE_FIGS`) -- present (as a "no data" note) for a run that
    predates `conv_*`, and rendered with real traces once it has them."""
    res = tmp_path / "results"
    d = _finished_run(res, "r")
    board_app.set_results_dir(res)
    tab = run.build_progress_tab("r", res, ignore_outliers=False)
    html_str = str(tab)
    assert "run-fig-model_uncertainty" in html_str
    assert "run-fig-lengthscales" in html_str

    # now with conv_* columns journalled -- same tab, must still build
    (d / "trials.jsonl").write_text("".join(
        json.dumps({
            "trial_index": i, "trial_status": "COMPLETED", "generation_node": "MBM",
            "gbw": 1e7, "conv_acq": -1.0 - i, "conv_sd_cand": 0.5, "conv_sd_mean": 0.6,
            "conv_space": "full",
            "conv_lengthscales": json.dumps({"w_dp": 0.3, "l_dp": 0.4}), "conv_eff_dim": 1.5,
        }) + "\n"
        for i in range(6)
    ))
    tab2 = run.build_progress_tab("r", res, ignore_outliers=False)
    assert tab2 is not None


def test_layout_seeds_active_tab_from_the_query_param(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "r")
    board_app.set_results_dir(res)
    assert run._valid_tab(None) == "overview"
    assert run._valid_tab("bogus") == "overview"

    def _tabs(node):
        if type(node).__name__ == "Tabs":
            return node
        ch = getattr(node, "children", None)
        for c in (ch if isinstance(ch, (list, tuple)) else [ch] if ch is not None else []):
            hit = _tabs(c)
            if hit is not None:
                return hit
        return None

    for t in ("progress", "analysis", "diagnostics", "acqf"):
        assert run._valid_tab(t) == t
        assert _tabs(run.layout(name="r", tab=t)).active_tab == t
    # a stray url->tab callback was the tab-switch race -- there must not be one
    assert not hasattr(run, "_sync_tab_from_url")


# ------------------------------------------------------ Slice D tab builders

def _add_diagnostics(d: Path) -> None:
    pd.DataFrame([
        {"trial_index": i, "gbw": 1e7, "gain": 41.0, "power": 1e-4,
         "n_saturated": i % 3, "gain_margin": 12.0,
         "region_I0_MN1": 2, "satmargin_I0_MN1": 0.05 - 0.01 * i, "gmid_I0_MN1": 15.0 + i}
        for i in range(6)
    ]).to_parquet(d / "diagnostics.parquet")


def _add_acqf(d: Path, *, contours=(("w_dp", "l_dp"),)) -> None:
    sl = d / "acqf" / "slices"
    sl.mkdir(parents=True)
    for snap in (2, 4):
        rows = [
            {"param": p, "metric": m, "grid_i": i, "x": float(i),
             "mean": 1e7 * (i + 1), "sigma": 1e6, "acqf": 0.1 * i}
            for p in ("w_dp", "l_dp") for m in ("gbw", "gain") for i in range(5)
        ]
        pd.DataFrame(rows).to_parquet(sl / f"{snap:04d}.parquet")
    for x, y in contours:
        cd = d / "acqf" / "contour" / f"{x}__{y}"
        cd.mkdir(parents=True)
        for snap in (2, 4):
            pd.DataFrame({
                "cell": range(9),
                "x": [0.0, 1.0, 2.0] * 3, "y": [0.0] * 3 + [1.0] * 3 + [2.0] * 3,
                "mean": [1e7] * 9, "feas_prob": [0.9] * 9,
            }).to_parquet(cd / f"{snap:04d}.parquet")
    (d / "acqf" / "meta.json").write_text(json.dumps({
        "obj_metric": "gbw", "metrics": ["gbw", "gain"],
        "grid": {"w_dp": {"log": False, "n": 5}, "l_dp": {"log": False, "n": 5}},
        "contours": [list(p) for p in contours],
    }))


def test_analysis_tab_builds(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "r")
    board_app.set_results_dir(res)
    assert run.build_analysis_tab("r", res, ignore_outliers=False) is not None
    # with a live cross-filter selection -> the highlightable panels carry a
    # vline at that trial
    tab = run.build_analysis_tab("r", res, ignore_outliers=False, selected=3)
    figs = [g.figure for g in _iter_graphs(tab) if hasattr(g, "figure")]
    assert any(any(s.x0 == s.x1 == 3 for s in f.layout.shapes) for f in figs)


def test_diagnostics_tab_gated_without_data(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "r")
    board_app.set_results_dir(res)
    out = run.build_diagnostics_tab("r", res)
    assert isinstance(out, dbc.Alert) and "no per-device diagnostics" in str(out.children)


def test_diagnostics_tab_with_data(tmp_path: Path) -> None:
    res = tmp_path / "results"
    d = _finished_run(res, "r")
    _add_diagnostics(d)
    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()
    board_app.set_results_dir(res)
    out = run.build_diagnostics_tab("r", res)
    assert not isinstance(out, dbc.Alert)
    assert out is not None


def test_diagnostics_tab_includes_pz_checklist_only_when_pz_data_present(tmp_path: Path) -> None:
    res = tmp_path / "results"
    d = _finished_run(res, "r")
    _add_diagnostics(d)  # no pole_*/zero_* columns -- e.g. ota5t, no pz deck
    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()
    board_app.set_results_dir(res)
    out = run.build_diagnostics_tab("r", res)
    assert not any(getattr(g, "id", None) == "pz-plot-fig" for g in _iter_graphs(out))
    assert not any(getattr(c, "id", None) == "pz-poles" for c in _iter_components(out))

    res2 = tmp_path / "results2"
    d2 = _finished_run(res2, "r2")
    pd.DataFrame([
        {"trial_index": i, "gbw": 1e7, "gain": 41.0, "power": 1e-4,
         "pole_1_re_hz": -3.0e7, "pole_1_im_hz": 0.0,
         "pole_2_re_hz": -7.5e8, "pole_2_im_hz": 0.0,
         "pole_3_re_hz": -3.1e11, "pole_3_im_hz": 5.0e10,
         "zero_1_re_hz": -1.5e8, "zero_1_im_hz": 0.0}
        for i in range(6)
    ]).to_parquet(d2 / "diagnostics.parquet")
    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()
    board_app.set_results_dir(res2)
    out2 = run.build_diagnostics_tab("r2", res2)
    assert any(getattr(g, "id", None) == "pz-plot-fig" for g in _iter_graphs(out2))
    assert any(getattr(g, "id", None) == "pz-trials-fig" for g in _iter_graphs(out2))

    # checkboxes, not a dropdown -- one per pole/zero index found, each
    # defaulting to what pz_metrics itself selects, swatch-colored to match
    # that index's trace in pz-plot-fig/pz-trials-fig (analysis.pz_color).
    comps = list(_iter_components(out2))
    poles_cl = next(c for c in comps if getattr(c, "id", None) == "pz-poles")
    zeros_cl = next(c for c in comps if getattr(c, "id", None) == "pz-zeros")
    assert isinstance(poles_cl, dcc.Checklist) and isinstance(zeros_cl, dcc.Checklist)
    assert [o["value"] for o in poles_cl.options] == [1, 2, 3]
    assert poles_cl.value == [2]
    assert [o["value"] for o in zeros_cl.options] == [1]
    assert zeros_cl.value == [1]
    swatch = poles_cl.options[1]["label"].children[0]  # pole 2's option
    assert swatch.style["backgroundColor"] == analysis.pz_color(2)


def test_diagnostics_tab_shows_pz_block_without_a_feasible_incumbent(tmp_path: Path) -> None:
    """`incumbent_diagnostics()` (hence `inc`) is empty whenever no trial is
    feasible -- e.g. every trial trips the `pz_gap_pct` constraint itself.
    The pz block must not gate on `inc`: `pz_over_trials` reads the whole
    diagnostics frame regardless of feasibility, and hiding it is exactly
    the state where seeing every pole/zero trend matters most."""
    res = tmp_path / "results"
    d = _finished_run(res, "r")
    infeasible = _trials_df()
    infeasible["gain"] = 10.0  # manifest requires gain >= 40 -- nothing is feasible
    infeasible.to_parquet(d / "trials.parquet")
    pd.DataFrame([
        {"trial_index": i, "gbw": 1e7, "gain": 10.0, "power": 1e-4,
         "pole_1_re_hz": -3.0e7, "pole_1_im_hz": 0.0,
         "pole_2_re_hz": -7.5e8, "pole_2_im_hz": 0.0,
         "zero_1_re_hz": -1.5e8, "zero_1_im_hz": 0.0}
        for i in range(6)
    ]).to_parquet(d / "diagnostics.parquet")
    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()
    board_app.set_results_dir(res)

    run_obj = data.get_run("r", res)
    assert run_obj.best_trial_index is None  # sanity: the discriminating state
    assert run_obj.incumbent_diagnostics() == {}

    out = run.build_diagnostics_tab("r", res)
    assert any(getattr(g, "id", None) == "pz-trials-fig" for g in _iter_graphs(out))
    poles_cl = next(c for c in _iter_components(out) if getattr(c, "id", None) == "pz-poles")
    assert [o["value"] for o in poles_cl.options] == [1, 2]


def _pz_diagnostics_tab(tmp_path: Path) -> tuple:
    """A finished run with 3 poles / 2 zeros logged -- shared fixture for the
    select-all/none-button and pinned-compensation-plot tests below."""
    res = tmp_path / "results"
    d = _finished_run(res, "r")
    pd.DataFrame([
        {"trial_index": i, "gbw": 1e7, "gain": 41.0, "power": 1e-4,
         "pole_1_re_hz": -3.0e7, "pole_1_im_hz": 0.0,
         "pole_2_re_hz": -7.5e8, "pole_2_im_hz": 0.0,
         "pole_3_re_hz": -3.1e11, "pole_3_im_hz": 5.0e10,
         "zero_1_re_hz": -1.5e8, "zero_1_im_hz": 0.0,
         "zero_2_re_hz": -8.2e8, "zero_2_im_hz": 0.0}
        for i in range(6)
    ]).to_parquet(d / "diagnostics.parquet")
    analysis._RUN_INDEX_CACHE.clear()
    analysis._RUN_INDEX_DF_CACHE.clear()
    board_app.set_results_dir(res)
    return res, run.build_diagnostics_tab("r", res)


def test_diagnostics_tab_pz_checklists_have_select_all_none_buttons(tmp_path: Path) -> None:
    _res, out = _pz_diagnostics_tab(tmp_path)
    comps = list(_iter_components(out))
    ids = {getattr(c, "id", None) for c in comps if isinstance(getattr(c, "id", None), str)}
    assert {"pz-poles-all", "pz-poles-none", "pz-zeros-all", "pz-zeros-none"} <= ids
    poles_all = next(c for c in comps if getattr(c, "id", None) == "pz-poles-all")
    assert poles_all.children == "all"


def test_pz_select_all_and_none_pick_every_or_no_checklist_option() -> None:
    options = [run._pz_option("pole", i) for i in (1, 2, 3)]
    assert run._pz_select_all_or_none("pz-poles-all", "pz-poles-all", options) == [1, 2, 3]
    assert run._pz_select_all_or_none("pz-poles-none", "pz-poles-all", options) == []
    assert run._pz_select_all_or_none(None, "pz-poles-all", options) == []


def test_diagnostics_tab_has_a_fixed_compensation_pair_plot(tmp_path: Path) -> None:
    """`pz-comp-fig` always shows the compensating pair (pole 2 / zero 1),
    separate from the checkbox-driven `pz-trials-fig` -- so it can't be
    checked/unchecked away while exploring other poles/zeros."""
    _res, out = _pz_diagnostics_tab(tmp_path)
    graph_ids = [getattr(g, "id", None) for g in _iter_graphs(out)]
    assert "pz-comp-fig" in graph_ids
    assert "pz-trials-fig" in graph_ids
    comp_fig = next(g for g in _iter_graphs(out) if getattr(g, "id", None) == "pz-comp-fig").figure
    names = [tr["name"] for tr in comp_fig["data"]]
    assert names == ["pole 2 (compensating)", "zero 1 (compensating)"]


def test_diagnostics_tab_has_the_reconstructed_bode_plot(tmp_path: Path) -> None:
    _res, out = _pz_diagnostics_tab(tmp_path)
    bode = next(g for g in _iter_graphs(out) if getattr(g, "id", None) == "pz-bode-fig")
    names = [tr["name"] for tr in bode.figure["data"]]
    assert names == ["|H(jw)|", "angle H(jw)"]


def test_acqf_tab_without_and_with_snapshots(tmp_path: Path) -> None:
    res = tmp_path / "results"
    d = _finished_run(res, "r")
    board_app.set_results_dir(res)
    empty = run.build_acqf_tab("r", res)
    assert isinstance(empty, dbc.Alert) and "no acqf snapshots" in str(empty.children)

    _add_acqf(d)
    data._RUN_CACHE.clear()
    data._FIG_CACHE.clear()
    out = run.build_acqf_tab("r", res)
    assert not isinstance(out, dbc.Alert) and out is not None


def _iter_components(component):
    """Depth-first walk yielding every dash component in a component tree
    (any type -- `_iter_graphs` below narrows this to just `dcc.Graph`)."""
    stack = [component]
    while stack:
        node = stack.pop()
        yield node
        children = getattr(node, "children", None)
        if isinstance(children, (list, tuple)):
            stack.extend(children)
        elif children is not None:
            stack.append(children)


def _iter_graphs(component):
    """Depth-first walk yielding every dcc.Graph in a component tree."""
    return (c for c in _iter_components(component) if isinstance(c, dcc.Graph))


def test_highlight_figures_helper(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "r")
    board_app.set_results_dir(res)
    figs = run.highlight_figures("r", res, False, 3,
                                 ["objective_over_time", "timing"])
    assert len(figs) == 2 and all(isinstance(f, go.Figure) for f in figs)
    assert any(s.x0 == s.x1 == 3 for s in figs[0].layout.shapes)
    # None selection -> no dashed highlight vline
    plain = run.highlight_figures("r", res, False, None, ["objective_over_time"])[0]
    assert not [s for s in plain.layout.shapes
                if s.x0 == s.x1 and getattr(s.line, "dash", None) == "dash"]


# --------------------------------------------------------------- Flask smoke

def test_flask_smoke(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "ota5t_gbw_smoke")
    app = board_app.get_app(res)
    client = app.server.test_client()

    root = client.get("/")
    assert root.status_code == 200
    assert b"bopac" in root.data

    assert client.get("/_dash-layout").status_code == 200
    assert client.get("/run/ota5t_gbw_smoke").status_code == 200
    assert client.get("/trash").status_code == 200


def test_home_apply_delete(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "doomed")

    assert home.apply_delete(None, res) is False
    assert home.apply_delete("doomed", res) is True
    assert not (res / "doomed").exists()
    assert data.list_trash(res)[0]["original"] == "doomed"


def test_home_apply_delete_refuses_running(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _running_run(res, "live")
    assert home.apply_delete("live", res) is False
    assert (res / "live").is_dir()


def test_run_not_found_panel(tmp_path: Path) -> None:
    res = tmp_path / "results"
    res.mkdir()
    board_app.set_results_dir(res)
    panel = run.layout(name="does_not_exist")
    assert "not found" in str(panel).lower()


# ---------------------------------------------------- QC-fix behaviour (Slice C)

def _fire(client, want_output_prop, inputs, state, changed) -> dict:
    """POST /_dash-update-component for the callback whose output set contains
    `want_output_prop` (e.g. 'run-del-modal.is_open'), using the exact output
    key Dash registered. Asserts a 200 and returns the parsed response."""
    deps = client.get("/_dash-dependencies").get_json()
    wid, wprop = want_output_prop.split(".")
    for dep in deps:
        raw = dep["output"]  # str: "id.prop" or "..a.b...c.d.."
        specs = [{"id": p.split(".")[0], "property": p.split(".", 1)[1]}
                 for p in raw.strip(".").split("...")]
        if any(o["id"] == wid and o["property"] == wprop for o in specs):
            body = {"output": raw,
                    "outputs": specs if raw.startswith("..") else specs[0],
                    "inputs": inputs, "state": state, "changedPropIds": changed}
            r = client.post("/_dash-update-component", data=json.dumps(body),
                            content_type="application/json")
            assert r.status_code == 200, (r.status_code, r.data[:300])
            return r.get_json()
    raise AssertionError(f"no callback outputs {want_output_prop}")


_DEL_INPUTS = [
    {"id": "run-delete", "property": "n_clicks", "value": 1},
    {"id": "run-del-cancel", "property": "n_clicks", "value": None},
    {"id": "run-del-confirm", "property": "n_clicks", "value": 1},
]


def test_run_delete_confirm_trashes_and_redirects(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "goner")
    client = board_app.get_app(res).server.test_client()

    jr = _fire(
        client, "run-url.href", _DEL_INPUTS,
        state=[{"id": "run-name", "property": "data", "value": "goner"}],
        changed=["run-del-confirm.n_clicks"],
    )
    assert jr["response"]["run-url"]["href"] == "/"
    assert not (res / "goner").exists()
    assert data.list_trash(res)[0]["original"] == "goner"


def test_run_delete_refuses_a_running_run(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _running_run(res, "live")
    client = board_app.get_app(res).server.test_client()

    jr = _fire(
        client, "run-del-modal.is_open", _DEL_INPUTS,
        state=[{"id": "run-name", "property": "data", "value": "live"}],
        changed=["run-del-confirm.n_clicks"],
    )
    assert jr["response"]["run-del-modal"]["is_open"] is True
    assert "still running" in jr["response"]["run-del-msg"]["children"]
    assert (res / "live").is_dir()


def test_tradeoff_dropdown_returns_a_figure(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "r")
    client = board_app.get_app(res).server.test_client()

    jr = _fire(
        client, "an-tradeoff-fig.figure",
        inputs=[{"id": "an-tradeoff-x", "property": "value", "value": "gain"},
                {"id": "an-tradeoff-y", "property": "value", "value": "gbw"},
                {"id": "an-tradeoff-color", "property": "value", "value": "(none)"}],
        state=[{"id": "run-name", "property": "data", "value": "r"},
               {"id": "ro-switch", "property": "value", "value": False},
               {"id": "selected-trial", "property": "data", "value": None}],
        changed=["an-tradeoff-x.value"],
    )
    fig = jr["response"]["an-tradeoff-fig"]["figure"]
    assert fig["data"] and fig["layout"]["xaxis"]["title"]["text"] == "gain"


def test_metric_pickers_are_labelled(tmp_path: Path) -> None:
    """Every Trade-offs / Pareto dropdown sits in a `.picker-field` with a
    caption above it, so a bare 'gbw / pm / gbw' row is legible."""
    res = tmp_path / "results"
    _finished_run(res, "r")
    tab = run.build_analysis_tab("r", res)

    fields: list = []

    def _walk(node):
        if getattr(node, "className", None) == "picker-field":
            fields.append(node)
        ch = getattr(node, "children", None)
        for c in (ch if isinstance(ch, (list, tuple)) else [ch] if ch is not None else []):
            _walk(c)

    _walk(tab)
    assert len(fields) == 5  # tradeoff x/y/colour + pareto x/y
    for f in fields:
        label, dd = f.children
        assert label.className == "picker-label" and isinstance(label.children, str)
        assert label.htmlFor == dd.id


def test_metric_options_include_extra_diagnostics_not_just_obj_and_constraints(
    tmp_path: Path,
) -> None:
    """`cmrr_db`-style scalar diagnostics (logged by `evaluate()` but not the
    objective or a constraint) show up in the Analysis-tab pickers and the
    parcoords trials table too -- not just `gain`/`gbw`/`power`."""
    res = tmp_path / "results"
    d = _finished_run(res, "r")
    diag = pd.DataFrame({
        "trial_index": range(6), "cmrr_db": [55.0 + i for i in range(6)],
        "region_I0_N1": [2] * 6,  # structured -- stays out of the picker
    })
    diag.to_parquet(d / "diagnostics.parquet")
    r = data.get_run("r", res)

    opts = run._metric_options(r)
    assert opts[:3] == ["gbw", "gain", "power"]  # objective + constraints first
    assert "cmrr_db" in opts
    assert "region_I0_N1" not in opts  # structured per-device family, not here

    cols = run._trials_table_cols(r)
    assert "cmrr_db" in cols
    rows = run._brushed_rows(r, None, cols)
    assert all(row.get("cmrr_db") is not None for row in rows)  # real values, not dropped


def test_parcoords_brush_narrows_the_trials_table(tmp_path: Path) -> None:
    """A `constraintrange` on a parcoords axis filters the trials table to the
    matching feasible trials; no brush -> every feasible trial."""
    res = tmp_path / "results"
    _finished_run(res, "r")               # gain >= 40 -> feasible trials 2..5, w_dp = 3..6
    r = data.get_run("r", res)

    cols = run._trials_table_cols(r)
    assert cols[0] == "trial_index" and {"w_dp", "l_dp", "gbw"} <= set(cols)

    assert len(run._brushed_rows(r, None, cols)) == 4
    assert run._brushed_rows(r, {}, cols) == run._brushed_rows(r, None, cols)

    fig = {"data": [{"dimensions": [{"label": "w_dp", "constraintrange": [3.5, 10]}]}]}
    assert run._parcoords_constraints(fig) == [("w_dp", [[3.5, 10.0]])]
    rows = run._brushed_rows(r, fig, cols)
    assert {row["trial_index"] for row in rows} == {3, 4, 5}

    # two-range brush on one axis is OR'd
    fig2 = {"data": [{"dimensions": [
        {"label": "w_dp", "constraintrange": [[3.0, 3.1], [6.0, 9]]}]}]}
    assert {row["trial_index"] for row in run._brushed_rows(r, fig2, cols)} == {2, 5}


def test_parcoords_brush_callback_reports_the_count(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "r")
    client = board_app.get_app(res).server.test_client()

    fig = {"data": [{"dimensions": [{"label": "w_dp", "constraintrange": [3.5, 10]}]}]}
    jr = _fire(
        client, "an-brushed.data",
        inputs=[{"id": "an-parcoords", "property": "restyleData", "value": [{"x": 1}, [0]]}],
        state=[{"id": "an-parcoords", "property": "figure", "value": fig},
               {"id": "run-name", "property": "data", "value": "r"}],
        changed=["an-parcoords.restyleData"],
    )
    rows = jr["response"]["an-brushed"]["data"]
    assert {row["trial_index"] for row in rows} == {3, 4, 5}
    assert "match" in jr["response"]["an-brushed-count"]["children"]


def test_compare_page(tmp_path: Path) -> None:
    """`/compare?runs=a,b` renders a summary table + the multi-run figures;
    fewer than two valid runs -> the "pick 2+" alert."""
    from bopac.board.pages import compare

    res = tmp_path / "results"
    _finished_run(res, "run_a")
    _finished_run(res, "run_b")
    board_app.set_results_dir(res)

    assert compare.parse_runs(" run_a , run_b ,run_a, ") == ["run_a", "run_b"]
    assert compare.valid_runs(["run_a", "nope", "run_b"], res) == ["run_a", "run_b"]

    body = compare.layout(runs="run_a,run_b")
    ids = set()

    def _walk(node):
        cid = getattr(node, "id", None)
        if isinstance(cid, str):
            ids.add(cid)
        ch = getattr(node, "children", None)
        for c in (ch if isinstance(ch, (list, tuple)) else [ch] if ch is not None else []):
            _walk(c)

    _walk(body)
    assert {"compare-summary", "compare-best-values", "compare-sizing",
            "compare-ro-switch"} <= ids

    # the figure grid itself is filled in by the ignore-outliers switch's own
    # callback (`_rerender_figs`), not `layout()` -- call it directly, same
    # as Dash's initial callback dispatch would.
    before = set(ids)
    for node in compare._rerender_figs(False, ["run_a", "run_b"], ["gbw", "gain", "power"]):
        _walk(node)
    fig_ids = ids - before
    assert {
        "compare-convergence", "compare-feasibility",
        "compare-objective_distribution_compare", "compare-sensitivity_compare",
    } <= fig_ids

    recs = compare.summary_records(["run_b", "run_a"], res)
    assert [r["name"] for r in recs] == ["run_b", "run_a"]   # order follows the arg
    assert recs[0]["gen_strategy"] == "Sobol+MBM:logei"      # from the manifest

    # best-values table: one row per run, one column per objective/constraint
    # metric, formatted engineering -- matches the fixture's best.yaml
    best_recs, best_metrics = compare.best_values_records(["run_a", "run_b"], res)
    assert set(best_metrics) == {"gbw", "power", "gain"}
    assert [r["run"] for r in best_recs] == ["run_a", "run_b"]
    assert best_recs[0]["gbw"] == "60M"
    assert best_recs[0]["gain"] == "43"
    assert best_recs[0]["power"] == "100µ"

    # sizing table: one row per run, one column per searched parameter --
    # the fixture's best.yaml has no `netlist_parameters`, so this exercises
    # the fall back to the raw BO search value
    sizing_recs, sizing_params = compare.sizing_records(["run_a", "run_b"], res)
    assert set(sizing_params) == {"w_dp", "l_dp"}
    assert [r["run"] for r in sizing_recs] == ["run_a", "run_b"]
    assert sizing_recs[0]["w_dp"] == "5"
    assert sizing_recs[0]["l_dp"] == "500m"

    lone = compare.layout(runs="run_a")
    assert "two or more" in str(lone.children)


def test_compare_batch_section_includes_model_uncertainty(tmp_path: Path) -> None:
    """`_batch_section` (2+ runs sharing a `batch_id`) carries the
    `convergence_by_batch` graph and its `model_uncertainty_compare`
    sibling -- the latter must build even with no `conv_*` columns
    anywhere (a note, via `graph`'s own error boundary, not a crash)."""
    from bopac.board.pages import compare

    res = tmp_path / "results"
    _finished_run(res, "miller_fMax_a", batch_id="B")
    _finished_run(res, "miller_fMax_b", batch_id="B")
    _finished_run(res, "miller_fMax_solo")  # a second batch group (of 1) --
    # batch_summary needs >= 2 groups before _batch_section shows anything.
    board_app.set_results_dir(res)

    section = compare._batch_section(
        ["miller_fMax_a", "miller_fMax_b", "miller_fMax_solo"], res,
    )
    ids = [getattr(c, "id", None) for c in section]
    assert "compare-convergence-by-batch" in ids
    assert "compare-model-uncertainty" in ids


def test_compare_sizing_prefers_netlist_over_raw_search_value(tmp_path: Path) -> None:
    """The sizing table shows the netlist geometry (finger-split, as actually
    rendered) over the raw BO search value when a run's best.yaml has both --
    they can carry very different numbers for the same parameter name."""
    from bopac.board.pages import compare

    res = tmp_path / "results"
    d = _finished_run(res, "run_with_sizer")
    best = yaml.safe_load((d / "best.yaml").read_text())
    best["netlist_parameters"] = {"n_dp": 9, "w_dp": 1.0, "l_dp": 0.5}  # != raw "parameters"
    (d / "best.yaml").write_text(yaml.safe_dump(best))
    board_app.set_results_dir(res)

    recs, params = compare.sizing_records(["run_with_sizer"], res)
    assert set(params) == {"n_dp", "w_dp", "l_dp"}
    assert recs[0]["w_dp"] == "1"       # netlist value, not the raw search value (5.0)
    assert recs[0]["n_dp"] == "9"


def test_compare_best_values_includes_diagnostics_not_just_objective_and_constraints(
    tmp_path: Path,
) -> None:
    """The best-values table also carries every scalar diagnostic any of the
    compared runs logged (cmrr_db here) -- not just the declared objective/
    constraints (gbw/gain/power)."""
    from bopac.board.pages import compare

    res = tmp_path / "results"
    d = _finished_run(res, "run_with_diag")
    # extra_metric_names reads diagnostics.parquet (or trials.jsonl live),
    # not trials.parquet -- see Run.diagnostics_frame's own docstring.
    pd.DataFrame({"trial_index": range(6), "cmrr_db": 30.0}).to_parquet(
        d / "diagnostics.parquet"
    )
    best = yaml.safe_load((d / "best.yaml").read_text())
    best["measured"] = {"gbw": 6e7, "gain": 43.0, "power": 1e-4, "cmrr_db": 31.5}
    (d / "best.yaml").write_text(yaml.safe_dump(best))
    board_app.set_results_dir(res)

    recs, metrics = compare.best_values_records(["run_with_diag"], res)
    assert "cmrr_db" in metrics
    assert recs[0]["cmrr_db"] == "31.5"


def test_compare_page_has_a_metric_over_trials_plot_per_metric(tmp_path: Path) -> None:
    """The compare page's own "metrics over trials" plots -- the only place
    a constraint/diagnostic shows as a trend over the campaign, not just one
    incumbent number in the best-values table. One plot per constraint
    (power, gain, here), no dropdown -- the objective (gbw) is skipped since
    it already has its own dedicated COMPARE_FIGS."""
    from bopac.board.pages import compare

    res = tmp_path / "results"
    _finished_run(res, "run_a")
    _finished_run(res, "run_b")
    board_app.set_results_dir(res)

    # the figure grid is filled in by the ignore-outliers switch's own
    # callback (`_rerender_figs`), not `layout()` -- see
    # `test_compare_page`'s own note on this.
    figs = compare._rerender_figs(False, ["run_a", "run_b"], ["gbw", "gain", "power"])

    def _find(node, id_, out):
        if node is None:
            return
        if isinstance(node, (list, tuple)):
            for c in node:
                _find(c, id_, out)
            return
        if getattr(node, "id", None) == id_:
            out.append(node)
        _find(getattr(node, "children", None), id_, out)

    power_graphs, gain_graphs, gbw_graphs = [], [], []
    _find(figs, "compare-metric-power", power_graphs)
    _find(figs, "compare-metric-gain", gain_graphs)
    _find(figs, "compare-metric-gbw", gbw_graphs)
    assert len(power_graphs) == 1 and len(gain_graphs) == 1
    assert not gbw_graphs  # objective already has its own dedicated figures

    fig = power_graphs[0].figure
    assert fig["layout"]["title"]["text"] == "power over trials"
    # each run gets a raw-reading trace plus an incumbent-path trace
    assert {tr["name"] for tr in fig["data"]} == {
        "run_a", "run_a (incumbent)", "run_b", "run_b (incumbent)",
    }


def test_compare_ignore_outliers_switch_clips_the_figures(tmp_path: Path) -> None:
    """The "ignore outliers" switch wires straight into `analysis.clip_outliers`
    -- the same mechanism `run.py`'s own switch already uses -- narrowing a
    figure's axis range around a wild trial instead of leaving the plot
    stretched flat by it."""
    from bopac.board.pages import compare

    res = tmp_path / "results"
    d = _finished_run(res, "run_a")
    tr = pd.read_parquet(d / "trials.parquet")
    tr.loc[2, "gbw"] = 5e13  # one wild trial
    tr.to_parquet(d / "trials.parquet")
    _finished_run(res, "run_b")
    board_app.set_results_dir(res)

    def _graph(figs, id_):
        out = []

        def _find(node):
            if node is None:
                return
            if isinstance(node, (list, tuple)):
                for c in node:
                    _find(c)
                return
            if getattr(node, "id", None) == id_:
                out.append(node)
            _find(getattr(node, "children", None))

        _find(figs)
        return out[0]

    names, metrics = ["run_a", "run_b"], ["gbw", "gain", "power"]
    plain = _graph(compare._rerender_figs(False, names, metrics), "compare-convergence")
    clipped = _graph(compare._rerender_figs(True, names, metrics), "compare-convergence")
    assert not plain.figure.layout.yaxis.range  # autorange, spans the outlier
    assert clipped.figure.layout.yaxis.range    # clipped narrows it


def test_home_compare_link() -> None:
    from bopac.board.pages import home

    assert home.compare_href(frozenset()) == ("", True)
    assert home.compare_href(frozenset({"a"})) == ("", True)
    assert home.compare_href(frozenset({"a", "c"})) == ("/compare?runs=a,c", False)


def test_selected_names_from_table_resolves_indices_to_names() -> None:
    data_rows = [{"name": "a"}, {"name": "b"}, {"name": "c"}]
    assert home.selected_names_from_table([0, 2], data_rows) == frozenset({"a", "c"})
    assert home.selected_names_from_table([], data_rows) == frozenset()
    assert home.selected_names_from_table(None, data_rows) == frozenset()
    assert home.selected_names_from_table([5], data_rows) == frozenset()  # out of range
    assert home.selected_names_from_table([0], None) == frozenset()      # no table yet


def test_selected_names_from_all_unions_across_every_finished_table() -> None:
    """The solo catch-all table and every batch's own table each contribute
    their own ticked rows to one combined selection."""
    rows_list = [[0], [1, 0]]
    data_list = [[{"name": "solo"}], [{"name": "b_x"}, {"name": "b_y"}]]
    assert home.selected_names_from_all(rows_list, data_list) == {"solo", "b_x", "b_y"}
    assert home.selected_names_from_all([], []) == frozenset()
    assert home.selected_names_from_all(None, None) == frozenset()


def test_build_finished_table_restores_selection_by_name(tmp_path: Path) -> None:
    """A periodic refresh rebuilds the DataTable from scratch -- selection
    must be re-resolved by run *name*, not carried as raw row indices (which
    a native sort/filter, or just a different row order, would make
    meaningless)."""
    res = tmp_path / "results"
    _finished_run(res, "run_a")
    _finished_run(res, "run_b")
    idx = home.annotate_state(data.get_index(res), res)
    _running, finished = home.split_index(idx)

    table = home.build_finished_table(finished, frozenset({"run_b"}))
    assert table.data[table.selected_rows[0]]["name"] == "run_b"


def test_sync_selected_runs_mirrors_table_selection_as_names() -> None:
    data_list = [[{"name": "a"}, {"name": "b"}, {"name": "c"}]]
    assert set(home._sync_selected_runs([[0, 2]], data_list)) == {"a", "c"}
    assert home._sync_selected_runs([[]], data_list) == []


def test_no_callback_states_the_finished_table_from_an_on_load_trigger(
    tmp_path: Path,
) -> None:
    """Regression guard for the bug this exact feature caused once already:
    `home-tick`'s Input (and the delete button's `ALL`-pattern Input) both
    fire once immediately on page render, before any Finished table exists
    -- they're only created once `_refresh` itself populates `home-finished`.
    A `State` on one of them from either callback is a circular dependency
    Dash's client-side validator rejects at dispatch time, silently, before
    the request is even sent -- the board showed nothing but its header and
    never recovered until this was fixed to read a Store
    (`home-selected-runs`) instead. Checks both the old fixed id (in case a
    future edit reintroduces one) and the current `finished-table`
    pattern-matching id (`_finished_table_id`)."""
    res = tmp_path / "results"
    _finished_run(res, "run_a")
    client = board_app.get_app(res).server.test_client()
    deps = client.get("/_dash-dependencies").get_json()

    for dep in deps:
        inputs = dep.get("inputs") or []
        fires_on_load = any(i["id"] == "home-tick" for i in inputs) or any(
            isinstance(i["id"], dict) and i["id"].get("kind") == "home-delete"
            for i in inputs
        )
        if not fires_on_load:
            continue
        state_ids = [s["id"] for s in dep.get("state") or []]
        assert "home-finished-table" not in state_ids
        dynamic_kinds = ("finished-table", "finished-batch-details")
        assert not any(
            isinstance(sid, dict) and sid.get("kind") in dynamic_kinds for sid in state_ids
        )


def test_refresh_preserves_selection_across_a_rebuild(tmp_path: Path) -> None:
    """The bug this guards: rebuilding `home-finished-table` from scratch on
    every poll used to always pass `selected_rows=[]`, silently clearing
    whatever the user had just ticked for "Compare selected"."""
    res = tmp_path / "results"
    _finished_run(res, "run_a")
    _finished_run(res, "run_b")
    board_app.set_results_dir(res)

    _running, finished, _idx = home._rebuild(None, frozenset({"run_a", "run_b"}))
    assert finished is not None  # only None when the index is empty; two runs exist here
    table = finished.children[1]
    assert set(table.selected_rows) == {0, 1}


def test_home_sections_are_reused_until_the_index_or_selection_changes(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "run_a")
    _finished_run(res, "run_b")
    board_app.set_results_dir(res)

    first = home._rebuild(None)[:2]
    assert home._rebuild(None)[:2] == first                      # an idle tick: same components
    assert home._rebuild(None)[1] is first[1]
    picked = home._rebuild(None, frozenset({"run_a"}))[1]        # a selection: rebuilt
    assert picked is not None and picked is not first[1]
    table = picked.children[1]
    assert table.selected_rows == [i for i, r in enumerate(table.data) if r["name"] == "run_a"]
    _finished_run(res, "run_c")                                  # a new run: rebuilt
    assert "run_c" in str(home._rebuild(None)[1])


def test_acqf_snapshot_index_maps_frame_to_snapshot() -> None:
    assert run._acqf_snapshot(0, [2, 4, 7]) == 2
    assert run._acqf_snapshot(2, [2, 4, 7]) == 7
    assert run._acqf_snapshot(None, [2, 4]) is None
    assert run._acqf_snapshot(9, [2, 4]) is None      # out of range -> None, no crash


def test_acqf_advance_wraps() -> None:
    assert run._acqf_advance(1, 0, 3) == 1
    assert run._acqf_advance(1, 3, 3) == 0            # at the end -> back to start
    assert run._acqf_advance(1, None, 3) == 0


def test_acqf_slider_rebuilds_the_slice_for_the_frame(tmp_path: Path) -> None:
    res = tmp_path / "results"
    d = _finished_run(res, "r")
    _add_acqf(d)  # snapshots 2, 4
    client = board_app.get_app(res).server.test_client()

    jr = _fire(
        client, "acqf-slice-fig.figure",
        inputs=[{"id": "acqf-param", "property": "value", "value": "l_dp"},
                {"id": "acqf-frame", "property": "value", "value": 0}],
        state=[{"id": "acqf-snaps", "property": "data", "value": [2, 4]},
               {"id": "run-name", "property": "data", "value": "r"},
               {"id": "ro-switch", "property": "value", "value": False}],
        changed=["acqf-frame.value"],
    )
    assert jr["response"]["acqf-slice-fig"]["figure"]["data"]


def test_acqf_contour_pair_picker(tmp_path: Path) -> None:
    res = tmp_path / "results"
    d = _finished_run(res, "r")
    _add_acqf(d, contours=(("w_dp", "l_dp"), ("w_dp", "gain")))
    board_app.set_results_dir(res)

    assert run._pair_from_label("l_dp vs w_dp") == ("w_dp", "l_dp")
    assert run._pair_from_label(None) is None

    tab = run.build_acqf_tab("r", res)
    ids = set()

    def _walk(n):
        if isinstance(getattr(n, "id", None), str):
            ids.add(n.id)
        ch = getattr(n, "children", None)
        for c in (ch if isinstance(ch, (list, tuple)) else [ch] if ch is not None else []):
            _walk(c)

    _walk(tab)
    assert "acqf-contour-pair" in ids and "acqf-contour-fig" in ids

    client = board_app.get_app(res).server.test_client()
    jr = _fire(
        client, "acqf-contour-fig.figure",
        inputs=[{"id": "acqf-frame", "property": "value", "value": 1},
                {"id": "acqf-contour-pair", "property": "value", "value": "gain vs w_dp"}],
        state=[{"id": "acqf-snaps", "property": "data", "value": [2, 4]},
               {"id": "run-name", "property": "data", "value": "r"},
               {"id": "ro-switch", "property": "value", "value": False}],
        changed=["acqf-contour-pair.value"],
    )
    assert jr["response"]["acqf-contour-fig"]["figure"]["data"]


def test_home_tick_keeps_a_slow_heartbeat_when_idle(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "done")  # nothing running
    board_app.set_results_dir(res)
    _, _, idx = home._rebuild(None)
    assert not home.has_live_runs(idx)
    # _refresh returns the interval, not `disabled` -- idle keeps polling slowly
    *_, interval = home._refresh(1, None, None, None)
    assert interval == home._IDLE_MS


# ------------------------------------------------- cross-filter (Slice D)

@pytest.mark.parametrize(("point", "fn", "expected"), [
    ({"customdata": 4}, "tradeoffs", 4),
    ({"customdata": [7]}, "parameter_effects", 7),
    ({"customdata": [], "x": 2}, "objective_over_time", 2),   # empty list -> fall to x
    ({"x": 2.7}, "objective_over_time", 3),                    # line click -> rounded
    ({"x": 5}, "constraint_traces", 5),
    ({"x": 3}, "sensitivity", None),        # not trial-indexed, no customdata
    ({}, "objective_over_time", None),      # nothing usable
])
def test_point_to_trial(point, fn, expected) -> None:
    assert run._point_to_trial(point, fn) == expected


def test_highlight_figures_empty_list_is_a_noop(tmp_path: Path) -> None:
    """The empty-`outputs_list` case `_apply_highlight` guards against -- an
    active tab with zero `{"type": "run-fig"}` graphs (Overview)."""
    res = tmp_path / "results"
    _finished_run(res, "r")
    board_app.set_results_dir(res)
    assert run.highlight_figures("r", res, False, 3, []) == []


def test_highlight_figures_tolerates_a_bad_fn(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "r")
    board_app.set_results_dir(res)
    out = run.highlight_figures("r", res, False, 3,
                                ["objective_over_time", "not_a_real_fn"])
    assert isinstance(out[0], go.Figure)
    assert out[1] is dash.no_update  # the bad one degrades, the good one still marks


def test_cli_pins_host_env_against_tcsh_host_var(tmp_path: Path, monkeypatch) -> None:
    """`bopac-board --host 127.0.0.1` must win over an inherited `$HOST`
    (tcsh auto-exports the FQDN, and Dash.run reads `os.getenv("HOST")`)."""
    from bopac.board import cli

    monkeypatch.setenv("HOST", "node2.example.org")
    monkeypatch.setattr(cli.Path, "resolve", lambda self: self)
    seen = {}
    monkeypatch.setattr(
        "bopac.board.app.get_app",
        lambda _r: type("A", (), {"run": lambda _s, **kw: seen.update(kw)})(),
    )
    cli.main(["--results", str(tmp_path), "--host", "127.0.0.1", "--port", "6006"])
    assert os.environ["HOST"] == "127.0.0.1" and os.environ["PORT"] == "6006"
    assert seen == {"host": "127.0.0.1", "port": 6006, "debug": False}


def test_render_tab_inputs_are_all_in_the_run_layout(tmp_path: Path) -> None:
    """`_render_tab` (and `_tick_gate`) must not depend on a component that only
    exists inside a built tab -- Dash won't fire a callback whose Input is
    missing from the layout, so the whole run page would stay blank on load."""
    res = tmp_path / "results"
    _finished_run(res, "r")
    board_app.set_results_dir(res)
    layout_ids = set()

    def _walk(node):
        cid = getattr(node, "id", None)
        if isinstance(cid, str):
            layout_ids.add(cid)
        ch = getattr(node, "children", None)
        for c in (ch if isinstance(ch, (list, tuple)) else [ch] if ch is not None else []):
            _walk(c)

    _walk(run.layout(name="r"))
    for needed in ("run-tabs", "ro-switch", "run-tick", "run-name", "selected-trial",
                   "run-tab-content", "run-url", "run-delete", "run-mark-finished",
                   "tab-url-sync"):
        assert needed in layout_ids, needed


def test_mark_finished_button_hidden_unless_stale(tmp_path: Path) -> None:
    """The button is always in the layout (Dash needs the Input present) but
    only visible for a stale run."""
    res = tmp_path / "results"
    _finished_run(res, "done")
    _running_run(res, "zombie", pid=2_000_000_000)
    board_app.set_results_dir(res)

    def _find(node, want):
        if getattr(node, "id", None) == want:
            return node
        ch = getattr(node, "children", None)
        for c in (ch if isinstance(ch, (list, tuple)) else [ch] if ch is not None else []):
            hit = _find(c, want)
            if hit is not None:
                return hit
        return None

    hidden = _find(run.layout(name="done"), "run-mark-finished")
    shown = _find(run.layout(name="zombie"), "run-mark-finished")
    assert hidden is not None and hidden.style == {"display": "none"}
    assert shown is not None and shown.style is None


def test_batch_select_all_ticks_every_row_and_tracks_hand_ticks() -> None:
    data_ = [{"name": "a"}, {"name": "b"}, {"name": "c"}]
    assert home.batch_select_all("checkbox", True, [], data_) == ([0, 1, 2], True)
    assert home.batch_select_all("checkbox", False, [0, 1, 2], data_) == ([], False)
    assert home.batch_select_all("rows", False, [0, 2], data_) == ([0, 2], False)
    assert home.batch_select_all("rows", False, [2, 0, 1], data_) == ([2, 0, 1], True)
    assert home.batch_select_all("rows", True, [], []) == ([], False)


def test_finished_batch_has_a_select_all_checkbox(tmp_path: Path) -> None:
    for i in range(2):
        _finished_run(tmp_path, f"b{i}", batch_id="B")
    idx = home.annotate_state(data.get_index(tmp_path), tmp_path)
    _, finished = home.split_index(idx)
    section = home.build_finished_section(finished, frozenset({"b0", "b1"}))
    boxes = [c for c in section.children[1].children if isinstance(c, dbc.Checkbox)]
    assert len(boxes) == 1 and boxes[0].id == home._batch_select_all_id("B")
    assert boxes[0].value is True
    section = home.build_finished_section(finished, frozenset({"b0"}))
    boxes = [c for c in section.children[1].children if isinstance(c, dbc.Checkbox)]
    assert boxes[0].value is False


# ------------------------------------------------------------- copy designs


def test_design_from_best_yaml_and_trials(tmp_path: Path) -> None:
    d = _finished_run(tmp_path, "r")
    run_ = analysis.load_run(d)
    assert analysis.design(run_) == {"w_dp": 5.0, "l_dp": 0.5}      # best.yaml
    assert analysis.design(run_, kind="netlist") == {}              # none recorded
    assert analysis.design(run_, 2) == {"w_dp": 3.0, "l_dp": pytest.approx(0.4)}
    assert analysis.design(run_, 99) == {}
    with pytest.raises(ValueError, match="kind"):
        analysis.design(run_, kind="maestro")


def test_design_netlist_values_and_running_incumbent(tmp_path: Path) -> None:
    d = _finished_run(tmp_path, "r")
    best = yaml.safe_load((d / "best.yaml").read_text())
    best["netlist_parameters"] = {"wf_dp": 1.0, "nf_dp": 5, "l_dp": 0.5}
    (d / "best.yaml").write_text(yaml.safe_dump(best))
    assert analysis.design(analysis.load_run(d), kind="netlist") == {
        "l_dp": 0.5, "wf_dp": 1.0, "nf_dp": 5.0,   # run's own params first
    }
    live = analysis.load_run(_running_run(tmp_path, "live"))
    # no best.yaml yet: the running incumbent's row (max gbw, gain >= 40)
    assert analysis.design(live) == {"w_dp": 4.0, "l_dp": 0.3}
    assert analysis.design(live, kind="netlist") == {}


def test_design_yaml_round_trips_at_full_precision() -> None:
    values = {"c_dd_fF": 432.15217178560374, "w_n_um": 20.000000000000004}
    text = analysis.design_yaml(values, "run  trial 7  fom=-190")
    assert text.startswith("# run  trial 7  fom=-190\n")
    assert yaml.safe_load(text) == values


def test_design_label(tmp_path: Path) -> None:
    run_ = analysis.load_run(_finished_run(tmp_path, "r"))
    assert analysis.design_label(run_, 2) == "r  trial 2  gbw=3e+07"
    assert analysis.design_label(run_).startswith("r  incumbent ")


def test_design_text_formats() -> None:
    one = [("r  trial 2", {"w_dp": 3.0, "l_dp": 0.4})]
    assert yaml.safe_load(analysis.design_text(one, "yaml")) == {"w_dp": 3.0, "l_dp": 0.4}
    assert analysis.design_text(one, "table") == "w_dp\t3.0\nl_dp\t0.4\n"
    assert analysis.design_text(one, "fix") == "# r  trial 2\n--fix w_dp=3.0 --fix l_dp=0.4\n"
    assert json.loads(analysis.design_text(one, "json")) == {"w_dp": 3.0, "l_dp": 0.4}
    two = [*one, ("s  incumbent 5", {"w_dp": 5.0, "x": 1.0})]
    table = analysis.design_text(two, "table").splitlines()
    assert table[0] == "parameter\tr  trial 2\ts  incumbent 5"
    assert table[1:] == ["w_dp\t3.0\t5.0", "l_dp\t0.4\t", "x\t\t1.0"]
    assert set(json.loads(analysis.design_text(two, "json"))) == {"r  trial 2", "s  incumbent 5"}
    assert analysis.design_text([("empty", {})], "yaml") == ""
    with pytest.raises(ValueError, match="format"):
        analysis.design_text(one, "csv")


def test_copy_design_popup(tmp_path: Path) -> None:
    from bopac.board import design_copy
    from bopac.board.pages import compare

    for n in ("a", "b"):
        _finished_run(tmp_path, n)
    board_app.set_results_dir(tmp_path)
    # one run's incumbent, YAML; netlist not recorded -> option disabled, param used
    text, what, options = design_copy._preview_design(
        {"runs": ["a"], "trial": None}, "netlist", "yaml")
    assert yaml.safe_load(text) == {"w_dp": 5.0, "l_dp": 0.5}
    assert what == "a -- incumbent" and options[1]["disabled"] is True
    # a selected trial as --fix flags
    text, _, _ = design_copy._preview_design({"runs": ["a"], "trial": 2}, "param", "fix")
    assert text.splitlines()[1] == "--fix w_dp=3.0 --fix l_dp=0.4"
    # the compare page's "all runs": a parameter x run table
    text, what, _ = design_copy._preview_design({"runs": ["a", "b"], "trial": None}, "param",
                                                "table")
    assert text.splitlines()[0].startswith("parameter\ta  incumbent") and what.startswith("2 runs")
    # the run page's header opener copies the selected trial
    assert run._open_selected_design(1, 4, "a") == (True, {"runs": ["a"], "trial": 4})
    assert run._open_selected_design(1, None, "a") == (True, {"runs": ["a"], "trial": None})
    assert run._selected_design_label(4) == "copy trial 4…"
    # the buttons are on the pages
    assert "design-open" in str(run.build_overview_tab("a", tmp_path))
    body = str(compare.build_body(["a", "b"], tmp_path))
    assert body.count("'type': 'design-open'") == 1 and "design-modal" in body
    # the sizing table's copy cell opens the popup for that (sorted) row's run
    rows = [{"run": "b", compare._COPY_COL: "copy…"}, {"run": "a", compare._COPY_COL: "copy…"}]
    cell = {"row": 1, "column": 0, "column_id": compare._COPY_COL}
    assert compare._copy_from_sizing_table(cell, rows) == (
        True, {"runs": ["a"], "trial": None}, None)
    with pytest.raises(dash.exceptions.PreventUpdate):
        compare._copy_from_sizing_table({"row": 0, "column": 1, "column_id": "run"}, rows)


def test_home_batch_run_names_and_apply_delete_many(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _finished_run(res, "a1", batch_id="B1")
    _finished_run(res, "a2", batch_id="B1")
    _finished_run(res, "b1", batch_id="B2")
    _running_run(res, "live")

    index_df = home.annotate_state(data.get_index(res), res)
    assert sorted(home.batch_run_names(index_df, "B1")) == ["a1", "a2"]
    assert home.batch_run_names(index_df, "nope") == []

    deleted, skipped = home.apply_delete_many(["a1", "a2", "live", "ghost"], res)
    assert deleted == ["a1", "a2"] and skipped == ["live", "ghost"]
    assert (res / "b1").is_dir() and (res / "live").is_dir()


def test_board_import_does_not_load_ax_or_torch() -> None:
    """The board only reads run directories: importing it must not pull in the problem
    registry (Ax / torch, ~5 s and ~0.5 GB at start-up). Checked in a fresh interpreter --
    this test process has both loaded already."""
    import subprocess
    import sys

    code = ("import sys, bopac.board.app; "
            "print(sorted(m for m in ('ax', 'botorch', 'torch') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True, env={**os.environ, "BOPAC_ENV_FILE": ""})
    assert out.stdout.strip().splitlines()[-1] == "[]"

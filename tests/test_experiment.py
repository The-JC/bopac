"""bopac.experiment: variant configs, paired launches, the recorded group, and its summary."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from bopac import experiment as ex
from bopac import launch


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "booth.yaml").write_text("problem: booth\ntrials: 3\ncache: false\n")
    (tmp_path / "configs" / "default.yaml").write_text("survey: 2d\n")
    monkeypatch.delenv("BOPAC_REPEAT_HOSTS", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _wait(cond, timeout: float = 240.0, step: float = 0.5):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = cond()
        if v:
            return v
        time.sleep(step)
    raise AssertionError("timed out waiting for condition")


def test_coerce_values_validates_the_setting_and_the_values() -> None:
    assert ex.coerce_values("bo.dropout.when_infeasible", ["ei", "pof", "ei"]) == ["ei", "pof"]
    assert ex.coerce_values("bo.sobol_trials", ["3", "5"]) == [3, 5]
    for key, raw, msg in [
        ("bo.nonsense", ["a", "b"], "not a run setting"),
        ("seed_nominal", ["true", "false"], "not a run setting"),
        ("bo.dropout.when_infeasible", ["ei"], "at least two"),
        ("bo.dropout.when_infeasible", ["ei", "nope"], "not one of"),
        ("bo.sobol_trials", ["3", ""], "give a value"),
        ("bo.sobol_trials", [str(i) for i in range(1, 9)], "at most 6"),
    ]:
        with pytest.raises(ex.ExperimentError, match=msg):
            ex.coerce_values(key, raw)


def test_a_variant_config_overrides_only_the_varied_setting(root: Path) -> None:
    text = ex._variant_text("booth.yaml", "bo.dropout.when_infeasible", "pof", "X")
    assert "extends: booth.yaml" in text and "when_infeasible: pof" in text
    assert text.startswith("# bopac experiment X")


def test_start_rejects_bad_requests_without_leaving_files(root: Path) -> None:
    with pytest.raises(ex.ExperimentError, match="seeds"):
        ex.start(root, "booth.yaml", "bo.sobol_trials", ["2", "3"], 0)
    with pytest.raises(ex.ExperimentError, match="config"):
        ex.start(root, "missing.yaml", "bo.sobol_trials", ["2", "3"], 1)
    # a dropout setting under the default (mbm) strategy is rejected by BoConfig, before any launch
    with pytest.raises(ex.ExperimentError, match=r"booth\.yaml uses the mbm strategy"):
        ex.start(root, "booth.yaml", "bo.dropout.fill", ["best", "random"], 1)
    assert sorted(p.name for p in (root / "configs").glob("_exp_*")) == []
    assert launch.list_jobs(root) == []


def test_an_experiment_runs_summarises_and_is_removed_keeping_the_runs(root: Path) -> None:
    exp = ex.start(root, "booth.yaml", "bo.sobol_trials", ["2", "3"], 1, trials=2, survey=2, seed=7)
    assert [a.value for a in exp.arms] == ["2", "3"] and exp.seed == 7
    variants = sorted(p.name for p in (root / "configs").glob("_exp_*"))
    assert len(variants) == 2 and launch.list_configs(root) == ["booth.yaml"]   # hidden
    assert ex.list_experiments(root)[0].id == exp.id
    assert ex.remove(root, exp.id) is False             # refused while an arm still runs
    _wait(lambda: ex.is_finished(root, exp))
    rows = ex.summarize(root, exp)
    assert [r.value for r in rows] == ["2", "3"]
    for r in rows:
        assert len(r.runs) == 1 and r.runs[0].state == "finished" and r.runs[0].done >= 4
        assert r.done == r.total > 0
    names = [d.name for runs in ex.arm_runs(root, exp).values() for d in runs]
    assert len(names) == 2
    assert ex.compare_url(root, exp) == "/compare?runs=" + ",".join(names)
    assert ex.remove(root, "../x") is False
    assert ex.remove(root, exp.id) is True
    assert list((root / "configs").glob("_exp_*")) == [] and ex.list_experiments(root) == []
    assert launch.list_jobs(root) == []                 # the launch records go with it ...
    assert all((root / "results" / n).is_dir() for n in names)   # ... the runs themselves stay


def _fake_run(d: Path, objective: str, rows: list[dict], *, planned: int = 6, survey: int = 2,
              state: str = "running") -> Path:
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({
        "state": state, "objective": objective, "outcome_constraints": ["g >= 0"],
        "trials_planned": planned, "survey_n": survey}))
    (d / "trials.jsonl").write_text(
        "".join(json.dumps({"trial_index": i, "trial_status": "COMPLETED", **r}) + "\n"
                for i, r in enumerate(rows)))
    return d


def test_run_stats_counts_feasible_trials_and_the_best_objective(tmp_path: Path) -> None:
    rows = [{"f": 5.0, "g": -1.0}, {"f": 4.0, "g": -2.0}, {"f": 3.0, "g": 1.0},
            {"f": 2.0, "g": 2.0}, {"f": 1.0, "g": -3.0}]
    mn = ex.run_stats(_fake_run(tmp_path / "mn", "-1 * f", rows))     # minimise f
    assert (mn.done, mn.planned, mn.feasible, mn.first_feasible, mn.best) == (5, 8, 2, 2, 2.0)
    mx = ex.run_stats(_fake_run(tmp_path / "mx", "f", rows))          # maximise f
    assert mx.best == 3.0
    none = ex.run_stats(_fake_run(tmp_path / "no", "f", [{"f": 1.0, "g": -1.0}]))
    assert none.feasible == 0 and none.first_feasible is None and none.best is None
    assert ex.run_stats(tmp_path / "missing").done == 0


def test_arm_summary_medians(tmp_path: Path) -> None:
    runs = [ex.RunStats("a", "finished", feasible=1, first_feasible=4, best=2.0),
            ex.RunStats("b", "finished", feasible=0),
            ex.RunStats("c", "finished", feasible=3, first_feasible=10, best=1.0)]
    arm = ex.ArmSummary("pof", runs, 30, 30)
    assert arm.found == 2 and arm.median_first_feasible == 7.0 and arm.median_best == 1.5
    empty = ex.ArmSummary("ei", [], 0, 0)
    assert empty.found == 0 and empty.median_best is None and empty.median_first_feasible is None


def _fake_experiment(root: Path) -> ex.Experiment:
    """A recorded two-arm experiment (`ei` / `pof`) whose runs and launch records are on disk."""
    arms = []
    for i, (value, rows) in enumerate([
        ("ei", [{"f": 5.0, "g": -1.0}, {"f": 4.0, "g": -2.0}]),
        ("pof", [{"f": 5.0, "g": -1.0}, {"f": 3.0, "g": 1.0}, {"f": 2.0, "g": 2.0}]),
    ]):
        run = _fake_run(root / "results" / f"r_{value}", "-1 * f", rows, planned=3, survey=1,
                        state="finished")
        log = root / "runs" / f"launch_j{i}.log"
        log.parent.mkdir(exist_ok=True)
        log.write_text(f"run_dir: results/{run.name}\n")
        job = launch.Job(id=f"j{i}", created="c", config=f"_exp_x_{i}.yaml", args=[], host=None,
                         submit_host="h", pid=1, log=str(log))
        launch._jobs_dir(root).joinpath(f"j{i}.json").write_text(json.dumps(job.__dict__))
        arms.append(ex.Arm(value, f"_exp_x_{i}.yaml", f"j{i}"))
    exp = ex.Experiment(id="x", created="now", base="booth.yaml", key="bo.dropout.when_infeasible",
                        seeds=1, seed=3, arms=arms)
    (root / "configs" / "_exp_x_0.yaml").write_text("extends: booth.yaml\n")
    (ex._dir(root) / "x.json").write_text(json.dumps(
        {**exp.__dict__, "arms": [a.__dict__ for a in arms]}))
    return exp


def test_experiment_card_summarises_arms_and_links_compare(root: Path) -> None:
    import bopac.board.app  # noqa: F401  (builds the Dash app the page registers on)
    from bopac.board.pages import launch as page

    exp = _fake_experiment(root)
    rows = ex.summarize(root, exp)
    assert [(r.value, r.found, r.median_first_feasible, r.median_best) for r in rows] == [
        ("ei", 0, None, None), ("pof", 1, 1.0, 2.0)]
    card = repr(page.experiment_card(root, exp))
    assert "ei vs pof" in card and "1/1" in card and "/compare?runs=r_ei,r_pof" in card
    assert "exp-stop" in card and "exp-remove" in card
    view = repr(page.experiments_view(root))
    assert "ei vs pof" in view
    assert "No experiments yet" in repr(page.experiments_view(root / "nowhere"))


def test_removing_an_experiment_can_hand_every_arms_runs_to_trash_runs(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exp = _fake_experiment(root)
    seen: list[str] = []
    monkeypatch.setattr(launch, "is_alive", lambda j, **k: False)
    assert ex.remove(root, exp.id, trash_runs=lambda runs: seen.extend(r.name for r in runs))
    assert sorted(seen) == ["r_ei", "r_pof"]
    assert ex.list_experiments(root) == [] and launch.list_jobs(root) == []
    assert not (root / "configs" / "_exp_x_0.yaml").exists()
    assert (root / "results" / "r_ei").is_dir()          # without a trash function they stay


def test_experiment_values_are_chips_for_fixed_options_and_text_otherwise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import bopac.board.app  # noqa: F401  (builds the Dash app the page registers on)
    from bopac.board.pages import launch as page

    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.delenv("BOPAC_ALLOW_LAUNCH", raising=False)
    choice = page._pick_widgets("bo.dropout.when_infeasible")
    assert choice["show_pick"] and choice["pick"]["value"] == ["ei", "pof"]
    assert [o["value"] for o in choice["pick"]["options"]] == ["ei", "pof"]
    flag = page._pick_widgets("cache")                       # on / off, shown as such
    assert flag["pick"]["value"] == ["true", "false"]
    assert [o["label"] for o in flag["pick"]["options"]] == ["on", "off"]
    many = page._pick_widgets("spectre_mode")                 # more options than values allowed
    assert many["show_pick"] and many["pick"]["value"] == [] and len(many["pick"]["options"]) > 6
    for key in ("bo.sobol_trials", "trials", "spectre_model_path", "nonsense", None):
        assert page._pick_widgets(key)["show_pick"] is False   # typed, comma separated
    assert "exp-values-pick" in repr(page.layout()) and "exp-text-wrap" in repr(page.layout())


def test_run_stats_are_memoised_until_the_journal_changes(tmp_path: Path) -> None:
    run = _fake_run(tmp_path / "r", "-1 * f", [{"f": 5.0, "g": 1.0}], planned=3, survey=1)
    first = ex.run_stats(run)
    assert first.best == 5.0 and first.metric == "f" and first.maximize is False
    assert ex.run_stats(run) is first                      # nothing changed: not re-read
    with (run / "trials.jsonl").open("a") as fh:
        fh.write(json.dumps({"trial_index": 1, "trial_status": "COMPLETED", "f": 2.0, "g": 1.0})
                 + "\n")
    again = ex.run_stats(run)
    assert again is not first and again.best == 2.0 and again.feasible == 2


def test_launch_rows_show_the_best_objective_and_link_all_runs(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import bopac.board.app  # noqa: F401  (builds the Dash app the page registers on)
    from bopac.board.pages import launch as page

    rows = {"a": [{"f": 5.0, "g": -1.0}, {"f": 4.0, "g": 1.0}],     # feasible at trial 1, best 4
            "b": [{"f": 9.0, "g": -1.0}, {"f": 8.0, "g": -2.0}],    # never feasible
            "c": [{"f": 3.0, "g": 1.0}, {"f": 2.5, "g": 1.0}]}      # best 2.5
    log = ""
    for name, r in rows.items():
        run = _fake_run(root / "results" / f"r_{name}", "-1 * f", r, planned=3, survey=1,
                        state="finished")
        log += f"run_dir: results/{run.name}\n"
    path = root / "runs" / "launch_m.log"
    path.parent.mkdir(exist_ok=True)
    path.write_text(log)
    job = launch.Job(id="m", created="2026-10-02T10:00:00", config="booth.yaml",
                     args=["--config", "configs/booth.yaml", "--repeat", "3"], host=None,
                     submit_host="h", pid=1, log=str(path), repeat=3)
    monkeypatch.setattr(launch, "is_alive", lambda j, **k: False)
    summary = ex.launch_summary(job)
    assert summary.best == 2.5 and summary.found == 2 and summary.metric == "f"
    line = page.result_line(summary)
    assert line.startswith("best f 2.5 (median 3.25, 2.5 … 4)")
    assert "feasible in 2/3 runs" in line and "first feasible at trial 0.5 (median)" in line
    view = repr(page.jobs_view([job]))
    assert "Compare all 3 runs" in view and "/compare?runs=r_a,r_b,r_c" in view
    assert line in view
    assert page.result_line(ex.ArmSummary("x", [], 0, 0)) == ""
    one = ex.ArmSummary("y", [ex.RunStats("r", "running", feasible=0, metric="f")], 3, 8)
    assert page.result_line(one) == "no feasible design yet"
    one.runs[0].feasible, one.runs[0].first_feasible, one.runs[0].best = 4, 7, 1.5
    assert page.result_line(one) == "best f 1.5 · 4 feasible trials, first at #7"


def test_experiment_arms_are_launched_as_separate_batches(root: Path) -> None:
    exp = ex.start(root, "booth.yaml", "bo.sobol_trials", ["2", "3"], 1, trials=2, survey=2, seed=7)
    jobs = {j.id: j for j in launch.list_jobs(root)}
    for arm in exp.arms:
        args = jobs[arm.job_id].args
        assert args[args.index("--batch-id") + 1] == ex.batch_name(exp.id, arm.value)
    assert ex.batch_name("X", 2) == "exp_X_2" and ex.batch_name("X", "a b/c") == "exp_X_a-b-c"
    _wait(lambda: ex.is_finished(root, exp))
    ids = {d.name: json.loads((d / "status.json").read_text()).get("batch_id")
           for runs in ex.arm_runs(root, exp).values() for d in runs}
    assert sorted(ids.values()) == sorted(ex.batch_name(exp.id, a.value) for a in exp.arms)
    assert ex.fix_batch_ids(root, exp) == 0                       # already right: nothing to do
    ex.remove(root, exp.id)


def test_fix_batch_ids_separates_arms_that_shared_one_id(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exp = _fake_experiment(root)
    runs = {a.value: root / "results" / f"r_{a.value}" for a in exp.arms}
    for r in runs.values():                                       # the old behaviour: one shared id
        for name in ("status.json", "manifest.json"):
            f = r / name
            data = json.loads(f.read_text()) if f.exists() else {}
            f.write_text(json.dumps({**data, "batch_id": "repeat_20261002-161316"}))
    with monkeypatch.context() as m:
        m.setattr(launch, "is_alive", lambda j, **k: True)       # still running: leave them alone
        assert ex.fix_batch_ids(root, exp) == 0
    monkeypatch.setattr(launch, "is_alive", lambda j, **k: False)
    assert ex.fix_batch_ids(root, exp) == 4                       # 2 arms x (status + manifest)
    for value, r in runs.items():
        for name in ("status.json", "manifest.json"):
            assert json.loads((r / name).read_text())["batch_id"] == ex.batch_name("x", value)
    assert ex.fix_batch_ids(root, exp) == 0                       # idempotent

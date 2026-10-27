"""Experiments: run one base campaign several ways -- one run setting varied over a few values, the
same seeds for every value -- and summarise the outcome side by side.

An experiment is a recorded group of launches (`runs/experiments/<id>.json`). For each value of
the varied setting the tool writes a tiny *variant config* next to the base
(`configs/_exp_<id>_<n>.yaml`: `extends: <base>` plus the one override) and launches it with
`--repeat <seeds> --seed <S>`, so every arm sees the same Sobol seeds (a paired comparison).
`summarize` then reads each run's journal for how often a feasible design was found, after how
many trials, and the best objective; the Compare page (`/compare?runs=...`) shows the runs
themselves.

Used by the board's Launch page; nothing here needs Dash.
"""

from __future__ import annotations

import json
import random
import re
import statistics
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from bopac import draft as dr
from bopac import launch as bl
from bopac.config import load_config

EXPERIMENT_DIR = "runs/experiments"
VARIANT_PREFIX = "_exp_"          # variant configs; `launch.list_configs` hides them
#: a setting that is not a plain config key cannot be varied through a variant config
NOT_VARIABLE = frozenset({"seed_nominal"})


class ExperimentError(ValueError):
    """A request that cannot be started (message is shown to the user)."""


@dataclass
class Arm:
    value: str              # the setting value, as typed / coerced to text
    config: str             # the variant config's file name under configs/
    job_id: str


@dataclass
class Experiment:
    id: str
    created: str
    base: str               # base config file name
    key: str                # the varied run setting, e.g. `bo.dropout.when_infeasible`
    seeds: int
    seed: int               # first seed; child i uses seed + i, the same for every arm
    arms: list[Arm] = field(default_factory=list)
    trials: int | None = None
    survey: int | str | None = None

    @property
    def title(self) -> str:
        return f"{self.key}: " + " vs ".join(a.value for a in self.arms)


def batch_name(exp_id: str, value: object) -> str:
    """The batch an arm's runs are grouped under on the board: `exp_<id>_<value>`."""
    return f"exp_{exp_id}_" + re.sub(r"[^\w.-]+", "-", str(value)).strip("-")


def variable_settings() -> list[dr.Setting]:
    return [s for s in dr.SETTINGS if s.key not in NOT_VARIABLE]


def coerce_values(key: str, raw: list[str]) -> list:
    """The typed values of the varied setting (`ExperimentError` for an unknown setting, a value
    that does not parse, or fewer than two distinct values)."""
    setting = dr.SETTING_BY_KEY.get(key)
    if setting is None or key in NOT_VARIABLE:
        raise ExperimentError(f"{key!r} is not a run setting that can be varied")
    values: list = []
    for r in raw:
        v, err = dr.coerce_setting(setting, r)
        if err:
            raise ExperimentError(err)
        if v is None:
            raise ExperimentError(f"{setting.label}: give a value (blank is not a variant)")
        if v not in values:
            values.append(v)
    if len(values) < 2:
        raise ExperimentError("an experiment compares at least two different values")
    if len(values) > 6:
        raise ExperimentError("at most 6 values per experiment")
    return values


def _variant_text(base: str, key: str, value, exp_id: str) -> str:
    cfg: dict = {"extends": base}
    dr._put(cfg, key, value)
    head = (f"# bopac experiment {exp_id}: {base} with {key} = {value}\n"
            "# generated and removed with the experiment -- edit the base config instead\n")
    return head + yaml.safe_dump(cfg, sort_keys=False)


def _check_variant(path: Path, label: str) -> None:
    """Fail now (not at launch) when the merged variant is not a valid BO / viz block."""
    from bopac.optim.strategy import BoConfig
    from bopac.optim.viz import VizConfig

    cfg = load_config(path)
    try:
        BoConfig.from_dict(cfg.get("bo") or None)
        VizConfig.from_dict(cfg.get("viz") or None)
    except (ValueError, TypeError) as exc:
        raise ExperimentError(f"{label}: {exc}") from exc


def _dir(root: Path) -> Path:
    d = Path(root) / EXPERIMENT_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def start(
    root: Path, base: str, key: str, raw_values: list[str], seeds: int, *,
    trials: int | None = None, survey: int | str | None = None, seed: int | None = None,
    hosts: list[str] | None = None,
) -> Experiment:
    """Write the variant configs and launch every arm. Either all arms start or none stay
    (a failure stops the arms already launched and removes the variant files)."""
    root = Path(root).resolve()
    if not (isinstance(seeds, int) and not isinstance(seeds, bool) and 1 <= seeds <= 16):
        raise ExperimentError("seeds must be an integer from 1 to 16")
    try:
        bl.validate(bl.LaunchRequest(config=base), root)
    except bl.LaunchError as exc:
        raise ExperimentError(str(exc)) from exc
    values = coerce_values(key, raw_values)
    if key.startswith("bo.dropout."):
        strategy = (load_config(root / "configs" / base).get("bo") or {}).get("strategy", "mbm")
        if strategy != "dropout":
            raise ExperimentError(
                f"{base} uses the {strategy} strategy, but {key} only applies with strategy "
                "dropout: choose a config that uses it (check the config dropdown), or vary "
                "bo.strategy instead")
    exp_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"  # noqa: DTZ005
    seed0 = random.SystemRandom().randrange(0, 2**30) if seed is None else int(seed)
    cfg_dir = root / "configs"
    files: list[Path] = []
    arms: list[Arm] = []
    launched: list[bl.Job] = []
    try:
        for i, v in enumerate(values, 1):
            name = f"{VARIANT_PREFIX}{exp_id}_{i}.yaml"
            path = cfg_dir / name
            path.write_text(_variant_text(base, key, v, exp_id))
            files.append(path)
            _check_variant(path, f"{key} = {v}")
        for v, path in zip(values, files, strict=True):
            req = bl.LaunchRequest(config=path.name, trials=trials, survey=survey, seed=seed0,
                                   repeat=seeds, hosts=hosts, batch_id=batch_name(exp_id, v))
            job = bl.launch(req, root)
            launched.append(job)
            arms.append(Arm(value=str(v), config=path.name, job_id=job.id))
    except (bl.LaunchError, ExperimentError, OSError):
        for j in launched:
            bl.stop(j)
        for f in files:
            f.unlink(missing_ok=True)
        raise
    exp = Experiment(id=exp_id, created=datetime.now().isoformat(timespec="seconds"),  # noqa: DTZ005
                     base=base, key=key, seeds=seeds, seed=seed0, arms=arms, trials=trials,
                     survey=survey)
    (_dir(root) / f"{exp_id}.json").write_text(json.dumps(asdict(exp), indent=2))
    return exp


def list_experiments(root: Path, *, limit: int = 20) -> list[Experiment]:
    """Recorded experiments, newest first."""
    out = []
    for f in sorted(_dir(root).glob("*.json"), reverse=True)[:limit]:
        try:
            d = json.loads(f.read_text())
            out.append(Experiment(**{**d, "arms": [Arm(**a) for a in d["arms"]]}))
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return out


def _jobs(root: Path, exp: Experiment) -> dict[str, bl.Job | None]:
    by_id = {j.id: j for j in bl.list_jobs(root, limit=10_000)}
    return {a.job_id: by_id.get(a.job_id) for a in exp.arms}


def arm_runs(root: Path, exp: Experiment) -> dict[str, list[Path]]:
    """Run directories each arm has opened so far (by job id)."""
    return {jid: (bl.run_dirs(j) if j else []) for jid, j in _jobs(root, exp).items()}


def compare_url(root: Path, exp: Experiment) -> str | None:
    """The Compare page for every run of the experiment (None until a run exists)."""
    names = [d.name for runs in arm_runs(root, exp).values() for d in runs]
    return "/compare?runs=" + ",".join(names) if len(names) >= 2 else None


def is_finished(root: Path, exp: Experiment) -> bool:
    jobs = _jobs(root, exp).values()
    return bool(jobs) and all(j is None or bl.is_alive(j) is False for j in jobs)


def fix_batch_ids(root: Path, exp: Experiment) -> int:
    """Give each arm of a *finished* experiment its own batch id in its runs' `status.json` /
    `manifest.json` (`exp_<id>_<value>`). Launches made before experiments named their batches
    shared one second-resolution id, so the board's "By batch" view merged the arms. A no-op when
    the ids are already right or an arm still runs. Returns how many files were rewritten."""
    root = Path(root)
    if not is_finished(root, exp):
        return 0
    changed = 0
    for arm in exp.arms:
        target = batch_name(exp.id, arm.value)
        for run in arm_runs(root, exp).get(arm.job_id, []):
            for name in ("status.json", "manifest.json"):
                f = run / name
                try:
                    data = json.loads(f.read_text())
                except (OSError, ValueError):
                    continue
                if "batch_id" in data and data["batch_id"] != target:
                    data["batch_id"] = target
                    tmp = f.with_suffix(".json.tmp")
                    tmp.write_text(json.dumps(data, indent=2))
                    tmp.replace(f)
                    changed += 1
    return changed


def wall_seconds(root: Path, exp: Experiment) -> float | None:
    """How long the experiment has taken (running: so far): its slowest arm."""
    walls = []
    for j in _jobs(Path(root), exp).values():
        if j is not None:
            w = bl.outcome(j, bl.is_alive(j)).wall
            if w is not None:
                walls.append(w)
    return max(walls) if walls else None


def stop(root: Path, exp: Experiment) -> int:
    """Interrupt every arm that is still running (runs are finalized in place)."""
    return sum(bool(j and bl.is_alive(j) is True and bl.stop(j))
               for j in _jobs(root, exp).values())


def remove(root: Path, exp_id: str, *, trash_runs=None) -> bool:
    """Forget a finished experiment: its record, its variant configs and its launch records. The
    runs it produced are kept unless `trash_runs` is given (see `launch.remove_job`). Refuses
    while any arm still runs."""
    if not re.fullmatch(r"[\w-]+", exp_id or ""):
        return False
    root = Path(root)
    exp = next((e for e in list_experiments(root, limit=10_000) if e.id == exp_id), None)
    if exp is None or not is_finished(root, exp):
        return False
    for a in exp.arms:
        bl.remove_job(root, a.job_id, trash_runs=trash_runs)
        (root / "configs" / a.config).unlink(missing_ok=True)
    (_dir(root) / f"{exp_id}.json").unlink(missing_ok=True)
    return True


# -- results ------------------------------------------------------------------------------


@dataclass
class RunStats:
    name: str
    state: str
    done: int = 0
    planned: int = 0
    feasible: int = 0
    first_feasible: int | None = None   # trial index of the first feasible trial
    best: float | None = None           # best objective among the feasible trials
    metric: str | None = None           # the objective metric `best` is a value of
    maximize: bool = True


_STATS_CACHE: dict[str, tuple[tuple[int, int, int], RunStats]] = {}


def run_stats(run_dir: Path) -> RunStats:
    """One run's feasibility record, read from its journal (works while it runs). Memoised on the
    journal's size / mtime, so the board's 4-second refresh re-reads only runs that changed."""
    def mtime(f: str) -> int:
        try:
            return (run_dir / f).stat().st_mtime_ns
        except OSError:
            return 0

    try:
        size = (run_dir / "trials.jsonl").stat().st_size
    except OSError:
        size = -1
    sig = (mtime("status.json"), mtime("trials.jsonl"), size)
    hit = _STATS_CACHE.get(str(run_dir))
    if hit is not None and hit[0] == sig:
        return hit[1]
    st = _read_run_stats(run_dir)
    _STATS_CACHE[str(run_dir)] = (sig, st)
    return st


def _read_run_stats(run_dir: Path) -> RunStats:
    from bopac.optim.viz import is_feasible, objective_metrics

    try:
        status = json.loads((run_dir / "status.json").read_text())
    except (OSError, ValueError):
        status = {}
    st = RunStats(run_dir.name, str(status.get("state") or "?"),
                  planned=int(status.get("trials_planned") or 0) + int(status.get("survey_n") or 0))
    metric, maximize = (objective_metrics(status["objective"])[0]
                        if status.get("objective") else (None, True))
    st.metric, st.maximize = metric, maximize
    cons = status.get("outcome_constraints") or []
    try:
        lines = (run_dir / "trials.jsonl").read_text().splitlines()
    except OSError:
        return st
    for ln in lines:
        if not ln.strip():
            continue
        st.done += 1
        try:
            row = json.loads(ln)
        except ValueError:
            continue
        if row.get("trial_status") != "COMPLETED":
            continue
        outcomes: dict[str, float] = {
            k: float(v) for k, v in row.items() if isinstance(v, (int, float))}
        if not is_feasible(outcomes, cons):
            continue
        st.feasible += 1
        if st.first_feasible is None:
            st.first_feasible = int(row.get("trial_index", st.done - 1))
        v = outcomes.get(metric) if metric else None
        if v is not None and (st.best is None or (v > st.best if maximize else v < st.best)):
            st.best = float(v)
    return st


@dataclass
class ArmSummary:
    value: str
    runs: list[RunStats]
    done: int
    total: int

    @property
    def found(self) -> int:
        return sum(r.feasible > 0 for r in self.runs)

    @property
    def median_first_feasible(self) -> float | None:
        v = [r.first_feasible for r in self.runs if r.first_feasible is not None]
        return float(statistics.median(v)) if v else None

    @property
    def bests(self) -> list[float]:
        return [r.best for r in self.runs if r.best is not None]

    @property
    def median_best(self) -> float | None:
        return float(statistics.median(self.bests)) if self.bests else None

    @property
    def best(self) -> float | None:
        """The best objective over all runs (in the objective's own direction)."""
        if not self.bests:
            return None
        return max(self.bests) if (self.runs and self.runs[0].maximize) else min(self.bests)

    @property
    def metric(self) -> str | None:
        return next((r.metric for r in self.runs if r.metric), None)


def summarize(root: Path, exp: Experiment) -> list[ArmSummary]:
    jobs = _jobs(Path(root), exp)
    out = []
    for a in exp.arms:
        job = jobs[a.job_id]
        runs = [run_stats(d) for d in (bl.run_dirs(job) if job else [])]
        done, total = bl.progress(job) if job else (0, 0)
        out.append(ArmSummary(a.value, runs, done, total))
    return out


def launch_summary(job: bl.Job) -> ArmSummary:
    """The same record for one launch: its runs' feasibility and best objective."""
    runs = [run_stats(d) for d in bl.run_dirs(job)]
    done, total = bl.progress(job)
    return ArmSummary(job.id, runs, done, total)

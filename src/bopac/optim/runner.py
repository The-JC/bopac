"""Generic Ax-driven trial loop, shared by every Problem."""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
import warnings
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from ax.api.client import Client
from ax.exceptions.core import UnsupportedError

from bopac import term
from bopac.optim.convergence import conv_points, make_truth_fn, mbm_conv_extra, mbm_truth_values
from bopac.optim.dropout import trial_provenance
from bopac.optim.journal import _native, export_dashboard, open_run
from bopac.optim.progress import ProgressReporter
from bopac.optim.provenance import (
    code_version,
    host_info,
    library_versions,
    prescreen_mode,
    resolved_bo,
    resolved_viz,
    thread_info,
)
from bopac.optim.rng import derive_seed, global_rng
from bopac.optim.sampling import sobol_points
from bopac.optim.strategy import BoConfig, build_generation_strategy
from bopac.optim.viz import (
    VizConfig,
    extract_acqf_setup,
    is_feasible,
    objective_metrics,
    parse_constraints,
    record_contour_from,
    record_slices_from,
)
from bopac.problems.base import Problem, uses_unreliable_metrics


def _floats(params: Mapping[str, Any]) -> dict[str, float]:
    """Ax hands back `TParameterization` (values may be int/str/bool); every
    Problem here searches only float ranges, so coerce to the `dict[str, float]`
    the evaluators and loggers expect."""
    return {k: float(v) for k, v in params.items()}


def _fmt_hms(seconds: float) -> str:
    """Compact duration: '4.2s', '1m03s', '2h11m'."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m{int(seconds % 60):02d}s"
    return f"{int(seconds // 3600)}h{int((seconds % 3600) // 60):02d}m"


def _gen_node_name(client: Client, trial_index: int) -> str:
    """Best-effort name of the Ax generation node that produced this trial
    (e.g. 'Sobol', 'MBM'). Falls back to 'BO' -- purely cosmetic, for the
    live display, so any Ax-internal reshuffle just yields the fallback."""
    try:
        for gr in client._experiment.trials[trial_index].generator_runs:
            name = getattr(gr, "_generation_node_name", None)
            if name:
                return str(name)
    except Exception:  # noqa: BLE001
        pass
    return "BO"


def _cap_torch_threads(threads: int) -> None:
    """Limit BoTorch's intra-op parallelism. On a shared, oversubscribed box
    (e.g. 32 cores, load average routinely 40+) a 32-way parallel GP
    fit + acquisition optimisation thrashes -- capping it lower is usually
    *faster* in wall-clock and far kinder to other users."""
    import torch

    was = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(threads)
    except RuntimeError:
        pass  # interop pool already started; can only be set once, early
    _limit_native_pools(threads)
    print(term.dim(f"torch threads: {was} -> {threads}"))


def _limit_native_pools(threads: int) -> None:
    """Shrink the already-created native BLAS/OpenMP pools (numpy's and
    scipy's bundled OpenBLAS, MKL, libgomp) to `threads`. Setting
    `OPENBLAS_NUM_THREADS` etc. here is too late -- those libraries read it
    once at load, and numpy/scipy are imported long before `run_campaign`.
    Found the hard way: two `--repeat 2` children on a 28-core host each
    still ran scipy's full 28-thread OpenBLAS pool,
    busy-spinning at 100% per thread (~8 h CPU each after 19 h), starving
    the 4 cores the NUTS fit was actually capped to. threadpoolctl calls
    each library's own runtime setter (`openblas_set_num_threads`, ...)."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # transitive dep, not a direct one -- best effort
        return
    threadpool_limits(limits=threads)


def _pin_all_threads(cores: set[int]) -> None:
    """`sched_setaffinity` on *every* thread of this process, not just the
    caller: `sched_setaffinity(0, ...)` only moves the calling thread (and
    threads it spawns later), so pools created at import time (OpenBLAS's
    `blas_thread_server`s) kept the full host mask -- see
    `_limit_native_pools`."""
    os.sched_setaffinity(0, cores)
    try:
        tids = [int(t.name) for t in Path("/proc/self/task").iterdir()]
    except OSError:
        return  # no procfs -- the calling thread is the best we can do
    for tid in tids:
        try:
            os.sched_setaffinity(tid, cores)
        except OSError:
            pass  # thread exited in between


def _core_slice(allowed: list[int], threads: int, cpu_slot: int) -> set[int]:
    """`threads` cores out of `allowed`, starting at slot `cpu_slot` (wrapping
    around). `bopac-run --repeat N` gives child k slot k, so N children on
    one host land on disjoint cores instead of all on `allowed[:threads]`
    (the old behavior -- both children above shared cores 0-3)."""
    start = (cpu_slot * threads) % len(allowed)
    return {allowed[(start + i) % len(allowed)] for i in range(threads)}


def _cap_jax_threads(threads: int, cpu_slot: int = 0) -> None:
    """Limit JAX/XLA's CPU intra-op parallelism, the `model: saas` (fully-
    Bayesian NUTS) equivalent of `_cap_torch_threads`. JAX/XLA's CPU backend
    sizes its Eigen thread pool from the process's OS CPU affinity mask
    (`sched_getaffinity`) at backend init (tsl::port::NumSchedulableCPUs()),
    so restricting affinity before that first init bounds it -- this must
    run before anything imports/uses `jax`. Confirmed the hard way
    (2026-09-22): on an uncapped many-core host, NUTS's own JIT compilation
    spawned one LLVM compile per core simultaneously, all fighting over
    memory at once -- `LLVM compilation error: Cannot allocate memory` from
    ~30 threads within the same second, on a host that had memory to spare
    moments before and after (a transient spike, not real exhaustion).

    NOTE (2026-09-23): two earlier versions of this got the mechanism
    wrong. v1 set `--xla_cpu_multi_thread_eigen=false`, JAX's own
    documented recipe for going fully *single*-threaded (Eigen backs XLA
    CPU's matmuls, i.e. NUTS's actual numerics, not just the JIT compile
    step) -- that silently pinned the whole SAAS fit to one core. v2 tried
    to bound it instead via `intra_op_parallelism_threads=N` /
    `inter_op_parallelism_threads=N` XLA_FLAGS, which crashed
    (`Could not open file "..." to read flags`) -- turns out neither flag
    exists in this jaxlib build at all (verified by grepping its compiled
    DebugOptions symbols); XLA silently swallowed it even in v1, where it
    did nothing and the single-threading was entirely from the eigen=false
    half. There's no XLA flag for "cap the CPU thread pool at N" in this
    build -- OS CPU affinity is the real, empirically-verified lever
    (confirmed via a background matmul: 4-core affinity keeps genuine
    multi-core use, capped at ~4 cores, not 1 and not all 32)."""
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except AttributeError:
        allowed = list(range(os.cpu_count() or threads))  # no sched_getaffinity (non-Linux)
    cores = set(allowed)
    if len(allowed) > threads:
        cores = _core_slice(allowed, threads, cpu_slot)
        _pin_all_threads(cores)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(threads))
    _limit_native_pools(threads)
    print(term.dim(
        f"jax/XLA CPU threads capped at {threads} on cores {sorted(cores)} (model: saas)"
    ))


def _acqf_meta(client: Client, problem: Problem, viz: VizConfig) -> dict:
    """Descriptive header for `acqf/meta.json`: the per-parameter grid spec,
    the recorded metric names, the parsed constraints, and the objective."""
    pc = client._experiment.search_space.parameters
    contour_axes = {p for pair in viz.contour for p in pair}
    keep = set(viz.params or pc) | contour_axes  # contour axes always in

    def _spec(name, p) -> dict:  # p is a RangeParameter -- base type omits bounds
        return {
            "lo": float(p.lower), "hi": float(p.upper),
            "log": bool(getattr(p, "log_scale", False)),
            "n": viz.contour_n_grid if name in contour_axes else viz.n_grid,
        }

    grid = {name: _spec(name, p) for name, p in pc.items() if name in keep}
    cons = parse_constraints(problem.outcome_constraints)
    obj_specs = objective_metrics(problem.objective)
    meta = {
        "grid": grid,
        "metrics": [m for m, _ in obj_specs] + list(cons),
        "constraints": [
            {"metric": c.metric, "op": c.op, "bound": c.bound}
            for cs in cons.values() for c in cs
        ],
        "obj_metric": obj_specs[0][0],
        "maximize": obj_specs[0][1],
    }
    if viz.contour:
        # every recorded (x, y) pair -- the board's acqf tab lets you pick one
        meta["contours"] = [list(p) for p in viz.contour]
    return meta


def _write_acqf_snapshot(
    journal, step: int, setup, viz: VizConfig, meta: dict, *, with_contour: bool,
) -> None:
    """Predict the GP surfaces off the captured `setup` (no live `client`) and
    write them to `acqf/`. Runs on the recorder thread -- best-effort."""
    try:
        slices_df = record_slices_from(
            setup, n_grid=viz.n_grid, only=list(viz.params) if viz.params else None,
        )
        contours: dict[tuple[str, str], object] = {}
        if with_contour:
            for x, y in viz.contour:
                df = record_contour_from(setup, x, y, n_grid=viz.contour_n_grid)
                if df is not None:
                    contours[(x, y)] = df
        # `only` may match no searched parameter (slices None) while `contour`
        # is still recordable -- write whatever surfaces we got, skip if none.
        if slices_df is not None or contours:
            journal.acqf_snapshot(step, slices_df, contours or None, meta=meta)
    except Exception as exc:  # noqa: BLE001 -- a recording failure never aborts a run
        print(term.dim(f"  (acqf snapshot skipped: {exc})"))


class _AcqfRecorder:
    """A one-worker background recorder: the model snapshot is taken on the
    campaign thread (fast, needs the live `client`), the grid `predict`s run
    off-thread so the ask/tell loop doesn't stall.

    `run_campaign` takes a snapshot right after a round's ask, so the
    predicts overlap that round's simulations, and `wait`s for it before the
    next ask: Ax refits the MBM adapter *in place*, so a predict still running
    then would read a half-refitted model (and flip its train/eval mode under
    the fit). Every predict and fit also holds `bopac.optim.rng.
    TORCH_RNG_LOCK`. Together, recording never changes which trials the
    campaign proposes, and a snapshot's content does not depend on timing."""

    def __init__(self, client, problem, journal, viz: VizConfig, truth_fn=None) -> None:
        self._client, self._problem, self._journal, self._viz = client, problem, journal, viz
        self._truth_fn = truth_fn
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="acqf")
        self._pending: Future | None = None

    def wait(self) -> bool:
        """Block until the in-flight snapshot (if any) is written. Returns
        whether there was one. Its errors were already reported by the job."""
        pending, self._pending = self._pending, None
        if pending is None:
            return False
        try:
            pending.result()
        except Exception:  # noqa: BLE001 -- a recording failure never aborts a run
            pass
        return True

    def record(self, step: int, *, with_contour: bool) -> None:
        self.wait()   # one snapshot at a time, in order
        try:
            setup = extract_acqf_setup(
                self._client, self._problem.objective, self._problem.outcome_constraints,
                truth_fn=self._truth_fn,
            )
        except Exception as exc:  # noqa: BLE001
            print(term.dim(f"  (acqf snapshot skipped: {exc})"))
            return
        if setup is None:
            return  # still in the Sobol phase
        meta = _acqf_meta(self._client, self._problem, self._viz)
        self._pending = self._pool.submit(
            _write_acqf_snapshot, self._journal, step, setup, self._viz, meta,
            with_contour=with_contour and bool(self._viz.contour),
        )

    def close(self) -> None:
        """Give an in-flight snapshot a bounded chance to land, then let go. A
        genuinely hung `predict` leaks its worker thread rather than blocking
        campaign finalisation forever."""
        finished = True
        try:
            if self._pending is not None:
                self._pending.result(timeout=180)
        except TimeoutError:
            finished = False
            print(term.dim("  (acqf snapshot still running at finalize -- detaching)"))
        except Exception:  # noqa: BLE001
            pass
        self._pool.shutdown(wait=finished, cancel_futures=True)


def _ask_yes_no(question: str, *, default: bool = False) -> bool:
    """Prompt on the terminal. Returns `default` with no TTY (a batch / nohup
    run) or when the reader hits EOF or another Ctrl-C."""
    if not sys.stdin.isatty():
        return default
    try:
        answer = input(term.warn(f"{question} {'[Y/n]' if default else '[y/N]'} ")).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    return default if not answer else answer[0] == "y"


#: SEM floor for a metric `problem.unreliable_metrics` flags as a floor/
#: placeholder, not a real reading. Deliberately a large *absolute* floor,
#: not scaled to the reported value's own magnitude -- a first attempt at
#: this scaled to `abs(v)` instead and broke immediately: a floor value is
#: often small/exactly 0 (e.g. this project's own `_FOM_BAD = 0.0`), which
#: is no indication of the metric's real population scale (that same
#: problem's `gbw` floors to `1.0` but ranges ~1e7 when real) -- scaling off
#: the floor itself produced a SEM *smaller* than the metric's real spread,
#: which is the opposite of "huge", and unusual per-point noise on top of a
#: separate near-constant outcome pushed BoTorch's GP fit to NaN (confirmed:
#: `botorch.exceptions.errors.InputDataError: Input data contains NaN
#: values.`, see `tests/test_runner.py`'s regression test for the exact
#: repro).
#:
#: NOTE (2026-09-24): this constant was `1e9` until a *second*, more subtle
#: bug surfaced: `model: saas` puts this SEM (squared to Yvar) on the same
#: metric's diagonal alongside `_MIN_SEM`-floored rows for the same metric's
#: reliable trials. `_UNRELIABLE_SEM = 1e9` against `_MIN_SEM = 1e-2` is a
#: SEM ratio of 1e11 -- 1e22 in variance terms -- on one GP's covariance
#: diagonal. JAX's fully-Bayesian NUTS path runs in float32 by default (no
#: `jax_enable_x64`, and neither Ax nor BoTorch sets it), and `jnp.linalg.
#: cholesky` on a matrix with that much diagonal-magnitude spread comes back
#: NaN, which numpyro's `MultivariateNormal` then rejects at construction:
#: `ValueError: MultivariateNormal distribution got invalid covariance_matrix
#: parameter.`
#:
#: `1e9` was confirmed to crash by replaying a real oscillator campaign's
#: actual 80-trial survey through a real `ax.api.Client` + the real `SAASBO`
#: generation strategy -- reproduced the exact traceback byte-for-byte. That
#: same replay showed `1e4` (ratio 1e6 against `_MIN_SEM`) fitting cleanly --
#: but a *different* real campaign then hit the identical crash at `1e4`
#: anyway. The "safe" ratio isn't a fixed constant: it depends on that
#: metric's own `K_noiseless` conditioning for the *specific* data in play
#: (parameter spread, how many points share near-identical floored values,
#: ...), so a boundary confirmed safe against one dataset can still fail on
#: another -- pushing right up against a single-replay's observed edge isn't
#: reliable. `1e2` (ratio 1e4) is the value confirmed safe in real,
#: continued use after `1e4` still crashed live; still plenty "huge" against
#: any real metric scale this project has (an oscillator's own metrics span
#: roughly -130 to 23) -- a too-huge SEM isn't what caused any of this; an
#: extreme *ratio* against another row's SEM on the same metric's diagonal
#: is, and there's no known-exact threshold for it, only confirmed-safe and
#: confirmed-unsafe points. Prefer erring conservative over re-chasing the
#: boundary.
_UNRELIABLE_SEM = 1.0e2


def _unreliable_sem(v: float) -> float:
    return max(_UNRELIABLE_SEM, 1.0e3 * abs(v))


#: Floor for a metric's SEM when it's being reported as "trust this almost
#: exactly" (below, both the `obs_noise` floor and `uses_unreliable_metrics`'s
#: per-trial sem on a *reliable* row -- see `_ax_raw_data`). Confirmed the
#: hard way (2026-09-24, a real `model: saas` campaign): the old floor here
#: was `1e-12`, and BoTorch's fully-Bayesian NUTS path applies *no* safety
#: floor of its own when an explicit `train_Yvar` is supplied -- that's only
#: for the "let BoTorch infer noise itself" branch
#: (`botorch.models.fully_bayesian.PyroModel.sample_noise`:
#: `MIN_INFERRED_NOISE_LEVEL + numpyro.sample(...)` if `train_Yvar_jax is
#: None`, else the raw supplied value with nothing added). `1e-12` SEM ->
#: `Yvar = 1e-24`, feeding `K = K_noiseless + 1e-24*I` straight into NUTS
#: with essentially zero regularization -- crashed with
#: `numpyro.distributions.distribution.ValueError: MultivariateNormal
#: distribution got invalid covariance_matrix parameter.` `gpytorch`'s MAP
#: path (the default `model: botorch`) tolerates the same tiny SEM because
#: it adds its own Cholesky jitter automatically during `.fit()`/`.posterior()`
#: calls; NUTS has no equivalent. `_MIN_SEM`'s value is `sqrt(MIN_INFERRED_
#: NOISE_LEVEL)` -- the largest SEM that still rounds down to BoTorch's own
#: considered-safe noise-variance floor, so this matches what BoTorch would
#: have used anyway had it inferred the noise itself.
_MIN_SEM = 1.0e-2


def _ax_raw_data(
    problem: Problem, outputs: dict, obs_noise: float = 0.0, *, drop_floored: bool = False,
) -> dict:
    """The objective + constraint metrics only. Anything else an evaluate()
    returns (e.g. the diagnostic saturation metrics) is still recorded in
    `trials.jsonl` / `diagnostics.parquet`, but kept out of `complete_trial` --
    a custom acquisition function raises `einsum(): subscript m has size ...`
    when the surrogate models outcomes the optimization config doesn't know
    about.

    ``obs_noise`` > 0 attaches a per-metric standard error of
    ``obs_noise * |value|`` (relative) so the GP treats each measurement as
    approximate -- Spectre's ``reltol`` / the `stb` interpolation / the
    finger-count kinks are all ~0.1-1%. It regularises the surrogate (one
    marginally-converged point can't warp it); it is *not* an escape hatch
    for local optima -- LogEI's own uncertainty term handles exploration.

    A metric `problem.unreliable_metrics(outputs)` names gets `_unreliable_
    sem(v)`'s (much larger) SEM instead of `obs_noise`'s -- it always wins
    over the regular noise treatment, since a floored value needs to read
    as "ignore this", not "approximately this".

    Once a problem overrides `unreliable_metrics` at all, *every* kept
    metric is reported as a `(value, sem)` pair on *every* trial, even a
    trial where nothing is flagged this time (`_MIN_SEM` then, same floor
    `obs_noise` already uses for an exact value -- see `_MIN_SEM`'s own
    comment for why it's *not* arbitrarily tiny). A single
    metric can be unreliable on some trials and not others (e.g.
    an oscillator's figure of merit, floored only when it did not oscillate) --
    reporting it as a bare value on the *reliable* trials while other
    trials of that same metric carry an explicit sem breaks BoTorch's GP
    fit outright: `train_Yvar` comes back with real numbers on the flagged
    rows and NaN on the rest (nothing was reported for them, and there is
    no default to fall back on once *any* row has a real sem), and
    `botorch.exceptions.errors.InputDataError: Input data contains NaN
    values.` follows at construction time -- confirmed via this exact
    scenario (see `tests/test_runner.py`'s regression test). Reporting a
    tiny sem consistently on every row sidesteps the mixing entirely.

    ``drop_floored`` (``bo: {floored: drop}``) leaves out every metric
    `problem.floored_metrics(outputs)` names -- the trial reaches Ax with
    only its real measurements, for a generation node that fits each metric
    on the trials that have it (only `strategy: dropout` does; see
    `BoConfig.floored`)."""
    keep = {m for m, _ in objective_metrics(problem.objective)}
    keep |= set(parse_constraints(problem.outcome_constraints))
    if drop_floored:
        keep -= problem.floored_metrics(outputs)
    kept = {k: v for k, v in outputs.items() if k in keep}
    unreliable = problem.unreliable_metrics(outputs) & kept.keys()
    overrides = uses_unreliable_metrics(problem)
    if obs_noise <= 0.0 and not unreliable and not overrides:
        return kept
    result: dict[str, float | tuple[float, float]] = {}
    for k, v in kept.items():
        if k in unreliable:
            result[k] = (v, _unreliable_sem(v))
        elif obs_noise > 0.0:
            result[k] = (v, max(obs_noise * abs(v), _MIN_SEM))
        elif overrides:
            result[k] = (v, _MIN_SEM)
        else:
            result[k] = v
    return result


def _tell_ax(
    client: Any, trial_index: int, problem: Problem, outputs: dict, obs_noise: float,
    *, drop_floored: bool,
) -> bool:
    """Report a finished trial to Ax. With ``bo: {floored: drop}`` a point where *every*
    objective / constraint metric came back floored (a dead oscillator) has nothing left to
    report, and Ax refuses an empty `complete_trial` ("Data to attach is empty") -- such a trial
    is marked abandoned instead, which is exactly "this point yielded no model data" for the
    validity model (its floors stay in the journal). Returns whether it was completed."""
    raw = _ax_raw_data(problem, outputs, obs_noise, drop_floored=drop_floored)
    if not raw:
        client.mark_trial_abandoned(trial_index=trial_index)
        return False
    client.complete_trial(trial_index=trial_index, raw_data=raw)
    return True


def resolve_survey_target(target: int | str | None, n_params: int) -> int | None:
    """`survey_target_feasible` -> a feasible-point count (or None = off).
    ``"auto"`` is max(2 * D, 10) -- the usual "enough feasible points for a
    usable initial GP" rule of thumb, D = number of BO parameters."""
    if target is None:
        return None
    if isinstance(target, str):
        if target.strip().isdigit():   # a quoted count ("1") in a hand-edited or older config
            target = int(target)
        elif target.strip().lower() == "auto":
            return max(2 * n_params, 10)
        else:
            raise ValueError(f"survey_target_feasible must be an int or 'auto', got {target!r}")
    if int(target) < 1:
        raise ValueError(f"survey_target_feasible must be >= 1, got {target!r}")
    return int(target)


def load_seed_points(
    spec: str | Path | list | dict | None, parameters: Sequence[Any],
    *, ignore: set[str] | None = None,
) -> list[dict[str, float]]:
    """Expert seed designs for the survey. ``spec`` is a list of
    ``{param: value}`` dicts, one such dict, or a path to a YAML file holding
    either -- or a run's ``best.yaml`` (its ``parameters:`` block is used).
    Every design must set exactly the problem's BO parameters, inside their
    bounds: a seed is meant to be a real design, so a typo or an
    out-of-range value is an error rather than something to clamp. Keys in
    ``ignore`` (parameters pinned with ``--fix``) are dropped first, so a
    full run's ``best.yaml`` still works as a seed for a pinned campaign."""
    if spec is None:
        return []
    content: Any = spec
    if isinstance(spec, (str, Path)):
        content = yaml.safe_load(Path(spec).read_text())
        if isinstance(content, dict) and isinstance(content.get("parameters"), dict):
            content = content["parameters"]        # a run's best.yaml
    designs: list[Any] = [content] if isinstance(content, dict) else list(content)
    bounds = {p.name: p.bounds for p in parameters}
    out: list[dict[str, float]] = []
    for i, d in enumerate(designs):
        if not isinstance(d, dict):
            raise TypeError(f"seed_points[{i}] is not a mapping of parameter -> value")
        d = {k: v for k, v in d.items() if k not in (ignore or set())}
        missing, unknown = set(bounds) - set(d), set(d) - set(bounds)
        if missing or unknown:
            raise ValueError(
                f"seed_points[{i}]: missing {sorted(missing)}, unknown {sorted(unknown)}"
            )
        point = {k: float(d[k]) for k in bounds}
        for k, v in point.items():
            lo, hi = bounds[k]
            if not lo <= v <= hi:
                raise ValueError(f"seed_points[{i}]: {k}={v} outside its bounds [{lo}, {hi}]")
        out.append(point)
    return out


def _seed_from_survey(
    client: Client,
    problem: Problem,
    journal,
    survey_n: int,
    seed: int | None,
    progress: ProgressReporter | None = None,
    obs_noise: float = 0.0,
    *,
    target_feasible: int | None = None,
    survey_max: int | None = None,
    survey_step: int = 16,
    seed_points: list[dict[str, float]] | None = None,
    drop_floored: bool = False,
) -> list[dict[str, float] | None]:
    """Simulate `survey_n` Sobol points (in parallel, via evaluate_batch) and
    attach them as completed trials, so the BO loop starts from a rough
    picture of the landscape instead of its own sequential init points.
    Returns the per-point outcome dicts (None for an abandoned point), in
    trial order.

    ``seed_points`` (expert designs) are simulated in the first batch, ahead
    of the Sobol points, and journalled with ``seed_point: true``.
    ``target_feasible`` makes the survey adaptive: while fewer than that many
    survey points are feasible, keep drawing ``survey_step`` more points from
    the same scrambled Sobol sequence, up to ``survey_max`` Sobol points in
    total. Off (None) reproduces the fixed ``survey_n``-point survey exactly.

    Each point is journalled with an empty timings dict -- the survey runs as
    parallel batches, so there is no meaningful per-point wall-clock split."""
    seeds = list(seed_points or [])
    cap = max(survey_n, survey_max if survey_max is not None else survey_n)
    if progress is None:
        what = f"{survey_n} Sobol point(s)" + (f" + {len(seeds)} seed design(s)" if seeds else "")
        goal = (f", extending until {target_feasible} feasible (max {cap} Sobol)"
                if target_feasible else "")
        print(term.info(f"\nSurvey: seeding the campaign with {what}{goal}..."))

    results: list[dict[str, float] | None] = []
    seeded = abandoned = feasible = from_cache = skipped = 0
    elapsed = 0.0
    batch = [(p, True) for p in seeds] + [
        (p, False) for p in sobol_points(problem.parameters, survey_n, seed=seed)
    ]
    n_sobol = survey_n
    rounds = 0
    while batch:
        _raise_if_interrupted()
        rounds += 1
        t0 = time.perf_counter()
        outs = problem.evaluate_batch([p for p, _ in batch])
        elapsed += time.perf_counter() - t0
        from_cache += sum(getattr(problem, "last_batch_hits", []) or [])
        for (params, is_seed), outputs in zip(batch, outs, strict=True):
            extra = {"seed_point": True} if is_seed else None
            trial_index = client.attach_trial(parameters=params)
            results.append(outputs)
            if outputs is None:
                client.mark_trial_abandoned(trial_index=trial_index)
                journal.trial(
                    trial_index, status="ABANDONED", node="survey",
                    params=params, metrics=None, timings={}, extra=extra,
                )
                abandoned += 1
                continue
            _tell_ax(client, trial_index, problem, outputs, obs_noise, drop_floored=drop_floored)
            journal.trial(
                trial_index, status="COMPLETED", node="survey",
                params=params, metrics=outputs, timings={},
                unreliable=problem.unreliable_metrics(outputs), extra=extra,
            )
            seeded += 1
            skipped += bool(outputs.get("prescreen_skip"))
            feasible += is_feasible(outputs, problem.outcome_constraints)
            if progress is None:
                print(f"Survey {trial_index:>3}: {params} -> {outputs}")
        batch = []
        if target_feasible and feasible < target_feasible and n_sobol < cap:
            k = min(survey_step, cap - n_sobol)
            batch = [(p, False) for p in
                     sobol_points(problem.parameters, k, seed=seed, skip=n_sobol)]
            n_sobol += k
            if progress is None:
                print(term.info(
                    f"Survey: {feasible}/{target_feasible} feasible after "
                    f"{n_sobol - k} Sobol point(s) -- drawing {k} more..."
                ))

    total = len(results)
    if target_feasible and feasible < target_feasible:
        print(term.warn(
            f"Survey: stopped at the {cap}-point cap with {feasible}/{target_feasible} "
            "feasible -- BO starts from fewer feasible points than asked for."
        ))
    per_point = elapsed / total if total else 0.0
    cache_note = f", {from_cache} from cache" if from_cache else ""
    if progress is not None:
        progress.survey_done(seeded, abandoned, feasible, elapsed, skipped=skipped)
    else:
        feas_note = term.ok(f"{feasible} feasible") if feasible else term.warn("0 feasible")
        if skipped:
            feas_note += f", {skipped} DC-skipped"
        print(
            f"Survey: {term.ok(f'{seeded} seeded')} ({feas_note}), "
            f"{term.warn(f'{abandoned} abandoned') if abandoned else '0 abandoned'} "
            f"in {_fmt_hms(elapsed)} "
            f"({total} sims in {rounds} parallel batch(es){cache_note}, "
            f"{_fmt_hms(per_point)}/point wall).\n"
        )
    return results


#: Set by the SIGINT handler (`bopac.cli`). A bare `KeyboardInterrupt` can be lost: when the signal
#: lands while Python runs a ctypes callback -- `threadpoolctl` scans loaded libraries that way on
#: every BO step -- the exception cannot cross C, is printed as "Exception ignored" and dropped,
#: and the campaign would run on to its last trial. The flag survives, and is checked at trial
#: boundaries.
INTERRUPT = threading.Event()


def _raise_if_interrupted() -> None:
    if INTERRUPT.is_set():
        raise KeyboardInterrupt


def run_campaign(
    problem: Problem,
    trials: int,
    out_dir: Path,
    *,
    survey_n: int = 0,
    seed: int | None = None,
    threads: int | None = None,
    bo: BoConfig | None = None,
    viz: VizConfig | None = None,
    progress: ProgressReporter | None = None,
    batch_id: str | None = None,
    batch_size: int = 1,
    cpu_slot: int = 0,
    survey_target_feasible: int | str | None = None,
    survey_max: int | None = None,
    survey_step: int = 16,
    seed_points: list[dict[str, float]] | None = None,
    dashboard: bool | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> None:
    """Run one Ax ask/tell campaign against `problem` and write its results.

    Optionally seeds the campaign with a Sobol `--survey` (`survey_n > 0`)
    before the loop starts, then asks Ax for `batch_size` candidate(s) per
    round (`batch_size=1`, the default, reproduces the old one-at-a-time
    loop exactly) and evaluates each round via `problem.evaluate_batch` --
    real parallelism for a `SpectreProblem` (`spectre_workers`), sequential
    for anything else. Ax still needs a round's results before proposing the
    next, so rounds themselves are sequential; only the round's own points
    run concurrently. A `KeyboardInterrupt` mid-loop is caught, not
    re-raised: the run is still finalized (journal + manifest + best.yaml)
    with whatever trials completed, and the caller is asked whether to keep
    or discard it. Every artifact (run directory, `trials.jsonl`,
    `manifest.json`, `best.yaml`, the optional dashboard) is written under
    `out_dir`; nothing is returned to the caller -- inspect the run
    directory (or `bopac.analysis`) instead.

    `batch_id` (see `journal.open_run`) is opaque here -- just forwarded into
    `status.json`/`manifest.json` so `cli.py`'s `--repeat N` children can be
    grouped on the board. `cpu_slot` (likewise from `--repeat`) picks which
    `threads`-core slice of the host a `model: saas` run pins itself to.

    `survey_target_feasible` (int or ``"auto"`` = max(2 * D, 10)) makes the
    survey adaptive -- see `_seed_from_survey`; `survey_max` caps it
    (default 4 * `survey_n`) and `survey_step` is the batch it grows by.
    `seed_points` are expert designs simulated with the survey (see
    `load_seed_points`). The journal's `survey_n` is updated to the number of
    survey trials actually run.

    `seed` is the campaign seed (`None`: unseeded, random). It seeds the
    Sobol survey and the dropout / TuRBO generator, and every round's ask
    runs with torch / numpy / `random` seeded from `derive_seed(seed, "ask",
    <trials so far>)` (restored afterwards), so the same config + seed with
    the same code, library versions and thread count proposes the same
    trials. Acqf recording (`viz`) never changes them (`_AcqfRecorder`).

    `dashboard` (default `None`) controls whether the end-of-run Ax HTML
    report (`journal.export_dashboard`, ~0.85 MB per run) is written:
    `None` defers to the `BOPAC_DASHBOARD=1` environment variable (`cli.py`
    also reads a `dashboard: true` config key into this same argument), and
    either way it's never written for an interrupted run. Off by default --
    the board's own Overview tab shows everything in it, and it once filled
    the home disk during a 600-run study.

    `provenance` (optional) is merged into the run's ``provenance`` block --
    `cli.py` adds the config file's path, the hash of its resolved content and
    the command line; everything else in it (code commit, library versions,
    host, threads, the resolved ``bo:`` / ``viz:`` / survey settings, the
    seeds) is collected here when the campaign starts
    (`bopac.optim.provenance`). It goes into ``status.json`` right away and
    into ``manifest.json`` at the end, with the per-round ask seeds.
    """
    batch_size = max(1, batch_size)
    drop_floored = bo is not None and bo.floored == "drop"
    if drop_floored:
        # the metrics no longer share one set of trials; let BoTorch's EI /
        # NEI input constructors accept that (Ax's MBM / default strategy)
        from bopac.optim.non_block import register

        register()
    target_feasible = resolve_survey_target(survey_target_feasible, len(problem.parameters))
    seed_points = list(seed_points or [])
    if target_feasible and survey_n <= 0:
        raise ValueError("survey_target_feasible needs a survey (survey_n > 0) to extend")
    if survey_max is None:
        survey_max = 4 * survey_n
    viz = viz or VizConfig()
    # acqf snapshots are taken between BO rounds only (see `_AcqfRecorder`)
    record_every, contour_every = viz.strides(batch_size)
    if viz.enabled and (record_every, contour_every) != (viz.record_every, viz.contour_stride):
        print(term.warn(
            f"viz: record_every {viz.record_every} / contour_every {viz.contour_stride} "
            f"is not a multiple of batch_size {batch_size} -- recording every "
            f"{record_every} / {contour_every} trials instead (whole rounds)"
        ))
    # Expected and noisy while every point is still infeasible (early in a
    # constrained campaign) -- it fires from BoTorch on every acquisition build
    # and, unmuted, tears through the live progress display.
    warnings.filterwarnings(
        "ignore", message="When all training points are infeasible", module="botorch.*"
    )
    # qLogEHVI's fused C++ kernel (ehvi / nehvi only) JIT-compiles on first use;
    # it can't build on a box with an old compiler or no Python dev headers.
    # The pure-Python path is correct, just ~3x slower on the acqf eval -- see
    # README ("faster multi-objective"). Muted so it prints once, not per run.
    warnings.filterwarnings("ignore", message="Failed to compile fused qLogEHVI")
    if threads:
        _cap_torch_threads(threads)
        if bo is not None and bo.model == "saas":
            _cap_jax_threads(threads, cpu_slot=cpu_slot)
    # What ran (bopac.optim.provenance), taken now rather than at finalize: a
    # `git pull` during a long campaign must not change the recorded commit.
    prov: dict[str, Any] = {
        "code": code_version(),
        "versions": library_versions(),
        "host": host_info(),
        "threads": thread_info(threads),
        "bo": resolved_bo(bo, len(problem.parameters)),
        "viz": resolved_viz(viz, batch_size),
        "survey": {
            "n": survey_n, "target_feasible": survey_target_feasible,
            "target_feasible_resolved": target_feasible, "max": survey_max,
            "step": survey_step, "seed_points": len(seed_points),
        },
        "prescreen": prescreen_mode(problem),
        "rng": {"seed": seed},
        **dict(provenance or {}),
    }
    problem.setup()
    try:
        client = Client()
        client.configure_experiment(name=problem.name, parameters=list(problem.parameters))
        client.configure_optimization(
            objective=problem.objective,
            outcome_constraints=list(problem.outcome_constraints) or None,
        )

        obj_specs = objective_metrics(problem.objective)     # [(metric, maximize), ...]
        obj_metric, maximize = obj_specs[0]
        moo = len(obj_specs) > 1
        obs_noise = bo.obs_noise if bo is not None else 0.0

        if moo:  # pre-build BoTorch's fused qLogEHVI kernel (best-effort)
            from bopac._cppext import ensure_fused_kernel

            status = ensure_fused_kernel()
            if status != "present":
                print(term.dim(f"fused qLogEHVI kernel: {status}"))

        # cheap_truth (bopac.optim.convergence): only a synthetic problem
        # opts in (a real circuit's "truth" needs a simulation, never
        # cheap) -- the dropout node has no `Problem` reference of its own,
        # so it's handed just this one function. One-level unwrap past
        # `CachedProblem` only (same convention as the sizer lookup at
        # finalize time, below) -- calling the *raw* evaluate() avoids
        # spamming the on-disk cache file with ~1024 synthetic points every
        # BO step; `FixedProblem`, if present, stays in the loop (its own
        # `evaluate()` merges the fixed dims back in, which the truth
        # function needs too, over the same reduced parameter set `conv_U`
        # is built over).
        truth_problem = getattr(problem, "_inner", problem)
        truth_fn = make_truth_fn(truth_problem, obj_metric)
        strategy = (
            build_generation_strategy(
                bo, seed=seed, n_objectives=len(obj_specs), truth_fn=truth_fn,
            )
            if bo is not None else None
        )
        if strategy is not None:
            client.set_generation_strategy(generation_strategy=strategy)
            print(term.dim(f"generation strategy: {strategy.name}"))
        if obs_noise > 0:
            print(term.dim(f"observation noise: {obs_noise:.1%} relative SEM per metric"))
        journal = open_run(
            out_dir, f"{problem.name}_{obj_metric}",
            problem=problem.name, objective=problem.objective,
            outcome_constraints=list(problem.outcome_constraints),
            parameters=[
                {"name": p.name, "bounds": list(p.bounds), "scaling": p.scaling}
                for p in problem.parameters
            ],
            trials_planned=trials, survey_n=survey_n, batch_id=batch_id,
        )
        run_dir = journal.run_dir
        run_name = journal.run_name
        journal.update_status(batch_size=batch_size, provenance=prov)
        # A single, greppable marker line -- `bopac-run --repeat`'s host-
        # distribution / Ctrl-C handling (cli.py's `_run_repeated`) parses
        # this out of each child's relayed output to know which directory to
        # offer for deletion on an interrupt, since the run name (timestamp +
        # disambiguator) is only decided here, not predictable beforehand.
        print(term.dim(f"run_dir: {run_dir}"))
        parameter_names = [p.name for p in problem.parameters]

        # Fixed quasi-random point set for `conv_sd_mean` (see
        # bopac.optim.convergence) -- built once per campaign so every BO
        # step's "total model uncertainty" is read against the same
        # yardstick. `None` only if scipy's qmc Sobol construction itself
        # fails (bad seed/dimension) -- conv_* columns are then just absent
        # for the whole run rather than aborting it.
        conv_U = None
        conv_truth_raw = None
        try:
            conv_U = conv_points(len(problem.parameters), seed)
            if truth_fn is not None:
                param_cfgs = client._experiment.search_space.parameters
                conv_truth_raw = mbm_truth_values(conv_U, parameter_names, param_cfgs, truth_fn)
        except Exception as exc:  # noqa: BLE001
            print(term.dim(f"  (convergence point set unavailable: {exc})"))

        # running best feasible value per objective metric -- kept in memory for
        # the live progress reporter; the convergence curve itself is derived at
        # read time in `bopac.analysis` (`Run.running_best`), not persisted.
        best_obj: dict[str, float] = {}

        # Every completed trial's full evaluate() output (objective + constraints
        # + the non-Ax diagnostics), keyed by trial_index -- persisted at
        # finalization as `diagnostics.parquet` so analysis doesn't have to
        # reconstruct the per-device operating point.
        diag_rows: dict[int, dict] = {}

        def _note_best(outputs: dict | None) -> None:
            """Update `best_obj` in place if this trial is feasible and beats
            the running best for any objective metric. An abandoned or
            infeasible trial leaves `best_obj` untouched -- it never counts
            as an improvement."""
            feasible = outputs is not None and is_feasible(
                outputs, problem.outcome_constraints
            )
            for metric, maximise in obj_specs:
                v = outputs.get(metric) if (feasible and outputs is not None) else None
                if v is not None:
                    v = float(v)
                    cur = best_obj.get(metric)
                    if cur is None or (v > cur if maximise else v < cur):
                        best_obj[metric] = v

        sim_total = bo_total = 0.0
        completed = abandoned = done = 0
        ask_seeds: list[list[int]] = []   # [trials before the round, its ask seed]
        interrupted = False
        loop_start = time.perf_counter()
        acqf_rec = (
            _AcqfRecorder(client, problem, journal, viz, truth_fn=truth_fn)
            if viz.enabled else None
        )

        # The reporter is a context manager scoped to *just* the loop: a normal
        # return AND the KeyboardInterrupt below both leave this `with` block, so
        # `rich.live.Live` is always torn down before finalization prompts on
        # stdin. `progress is None` -> nullcontext + today's verbose print()s.
        try:
            with progress or nullcontext():
                if survey_n > 0 or seed_points:
                    survey_out = _seed_from_survey(
                        client, problem, journal, survey_n, seed, progress, obs_noise,
                        target_feasible=target_feasible, survey_max=survey_max,
                        survey_step=survey_step, seed_points=seed_points,
                        drop_floored=drop_floored,
                    )
                    for i, out in enumerate(survey_out):
                        _note_best(out)
                        if out is not None:
                            diag_rows[i] = out
                    # An adaptive survey / seed designs change how many survey
                    # trials there are; everything downstream (acqf snapshot
                    # indices, manifest, the board's "end of survey") keys off it.
                    if len(survey_out) != survey_n:
                        survey_n = len(survey_out)
                        journal.update_status(survey_n=survey_n)

                loop_start = time.perf_counter()  # exclude the survey from the loop timer
                done = 0
                next_record, next_contour = record_every, contour_every  # in BO trials
                using_saas = bo is not None and bo.model == "saas"
                while done < trials:
                    _raise_if_interrupted()
                    n = min(batch_size, trials - done)
                    t_viz_round: float | None = None
                    if acqf_rec is not None:
                        # the last snapshot's predicts read the adapter this ask refits
                        t = time.perf_counter()
                        if acqf_rec.wait():
                            t_viz_round = time.perf_counter() - t
                    # A seeded campaign seeds torch / numpy / random for each ask (Ax's
                    # MBM node draws its raw samples and MC base samples from torch's
                    # global generator), a fresh seed per round; unseeded stays random.
                    # Under the RNG lock either way: the recorder fits / predicts on its
                    # own thread (bopac.optim.rng).
                    n_before = len(client._experiment.trials)
                    ask_seed = None if seed is None else derive_seed(seed, "ask", n_before)
                    if ask_seed is not None:
                        ask_seeds.append([n_before, ask_seed])
                    t = time.perf_counter()
                    with global_rng(ask_seed):
                        next_trials = client.get_next_trials(max_trials=n)
                    t_ask_round = time.perf_counter() - t
                    t_ask = t_ask_round / len(next_trials) if next_trials else t_ask_round
                    if using_saas:
                        # model: saas re-fits on a training set one round
                        # bigger every time -- every round is therefore a
                        # never-before-seen array shape, and JAX recompiles
                        # (and *keeps*, uncollected) a fresh XLA executable
                        # for every distinct shape it sees. Confirmed the
                        # hard way (2026-09-23): a real campaign hit
                        # "LLVM ERROR: Unable to allocate section memory!"
                        # reproducibly ~19 rounds in (~76 real trials at
                        # batch_size=4) -- not data-dependent, just enough
                        # accumulated never-freed compiled code to blow the
                        # compiler's own memory budget. clear_caches() is
                        # JAX's own documented mitigation; it doesn't always
                        # reclaim everything (a known JAX memory-leak-class
                        # issue), but it measurably slows the growth, so
                        # call it every round rather than let it compound
                        # for the whole campaign.
                        import jax

                        t = time.perf_counter()
                        jax.clear_caches()
                        t_jax_clear = (time.perf_counter() - t) / max(1, len(next_trials))
                    else:
                        t_jax_clear = None

                    trial_indices = list(next_trials.keys())
                    batch_params = [_floats(next_trials[ti]) for ti in trial_indices]

                    # Record the GP surface at round boundaries only: right after the
                    # ask of the first round (the model fit on the survey alone) and
                    # then at the first round boundary at or past every multiple of
                    # `record_every` BO trials (whole rounds, see `VizConfig.strides`;
                    # "at or past" so that a short round -- Ax can return fewer
                    # candidates than asked -- does not end the recording); contours
                    # likewise every `contour_every`. The snapshot is the model that
                    # proposed this round, labelled with the round's first trial. Only
                    # the model/acqf extraction blocks here; the grid predictions +
                    # parquet writes run on the recorder's thread while this round
                    # simulates.
                    if acqf_rec is not None and trial_indices:
                        post_survey = survey_n > 0 and done == 0
                        if post_survey or (done > 0 and done >= next_record):
                            with_contour = post_survey or done >= next_contour
                            t = time.perf_counter()
                            acqf_rec.record(trial_indices[0], with_contour=with_contour)
                            t_viz_round = (t_viz_round or 0.0) + time.perf_counter() - t
                            next_record = (done // record_every + 1) * record_every
                            if with_contour:
                                next_contour = (done // contour_every + 1) * contour_every

                    t = time.perf_counter()
                    batch_outputs = problem.evaluate_batch(batch_params)
                    t_sim_round = time.perf_counter() - t
                    t_sim = t_sim_round / len(batch_outputs) if batch_outputs else t_sim_round
                    # per-point stage wall times (SpectreProblem: render /
                    # spectre / vb_parse / psf_parse / extract) -- *not* divided by the
                    # batch like t_sim: points run concurrently, so each is
                    # that point's own cost.
                    batch_stages = list(getattr(problem, "last_batch_timings", None) or [])
                    if len(batch_stages) != len(batch_outputs):
                        batch_stages = [{}] * len(batch_outputs)
                    batch_hits = list(getattr(problem, "last_batch_hits", None) or [])
                    if len(batch_hits) != len(batch_outputs):
                        batch_hits = [bool(getattr(problem, "last_hit", False))] * len(
                            batch_outputs
                        )

                    for trial_index, parameters, outputs, cache_hit, stages in zip(
                        trial_indices, batch_params, batch_outputs, batch_hits, batch_stages,
                        strict=True,
                    ):
                        # recorder time (waiting for the last snapshot + taking this
                        # round's) is booked on the round's first trial
                        t_viz, t_viz_round = t_viz_round, None
                        done += 1
                        t = time.perf_counter()
                        if outputs is None:
                            client.mark_trial_abandoned(trial_index=trial_index)
                            abandoned += 1
                        else:
                            _tell_ax(
                                client, trial_index, problem, outputs, obs_noise,
                                drop_floored=drop_floored,
                            )
                            completed += 1
                            diag_rows[trial_index] = outputs
                        t_tell = time.perf_counter() - t

                        t_bo = t_ask + t_tell
                        sim_total += t_sim
                        bo_total += t_bo
                        elapsed = time.perf_counter() - loop_start
                        eta = elapsed / done * (trials - done)

                        _note_best(outputs)

                        # Dropout-node conv_* columns ride on its own
                        # provenance (`DropoutGenerator.candidate`'s meta);
                        # the MBM path has no such per-trial metadata to
                        # piggyback on, so it's computed here instead --
                        # best-effort, {} on anything but an MBM-generated
                        # completed trial (see `convergence.mbm_conv_extra`).
                        extra = trial_provenance(client, trial_index) or {}
                        t_conv = None
                        if conv_U is not None and outputs is not None:
                            t = time.perf_counter()
                            conv_extra = mbm_conv_extra(
                                client, trial_index, obj_metric, parameters,
                                conv_U, parameter_names,
                                maximize=maximize, conv_truth_raw=conv_truth_raw,
                            )
                            if conv_extra:
                                t_conv = time.perf_counter() - t
                                extra = {**extra, **conv_extra}

                        journal.trial(
                            trial_index,
                            status="ABANDONED" if outputs is None else "COMPLETED",
                            node=_gen_node_name(client, trial_index),
                            params=parameters,
                            metrics=outputs,
                            timings={
                                "sim": t_sim, "bo": t_bo, "ask": t_ask, "tell": t_tell,
                                **stages,
                                **({"jax_clear": t_jax_clear} if t_jax_clear is not None else {}),
                                **({"viz": t_viz} if t_viz is not None else {}),
                                **({"conv": t_conv} if t_conv is not None else {}),
                            },
                            unreliable=(
                                problem.unreliable_metrics(outputs)
                                if outputs is not None else None
                            ),
                            extra=extra or None,
                        )

                        if progress is not None:
                            _obj_val = outputs.get(obj_metric) if outputs is not None else None
                            progress.trial(
                                trial_index,
                                _gen_node_name(client, trial_index),
                                float(_obj_val) if _obj_val is not None else None,
                                outputs is None,
                                outputs is not None
                                and is_feasible(outputs, problem.outcome_constraints),
                                best_obj.get(obj_metric),
                                t_sim, t_bo, elapsed, eta,
                                skipped=bool(outputs and outputs.get("prescreen_skip")),
                            )
                        else:
                            raw_verdict = "abandoned" if outputs is None else "ok"
                            verdict = (term.bad if outputs is None else term.ok)(
                                f"{raw_verdict:<9}"
                            )
                            marker = term.warn(" [cache]") if cache_hit else ""
                            detail = term.dim(
                                f"(sim {_fmt_hms(t_sim)} | BO {_fmt_hms(t_bo)})  "
                                f"elapsed {_fmt_hms(elapsed)}  eta {_fmt_hms(eta)}"
                            )
                            print(
                                f"{term.info(f'[{done:>3}/{trials}]')} trial {trial_index:<3} "
                                f"{verdict}{marker}  {_fmt_hms(t_sim + t_bo):>6}  {detail}"
                            )
                            if outputs is None:
                                print(
                                    term.dim(f"           {parameters} ")
                                    + term.bad("— failed")
                                )
                            else:
                                print(term.dim(f"           {parameters} -> {outputs}"))
        except KeyboardInterrupt:
            interrupted = True
            INTERRUPT.clear()   # consumed (an in-process caller may run another campaign)
            print(term.warn(
                f"\n\nCtrl-C — stopping the campaign after "
                f"{completed + abandoned}/{trials} trial(s) "
                f"({completed} completed, {abandoned} abandoned)."
            ))

        loop_elapsed = time.perf_counter() - loop_start
        if acqf_rec is not None:
            if not interrupted and trials > 0:
                # final GP-surface snapshot at the LAST real trial index
                # (survey_n .. survey_n+trials-1), never dropped
                acqf_rec.record(survey_n + trials - 1, with_contour=True)
            acqf_rec.close()  # wait for the in-flight snapshot, shut the pool down
        accounted = sim_total + bo_total or 1.0
        print(
            term.paint(
                f"\nCampaign loop: {completed} completed, {abandoned} abandoned in "
                f"{_fmt_hms(loop_elapsed)}  "
                f"(sim {_fmt_hms(sim_total)} {100 * sim_total / accounted:.0f}%, "
                f"BO {_fmt_hms(bo_total)} {100 * bo_total / accounted:.0f}%)",
                "bold",
            )
        )
    finally:
        problem.teardown()

    # A Ctrl-C'd campaign still has real trial data; offer to keep it (finalized
    # like any other run, minus the slow dashboard export) or throw it away.
    if interrupted and _ask_yes_no(
        f"\nDiscard this interrupted run ({run_name})?"
    ):
        shutil.rmtree(run_dir, ignore_errors=True)
        print(term.dim(f"Deleted run {run_name}."))
        return

    run_dir.mkdir(parents=True, exist_ok=True)

    # Mark the run terminal in status.json *before* the finalize-time artifact
    # writes below -- the campaign loop has finished; a later best.yaml /
    # trials.parquet write failing should not leave the run looking "running"
    # forever (indistinguishable from a hard kill).
    journal.finish(
        state="interrupted" if interrupted else "finished",
        counts={"completed": completed, "abandoned": abandoned},
        timing_seconds={"loop": loop_elapsed, "sim": sim_total, "bo": bo_total},
    )

    inner = getattr(problem, "_inner", problem)  # unwrap CachedProblem
    sizer = getattr(inner, "_size_params", None) or getattr(inner, "_netlist_params", None)

    def _point(params, metrics, trial_idx) -> dict[str, Any]:
        """Assemble one `best.yaml` / Pareto-frontier entry: the raw BO
        parameters, Ax's modeled metrics, the netlist/maestro-ready sizing
        (finger-split etc., if the problem exposes a sizer), and -- for a
        trial bopac actually ran -- the measured outputs, which can read
        noticeably differently from the model's mean/SEM prediction."""
        entry: dict[str, Any] = {
            "parameters": dict(params),
            # model prediction (mean, sem) -- can differ a lot from the raw
            # sim; see `measured`.
            "metrics": dict(metrics or {}),
        }
        if sizer is not None:
            entry["netlist_parameters"] = sizer(dict(params))  # finger-split as rendered
        if trial_idx is not None and trial_idx in diag_rows:
            entry["measured"] = diag_rows[trial_idx]
        return entry

    best_summary = ""  # one line for the closing "===== Best result =====" block
    # best.yaml's model predictions may refit / sample too: seeded like an ask
    best_rng = global_rng(None if seed is None else derive_seed(seed, "best"))
    if moo:
        # one Pareto set, not one best point. get_pareto_frontier() ->
        # [(params, {metric: (mean, sem)}, trial_index, arm_name), ...]
        try:
            with best_rng:
                front = client.get_pareto_frontier()
        except Exception as exc:  # noqa: BLE001 -- never lose the trial data below
            front = []
            print(term.warn(f"\nCould not compute the Pareto frontier ({exc})."))
        if front:
            payload = {"objectives": [m for m, _ in obj_specs],
                       "pareto": [_point(p, m, t) for p, m, t, _ in front]}
            (run_dir / "best.yaml").write_text(yaml.safe_dump(_native(payload)))
            best_summary = f"Pareto frontier: {len(front)} point(s) (see best.yaml)"
        else:
            best_summary = "(no Pareto frontier)"
    else:
        # get_best_parameterization() can raise (rather than return None) when
        # no trial satisfies every outcome_constraint within its CI -- normal
        # early in a constrained campaign. Don't lose the trial data below.
        try:
            with best_rng:
                bp, bm, bt = client.get_best_parameterization()[:3]
            (run_dir / "best.yaml").write_text(yaml.safe_dump(_native(_point(bp, bm, bt))))
            best_summary = f"{dict(bp)}\n{dict(bm or {})}"
        except (AssertionError, UnsupportedError):
            # (UnsupportedError: "no trials have been run yet" -- stopped before the first one)
            print(term.warn("\nNo trial satisfied all outcome_constraints; skipping best.yaml."))
            best_summary = "(none feasible)"

    client.summarize().to_parquet(run_dir / "trials.parquet")

    # One self-contained row per completed trial: `trial_index` + every metric
    # evaluate() returned (union across trials, NaN-filled). Redundant with
    # trials.parquet for the modelled metrics, but keeps every diagnostic the
    # surrogate never saw in one place. Written here (not further down) so an
    # interrupted run keeps its diagnostics too.
    wrote_diagnostics = bool(diag_rows)
    if wrote_diagnostics:
        pd.DataFrame(
            [{"trial_index": ti, **_native(out)} for ti, out in sorted(diag_rows.items())]
        ).to_parquet(run_dir / "diagnostics.parquet")

    manifest = {
        "schema": 1,
        "diagnostics": wrote_diagnostics,
        "run_name": run_name,
        "problem": problem.name,
        "objective": problem.objective,
        "objective_metric": obj_metric,   # the first objective (back-compat)
        "objectives": [{"metric": m, "maximize": mx} for m, mx in obj_specs],
        "maximize": maximize,
        "multi_objective": moo,
        "outcome_constraints": list(problem.outcome_constraints),
        "parameters": [
            {"name": p.name, "bounds": list(p.bounds), "scaling": p.scaling}
            for p in problem.parameters
        ],
        # non-empty only for a `--fix NAME=VALUE` run (FixedProblem) -- kept
        # here so a later look at this run's manifest can still tell what
        # was held constant, since it no longer shows up in "parameters"
        # (the whole point of --fix is dropping it from the search space).
        "fixed_parameters": dict(getattr(problem, "_fixed", {})),
        "survey_n": survey_n,
        "seed": seed,
        "trials": trials,
        "generation_strategy": strategy.name if strategy is not None else "ax-default",
        "obs_noise": obs_noise,
        "threads": threads,
        "counts": {"completed": completed, "abandoned": abandoned},
        "timing_seconds": {"loop": loop_elapsed, "sim": sim_total, "bo": bo_total},
        "interrupted": interrupted,
        "batch_size": batch_size,
        # what ran -- see `bopac.optim.provenance` and docs/configs.md#reproducibility
        "provenance": {**prov, "rng": {**prov["rng"], "ask_seeds": ask_seeds}},
    }
    if batch_id:
        manifest["batch_id"] = batch_id
    (run_dir / "manifest.json").write_text(json.dumps(_native(manifest), indent=2))

    # Opt-in (see `dashboard`'s own docstring): ~0.85 MB of HTML per run
    # (it embeds plotly.js), and the board's Overview tab already shows
    # everything in it -- a 600-run study once filled the home disk on
    # this.
    want_dashboard = (
        dashboard if dashboard is not None else os.environ.get("BOPAC_DASHBOARD") == "1"
    )
    if not interrupted and want_dashboard:
        export_dashboard(client, run_dir, parameter_names, obj_metric)

    tag = " (interrupted)" if interrupted else ""
    print(term.paint(f"\n===== Best result ({problem.name}){tag} =====", "bold"))
    print(term.ok(best_summary) if "none" not in best_summary else term.warn(best_summary))
    print(term.dim(f"\nResults written to {run_dir}"))

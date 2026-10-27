"""Common interface every optimization problem (circuit or synthetic) implements."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

from ax.api.configs import RangeParameterConfig

from bopac import spectre, tech, term, virtuoso
from bopac.sizing import GRID_UM, quantize_geometry

_UNSET: Any = object()  # sentinel: "argument not passed" vs. an explicit None


class Problem(ABC):
    """A parameter space + objective + evaluator, decoupled from the Ax trial loop.

    Subclass this once per circuit (or benchmark). `optim.runner.run_campaign`
    drives instances of this class; it never needs to know how a particular
    problem measures its outputs.
    """

    # Set in the class body of each subclass (see e.g. `Ota5T`); `CachedProblem`
    # instead forwards them from the problem it wraps. Plain annotations, not
    # `ClassVar`, so both bindings type-check (RUF012 is muted for problems/).
    name: str
    parameters: Sequence[RangeParameterConfig]
    objective: str
    outcome_constraints: Sequence[str] = ()

    #: Bump this whenever `evaluate()`/`_extract_metrics()`'s *return shape*
    #: changes (a metric added, renamed, or removed) -- `CachedProblem` reads
    #: it and discards its whole on-disk cache the first time it sees a
    #: mismatch, rather than silently replaying old metrics dicts that are
    #: missing whatever's new. Caught the hard way: adding `settleTime` as
    #: the objective, most of a cached Sobol survey's points came back from
    #: disk without it (an old cache entry, keyed only on parameters, has no
    #: idea the extraction code changed) -- Ax/BoTorch's qLogEI input
    #: constructor then hard-errors ("Currently only block designs are
    #: supported") on the resulting ragged per-metric observation counts,
    #: not just a quietly-wrong result.
    cache_version: int = 1

    #: Opt-in for `bopac.optim.convergence`'s model-vs-truth columns
    #: (`conv_rmse_true` / `conv_cover95` / their `_near` siblings): `True`
    #: promises `evaluate()` is a pure, deterministic, *instant* function
    #: with no side effects -- safe to call directly, off-trial, hundreds of
    #: times per BO step (once per point in the fixed convergence point
    #: set). Only ever `True` for a synthetic benchmark (e.g. `Booth`): a
    #: real circuit's "truth" needs an actual simulation, which is never
    #: cheap. Default `False` -- those columns are then simply absent.
    cheap_truth: bool = False

    #: bopac parameter/netlist name -> ADE design-variable name in the
    #: cellview, for `bopac-maestro`. Only the names that differ; anything
    #: unmapped is pushed as-is.
    maestro_var_names: dict[str, str] = {}

    def setup(self) -> None:
        """Called once before the campaign starts. Default: no-op."""

    @abstractmethod
    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        """Run one trial. Return {metric_name: value} for every measured metric,
        or None if the trial failed and should be abandoned."""

    def evaluate_batch(
        self, parameters_list: Sequence[dict[str, float]]
    ) -> list[dict[str, float] | None]:
        """Evaluate several points at once, returning results in input order.

        Default: evaluate sequentially. A problem whose simulator can run
        points concurrently (e.g. `Ota5T` with the direct-Spectre backend)
        overrides this to dispatch them in parallel -- used by
        `run_campaign`'s ``--survey`` seeding step.
        """
        return [self.evaluate(p) for p in parameters_list]

    def unreliable_metrics(self, outputs: dict[str, float]) -> set[str]:
        """Names of metrics in `outputs` that are placeholder/floor values
        for this trial, not real measurements -- e.g. a fixed floor an
        `_extract_metrics` reports when some precondition wasn't met (no
        oscillation, no unity-gain frequency, ...) so every trial still
        reports the same set of metrics (Ax/BoTorch's acqf construction
        requires a "block design" -- every declared metric present on every
        trial, confirmed against this project's actual installed Ax/BoTorch:
        leaving a metric out crashes with `NotImplementedError: Currently
        only block designs are supported`, not just silently ignored).

        `run_campaign`'s `_ax_raw_data` attaches a very large SEM to
        whatever this returns instead of the usual exact-or-`obs_noise`
        value, so the surrogate treats a floor as near-uninformative rather
        than fitting it as if it were a precise reading -- without that, a
        pile of trials floored at the same constant distorts the objective/
        constraint GP with an artificial discontinuity that has nothing to
        do with the real response surface.

        Default: empty -- every value in `outputs` is a real reading.
        Override when `_extract_metrics` floors something conditionally
        (an oscillator's figure of merit when nothing oscillated, say)."""
        _ = outputs
        return set()

    def simulation_key(self, parameters: dict[str, float]) -> dict[str, float]:
        """What actually gets simulated for ``parameters`` -- the on-disk
        cache (`CachedProblem`) keys on this, so two parameter sets that
        produce the same circuit share one result. Default: the parameters
        themselves; `SpectreProblem` overrides it with the grid-snapped
        netlist values."""
        return dict(parameters)

    def floored_metrics(self, outputs: dict[str, float]) -> set[str]:
        """Names of metrics in `outputs` that hold a placeholder sentinel
        because the measurement doesn't exist for this trial (a dead loop has
        no unity-gain frequency, so its `gbw`/`pm` are floored to fixed
        values). Distinct from `unreliable_metrics` (an imprecise reading
        reported with a wide SEM): with ``bo: {floored: drop}`` the runner
        leaves these metrics out of the trial's Ax data entirely, so a
        missing-data-aware generation node (`strategy: dropout` with
        per-metric training sets) never fits a fake value. The journal still
        records them. Default: empty."""
        _ = outputs
        return set()

    def teardown(self) -> None:
        """Called once after the campaign ends. Default: no-op."""


def uses_unreliable_metrics(problem: Problem) -> bool:
    """Whether the innermost problem (under any `CachedProblem`/
    `FixedProblem` wrappers, which only forward the call) actually
    overrides `Problem.unreliable_metrics`."""
    inner = problem
    while (nxt := getattr(inner, "_inner", None) or getattr(inner, "_wrapped", None)) is not None:
        inner = nxt
    return type(inner).unreliable_metrics is not Problem.unreliable_metrics


class VirtuosoProblem(Problem):
    """Base for problems backed by a live Virtuoso/Maestro session."""

    client: Any
    session: Any

    def __init__(self, port: int = 65432) -> None:
        self.port = port
        self.client: Any = None
        self.session: Any = None

    def setup(self) -> None:
        self.client, self.session = virtuoso.connect(self.port)

    def _size_params(self, parameters: dict[str, float]) -> dict[str, float]:
        """BO parameters -> maestro design-variable overrides (finger split,
        tied lengths, ...). Default: identity. Override to add structural
        transforms the cellview needs but BO doesn't search over directly
        (e.g. `bopac.sizing.split_fingers` turning a *total*-width BO
        variable into the per-finger width + finger-count pair the schematic
        actually references)."""
        return dict(parameters)

    def simulate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        """Set design variables, run the simulation, return measured outputs.

        Returns None instead of raising so a single bad operating point
        (simulation crash, timeout) abandons one trial rather than the
        whole campaign.
        """
        str_parameters = {
            name: str(value) for name, value in self._size_params(parameters).items()
        }
        try:
            return virtuoso.simulate(self.client, self.session, str_parameters)
        except (RuntimeError, TimeoutError):
            return None

    def simulate_batch(
        self, parameters_list: Sequence[dict[str, float]]
    ) -> list[dict[str, float] | None]:
        """Simulate several points in one Maestro run, dispatched in parallel
        (one corner per point; see `bopac.virtuoso.simulate_batch`). Results
        in input order; None for a point whose outputs didn't come back.

        A whole-run failure (crash, timeout) returns all-None rather than
        raising, so `--survey` seeding degrades to "no seeds" not "campaign
        aborted".
        """
        str_list = [
            {name: str(value) for name, value in self._size_params(p).items()}
            for p in parameters_list
        ]
        try:
            outs = virtuoso.simulate_batch(self.client, self.session, str_list)
        except (RuntimeError, TimeoutError):
            return [None] * len(parameters_list)
        return [o or None for o in outs]


class SpectreProblem(Problem):
    """Base for problems simulated by rendering a netlist and running Spectre
    directly (`bopac.spectre`) -- no live Virtuoso session needed.

    The counterpart to `VirtuosoProblem`: this class owns the render / run /
    parallel-dispatch / log-capture plumbing and the PDK model-path
    environment. A subclass supplies just the circuit-specific parts:

      - `netlist_path` (class attribute, or the `netlist_path=` kwarg) --
        the exported point netlist whose `parameters` statement holds the
        design variables and whose analyses produce the raw output;
      - `_extract_metrics(data)` -- turn the parsed PSF dict into the
        `{metric: value}` dict Ax consumes, or None if it can't be read.

    Every point (sequential trial or parallel survey) flows through
    `_metrics_from_result`, so failure handling, the environment-error
    abort, and log dumping are identical on both paths.
    """

    #: Default netlist; a subclass usually sets this as a class attribute, and
    #: the `netlist_path=` kwarg can override it per instance.
    netlist_path: Path
    #: Default PDK model root, used when `spectre_model_path=` isn't passed and
    #: `tech.yaml` names none (see `bopac.tech`).
    default_spectre_model_path: str | None = None
    #: Glob patterns for raw PSF files the standard directory parser skips
    #: (e.g. ``("*.stb",)`` for a stability analysis); a subclass sets this so
    #: their traces reach ``_extract_metrics`` in ``data``.
    spectre_extra_psf: Sequence[str] = ()
    #: Optional second netlist run for every point *after* the main one (same
    #: ``parameters`` overrides), for an analysis that is best kept in its own
    #: deck -- e.g. an autonomous ``pss`` + ``pnoise`` that must not share the
    #: main transient's stimuli. Its parsed traces reach ``_extract_metrics``
    #: in ``data`` with an ``aux_`` prefix. A failed aux run doesn't abandon
    #: the point: the ``aux_`` keys are simply absent, so ``_extract_metrics``
    #: must floor whatever it derives from them.
    aux_netlist_path: Path | None = None
    #: ``spectre_extra_psf`` equivalent for the aux run (e.g. ``("*.pnoise",)``).
    aux_extra_psf: Sequence[str] = ()
    #: False: `simulate_netlist(s)` reads no PSF at all and the subclass
    #: evaluates the kept raw directory itself (`SpecProblem` + OCEAN).
    parse_psf: bool = True

    def __init__(
        self,
        *,
        netlist_path: str | Path | None = None,
        spectre_model_path: str | Path | None = _UNSET,
        spectre_debug: bool = False,
        spectre_work_dir: str | Path | None = None,
        spectre_workers: int = 4,
        spectre_mode: str = "spectre",
        spectre_fast_psf_parser: bool = False,
        spectre_psf_format: str = "psfascii",
        geometry_grid_um: float | None = GRID_UM,
    ) -> None:
        if netlist_path is not None:
            self.netlist_path = Path(netlist_path)
        # `_UNSET` -> the model path of `tech.yaml`, else the class default; an
        # explicit None leaves `$SPECTRE_MODEL_PATH` unset.
        if spectre_model_path is _UNSET:
            spectre_model_path = tech.spectre_model_path() or self.default_spectre_model_path
        # spectre_model_path: PDK model root, expanded into the netlist's
        #   `include "$SPECTRE_MODEL_PATH/..."` (see spectre.render_netlist).
        # spectre_debug: print Spectre's log after every trial (always on any
        #   abandoned trial regardless).
        # spectre_work_dir: keep each run's netlist + raw output + log here,
        #   one subdir per point, instead of a deleted temp dir.
        # spectre_workers: concurrent Spectre jobs in evaluate_batch (the
        #   --survey seeding step); the sequential loop still runs one a time.
        # spectre_mode: "spectre" (classic, default -- unchanged behaviour)
        #   or one of virtuoso_bridge's Spectre X / APS presets ("aps", "x",
        #   "cx", "ax", "mx", "lx", "vx") -- the "mx"/"ax" multithreaded
        #   engines are usually markedly faster than classic on a pss+pnoise
        #   deck like this, at a small, Cadence-documented accuracy delta
        #   from classic (not bit-identical -- don't switch mid-campaign).
        # spectre_fast_psf_parser: "spectre_extra_psf"/"aux_extra_psf" files
        #   (e.g. `*.stb`, `*.pss`, `*.pnoise`) are parsed by the Rust-backed
        #   `bopac_psf` extension instead of virtuoso_bridge's pure-Python
        #   parser (see `bopac.spectre._merge_extra_psf`) -- opt-in, off by
        #   default; unproven-in-production like `spectre_mode`. Needs the
        #   `bopac_psf` extension built/installed (`rust/bopac_psf/`,
        #   `uv sync --extra fast-psf`) -- raises a clear, single-point
        #   failure (not an import error at module load) if it isn't. Only
        #   affects this extra-PSF merge; `SpectreSimulator.run_simulation`'s
        #   own "standard" PSF parsing is third-party code, out of scope.
        # geometry_grid_um: every simulated w_/wf_/l_ value is snapped to this
        #   grid (bopac.sizing.quantize_geometry; default 1 nm). None disables.
        self.geometry_grid_um = geometry_grid_um
        self.spectre_model_path = str(spectre_model_path) if spectre_model_path else None
        self.spectre_debug = spectre_debug
        self.spectre_work_dir = Path(spectre_work_dir) if spectre_work_dir else None
        self.spectre_workers = spectre_workers
        self.spectre_args = spectre.spectre_mode_args(spectre_mode)
        # spectre_psf_format: Spectre's `-format` -- "psfascii" (default) or
        #   "psfbin" (binary PSF: smaller, faster to write and parse; read
        #   only by `bopac_psf`, so it implies spectre_fast_psf_parser).
        if spectre_psf_format not in spectre.PSF_FORMATS:
            raise ValueError(
                f"spectre_psf_format must be one of {spectre.PSF_FORMATS}, "
                f"got {spectre_psf_format!r}"
            )
        self.spectre_psf_format = spectre_psf_format
        self.spectre_fast_psf_parser = spectre_fast_psf_parser or spectre_psf_format == "psfbin"
        self._trial_count = 0
        # Per-point stage wall times (seconds) from the most recent
        # evaluate() / evaluate_batch() -- `spectre.TIMINGS_KEY`'s render /
        # spectre / vb_parse / psf_parse (aux run summed in) plus `extract`. run_campaign
        # journals them per trial next to `sim_s`.
        self.last_batch_timings: list[dict[str, float]] = []
        self._warn_if_slow_psf_parser_in_use()

    def _warn_if_slow_psf_parser_in_use(self) -> None:
        """A loud, hard-to-miss warning once per process -- not a per-trial
        one, `evaluate`/`evaluate_batch` run far too often for that -- when
        this problem will hit `_merge_extra_psf`'s parsing path (it declares
        `spectre_extra_psf`/`aux_extra_psf`) without the fast parser opted
        in. This is exactly the code path and file shape (`*.pss`/`*.pnoise`
        -style large sweeps) that drove a real campaign to 119GB RSS and
        never finished (2026-09-22) -- worth surfacing loudly rather than
        letting someone discover it the same way. Silent no-op for any
        problem that never touches this path at all (most of them don't
        declare extra_psf) or that already opted in."""
        if self.spectre_fast_psf_parser or not (self.spectre_extra_psf or self.aux_extra_psf):
            return
        import importlib.util

        if importlib.util.find_spec("bopac_psf") is not None:
            print(term.dim(
                f"  {self.name}: bopac_psf is installed but spectre_fast_psf_parser "
                "isn't set -- using the slower, unbounded-memory PSF parser. Add "
                "`spectre_fast_psf_parser: true` to this problem's config to use it."
            ))
            return
        print(term.box(
            [
                "WARNING: the fast PSF parser (bopac_psf) is not installed.",
                "",
                f"{self.name} parses `spectre_extra_psf`/`aux_extra_psf` files ",
                "(pss/pnoise/stb-style sweeps) with virtuoso_bridge's pure-Python ",
                "parser, which has no size guard.",
                "A real campaign hit a ~9.5GB PSF file this way on 2026-09-22 --",
                "parsing it drove the process to 119GB RSS and it never finished.",
                "",
                "Fix: ./install.sh   (or: uv sync --extra fast-psf)",
                "then set spectre_fast_psf_parser: true in this problem's config.",
            ],
            "red", "bold",
        ))

    # -- subclass hook ----------------------------------------------------

    def _extract_metrics(
        self, data: dict, parameters: dict[str, float] | None = None
    ) -> dict[str, float] | None:
        """Turn parse_psf_ascii_directory's merged dict into measured
        outputs, or None (ideally after printing why) if unreadable.
        `parameters` (the same dict `evaluate`/`evaluate_batch` were called
        with) is None only for callers that predate it; a subclass that
        needs to know what was actually commanded (e.g. to interpret a
        `tran` trace against the pulse amplitude BO proposed) should treat
        a None here as "can't compute this metric", not raise."""
        raise NotImplementedError

    def dc_metrics(self, data: dict) -> dict[str, float]:
        """Metrics fully determined by the DC operating point, from a parsed
        DC-only run (`bopac.problems.prescreen`). Must use the *same*
        computation `_extract_metrics` uses for them, so the pre-screen's
        "this constraint is already violated" decision is exact. Default:
        none -- nothing to pre-screen on."""
        _ = data
        return {}

    def _netlist_params(self, parameters: dict[str, float]) -> dict[str, float]:
        """Map the Ax parameters to the overrides handed to the netlist's
        `parameters` statement. Default: identity. Override to add derived
        quantities the netlist needs but BO doesn't search over (e.g. finger
        counts computed from total width)."""
        return parameters

    def _aux_netlist_params(self, parameters: dict[str, float]) -> dict[str, float]:
        """Overrides for ``aux_netlist_path``. Default: same as the main
        netlist. Override to add knobs only the aux deck declares (e.g. a
        ``pss`` beat-frequency target that the tuning transient has no use
        for) -- passing those to the main render would raise ``ValueError``."""
        return self._netlist_params(parameters)

    #: Netlist parameters that steer the *analysis*, not the circuit (e.g. an
    #: adaptive sweep limit that depends on evaluation state) -- left out of
    #: `simulation_key` so they can't split one circuit into several cache
    #: entries.
    key_exclude: ClassVar[frozenset[str]] = frozenset()

    def _sim_params(self, parameters: dict[str, float]) -> dict[str, float]:
        """`_netlist_params` snapped to the geometry grid -- what every main
        deck render uses."""
        return quantize_geometry(self._netlist_params(parameters), self.geometry_grid_um)

    def _sim_aux_params(self, parameters: dict[str, float]) -> dict[str, float]:
        return quantize_geometry(self._aux_netlist_params(parameters), self.geometry_grid_um)

    def simulation_key(self, parameters: dict[str, float]) -> dict[str, float]:
        """The grid-snapped main-deck netlist values, minus `key_exclude`."""
        return {k: v for k, v in self._sim_params(parameters).items()
                if k not in self.key_exclude}

    # -- plumbing -------------------------------------------------------------

    @property
    def _env(self) -> dict[str, str]:
        """`$VAR`s the netlists may use: the `$BOPAC_*` technology placeholders
        (`bopac.tech.netlist_env`) and `$SPECTRE_MODEL_PATH`."""
        env = tech.netlist_env()
        if self.spectre_model_path:
            env["SPECTRE_MODEL_PATH"] = self.spectre_model_path
        return env

    def _run_dir(self, label: str) -> Path | None:
        if self.spectre_work_dir is None:
            return None
        return self.spectre_work_dir / label

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        """Run one point through the main netlist (and the aux netlist, if
        this problem has one, right after -- see `aux_netlist_path`), then
        extract metrics. Each call gets its own `trial_NNNN` label/work dir
        from a monotonically increasing counter, so `spectre_work_dir` runs
        never collide across the sequential trial loop."""
        self.last_batch_timings = []
        label = f"trial_{self._trial_count:04d}"
        run_dir = self._run_dir(label)
        self._trial_count += 1
        params = self._sim_params(parameters)
        result = spectre.simulate_netlist(
            self.netlist_path, params, env=self._env,
            work_dir=run_dir, extra_psf=self.spectre_extra_psf,
            spectre_args=self.spectre_args,
            fast_psf_parser=self.spectre_fast_psf_parser,
            psf_format=self.spectre_psf_format,
            parse_psf=self.parse_psf,
        )
        if result.ok and self.aux_netlist_path is not None:
            aux = spectre.simulate_netlist(
                self.aux_netlist_path, self._sim_aux_params(parameters), env=self._env,
                work_dir=self._run_dir(f"{label}_aux"), extra_psf=self.aux_extra_psf,
                spectre_args=self.spectre_args,
                fast_psf_parser=self.spectre_fast_psf_parser,
                psf_format=self.spectre_psf_format,
            )
            self._merge_aux(result, aux, self.aux_netlist_path)
            self._add_aux_timings(result, aux)
        return self._metrics_from_result(result, run_dir, parameters)

    @staticmethod
    def _add_aux_timings(
        result: spectre.SimulationResult, aux: spectre.SimulationResult
    ) -> None:
        """Bill the aux run's stage times to the main point's, stage by stage
        -- one trial's cost is both runs."""
        main = result.metadata.setdefault(spectre.TIMINGS_KEY, {})
        for k, v in (aux.metadata or {}).get(spectre.TIMINGS_KEY, {}).items():
            main[k] = main.get(k, 0.0) + v

    @staticmethod
    def _merge_aux(
        result: spectre.SimulationResult, aux: spectre.SimulationResult, aux_netlist_path: Path
    ) -> None:
        """Fold the aux run's traces into ``result.data`` under an ``aux_``
        prefix. A failed aux run contributes nothing (the point still stands
        on the main result) -- unless the failure is environment-wide (no
        `spectre` on PATH, missing PDK include, ...), which aborts the
        campaign the same way a broken main-netlist run does. Without this
        check, a broken aux setup would instead silently floor every single
        trial's aux metrics forever, reading as "every design has bad aux
        results" rather than "the environment is broken"."""
        if not aux.ok:
            spectre.raise_for_environment_error(aux, aux_netlist_path)
            print(term.dim(f"  aux netlist run failed ({aux.errors}) -- "
                           "aux_ metrics will be floored"))
            return
        for k, v in aux.data.items():
            result.data[f"aux_{k}"] = v

    def evaluate_batch(
        self, parameters_list: Sequence[dict[str, float]]
    ) -> list[dict[str, float] | None]:
        """Run every point's main netlist concurrently (`spectre_workers` at a
        time), then -- if this problem has one -- every point's aux netlist
        the same way, merging each pair before extracting metrics. Falls
        back to the sequential `evaluate` for 0 or 1 points, since there is
        nothing to parallelise."""
        self.last_batch_timings = []
        if len(parameters_list) <= 1:
            return super().evaluate_batch(parameters_list)

        print(
            f"Simulating {len(parameters_list)} points with up to "
            f"{self.spectre_workers} concurrent Spectre jobs..."
        )
        params_list = [self._sim_params(p) for p in parameters_list]
        results = spectre.simulate_netlists(
            self.netlist_path,
            params_list,
            env=self._env,
            max_workers=self.spectre_workers,
            work_dir=self.spectre_work_dir,
            extra_psf=self.spectre_extra_psf,
            spectre_args=self.spectre_args,
            fast_psf_parser=self.spectre_fast_psf_parser,
            psf_format=self.spectre_psf_format,
            parse_psf=self.parse_psf,
        )
        if self.aux_netlist_path is not None:
            aux_dir = self.spectre_work_dir / "aux" if self.spectre_work_dir else None
            aux_results = spectre.simulate_netlists(
                self.aux_netlist_path,
                [self._sim_aux_params(p) for p in parameters_list],
                env=self._env,
                max_workers=self.spectre_workers,
                work_dir=aux_dir,
                extra_psf=self.aux_extra_psf,
                spectre_args=self.spectre_args,
                fast_psf_parser=self.spectre_fast_psf_parser,
                psf_format=self.spectre_psf_format,
            )
            for result, aux in zip(results, aux_results, strict=True):
                if result.ok:
                    self._merge_aux(result, aux, self.aux_netlist_path)
                self._add_aux_timings(result, aux)
        # simulate_netlists lays points out as <work_dir>/point_NNNN/
        run_dirs = [self._run_dir(f"point_{i:04d}") for i in range(len(results))]
        return [
            self._metrics_from_result(result, run_dir, parameters)
            for result, run_dir, parameters in zip(results, run_dirs, parameters_list, strict=True)
        ]

    def _metrics_from_result(
        self,
        result: spectre.SimulationResult,
        run_dir: Path | None,
        parameters: dict[str, float] | None = None,
    ) -> dict[str, float] | None:
        """Shared post-processing for evaluate() and evaluate_batch()."""
        # A broken setup (no spectre binary, unreadable netlist, missing PDK
        # include, license failure) fails every point the same way -- abort
        # loudly rather than silently abandoning the whole trial budget.
        spectre.raise_for_environment_error(result, self.netlist_path)

        # A non-ok run still hands `_extract_metrics` whatever PSF traces
        # *were* written before the error (e.g. an autonomous `pss` that
        # errors out trying to lock onto a period after its own stabilizing
        # transient ran to completion -- SPCRTRF-15050, "signal too small to
        # detect the period" -- a real non-oscillating point, not a broken
        # environment). `_extract_metrics` decides what a given partial
        # trace is worth; on a hard failure with nothing parsed, `result.data`
        # is empty and this is equivalent to the old `if result.ok` gate.
        t = time.perf_counter()
        try:
            metrics = self._extract_metrics(result.data, parameters) if result.data else None
        except (RuntimeError, ValueError, KeyError, TypeError) as exc:
            print(term.bad(f"Point abandoned: metric extraction raised ({exc!r})."))
            metrics = None
        self.last_batch_timings.append(
            {**(result.metadata or {}).get(spectre.TIMINGS_KEY, {}),
             "extract": time.perf_counter() - t}
        )
        if not result.ok:
            print(term.dim(f"  Spectre run did not complete cleanly ({result.errors})."))
        if metrics is None:
            for w in result.warnings:
                if w.startswith("PSF parse of "):
                    print(term.bad(f"  {w}"))
            if not result.data:
                out = (result.metadata or {}).get("output_dir")
                n = len((result.metadata or {}).get("output_files") or [])
                print(term.bad(
                    f"  No PSF data was parsed at all (output dir {out}, {n} file(s); "
                    f"spectre_psf_format={getattr(self, 'spectre_psf_format', 'psfascii')})."
                ))
            print(term.bad(
                "Point abandoned: Spectre ran but metrics couldn't be "
                "extracted (see reason above)."
            ))

        # Dump Spectre's log in debug mode, or whenever a point is abandoned
        # for any reason -- so a dropped point is never silent. The work dir,
        # if kept, holds the netlist + raw output alongside the log.
        if self.spectre_debug or metrics is None:
            self._dump_spectre_log(result, run_dir)
        return metrics

    @staticmethod
    def _dump_spectre_log(result: spectre.SimulationResult, run_dir: Path | None) -> None:
        log = spectre.spectre_log(result)
        where = f" (kept at {run_dir})" if run_dir is not None else ""
        if log is None:
            print(term.dim(f"--- no Spectre log captured{where} ---"))
            return
        print(term.dim(f"--- Spectre log{where} ---") + f"\n{log}\n"
              + term.dim("--- end Spectre log ---"))

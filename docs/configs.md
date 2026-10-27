# Config file reference

Two kinds of YAML config in this repo: **campaign configs** (`configs/*.yaml`,
one per `bopac-run` — what to optimize and how) and **gm/ID characterization
configs** (`configs/gmid/*.yaml` — what transistor to sweep into a lookup
table). This page covers both.

## Campaign configs (`configs/*.yaml`)

```bash
uv run bopac-run --config configs/miller.yaml
```

A minimal config is just two keys:

```yaml
problem: miller
trials: 150
```

`problem:` selects the `Problem` subclass (`src/bopac/problems/PROBLEMS`,
see [problems.md](problems.md) for what's registered); `trials:` is the BO
trial budget (after the Sobol survey, if any).

### Command line (`bopac-run`)

`bopac-run --config FILE` reads the file; a few flags override its keys for one run:

| flag | overrides / does |
|---|---|
| `--out DIR` | results directory (default `results`) |
| `--trials N`, `--survey N\|Nd`, `--seed S` | [`trials`](#trials), [`survey`](#survey), the campaign seed: the survey's Sobol points, the dropout / TuRBO generators and every BO round's ask (see [Reproducibility](#reproducibility)); without it the campaign is random |
| `--threads N`, `--batch-size N` | [`threads`](#threads), [`batch_size`](#batch-size) |
| `--no-cache`, `--cache-dir DIR` | [`cache`](#cache) off / its directory (default `cache/` in the working directory) |
| `--plain` | one line per trial ([`progress`](#progress)) |
| `--repeat N` | N independent campaigns of this config as parallel subprocesses (extra seeds): `--threads` is split N ways, an explicit `--seed` becomes `seed`, `seed+1`, ..., every child logs to `runs/` and they share one `batch_id` so the board groups them. `.env.hosts` (`BOPAC_REPEAT_HOSTS=host1,host2`, see `.env.hosts.example`) spreads the children over ssh hosts |
| `--fix NAME=VALUE` | pin a parameter to a constant and drop it from the search space (repeatable) |
| `--eval` [`--set NAME=VALUE` ...] [`--json PATH`] | no campaign: evaluate **one** point (the midpoint of every box, with `--set` overrides) and print the metrics |
| `--push-maestro`, `--maestro-port P` | with `--eval`: also set that sizing in an open Maestro session |

`--eval` needs nothing but the problem itself, so it also works on a synthetic one:

```
$ bopac-run --config booth.yaml --eval --set x1=1 --set x2=3
Evaluating booth at:
  x1 = 1
  x2 = 3

Metrics:
  booth =        0   (0)
```

`Ctrl-C` (and `SIGTERM`, which is what `bopac-queue cancel` sends) stops the campaign: the run is
finalized as `interrupted` with the trials done so far and the OCEAN interpreters are closed.

!!! note "Defaults without `extends`"
    A config that does not say `extends: default` gets the code defaults, not the values of
    `configs/default.yaml`: no survey, `batch_size` 1, **no thread cap** (BoTorch uses every core of
    the host), no `bo:` block (Ax's own acquisition function), no surface recording (no `viz:` block),
    `spectre_workers` 4. The keys below name both where they differ.

Every key has its own heading, so it can be linked: `configs/#bo-dropout-validity`,
`configs/#survey-target-feasible`, ... (the New tab's help links go to the same anchors; a
dotted key `a.b` is written `a-b`). The groups below are the ones the board's **New** tab shows:

| Group | Keys |
|---|---|
| [General keys](#general-keys) | `problem`, `extends`, `objective`, `outcome_constraints`, `progress`, `dashboard`, ... |
| [Budget & sampling](#budget-sampling) | `trials`, `survey`, `seed_nominal`, `survey_target_feasible`, `survey_max`, `survey_step`, `batch_size`, `prescreen`, `cache`, `geometry_grid_um` |
| [Surrogate & acquisition](#surrogate-acquisition) | `bo.strategy`, `bo.acqf`, `bo.model`, `bo.kernel`, `bo.sobol_trials`, `bo.num_restarts`, `bo.raw_samples`, `bo.max_acqf_iter`, `bo.sample_around_best`, `bo.obs_noise`, `bo.floored` |
| [Dropout BO](#dropout-bo) | `bo.dropout.*` |
| [Simulation & compute](#simulation-compute) | `threads`, `spectre_*`, `ocean_*` |
| [Acquisition recording](#acquisition-recording) | `viz.*` |

[Presets](#presets) (the New tab's one-step settings bundles), then [convergence tracking](#convergence-tracking) (the `conv_*` journal columns, with figures) and a
[multi-objective example](#multi-objective-example).

### General keys {#general-keys}

#### `problem` {#problem}

**Required.** Registry name of the `Problem` subclass to run.

#### `extends` {#extends}

Optional, opt-in: `extends: default` layers this file over `configs/default.yaml` (or `extends: path/to/base.yaml`, relative to this file). Mappings merge key by key, scalars and lists are replaced; a config without `extends` loads exactly as written. The defaults file carries `survey: 2d`, `batch_size: 4`, `threads: 8`, `bo: {acqf: logei, kernel: rbf}`, `viz: {record_every: 8}` (every 2nd round of 4), the `spectre_*` engine settings (`spectre_mode: ax`, `spectre_workers: 8`, `psfbin` with the fast parser) and `ocean_workers: 2`. Keep an example config self-contained (no `extends`) when it has to run on a machine without Spectre.

#### `objective` {#objective}

Overrides the `Problem` subclass's own `objective`. A **comma-separated** value (e.g. `"gbw, -1 * power"`) makes it a multi-objective (Pareto) run.

#### `outcome_constraints` {#outcome-constraints}

Overrides the subclass's own list, e.g. `[pm >= 60, gain >= 50]`.

`objective`/`outcome_constraints` accept Ax's expression syntax directly —
a metric name, arithmetic (`-1 * power` to minimize instead of maximize,
since Ax always maximizes), and comparison operators (`>=`, `<=`) for
constraints.

#### `progress` {#progress}

`plain` forces one line per trial instead of the live `rich` table (same as `--plain` / `BOPAC_PLAIN=1`) — useful under `nohup`/`tmux` where a live-redrawing table just fills the scrollback.

#### `dashboard` {#dashboard}

`true` writes the end-of-run Ax HTML report (`<run>/dashboard.html`, the optimization-trace + contour cards `ax.analysis` renders) — `false`/omitted (default) skips it. Also settable per-process with `BOPAC_DASHBOARD=1` (either one is enough). Off by default: it embeds plotly.js (~0.85 MB per run) and the board's own Overview/Progress/Analysis tabs already show everything in it — a 600-run study once filled the home disk on this alone. Never written for an interrupted run either way.

#### `bo` {#bo}

Generation-strategy knobs — see [Surrogate & acquisition](#surrogate-acquisition).

#### `viz` {#viz}

Acquisition-function-surface recording — see [Acquisition recording](#acquisition-recording).

#### Any other key {#other-keys}

Passed straight through as a keyword argument to the `Problem` subclass's constructor — e.g. `spectre_model_path`, `spectre_workers`, `spectre_debug`, `spectre_work_dir`, `spectre_mode`, `spectre_fast_psf_parser` (`SpectreProblem`), `port` (`VirtuosoProblem`), or a problem-specific knob like `MillerGmid`'s `vds_frac`/`lut_n_path`. Check the subclass for what it accepts.

### Budget & sampling {#budget-sampling}

#### `trials` {#trials}

**Required.** BO trial budget (after the survey). `--trials N` on the CLI overrides it.

#### `survey` {#survey}

An int, or a multiple of the search-space dimension: `2d` = 2 x the number of BO parameters (after `--fix`). Simulate this many Sobol points in parallel *before* the BO loop, to seed it with a rough landscape. `0` (default) = off. `--survey N` / `--seed S` override.

#### `seed_nominal` {#seed-nominal}

New-tab setting, not a config key: simulate Maestro's own design with the survey (written as `seed_points`, marked `spec.seed_nominal: true`). Explained with the spec problem: [Seeding the Maestro nominal](problems.md#seeding-the-maestro-nominal).

##### `seed_points` {#seed-points}

Expert seed designs simulated with the survey, ahead of the Sobol points: a list of `{param: value}` mappings, or a path to a YAML file holding one (a run's `best.yaml` works -- its `parameters:` block is used). Every design must set exactly the BO parameters, inside their bounds; parameters pinned with `--fix` are ignored. Journalled with `seed_point: true`.

#### `survey_target_feasible` {#survey-target-feasible}

Make the survey adaptive: after the first `survey` points, keep drawing more from the *same* Sobol sequence (in batches of `survey_step`, default 16) until this many survey points are feasible, or `survey_max` Sobol points (default 4 x `survey`) have been simulated. An int, or `auto` = max(2 x D, 10) for D BO parameters. Unset = the fixed survey, unchanged. `status.json`/`manifest.json` record the survey size actually run. A quoted count (`"4"`) is accepted like `4`; the value must be at least 1 and needs a survey (`survey` > 0), otherwise the run stops at start with an error. When the cap is reached first the survey ends with `stopped at the N-point cap with k/target feasible` and BO starts from what it has. The New tab sets `survey_target_feasible: 1` for a new campaign; see [troubleshooting](troubleshooting.md#the-survey-never-ends) for a survey that seems to hang.

#### `survey_max` {#survey-max}

Cap on Sobol points for an adaptive survey (see [`survey_target_feasible`](#survey-target-feasible)).

#### `survey_step` {#survey-step}

Batch size an adaptive survey grows by (default 16).

#### `batch_size` {#batch-size}

Ask Ax for this many candidate points per BO round instead of one. The default is `1` (the code default, and every config without `extends`) or `4` (`configs/default.yaml`). Each round's points are evaluated via the `Problem`'s `evaluate_batch` — real parallelism for a `SpectreProblem` (bounded by `spectre_workers`), sequential otherwise (a synthetic problem gains nothing from a batch). The model is refitted once per round, so a batch of 4 is also 4 times fewer BO steps for the same number of simulations -- and four points proposed from the same model, which are less informed than four sequential ones. `trials` counts evaluated points, not rounds. `--batch-size N` overrides.

#### `prescreen` {#prescreen}

DC operating-point pre-screen (`bopac/problems/prescreen.py`): before the full simulation, run a DC-only copy of the deck. Skip the full run when DC fails to converge, or when a constraint on a metric the DC point fully determines (`dc_metrics`: the OTAs' `power`) is violated by more than 0.01% of its bound. Values: `false` (default, off), `abandon` (or `true`): a skipped point is abandoned, safe with any strategy; `partial`: it is reported with its DC metrics only, for `bo.strategy: dropout` (the missing-data-aware node; `bopac-run` refuses it with another strategy). Not applied by `--eval`. Every result carries a `prescreen_skip` diagnostic. Checked on real Spectre: DC-only metrics identical to the full run on ldo_nobg (within 1.2e-5 relative on miller), and no feasible point skipped; a DC-only run costs about 30-45% of a full one.

#### `cache` {#cache}

On-disk simulation cache (`true` by default): `<cache dir>/<problem>.json`, `cache/` in the working directory unless `--cache-dir` says otherwise. An identical circuit (see below) is looked up instead of resimulated, **also across campaigns and processes** of the same problem, so a second run of the same config reuses the first one's simulations; that is what makes comparing acquisition functions on the same survey cheap. Entries are discarded when the problem's `cache_version` changes (a different shape of `evaluate()`'s result). Campaigns of one problem may run at the same time (several processes, or several hosts on a shared home): every save takes an exclusive lock on `<problem>.json.lock`, adds the entries the others wrote since this campaign last looked, and replaces the file atomically, so no campaign's results are lost (the lock file is empty and harmless). A save writes to `<problem>.json.<host>.<pid>.tmp` first; one killed in between leaves that file behind, and the next campaign of the problem deletes those of dead processes on its own host and any older than an hour. Switch it off with `cache: false` or `--no-cache` when you change something the key does not see (a netlist template, a measurement); `--eval` never uses it.

#### `geometry_grid_um` {#geometry-grid-um}

Spectre problems: every simulated width / length (`w_*`, `wf_*`, `l_*` netlist values in um, not e.g. `l_tank_pH`) is snapped to this grid before rendering. Default `0.001` (1 nm, the layout grid: sub-nm differences can't be drawn and sit far below model accuracy); `null` disables it. The per-finger width is what gets snapped. The on-disk cache keys on these snapped netlist values (`Problem.simulation_key`, other values to 6 significant digits), so BO points that produce the same circuit share one cached result.

### Surrogate & acquisition {#surrogate-acquisition}

```yaml
bo:
  strategy: mbm        # mbm (default) | dropout | turbo
  acqf: logei          # default | logei | lognei | ehvi | nehvi
  model: botorch         # botorch (default) | saas
  floored: keep        # keep (default) | drop
  sobol_trials: 5       # random points before BO takes over
  num_restarts: 4        # optimize_acqf restarts
  raw_samples: 128        # optimize_acqf initialization samples
  max_acqf_iter: 200       # L-BFGS-B iteration cap per restart
  sample_around_best: 0.0  # sigma of restart seeds around the incumbent (0 = off)
  obs_noise: 0.0            # per-metric relative SEM (0 = exact)
  kernel: matern52          # unset (default: RBF) | rbf | matern52 | old_prior | mle
```

Where each key lands in BoTorch (the library does the modelling and the acquisition
optimisation; bopac only chooses and configures the pieces):

| Config | BoTorch / GPyTorch object |
|---|---|
| `acqf: logei` | [`qLogExpectedImprovement`][b-logei] -- the numerically stable log-EI of Ament et al., [*Unexpected Improvements to Expected Improvement*][logei-paper] |
| `acqf: lognei` | [`qLogNoisyExpectedImprovement`][b-lognei] |
| `acqf: ehvi` / `nehvi` | [`qLogExpectedHypervolumeImprovement`][b-ehvi] / [`qLogNoisyExpectedHypervolumeImprovement`][b-nehvi] |
| `num_restarts`, `raw_samples`, `max_acqf_iter` | the `num_restarts` / `raw_samples` arguments and `options={"maxiter": ...}` of [`optimize_acqf`][b-optimize] |
| `model: botorch` | [`SingleTaskGP`][b-stgp] (one per metric, wrapped in a [`ModelListGP`][b-mlgp] by `dropout` / `turbo`) |
| `model: saas` | [`SaasFullyBayesianSingleTaskGP`][b-saas] |
| `kernel` | the covariance of that GP: [GPyTorch kernels][g-kernels] (`RBF`, `MaternKernel` with `nu=2.5`, ...); the lengthscale priors are BoTorch's |
| `dropout.when_infeasible: pof` | [`qLogProbabilityOfFeasibility`][b-logpof] |
| `strategy: turbo` | the trust-region scheme of the BoTorch [TuRBO tutorial][b-turbo] |

The constrained acquisition in `dropout` / `turbo` follows BoTorch's convention: the objective is a
[`GenericMCObjective`][b-objective] on the model's standardised outputs and each constraint is a
callable that is `<= 0` where the design is feasible. The output transforms (auto-winsorize, bilog
on constraint metrics, standardize) mirror the ones [Ax](https://ax.dev/) applies for its own
modular BoTorch node.

[b-logei]: https://botorch.readthedocs.io/en/latest/acquisition.html#botorch.acquisition.logei.qLogExpectedImprovement
[b-lognei]: https://botorch.readthedocs.io/en/latest/acquisition.html#botorch.acquisition.logei.qLogNoisyExpectedImprovement
[b-ehvi]: https://botorch.readthedocs.io/en/latest/acquisition.html#botorch.acquisition.multi_objective.logei.qLogExpectedHypervolumeImprovement
[b-nehvi]: https://botorch.readthedocs.io/en/latest/acquisition.html#botorch.acquisition.multi_objective.logei.qLogNoisyExpectedHypervolumeImprovement
[b-logpof]: https://botorch.readthedocs.io/en/latest/acquisition.html#botorch.acquisition.logei.qLogProbabilityOfFeasibility
[b-objective]: https://botorch.readthedocs.io/en/latest/acquisition.html#botorch.acquisition.objective.GenericMCObjective
[b-optimize]: https://botorch.readthedocs.io/en/latest/optim.html#botorch.optim.optimize.optimize_acqf
[b-stgp]: https://botorch.readthedocs.io/en/latest/models.html#botorch.models.gp_regression.SingleTaskGP
[b-mlgp]: https://botorch.readthedocs.io/en/latest/models.html#botorch.models.model_list_gp_regression.ModelListGP
[b-saas]: https://botorch.readthedocs.io/en/latest/models.html#botorch.models.fully_bayesian.SaasFullyBayesianSingleTaskGP
[b-turbo]: https://botorch.org/docs/tutorials/turbo_1
[g-kernels]: https://docs.gpytorch.ai/en/stable/kernels.html
[logei-paper]: https://arxiv.org/abs/2310.20708

#### `bo.strategy` {#bo-strategy}

`mbm` (default): Ax's modular BoTorch node. `dropout`: our own generation node, the only one that handles partial results — see [Dropout BO](#dropout-bo). `turbo`: a trust-region baseline, below.

##### `bo.turbo` (trust-region baseline) {#bo-turbo}

```yaml
bo:
  acqf: logei
  strategy: turbo         # TuRBO-1 (Eriksson et al. 2019), a baseline next to dropout
  turbo:                  # all optional
    length_init: 0.8      # trust-region side, in [0,1]-normalised space
    length_min: 0.0078125 # below this the region restarts at length_init
    length_max: 1.6
    succ_tol: 3           # consecutive successes before the side doubles
    fail_tol: null        # consecutive failures before it halves; null -> max(4, D)
```

One trust region: a box of side `length` around the incumbent (best feasible trial, or the
least-violating one while none is feasible), inside which constrained qLogEI is maximised
(same GPs and acquisition as `dropout` with `d = D`). A trial is a success if it improves the
incumbent's objective by more than 0.1 % (feasible), or lowers the total violation while nothing
is feasible. The box is isotropic (no lengthscale weighting); a collapsed region restarts at
`length_init` around the incumbent rather than from fresh Sobol points. Single-objective,
float parameters, `acqf: logei`, `model: botorch` only. Trials carry generation node `TuRBO`.

#### `bo.acqf` {#bo-acqf}

Omit the whole block (or set `acqf: default`) to let Ax pick its own
strategy — `qLogNoisyExpectedImprovement`, which fantasizes over every
observed point on *every* acquisition evaluation. For a deterministic
simulator that's wasted work (~100s vs ~5s per BO step); `logei` builds a
`Sobol → BoTorch-modular` strategy with the plain, non-noisy
`qLogExpectedImprovement` instead. Use `lognei` only if evaluations are
genuinely noisy (e.g. Monte Carlo mismatch). `ehvi`/`nehvi` are the
multi-objective (hypervolume) equivalents, required when `objective` is
comma-separated.

#### `bo.model` {#bo-model}

`model: saas` swaps the surrogate from a MAP-fit `SingleTaskGP` (default)
to Ax's fully-Bayesian `SaasFullyBayesianSingleTaskGP` (NUTS over the whole
hyperparameter posterior instead of one point estimate) — needs the `saas`
extra (`uv sync --extra saas`, pulls in `jax`/`numpyro`). Tried on
an oscillator circuit as a black-box alternative to hand-reparameterizing
a suspected parameter-correlation ridge: cross-validated on real campaign
data it matched/slightly beat a hand-engineered "oracle" reparameterization
using only the raw parameters, but the gap to the plain default was within
one CV fold's own noise, and NUTS fitting is markedly slower per round than
the default MAP fit — only meaningfully useful in the low-data regime
(few dozen trials in several+ dimensions); once a campaign has a few hundred
trials the default already catches up. Only takes effect when `acqf` also
customises the strategy (i.e. not `default`).

#### `bo.kernel` {#bo-kernel}

`kernel` picks the GP covariance of the MAP model (`model: botorch`) and of the GPs of `strategy: dropout` and `strategy: turbo`. Unset and `rbf` build the same model: BoTorch's default, an ARD RBF kernel with the dimension-scaled LogNormal lengthscale prior of Hvarfner et al. (2024). Every run before this key existed used that; `rbf` only adds `:rbf` to the strategy name, which is why `configs/default.yaml` can say it explicitly.

| `kernel` | covariance | lengthscale prior |
|---|---|---|
| unset / `rbf` | ARD RBF | LogNormal, scaled with the dimension (BoTorch's default since 2024) |
| `matern52` | ARD Matern-5/2 | the **same** dimension-scaled prior (Ax's `DefaultMaternKernel`), so an RBF-vs-Matern comparison changes only the kernel family |
| `old_prior` | ARD Matern-5/2 | the pre-2024 BoTorch default: Gamma(3, 6) lengthscale and Gamma(2, 0.15) outputscale prior, no dimension scaling; a deliberately weaker prior in high dimension, used as a baseline for how much of a dropout-vs-plain gap is the prior |
| `mle` | ARD Matern-5/2 | none (plain maximum marginal likelihood, as the dropout paper describes its GP); BoTorch's noise prior stays |

A non-default kernel appends `:<kernel>` to the strategy name (`Sobol+MBM:logei:old_prior`, `Sobol+TuRBO:logei:matern52`). `model: saas` uses its own Matern-5/2 kernel, so it accepts only an unset or `matern52` kernel and rejects `rbf`, `old_prior` and `mle`. Like `model`, the key only takes effect when the strategy is customised (`acqf` is not `default`, or `strategy` is not `mbm`).

On a 25-dimensional synthetic function the lengthscale prior changes plain BO a lot, on the circuits tried much less -- see [Which strategy when](strategies.md#the-lengthscale-prior-moves-plain-bo):

![Effect of bo.kernel on a synthetic benchmark](images/strategy_kernel.png#only-light)
![Effect of bo.kernel on a synthetic benchmark](images/strategy_kernel-dark.png#only-dark)

*Plain BO (logEI) on `ackley4_d25` (a 4-dimensional Ackley function embedded in 25 dimensions, 50 survey points and 60 BO trials, 2 seeds per kernel; median and min-max band). A small illustration, not a benchmark: `scripts/make_strategy_figures.py` regenerates it.*

#### `bo.sobol_trials` {#bo-sobol-trials}

Random (Sobol) trials before BO takes over (with `survey` set they count toward it). With `floored: drop` it counts *attempts*, not trials with data (see [`bo.floored`](#bo-floored)).

#### `bo.num_restarts` {#bo-num-restarts}

`optimize_acqf` restarts (default 4). Also used by `dropout` / `turbo`.

#### `bo.raw_samples` {#bo-raw-samples}

`optimize_acqf` initialization samples (default 128).

#### `bo.max_acqf_iter` {#bo-max-acqf-iter}

L-BFGS-B iteration cap per `optimize_acqf` restart (default 200).

#### `bo.sample_around_best` {#bo-sample-around-best}

Sigma of the Gaussian perturbations of the current best point (in the unit
cube) that seed part of the `optimize_acqf` restarts, i.e. BoTorch's
`sample_around_best` / `sample_around_best_sigma` options. `0` (default) is
off. [Hvarfner et al. (2024)](https://github.com/hvarfner/vanilla_bo_in_highdim)
use `0.1` on their high-dimensional benchmarks, which makes the proposed steps
more local. Only with `strategy: mbm`.

#### `bo.obs_noise` {#bo-obs-noise}

`obs_noise` attaches a synthetic per-metric relative standard error to
every observation, regularizing the GP against real jitter (`reltol`,
`stb` interpolation, finger-count rounding) without switching to the
expensive noisy acquisition function. It is not a local-optimum escape
hatch — the acquisition function's own uncertainty term already does
exploration.

#### `bo.floored` {#bo-floored}

**Failures and missing measurements** (`bo.floored`, `dropout.validity`).
Some trials don't produce every metric: a dead `stb` loop has no unity-gain
frequency, so its `gbw`/`pm` are only placeholder floors, and some simulations
fail outright (abandoned). By default (`floored: keep`, `validity: none`) the
floors are fitted like real values and abandoned trials are ignored. Two
opt-in switches: `floored: drop` works with every strategy, `validity: gp`
with `strategy: dropout` only (our own generation node):

```yaml
bo:
  acqf: logei
  strategy: dropout
  floored: drop          # leave each problem's `floored_metrics` out of the model
  dropout:
    d: all               # plain BO through our node (or a dropout setting)
    validity: gp         # EI x P(valid) from a GP on "did this trial produce every metric"
```

- `floored: drop`: the runner leaves every metric the problem's
  `floored_metrics(outputs)` names out of the trial's Ax data. The journal
  still records it. Each metric's GP then trains on only the trials that
  measured it. With Ax's own MBM node (or `acqf: default`),
  `bopac.optim.non_block` lets BoTorch's EI / NEI accept that non-block
  data: EI's incumbent `best_f` comes from the trials that measured every
  metric (the model's posterior mean when there are none), NEI's baseline
  is every observed point. The strategy name gets a `:drop` suffix
  (`Sobol+MBM:logei:drop`).
- `validity: gp`: a GP on a 0/1 label over every finished trial (abandoned,
  or completed but missing an objective/constraint metric = 0) multiplies
  the acquisition by P(valid) = Phi((mu - 0.5) / sigma), in log space. This
  is the only part of the model that learns from failed simulations; without
  it a loop can keep re-proposing the same failing point
  (`tests/test_missing_data.py`).

### Dropout BO {#dropout-bo}

![One dropout step](images/dropout_step.png#only-light)
![One dropout step](images/dropout_step-dark.png#only-dark)

The cBO-style dropout of Chen et al. (IEEE TCAD 2022, Sec. III-C) in the
problem's own parameter space (`src/bopac/optim/dropout.py`). Each BO step picks one spec (the
objective or one outcome constraint, uniformly), ranks all D parameters by
the mutual information between each one and that spec's measured value over
the completed trials, fits one GP per metric on only the top `d` of them,
and maximizes constrained `qLogExpectedImprovement` there. The remaining
D-`d` parameters are copied from a *fill-in* point: a random member of the
non-dominated set over per-spec satisfaction scores (`pareto`, the paper's
choice), the incumbent (`best`), or uniform random (`random`), plus a little
noise. Output transforms (winsorize, bilog on constraint metrics,
standardize) and the acqf mirror the default MBM node, so `d: all` is plain
constrained-logEI BO through this code path (the control arm).

What a dropout trial records, the constraints of the node and the recommended `fill` / `select` are at the
[end of this section](#dropout-recommended).

```yaml
bo:
  acqf: logei
  strategy: dropout
  floored: drop          # leave each problem's `floored_metrics` out of the model
  dropout:
    d: all               # plain BO through our node (or a dropout setting)
    validity: gp         # EI x P(valid) from a GP on "did this trial produce every metric"
```

- `floored: drop`: the runner leaves every metric the problem's
  `floored_metrics(outputs)` names out of the trial's Ax data. The journal
  still records it. Each metric's GP then trains on only the trials that
  measured it. With Ax's own MBM node (or `acqf: default`),
  `bopac.optim.non_block` lets BoTorch's EI / NEI accept that non-block
  data: EI's incumbent `best_f` comes from the trials that measured every
  metric (the model's posterior mean when there are none), NEI's baseline
  is every observed point. The strategy name gets a `:drop` suffix
  (`Sobol+MBM:logei:drop`).
- `validity: gp`: a GP on a 0/1 label over every finished trial (abandoned,
  or completed but missing an objective/constraint metric = 0) multiplies
  the acquisition by P(valid) = Phi((mu - 0.5) / sigma), in log space. This
  is the only part of the model that learns from failed simulations; without
  it a loop can keep re-proposing the same failing point
  (`tests/test_missing_data.py`).

### Dropout BO {#dropout-bo}

![One dropout step](images/dropout_step.png#only-light)
![One dropout step](images/dropout_step-dark.png#only-dark)

The cBO-style dropout of Chen et al. (IEEE TCAD 2022, Sec. III-C) in the
problem's own parameter space (`src/bopac/optim/dropout.py`). Each BO step picks one spec (the
objective or one outcome constraint, uniformly), ranks all D parameters by
the mutual information between each one and that spec's measured value over
the completed trials, fits one GP per metric on only the top `d` of them,
and maximizes constrained `qLogExpectedImprovement` there. The remaining
D-`d` parameters are copied from a *fill-in* point: a random member of the
non-dominated set over per-spec satisfaction scores (`pareto`, the paper's
choice), the incumbent (`best`), or uniform random (`random`), plus a little
noise. Output transforms (winsorize, bilog on constraint metrics,
standardize) and the acqf mirror the default MBM node, so `d: all` is plain
constrained-logEI BO through this code path (the control arm).

Every dropout trial's `trials.jsonl` row carries `dropout_spec`,
`dropout_d`, `dropout_dims` (comma-separated names), `dropout_mi`
(`name=score,...`), `dropout_fill` and `dropout_fill_src` (the fill-in
trial index, -1 for none/random); `generation_node` is `Dropout`.
Constraints: single objective, `acqf: logei`, `model: botorch`,
`obs_noise: 0`, float range parameters only. `num_restarts` /
`raw_samples` / `max_acqf_iter` apply as for MBM. There is no MBM model, so
`best.yaml` reports raw observed values rather than model predictions, and the **Acqf** tab shows
a whole-space GP per metric fitted when a snapshot is due (see `viz:`). `configs/miller_dropout.yaml` is `configs/miller.yaml` with only this block changed.

```yaml
bo:
  acqf: logei
  strategy: dropout       # mbm (default: Ax's modular BoTorch node) | dropout | turbo
  dropout:
    d: 4                  # dims modelled per step; int | all | omit -> min(10, round(0.35 * D))
    fill: pareto          # pareto | best | random -- where the other D-d dims come from
    fill_noise: 0.01      # sigma of the Gaussian added to copied dims ([0,1]-normalised space)
    mi_neighbors: 3       # k of the KSG mutual-information estimator
    spec: uniform         # uniform: rank against a random spec each step | objective
    select: mi            # mi | random | mi_local | mi_weighted | mi_feasible | mi_paper
    mi_local_k: 100       # mi_local: rank on the k trials nearest the incumbent
    mi_floor: 0.25        # mi_weighted: share of uniform probability mixed into MI
    when_infeasible: ei   # ei | pof -- what to maximise while no complete trial is feasible
    validity: none        # none | gp
```

#### `bo.dropout.d` {#bo-dropout-d}

Dimensions modelled per step: an int, `all` (plain constrained BO through this node, the control arm), or omitted → `min(10, round(0.35 * D))`.

#### `bo.dropout.fill` {#bo-dropout-fill}

Where the other `D - d` dimensions come from: a random member of the non-dominated set over per-spec satisfaction scores (`pareto`, the paper's choice), the incumbent (`best`), or uniform random (`random`), plus `fill_noise`.

#### `bo.dropout.fill_noise` {#bo-dropout-fill-noise}

Sigma of the Gaussian noise added to copied dimensions, in the `[0, 1]`-normalised space (default 0.01).

#### `bo.dropout.select` {#bo-dropout-select}

How the `d` dimensions are chosen: `mi` (top-d by mutual information, the paper's choice), `random` (d dimensions uniformly), or one of the variants below. `mi_paper` is top-d by MI with z(objective) − sum of clipped, std-scaled constraint violations (Chen et al. 2022).

MI variants (the 2026-09 ablation of *why* top-d MI loses to random
selection): `mi_local` ranks by MI on only the `mi_local_k` trials nearest
the incumbent; `mi_weighted` draws the d dims at random with probability
`(1 - mi_floor) * MI / sum(MI) + mi_floor / D` instead of taking the top d,
so no dim is starved; `mi_feasible` ranks on the raw-feasible trials only
(all trials until 20 are feasible), so a dim pinned against a constraint
(miller's `ibias` at the power limit) stops scoring high.

#### `bo.dropout.spec` {#bo-dropout-spec}

`uniform` ranks the dimensions against a randomly chosen spec (the objective or one outcome constraint) each step; `objective` always against the objective.

#### `bo.dropout.mi_neighbors` {#bo-dropout-mi-neighbors}

`k` of the KSG mutual-information estimator (default 3).

#### `bo.dropout.mi_local_k` {#bo-dropout-mi-local-k}

`mi_local`: rank on the `k` trials nearest the incumbent (default 100).

#### `bo.dropout.mi_floor` {#bo-dropout-mi-floor}

`mi_weighted`: share of uniform probability mixed into the MI scores (default 0.25).

#### `bo.dropout.when_infeasible` {#bo-dropout-when-infeasible}

`when_infeasible`: `ei` (default, unchanged) maximises constrained logEI with a lower-bound
stand-in for the missing incumbent; `pof` maximises the log probability of feasibility alone until
one complete trial satisfies every constraint (BoTorch's recommendation for that case), then
switches to constrained logEI. Each trial's `dropout_acqf` column in `trials.jsonl` says which one
proposed it (`ei`, `pof`, or -- see below -- `valid` / `random`). A proposal that repeats a point
already tried (a flat acquisition, e.g. when the optimum sits in a corner of the box, returns the
same point again and again, which Ax's de-duplication rejects until it gives up) is replaced by a
uniform random point, also recorded as `random`.

**Hard-to-measure circuits.** With `floored: drop` a trial in which every objective and constraint
metric is floored (a VCO that does not oscillate) reaches Ax as an abandoned trial, and the Sobol
node hands over to the dropout node after `sobol_trials` *attempts*, not trials with data. Until
three trials have every metric measured the node only looks for where a trial can be measured: it
maximises the validity model's P(valid) (`validity: gp`, `dropout_acqf = valid`) or, with no
validity model or no valid attempt yet, draws a uniform random point (`random`). Then the normal
acquisition takes over. (Before this, such a campaign stayed on random Sobol points for its whole
budget.)

#### `bo.dropout.validity` {#bo-dropout-validity}

`gp`: EI × P(valid) from a GP on "did this trial produce every metric" (see [`bo.floored`](#bo-floored) for the full explanation); `none` (default) ignores failed trials. Needs `strategy: dropout`.

#### Recommended setting, and what a dropout trial records {#dropout-recommended}

**The shipped dropout configs use `fill: best` + `select: random`** (`configs/*_dropout.yaml`, the *Fast*
[preset](#presets)). In development comparisons (a few seeds each) it beat plain
BO with no seed overlap on a Miller op-amp (D = 12) and on a no-bandgap LDO (D = 30), and later runs on more seeds and on
a two-stage folded-cascode OTA (D = 23-25) agree, while on an 8-dimensional OTA it stops 8-12 %
short of the optimum plain BO finds, and on synthetic benchmarks a plain BO with the `old_prior` kernel or TuRBO
often beats it. The paper's own choices did not help: MI-ranked selection tied plain BO in raw space, and
`fill: pareto` stalled on the LDO. The code defaults stay at the paper's method (`fill: pareto`, `select: mi`) so
it can still be reproduced. [Which strategy when](strategies.md) lists the evidence and its caveats (few seeds).
Caveat of `fill: best`: with a small survey it can lock onto a poor first feasible design (one LDO seed with
`survey: 30` sat at about 7 times the typical result), so keep the survey large enough to find several feasible
points -- see [`survey_target_feasible`](#survey-target-feasible).

Every dropout trial's `trials.jsonl` row carries `dropout_spec`, `dropout_d`, `dropout_dims` (comma-separated names), `dropout_mi` (`name=score,...`), `dropout_fill` and `dropout_fill_src` (the fill-in trial index, -1 for none/random), `dropout_select` (the selection rule) and `dropout_acqf` (which acquisition proposed it: `ei`, `pof`, `valid` or `random`); `generation_node` is `Dropout`. A proposal that repeats a point already tried (a flat acquisition, e.g. when the optimum sits in a corner of the box, returns the same point again and again, which Ax's de-duplication rejects until it gives up) is replaced by a uniform random point, also recorded as `random`. Constraints: single objective, `acqf: logei`, `model: botorch`, `obs_noise: 0`, float range parameters only. `num_restarts` / `raw_samples` / `max_acqf_iter` apply as for MBM. There is no MBM model, so `best.yaml` reports raw observed values rather than model predictions, and the **Acqf** tab shows a whole-space GP per metric fitted when a snapshot is due (see [`viz.enabled`](#viz-enabled)). `configs/miller_dropout.yaml` / `configs/ldo_nobg_dropout.yaml` are the baselines with only this block changed.

### Simulation & compute {#simulation-compute}

#### `threads` {#threads}

Caps BoTorch's intra-op thread pool. **Unset means no cap**: torch then uses every core of the machine, and on a shared or loaded host a full-width GP fit thrashes -- 8 is usually a good compromise (what `configs/default.yaml` sets), 2 is plenty for a synthetic problem. `--threads N` overrides; `--repeat N` divides it by N.

#### `spectre_mode` {#spectre-mode}

`spectre_mode` (`SpectreProblem` only, default `"spectre"` = classic engine,
unchanged from before this option existed) selects one of virtuoso_bridge's
Spectre X / APS presets instead: `"aps"`, `"x"`, `"cx"`, `"ax"`, `"mx"`,
`"lx"`, `"vx"` (the X presets add `+mt`, multithreaded). These are usually
markedly faster than classic on an analysis-heavy deck (e.g. a `pss` +
`pnoise` with many harmonics/sidebands), at a small, Cadence-documented
accuracy delta from classic — not bit-identical, so don't switch mid-campaign
if you're comparing runs. `"mx"` (general-purpose) or `"ax"` (analog-tuned)
are the usual starting points; try one against a few known points with
`--eval` first to sanity-check the metrics before trusting a full campaign
to it.

#### `spectre_workers` {#spectre-workers}

Concurrent Spectre jobs (the survey and each BO batch). `SpectreProblem` only. Default 4 (8 with `extends: default`). `bopac-queue` charges a config job this many slots when the config file itself states it.

#### `spectre_psf_format` {#spectre-psf-format}

`spectre_psf_format` (`SpectreProblem` only, default `psfascii`) is
Spectre's `-format`. `psfbin` makes Spectre write binary PSF instead: ~3x
smaller files and a much faster parse (~25x vs. `bopac_psf`'s ASCII
parser, ~65x vs. `virtuoso_bridge`'s, on a 145-signal transient). Only
`bopac_psf` can read binary PSF (`rust/bopac_psf/src/binary.rs`, a port of
[libpsf](https://github.com/henjo/libpsf)), so `psfbin` implies
`spectre_fast_psf_parser: true` and replaces `virtuoso_bridge`'s standard
directory parse with `bopac.spectre._parse_psf_directory_fast` (same key
names: transient unprefixed, `dc_`/`ac_`, `<stem>_` for `*.info` and the
`spectre_extra_psf` files). Verified value-for-value against libpsf on its
example files, but not yet against a live campaign -- run a few `--eval`
points with both formats and compare the metrics before switching a real
run over.

#### `spectre_fast_psf_parser` {#spectre-fast-psf-parser}

`spectre_fast_psf_parser` (`SpectreProblem` only, default `false` =
unchanged behaviour) switches `spectre_extra_psf`/`aux_extra_psf` file
parsing (the `stb.stb`/`*.pss`/`*.pnoise`/etc. traces a problem asks for
beyond the standard directory parse — see each `Problem` subclass's own
`spectre_extra_psf`) to the Rust-backed `bopac_psf` extension
(`rust/bopac_psf/`) instead of `virtuoso_bridge`'s pure-Python PSF ASCII
parser. Exists because that Python parser has no size guard — a
pathological simulation point whose PSF output balloons (a real incident:
~9.5GB, 119GB RSS, never finished) can take down an otherwise-healthy
campaign; `bopac_psf` parses the same delta-compressed PSF ASCII format
into fixed-size Rust values with bounded, predictable memory. Like
`spectre_mode`, this is unproven-in-production and opt-in — it needs the
`bopac_psf` extension built/installed first (`uv sync --extra fast-psf`,
or see `rust/bopac_psf/README.md` for building a prebuilt wheel); without
it, a point using this flag fails cleanly with a message saying so, rather
than every trial failing silently. Only affects the *extra*-PSF parse —
`SpectreSimulator.run_simulation`'s own "standard" PSF directory parsing
(third-party `virtuoso_bridge` code) is unaffected either way, on or off.

#### `spectre_model_path` {#spectre-model-path}

Root of the PDK Spectre models (`$SPECTRE_MODEL_PATH` in the netlist). The technology data and models are not part of the repository (they stay local, under `tech/<node>/`).

#### `spectre_debug` {#spectre-debug}

Print Spectre's log after every trial (always done for abandoned ones). Default `false`. `spectre_work_dir: DIR` keeps every trial's netlist, raw output and log in `DIR/trial_NNNN/` (otherwise raw output goes to a temporary directory under [`BOPAC_SCRATCH`](environment.md) and is deleted).

#### `ocean_workers` {#ocean-workers}

`problem: spec` only: persistent `ocean` processes evaluating the measurement expressions; each holds an ADE licence (default 2).

#### `ocean_eval_timeout` {#ocean-eval-timeout}

`problem: spec` only: give up on one OCEAN evaluation after this many seconds (default 180).

### Acquisition recording {#acquisition-recording}

```yaml
viz:
  enabled: true
  record_every: 8               # BO trials; a multiple of batch_size (8 = every 2nd round of 4)
  contour: [w_in, w_tail]       # or a flat list of 3+ names (every pair),
                                 # or an explicit list of [x, y] pairs
  contour_every: 16             # record contours less often than slices
  contour_n_grid: 21
  params: [w_in, w_tail]        # restrict 1-D slices to these; default: all
  n_grid: 60
```

Once after the survey, then every `record_every` BO trials and once at the end, writes the GP's
predicted mean/sigma (a 1-D slice through the incumbent, per parameter) and, if `contour:` is set,
a 2-D grid over each named parameter pair — both to `<run>/acqf/*.parquet`. The board's **Acqf**
tab animates these over the campaign.

Snapshots are taken between BO rounds only, right after a round's ask: a snapshot shows the
surrogate on the data that round was proposed from, filed under the round's first trial index (the
post-survey one under the first BO trial, the last one under the last trial). So `record_every` and `contour_every` count in
whole rounds of [`batch_size`](#batch-size): a value that is not a multiple of it is rounded up,
with a warning at the start (`record_every: 5` at batch size 4 records every 8 trials), and the
manifest records both (`provenance.viz.record_every_effective`). The grid predictions run on a
background thread while the round simulates; the next ask waits for them, and recording never
changes which trials the campaign proposes ([Reproducibility](#reproducibility)).

`configs/default.yaml` sets `record_every: 8` (every 2nd round at its `batch_size: 4`), so every
config that extends it records unless it says `viz: false` (or `viz: {enabled: false}`); a blank
`record_every` in the New tab means that default, not "don't record". With `bo.strategy: mbm` the snapshots show Ax's
fitted model. With `dropout` there is no single model (each step fits only `d` of the
dimensions), so a whole-space GP per objective / constraint metric is fitted from the trials
so far when a snapshot is due, on the same transformed targets the generator uses and mapped
back to the metrics' units. Nothing is recorded until `_EXPLORE_MIN_ROWS` (3) trials are fully
measured. The acquisition column is the same constrained-EI proxy as for `mbm` (it ignores the
validity model and the P(feasible)-first mode).

#### `viz.enabled` {#viz-enabled}

Snapshot the GP surface for the Acqf tab; off = record nothing (`viz: false` is the shorthand). On by default whenever a `viz:` block exists.

#### `viz.record_every` {#viz-record-every}

Snapshot every N BO trials, in whole rounds of `batch_size` (rounded up, with a warning); blank in the New tab = the default from `configs/default.yaml` (8), not "don't record". Without any `viz:` block nothing is recorded; a `viz:` block without `record_every` means 1, i.e. every round.

#### `viz.n_grid` {#viz-n-grid}

Grid points per 1-D slice through the incumbent (default 41).

#### `viz.params` {#viz-params}

Restrict the 1-D slices to these parameters (default: all).

#### `viz.contour` {#viz-contour}

`[x, y]` for one 2-D contour, a flat list of 3+ names for every pair, or an explicit list of pairs.

#### `viz.contour_every` {#viz-contour-every}

Record contours less often than slices (default: every `record_every`).

#### `viz.contour_n_grid` {#viz-contour-n-grid}

Contour grid size per axis (default 25).

### Reproducibility {#reproducibility}

`--seed S` is the campaign seed. The same config and seed, run with the same code, library versions
and thread count on the same host, propose the same trials bit for bit, in a new process as well.
The seed drives

- the survey's scrambled Sobol points;
- the dropout / TuRBO generator's own random stream (spec, dimensions, fill-in, and the torch seed
  of every GP fit and acquisition optimisation);
- every BO round's ask: torch, numpy and Python's `random` start from
  `derive_seed(S, "ask", <trials so far>)` (`bopac.optim.rng`) for the duration of the ask and are
  restored afterwards. This is what makes Ax's own node (`strategy: mbm`: plain BO, `kernel:
  old_prior`, `sample_around_best`, ...) repeatable, and each round gets a fresh seed.

Without `--seed` all of these are random, a new campaign every time.

Acquisition recording ([`viz`](#acquisition-recording)) does not change the trials: the dropout
snapshot's whole-space GP is seeded from `derive_seed(S, "acqf-snapshot", <finished trials>)`, not
from the generator's stream, and every fit and prediction of the recorder's thread holds the lock
the campaign's own seeded sections hold (torch's random generator is one per process).

Not covered, and recorded in the manifest so a difference can be traced:

- **the thread count** ([`threads`](#threads)). BLAS and OpenMP sum in an order that depends on the
  number of threads, so 1 and 4 threads give different trials (measured: from the first BO trial
  on, for MBM and dropout alike).
- **library versions and the CPU**: another torch / BoTorch / Ax version, or a CPU with other vector
  instructions (MKL picks its kernels by CPU), can change the last digits, and BO then follows
  another trajectory.
- Runs made **before 2026-10-15** cannot be reproduced from config and seed: with `strategy: mbm`
  the seed only fixed the survey, and a dropout / TuRBO run with `viz` on drew its snapshot seeds
  from the candidate stream and raced the recorder thread (it differed from the second round on).
  Each seed is still an independent replicate, so medians over seeds stay valid.

`manifest.json` records what ran (`status.json` gets the same block when the run starts, so a killed
run has it too). New keys only; readers ignore what they do not know.

| key | content |
|---|---|
| `batch_size` | BO candidates per round |
| `provenance.code` | `commit`: git SHA of the checkout the running `bopac` was imported from; `dirty`: a tracked file differs from it (null for both outside a git checkout) |
| `provenance.config` | `path` and `sha256` of the resolved config (`extends:` merged, canonical JSON) and `argv` (`bopac-run` only) |
| `provenance.bo` | the `bo:` block with every default filled in, plus `dropout.d_resolved` / `turbo.fail_tol_resolved` |
| `provenance.viz` | the `viz:` block plus `record_every_effective` / `contour_every_effective` |
| `provenance.survey`, `provenance.prescreen` | survey size, `target_feasible` (as given and resolved), `max`, `step`, number of `seed_points`; the DC pre-screen mode |
| `provenance.rng` | `seed`, and `ask_seeds`: `[trials before the round, seed]` for every round |
| `provenance.threads` | the requested cap, what torch runs with, `OMP_NUM_THREADS` / `MKL_NUM_THREADS` / `OPENBLAS_NUM_THREADS` |
| `provenance.versions`, `provenance.host` | Python, torch, numpy, scipy, ax-platform, botorch, gpytorch, pandas; host name, CPU model, cores |

### Presets {#presets}

The **New** tab's *preset* dropdown (above the run settings) fills the strategy settings in one
step. It sets or clears only `bo.strategy`, `bo.acqf`, `bo.floored` and the dropout keys `d`,
`fill`, `select`, `validity`, `when_infeasible`; trials, survey, simulator and everything else
stay as they are, and the result is an ordinary list of settings in the saved YAML (no preset
key is written).

| Preset | Settings | Trade-off |
|---|---|---|
| **Default** | what a new campaign starts with: `strategy: dropout`, `acqf: logei`, `floored: drop`, `d: all`, `validity: gp`, `when_infeasible: pof`; `fill` / `select` left to the default | plain constrained BO that copes with failed measurements; every BO step fits GPs over all D dimensions |
| **Fast** | the same, with `d` = max(1, round(D / 3)) for D searched parameters, `fill: best`, `select: random` | each step models a third of the dimensions: smaller GPs and a smaller acquisition search (on `miller_analytic` with 2 threads a BO step took 7 s against 10 s for the Default preset; Ax's own node took 3-5 s there, so Fast is not cheaper than `strategy: mbm`). This is the random-dropout setting of the comparisons: it found better optima than plain BO on the high-dimensional circuits (D = 12-30) tried, not on the 8-dimensional one ([Which strategy when](strategies.md)) |

Applying a preset lists what changed (`key: old → new`), highlights those settings in the run-settings
groups until the next preset or load, and opens the groups that contain them.

See [`bo.dropout.d`](#bo-dropout-d), [`bo.dropout.fill`](#bo-dropout-fill) and
[`bo.dropout.select`](#bo-dropout-select) for what the knobs do.

### Convergence tracking {#convergence-tracking}

Every BO trial (not a Sobol/survey one) journals a few numbers in
`trials.jsonl` that read on whether the search is converging, shown on the
board's **Progress** tab (`model_uncertainty` / `lengthscales`) and the
compare page's per-batch section — nothing to turn on, always recorded
best-effort (a failure here never breaks a trial, it just leaves the
columns absent for that step). There is no config key; the columns are:

![Convergence signals of one dropout campaign](images/convergence_signals.png#only-light)
![Convergence signals of one dropout campaign](images/convergence_signals-dark.png#only-dark)

*A real dropout campaign (a 16-parameter op-amp, 150 BO trials after a 32-point survey, grey).
Top left: the best feasible objective so far. The three other panels are the `conv_*` columns
below.*

#### `conv_acq` {#conv-acq}

The acquisition value at the chosen candidate (qLogEI's
log-EI; the dropout node's own acqf, which can be log-PoF or
logEI + log P(valid) instead — see `dropout_acqf`). The classic
stopping-signal: as it flattens toward its floor, additional trials are
buying little. In the figure the median of the first 20 BO steps is about −0.96 and
that of the last 20 about −1.57, and the step-to-step scatter (standard deviation) shrinks from 0.39 to 0.15, while the best objective
improves by only 17 % over the last 100 trials. A single step can still
be far below the median (the dips): it is the *trend* that counts.

#### `conv_sd_cand` and `conv_sd_mean` {#conv-sd}

The objective GP's posterior standard
deviation at the candidate, and its mean over a fixed set of 1024
scrambled-Sobol points (seeded once per campaign, the same set every
step), both in the model's standardized units (comparable across
problems). `conv_sd_mean` is "total model uncertainty"; `conv_space` says
whether that was over the full parameter box (`"full"` — MBM, or
dropout with `d: all`) or just the dropout node's selected subspace
(`"subspace"`). In the figure `conv_sd_mean` stays high (about 0.78 throughout) — in 16
dimensions 180 points never pin the whole box down — while `conv_sd_cand`
falls from about 0.51 (first 30 BO steps) to 0.29 (last 30): the candidates move to regions the model knows.
A `conv_sd_cand` that stays well *below* `conv_sd_mean` is the model exploiting; one
close to it is still exploring.

#### `conv_rmse_true` and `conv_cover95` {#conv-calibration}

(+ `_near` siblings, the best 10% of
that same point set) — only for a `Problem` with `cheap_truth = True`
(a synthetic benchmark whose `evaluate()` is a pure, instant function;
never a real circuit): RMSE and 95%-interval coverage of the model
against the *true* objective over that point set. `conv_cover95` near
0.95 means well calibrated; well below it means overconfident.

![Model calibration on a synthetic benchmark](images/convergence_calibration.png#only-light)
![Model calibration on a synthetic benchmark](images/convergence_calibration-dark.png#only-dark)

*Booth with plain MBM (45 BO trials after an 8-point survey). Over the whole box the model is
overconfident (coverage 0.31–0.91, falling to 0.33 at the end; error growing as the search concentrates and leaves most of
the box unobserved); in the best 10 % of the points — the region that matters for the
optimum — it is accurate (RMSE 0.01–0.08 of the objective's standard deviation) and calibrated or
slightly conservative (coverage 0.88–1.0).* Judge a surrogate by the `_near` columns when what
you care about is the optimum.

#### `conv_lengthscales` {#conv-lengthscales}

The objective GP's per-dimension ARD lengthscale,
as a JSON object `{param: lengthscale}` in the model's own input units
(Ax's `[0, 1]`-normalized, log-scaled-where-the-parameter-is; the
dropout node's own `[0, 1]` log-aware space — the two aren't the same
scale, so don't compare lengthscales across strategies). MBM reports
all D parameters; dropout only the `d` it selected that step. A short
lengthscale means the model thinks that dimension matters.

![Relevance of every parameter over the campaign](images/convergence_lengthscales.png#only-light)
![Relevance of every parameter over the campaign](images/convergence_lengthscales-dark.png#only-dark)

*The same campaign as relevance `1/lengthscale²`, scaled to 1 for each step's most relevant
parameter (parameters sorted by their mean relevance). Early on the model changes its mind
every few steps — a different parameter is the "most relevant" one; later one parameter
dominates and a handful stay moderately relevant, while several length variables fade to the bottom of the ranking.*

#### `conv_eff_dim` {#conv-eff-dim}

The participation ratio of the per-dimension relevances
`1/lengthscale²` (`(Σr)² / Σr²`), an "effective dimension" of what the
model currently thinks matters: 1 means one dimension dominates, D means
every dimension matters equally. The figure's bottom-right panel: it wanders between 1.9 and 8.2
of 16 and settles around 7 — the model ends up believing roughly half of the parameters
matter, which is also a reasonable `d` for `bo.dropout.d`.

#### `conv_pred` {#conv-pred}

The surrogate's posterior at the point that was proposed, for every modelled metric, as a JSON object
`{metric: [mean, sd]}` in each metric's own units (`log_*` metrics in log units). It is written for the `mbm`, `dropout`
and `turbo` nodes; a proposal that was replaced by a random point (or a step with no model yet) logs nothing. The
*Model uncertainty* figure of the Progress tab compares it with what was measured next: the one-step prediction RMSE and the
coverage of the predicted interval, per metric. A model that cannot predict a metric one step ahead (settling time, gain-bandwidth
of a hard circuit) makes every GP strategy a local search.

#### Reading them together {#conv-reading}

- **Still improving**: the best objective keeps dropping, `conv_acq` is not at its floor,
  `conv_sd_cand` close to `conv_sd_mean`. Keep going.
- **Converged**: `conv_acq` flat, objective flat, `conv_sd_cand` well below `conv_sd_mean`.
  More trials buy little — or the bounds bind (the box corner is the optimum): check the
  parameter table for values at their limits.
- **Model unreliable**: on a synthetic benchmark `conv_cover95_near` far below 0.95; on a real
  circuit, a `conv_eff_dim` that never settles and lengthscales that keep reshuffling.

The figures are made by `scripts/make_doc_figures.py` from finished runs (see its docstring).

### Multi-objective example {#multi-objective-example}

```yaml
problem: miller
objective: "-1 * settleTime, -1 * power"
outcome_constraints:
  - gain >= 30
  - gbw >= 10e6
bo:
  acqf: ehvi
```

`best.yaml` then holds `pareto:` (one entry per front point) instead of a
single incumbent; the board's Overview tab renders it as a Pareto table.
See [board.md](board.md#what-a-run-writes) for what every run directory
writes.

## gm/ID characterization configs (`configs/gmid/*.yaml`)

```bash
cp configs/gmid/nfet.example.yaml configs/gmid/nfet.yaml   # PDK-specific, gitignored
uv run bopac-gmid --config configs/gmid/nfet.yaml
```

One YAML per device type, sweeping it in Spectre and writing a lookup table
to `lut/<model>.h5`:

```yaml
model: nfet              # LUT name -> lut/nfet.h5
type: n                  # n | p -- sets the applied-voltage polarity
# device: nfet           # Spectre model name; defaults to `nmos` / `pmos` of tech.yaml
corners: [tt]            # model-library sections; >1 adds a LUT axis
temps: [27]              # degrees C; >1 adds a LUT axis
w: 1.0e-6                # characterization width (data is stored per-W)
nf: 1                    # fingers

# Inner sweep -- one Spectre run covers the whole VGS x VDS grid.
vgs: {start: 0.0, stop: 1.0, step: 0.01}
vds: {start: 0.0, stop: 1.0, step: 0.025}

# Outer grid -- one Spectre run per (L x vsb x corner x temp) combination.
L: [0.1e-6, 0.2e-6, 0.5e-6, 1.0e-6]
vsb: [0.0]

# spectre_model_path: /path/to/pdk/spectre/models   # default: tech/<technology>/tech.yaml
timeout: 300              # seconds per Spectre run
```

Real configs are PDK-specific and **git-ignored** — only the
`*.example.yaml` template is committed, same as the LUT files themselves
(`lut/*.h5`, gm/ID data never goes in git). `uv run bopac-gmid --dry-run`
prints the run plan (how many Spectre jobs) without launching anything.
Full guide, including how to build a *denser* `L` grid and what the LUT's
linear interpolation implies for accuracy: [gmid.md](gmid.md).

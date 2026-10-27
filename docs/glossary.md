# Glossary

Terms as bopac uses them. The config keys are in the [config reference](configs.md).

## Optimisation

**Trial.** One proposed design that is simulated and reported back: parameters in, metrics out. `trials` in a config
counts BO trials *after* the survey; the journal numbers every trial, survey included (`trial_index`).

**Survey.** The first simulations, before any model exists: a scrambled Sobol sequence of `survey` points (an integer, or
`2d` = 2 x the number of searched parameters D), simulated in parallel. With `survey_target_feasible` it keeps going until
enough survey points are feasible. `seed_points` are expert designs simulated with it. In the board the survey is the
shaded start of every curve.

**Sobol sequence.** A low-discrepancy sequence that covers the box more evenly than random points. Log-scaled parameters are
interpolated in log space.

**BO step / round.** Fit the surrogate, optimise the acquisition function, propose `batch_size` designs, simulate them
(in parallel), tell the results to Ax. `generation_node` in `trials.jsonl` says which node proposed a trial: `survey`,
`Sobol`, `MBM`, `Dropout` or `TuRBO`.

**Objective, outcome constraint.** The metric to optimise (`-1 * x` means minimise `x`; Ax always maximises) and the
conditions on other metrics (`power <= 10e-6`). Both are written as Ax expressions.

**Feasible, incumbent.** A trial is feasible when it meets every outcome constraint. The incumbent is the best feasible
trial so far (the least violating one while none is feasible). *Best feasible so far* is the step curve every convergence
plot shows. `best.yaml` holds Ax's pick, which can differ from the best measured feasible trial because Ax ranks by the
model's prediction.

**Floor, floored metric, abandoned trial.** A measurement that could not be made (a loop without a crossover, an oscillator
that does not start) is reported as a *floor*, a value on the infeasible side of the constraints, so the model learns that
the region is bad; a problem lists them in `floored_metrics`. An *abandoned* trial has no result at all (the simulation
failed); it is ignored by the model unless the dropout node's validity model is on. With `bo.floored: drop` floored metrics
are left out of the training data of their own GP.

**Regret.** For a benchmark with a known optimum: how far the best value so far is from it. Real circuits have no known
optimum, so they are compared by the best feasible value and by how many feasible designs were found.

**Seed.** Fixes the Sobol survey and the dropout / TuRBO generators. A comparison across strategies should use the same seeds
(*paired*). Ax's own acquisition optimiser (`mbm`) is not seeded.

**Batch (`batch_id`).** The runs launched together by `--repeat N` (or one arm of an experiment) share a `batch_id`; the board
groups them and the *By batch* views aggregate them (median and min-max over seeds).

## Model

**GP (Gaussian process), surrogate.** The model of one metric over the parameters, fitted to the trials so far. bopac fits one
GP per metric (objective and each constraint).

**Kernel, lengthscale, ARD.** The GP's covariance. An ARD kernel has one lengthscale per parameter; a short lengthscale means the
metric changes fast along that parameter. `bo.kernel` chooses the kernel family and the prior on the lengthscales
([table](configs.md#bo-kernel)).

**Acquisition function (logEI).** What the next point maximises: the expected improvement over the incumbent (in log space,
`qLogExpectedImprovement`) weighted by the probability that the constraints hold. `lognei` is the noisy variant, `ehvi` /
`nehvi` the multi-objective ones.

**PoF (probability of feasibility).** With `when_infeasible: pof` the dropout node maximises only P(feasible) until one trial is
feasible, then switches to constrained logEI.

**Validity model.** `validity: gp`: a GP on "did this trial produce every metric" that multiplies the acquisition by P(valid); the only
part of the model that learns from failed simulations.

**Dropout BO.** Each step models only `d` of the D parameters and copies the others from a *fill-in* point (`fill`: the incumbent,
a Pareto-optimal earlier trial, or a random point). The `d` dimensions are chosen by mutual information (`select: mi`) or at random
(`select: random`). `d: all` is plain constrained BO through the same code. Described in [Dropout BO](configs.md#dropout-bo) after
Chen et al., IEEE TCAD 2022.

**Mutual information (MI), KSG.** How much one parameter tells about a metric over the trials so far, estimated with the
Kraskov-Stoegbauer-Grassberger nearest-neighbour estimator (`mi_neighbors`).

**TuRBO, trust region.** `strategy: turbo` maximises the acquisition inside a box of side `length` around the incumbent. The side
doubles after `succ_tol` successes, halves after `fail_tol` failures and the box restarts when it gets too small.

**Effective dimension.** The participation ratio of the per-parameter relevances `1/lengthscale^2` (`conv_eff_dim`): about how many parameters the
model thinks matter. A reasonable `d` for dropout.

**MBM.** Ax's *modular BoTorch* node, the default `bo.strategy: mbm`: one GP over all parameters, no dropout. Called "plain BO" in this documentation.

**Preset.** A bundle of strategy settings in the New tab (*Default*, *Fast*), written out as ordinary keys ([Presets](configs.md#presets)).

**`old_prior`, `matern52`, `mle`.** Kernel choices: the pre-2024 BoTorch prior, a Matern-5/2 kernel with the current prior, no prior at all.

## Circuits and simulation

**Problem.** A circuit (or a synthetic function) as the optimiser sees it: parameters with bounds and scaling, objective, constraints,
`evaluate()`. Registered by name in `bopac.problems.PROBLEMS`; `problem: spec` builds one from a Maestro testbench.

**Spectre, PSF.** The circuit simulator and its result format (`psfascii`, or the smaller and faster `psfbin`).

**Maestro, ADE Assembler, OCEAN.** Virtuoso's test-bench manager and its scripting language. A `spec` problem exports the
Maestro netlist and evaluates the measurement expressions with persistent `ocean` processes; each holds an ADE licence.

**Finger split.** A device's total width is searched; each trial splits it into `n = max(1, round(W / finger))` fingers of equal width
(`bopac.sizing.split_fingers`), so the finger count is never an optimiser variable.

**gm/ID, LUT.** Sizing by transconductance efficiency instead of widths: a lookup table of one device type (built by `bopac-gmid`) is
inverted at a target gm/ID, length and current to give the width. The `gmid:` block of a `spec` problem
uses it ([gm/ID](gmid.md)).

**DC pre-screen.** `prescreen`: run a DC-only copy of the deck first and skip the full simulation of points whose operating point already
breaks a constraint.

**Synthetic problem, `cheap_truth`.** A closed-form benchmark (Booth, Hartmann, Ackley, `miller_analytic`) that needs no simulator.
Those with `cheap_truth = True` also record `conv_rmse_true` / `conv_cover95`, the model's error against the true objective.

**Heartbeat.** An empty file `<run>/heartbeat` touched every 30 s by a thread while a campaign lives; the board reads its age
for the `stale` badge. `bopac-queue` only quotes it: it judges a campaign by whether its journal grows
([stalled jobs](queue.md#stalled-jobs)), because the thread keeps beating when the main thread hangs.

## Files and tools

**Run directory.** `results/<problem>_<objective metric>_<timestamp>/` with `status.json`, `trials.jsonl`, `trials.parquet`, `best.yaml`,
`manifest.json`, ... ([what a run writes](board.md#what-a-run-writes)).

**`extends`.** `extends: default` layers a config over `configs/default.yaml`; without it a config is read exactly as written.

**`conv_*`.** Per-trial convergence columns: acquisition value, model uncertainty, lengthscales, effective dimension
([Convergence tracking](configs.md#convergence-tracking)).

**Queue, slot, weight.** `bopac-queue` places jobs on hosts by *slots* (simulator workers a host offers) and *weight* (simulator workers a job needs)
([queue](queue.md)).

**Scratch.** A host-local disk for bulky temporary files and the Python environment (`BOPAC_SCRATCH`, `/scratch/$USER`;
[environment](environment.md#scratch-space-for-temporary-files)).

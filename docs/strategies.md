# Which strategy when

bopac ships three ways to propose the next design, plus a few knobs that change how well each of them
works. This page says what has been observed, with the numbers and **their caveats**: every real-circuit
result below comes from 2-10 seeds per arm, mostly without significance tests, on four circuits. Read
them as a guide to what to try first, not as established facts, and compare on your own circuit
([Compare two strategies](examples/compare-strategies.md) shows how, in a few minutes).

| `bo.strategy` | What it is | Config |
|---|---|---|
| `mbm` (default) | Ax's modular BoTorch node: one GP over all D parameters, constrained logEI. This is "plain BO" | [`bo.acqf`, `bo.kernel`](configs.md#surrogate-acquisition) |
| `dropout` | each step models only `d` of the D parameters (chosen at random or by mutual information) and copies the rest from the incumbent; `d: all` is plain BO through the same code | [Dropout BO](configs.md#dropout-bo) |
| `turbo` | TuRBO-1: constrained logEI inside a trust region around the incumbent that grows after successes and shrinks after failures | [`bo.turbo`](configs.md#bo-turbo) |

## A short recipe

1. **Low dimension (D up to about 8-10) or a cheap, smooth problem: plain BO** (`acqf: logei`). On the
   8-parameter op-amp `ota5t` dropout stopped 8-12 % short of the optimum that plain BO and TuRBO reach.
2. **High-dimensional circuit (D of 12 and more): try random dropout** (`fill: best`, `select: random`, the
   *Fast* preset, `d` about D / 3). It beat plain BO on the Miller op-amp (D = 12), the no-bandgap
   LDO (D = 30) and the folded-cascode amplifier (D = 23-25), with roughly 8-20 times more feasible points
   than plain BO on the last two. TuRBO was as good on the Miller op-amp, so keep it as the second arm.
3. **Few feasible designs, or the first one is slow to find: TuRBO or dropout, and a larger survey**
   (`survey_target_feasible`). Both find far more feasible points than plain BO; TuRBO more than dropout.
4. **Metrics that are sometimes missing** (an oscillator that does not start, a loop with no crossover): the
   New tab's default, `strategy: dropout` with `d: all`, `validity: gp` and `floored: drop`. It is plain
   constrained BO that learns from failed simulations.
5. **Whatever you choose, run a plain-BO control with the same seeds, and with `kernel: old_prior`** (see
   below), before you believe a gain.

## What the evidence says

### Random dropout helps on high-dimensional circuits, not on low-dimensional ones

| circuit | D | seeds | random dropout vs plain BO |
|---|---|---|---|
| Miller op-amp, settling time | 12 | 10 | about 35 % lower settling time (and the paper's MI selection did no better than plain BO) |
| no-bandgap LDO, quiescent current | 30 | 3-10 | 2-4 % lower current (two kernels), but about 200-255 feasible points of 800 evaluations against 13-33 for plain BO |
| folded-cascode amplifier, settling time | 23-25 | 2-5 | median 13 times lower than plain BO with the default kernel, 2 times lower with `old_prior` |
| 5-transistor OTA, gain-bandwidth | 8 | 5 | **8-12 % worse**; it still finds more feasible points (58-84 against 42-53 per run) |

Why it works, as far as it has been tested (analytic stand-in of the Miller op-amp, 5 seeds, analytic proxy, no
significance test): *anchoring the dimensions that are not modelled at the incumbent is the essential
ingredient*. Dropout with a random fill was no better than plain BO; a model-free search with random proposals in
the same random subspaces around the incumbent got within about 7 % of the model-driven one; an elite pool
instead of the single incumbent changed nothing. The GP mostly helps to find feasible points. The paper's
mutual-information selection (`select: mi`, `mi_paper`, `mi_local`, `mi_weighted`, `mi_feasible`) never beat a
random choice of dimensions.

On synthetic benchmarks with known structure dropout is less convincing: it lost to a plain BO with a better
prior (next section) and to TuRBO, it hurt on a function whose 30 dimensions all matter equally
(`dense_flat_d30`), and with `d` too small it is worse:

![Dropout d sweep on miller_analytic](images/strategy_dsweep.png#only-light)
![Dropout d sweep on miller_analytic](images/strategy_dsweep-dark.png#only-dark)

*`miller_analytic` (closed-form op-amp, D = 12), 24 survey points and 60 BO trials, 3 seeds per setting; median
and min-max band. Settings: d = 2, d = 4 (the default `0.35 D`) and `d: all` (plain BO through the dropout node).
Median best settling time at the end: 66 ns (d = 2), 49 ns (d = 4), 48 ns (all). With this budget and 3 seeds the
three bands overlap: the figure shows that very small `d` costs something, not that d = 4 beats `all`.*

### The lengthscale prior moves plain BO

BoTorch's default GP prior (a dimension-scaled LogNormal lengthscale prior, `kernel: rbf`) is a weak baseline in
25-30 dimensions on some problems. On the synthetic 25-dimensional Ackley function (`ackley4_d25`, 4 active
dimensions, 10 seeds) plain BO ended at a regret of 2.6 with the default prior and 0.05 with `kernel: old_prior`
(the pre-2024 BoTorch prior), better than every dropout arm; `kernel: matern52` alone closed part of the gap
(0.97 in a later check). On the real circuits tried the effect was small: all `old_prior` LDO results (3 seeds) lay
inside the default kernel's seed range, the analytic Miller stand-in showed no clear difference, and only on the
folded-cascode amplifier plain BO was 6 times better with `old_prior`. `kernel: mle` (no prior) failed to fit in 14
of 120 synthetic campaigns. Offline refits say `old_prior` is not a more accurate model but a better calibrated one,
and it keeps proposals closer to the data. **So compare dropout against plain BO with `old_prior` too.**

![Effect of bo.kernel on a synthetic benchmark](images/strategy_kernel.png#only-light)
![Effect of bo.kernel on a synthetic benchmark](images/strategy_kernel-dark.png#only-dark)

*`ackley4_d25`, 50 survey points and 60 BO trials, 2 seeds per kernel (median and min-max band). The order
`old_prior` < default < `matern52` at the end is the notes' order for the default and `old_prior`, but 2 seeds with
overlapping bands prove nothing: this is a pipeline demonstration, rebuilt by `scripts/make_strategy_figures.py`.*

### TuRBO improves feasibility more than the optimum (on the circuits)

On the LDO (`old_prior`, 3 seeds, 800 evaluations) TuRBO had 498 feasible points against 33 for plain BO and 255
for dropout, but its best current was within noise of plain BO's (0.2 % apart) and about 4 % worse than dropout's. On the synthetic problems TuRBO was often the best arm: on `miller_analytic` (15 seeds) it ended about 35 %
below plain BO and on `ackley4_d25` with the default prior 7 times lower than plain BO, and unlike dropout it did
not hurt `dense_flat_d30`. TuRBO plateaus early (150 and 300 trials gave the same result), and with few seeds its
variance is large (on the amplifier, 2 seeds per kernel, one TuRBO seed was many times better than the other).

![Plain BO, old_prior, random dropout and TuRBO on miller_analytic](images/strategy_convergence.png#only-light)
![Plain BO, old_prior, random dropout and TuRBO on miller_analytic](images/strategy_convergence-dark.png#only-dark)

*`miller_analytic`, 24 survey points and 60 BO trials, 3 seeds per arm; median and min-max band. End of the run,
median best settling time [min..max] in ns: plain 49 [41..105], plain with `old_prior` 87 [40..92], random
dropout 49 [40..95], TuRBO 36 [32..44]. Feasible points: plain 26, `old_prior` 15, dropout 30, TuRBO 49. At this
budget only the feasible count separates the arms (TuRBO most, `old_prior` fewest); the earlier 300-trial
comparisons put random dropout ahead of plain BO on this problem, which 60 trials and 3 seeds cannot show.*

### gm/ID parameterisation: faster to a feasible design, not necessarily better later (preliminary)

Searching gm/ID, length and current instead of raw widths (the `gmid:` block of a
`spec` problem) reached a first feasible design after fewer than 5 trials on both the Miller op-amp and the LDO,
against about 60-80 trials for raw widths (plain BO, default kernel, older code snapshots). The final result
depends on the circuit: on the Miller op-amp gm/ID was better after 500 BO trials (3 seeds), on the LDO the raw
parameterisation was about 5 % better, because the gm/ID space cannot express the best raw designs (width clamp,
tied follower length, narrow current and length boxes). It also lowers the effective dimension (about 7 of 12
parameters matter in raw widths, about 3 in gm/ID on the Miller op-amp), which is when the paper's MI selection stops
hurting. These numbers are from earlier runs and still have to be repeated on frozen code with matched seeds before
they are claimed anywhere.

### What costs time

On the closed-form `miller_analytic` (D = 12, 2 BO threads) the median BO step took 2.7-4.8 s for Ax's plain node,
7 s for random dropout with `d = 4`, 2.4 s with `d = 2`, 10.5 s for `d: all` through the dropout node and 11 s
for TuRBO: a smaller `d` is cheaper, but the dropout node is not faster than Ax's batched GP fit unless `d` is
small. For a simulation that takes seconds to minutes this is irrelevant; for a synthetic study it is the total
cost. Earlier measurements on `ota5t` (D = 8) found random dropout about 3 times cheaper per step than plain BO,
so measure on your problem. A `batch_size` of 4 divides the number of BO steps by 4.

### Other observations

- **A small survey can mislead `fill: best`.** One LDO seed with a 30-point survey locked onto a poor first feasible
  design (about 7 times the usual result). Use `survey_target_feasible` and a survey of a few times D.
- **A log objective alone is a trap:** with `-1 * log_settleTime` and raw power / gain-bandwidth constraints the
  plain BO found 0-2 feasible designs in 300 (analytic Miller). Modelling `log_power` / `log_gbw` fixed feasibility
  but not the optimum.
- **The acquisition optimiser is not the bottleneck:** a much larger budget (100 000 raw samples, 30 restarts, 500
  iterations instead of 128 / 4 / 200) helped plain BO by at most a factor 2 and dropout not at all, against up to
  50 times from the prior (`ackley4_d25`).
- **`sample_around_best`** (seeding acquisition restarts around the incumbent) changed little alone: on
  `ackley4_d25` the median regret went from 2.6 to 1.9 (the `old_prior` kernel: 0.05), on the analytic Miller it was worse
  (settling time 5.7 against 4.3, in units of 10 ns).
- **Against ADE Global Optimization** on the same Miller simulations, box and constraints (620 evaluations, one
  deterministic Maestro run against 3 bopac seeds), random dropout and TuRBO ended about 10 times better; Maestro
  stopped improving after 88 points. Maestro samples linear ranges and its optimiser is deterministic, so it is
  one run: not a like-for-like contest.

## How to read the results

A run is a table of trials. The questions, and where to look:

1. **Did it find a feasible design, and when?** The *Progress* tab's feasibility plot and the survey summary line
   (`Survey: 24 seeded (0 feasible)`). With `survey_target_feasible` the survey keeps going until there is one.
   Zero feasible points after the survey means BO starts blind: widen the survey, check the constraints and the
   bounds, try `when_infeasible: pof`.
2. **Is the best feasible value still improving?** *Convergence* (best feasible so far, a step curve): flat for a
   third of the budget and a `conv_acq` at its floor means it has converged or the bounds bind
   ([Convergence tracking](configs.md#convergence-tracking)). Look at the incumbent: parameters sitting exactly on a
   bound are a sign the box is too small (plain BO with the default prior put 17-23 % of the active coordinates of
   the synthetic benchmarks exactly on a bound).
3. **How much is seed noise?** One run proves nothing. Run 3-5 seeds per arm with the *same* seeds across arms
   (`bopac-run --repeat 5 --seed 0`, or the Launch page's *Experiments*, which pair the Sobol seeds), put them
   in one `batch_id`, and read the board's *By batch* median and min-max band. Beware: a seed fixes the Sobol survey and the
   dropout and TuRBO generators, but not Ax's own `mbm` acquisition optimiser, so a plain-BO rerun with the same seed
   still differs.
4. **Is the model any good?** On a synthetic problem `conv_cover95_near` near 0.95; on a circuit, `conv_sd_cand`
   below `conv_sd_mean` and a settling `conv_eff_dim`. A GP that cannot predict a metric (settling time, gain-bandwidth
   in the folded-cascode amplifier) makes every GP strategy a local search; that is where TuRBO and dropout do well.
5. **Is the winner measured or predicted?** `best.yaml` has `measured` (the simulated metrics of the incumbent) and
   `metrics` (the model's mean and standard error, which can be far off). Hand `measured` and `netlist_parameters` to
   the schematic.
6. **Count what you paid for:** feasible fraction, abandoned fraction and the BO time per trial are in *By batch*
   and *Timing*. A strategy that is 10 % better but needs three times the machine time may not be better.

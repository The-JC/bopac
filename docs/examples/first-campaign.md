# A first campaign

Everything on this page was run as shown, on a machine with no Cadence software. The problem is
`miller_analytic`, a closed-form stand-in for a two-stage Miller op-amp (12 parameters: transistor widths and
lengths, compensation `cc` / `rz`, bias current), so there is no simulator to wait for and the whole run takes
about a minute. Run the commands from the repository root.

## The config

[`docs/examples/first_campaign.yaml`](first_campaign.yaml):

```yaml
problem: miller_analytic    # closed-form stand-in for a two-stage op-amp, 12 parameters
trials: 20                  # BO trials after the survey
survey: 2d                  # 2 x 12 = 24 Sobol points are simulated first
threads: 2                  # cap BoTorch's thread pool (unset = every core of the machine)
bo:
  acqf: logei               # plain constrained logEI, the right choice for a deterministic simulator
viz: false                  # no acquisition-surface snapshots for this tiny run
```

It is self-contained on purpose: no `extends: default` (that file carries Spectre settings), and
`threads: 2`, because without a cap BoTorch uses every core of a shared machine. The objective and the constraints
(`power <= 10e-6`, `gain >= 30`, `gbw >= 10e6`) come from the problem; a config can override them with
`objective:` and `outcome_constraints:`.

## Run it

```
$ bopac-run --config docs/examples/first_campaign.yaml --out results_synthetic --seed 0 --plain 2>/dev/null
Using on-disk simulation cache at cache
torch threads: 32 -> 2
generation strategy: Sobol+MBM:logei
run_dir: results_synthetic/miller_analytic_settleTime_20261015-003149
Survey: 24 seeded (0 feasible), 0 abandoned in 0.0s.

[  1/20] trial 24  ok         MBM    settleTime=100.287n ✓ best=100.287n  (sim 0.0s | BO 2.3s)  elapsed 2.3s  eta 44.5s  (rss 705.028MB cpu 159%)
[  2/20] trial 25  ok         MBM    settleTime=209.448n ✓ best=100.287n  (sim 0.0s | BO 1.7s)  elapsed 4.6s  eta 41.3s  (rss 705.692MB cpu 172%)
[  3/20] trial 26  ok         MBM    settleTime=761.363n ✗ best=100.287n  (sim 0.0s | BO 0.8s)  elapsed 6.0s  eta 34.1s  (rss 706.556MB cpu 165%)
[  4/20] trial 27  ok         MBM    settleTime=52.8264n ✗ best=100.287n  (sim 0.0s | BO 2.2s)  elapsed 8.8s  eta 35.1s  (rss 707.445MB cpu 176%)
...
[ 16/20] trial 39  ok         MBM    settleTime=98.7732n ✓ best=98.7732n  (sim 0.0s | BO 3.4s)  elapsed 43.0s  eta 10.8s  (rss 717.959MB cpu 184%)
...
[ 20/20] trial 43  ok         MBM    settleTime=294.217n ✓ best=98.7732n  (sim 0.0s | BO 1.9s)  elapsed 54.5s  eta 0.0s  (rss 724.673MB cpu 180%)

Campaign loop: 20 completed, 0 abandoned in 55.3s  (sim 0.3s 1%, BO 42.7s 99%)
cache[miller_analytic]: 0 hits, 44 misses

===== Best result (miller_analytic) =====
{'w_in': 3.656503071112281, ...}
{'gbw': (np.float64(18528630.89185409), np.float64(19351734686.507664)), ..., 'settleTime': (np.float64(2.409536036193726e-06), np.float64(1.466363823623441e-11))}

Results written to results_synthetic/miller_analytic_settleTime_20261015-003149
```

(Lines marked `...` are cut out here; the rest is verbatim. `2>/dev/null` hides the one `INFO` line per trial that Ax
writes to stderr. The run directory carries the start time of your run.) What it says:

- **`generation strategy: Sobol+MBM:logei`** the survey is Sobol, then Ax's modular BoTorch node with logEI
  ([Which strategy when](../strategies.md)).
- **`Survey: 24 seeded (0 feasible)`** 24 = `2d` for 12 parameters. None of them met every constraint. That is normal for
  a constrained circuit problem (the feasible region is a small part of the box), and why a real campaign often sets
  `survey_target_feasible` ([configs](../configs.md#survey-target-feasible)).
- **`✓` / `✗`** the trial is feasible / not feasible. `best=` is the best *feasible* settling time so far; it appears as soon as
  one trial is feasible (the first BO trial was) and only improves on feasible trials. `settleTime=52.8264n` at trial 27 is
  a better number than the best, but it is a `✗`: it violates a constraint, so it does not count.
- **`sim 0.0s | BO 2.3s`** the problem needs no simulation, so the time is the model: fitting one GP per metric and
  maximising the acquisition. With a real simulator the left number grows to seconds or minutes.
- **`cache[miller_analytic]: 0 hits, 44 misses`** the on-disk simulation cache
  ([`cache`](../configs.md#cache)) writes `cache/miller_analytic.json`; a second run with the same seed would reuse the 24
  survey points.
- **The last block** is the incumbent Ax picked: parameters, and the model's `(mean, sem)` for each metric. The model's
  settling time (2.4 us) is far from the measured one: use the `measured` block of `best.yaml`
  ([Read the results](read-results.md)).

## Evaluate a single point

`--eval` skips the campaign and evaluates one design, the midpoint of every box unless `--set` says otherwise. On a
circuit problem it is the quickest check that the netlist and the measurements work; here, on Booth's function
(minimum 0 at x1 = 1, x2 = 3):

```
$ bopac-run --config booth.yaml --eval --set x1=1 --set x2=3
Evaluating booth at:
  x1 = 1
  x2 = 3

Metrics:
  booth =        0   (0)
```

where `booth.yaml` is the two lines `problem: booth` and `trials: 10`.

## Next

[Read the results](read-results.md) of this run, or [compare two strategies](compare-strategies.md).

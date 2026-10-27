# Problem catalog

Every `problem:` value a campaign config can select
(`src/bopac.problems.PROBLEMS`), what circuit it sizes, and how it's
simulated. See [configs.md](configs.md) for the config file fields and
[the overview](index.md) for how a `Problem` subclass fits into the
pipeline.

| `problem:` | Config | Backend | D | Objective |
|---|---|---|---|---|
| `miller` | `configs/miller.yaml`, `miller_dropout.yaml` | Spectre | 12 | `-1 * settleTime` |
| `ota5t` | `configs/ota5t.yaml` | Spectre | 8 | `gbw` |
| `spec` | your own, written by `bopac-new` | Spectre + OCEAN | per config | per config |
| `miller_analytic`, `miller_analytic_rough`, `miller_analytic_log`, `miller_analytic_logc` | (use `PROBLEMS[...]` or `scripts/synthetic_study.py`) | *(synthetic)* | 12 | `-1 * settleTime` |
| `hartmann6_d30`, `hartmann6_d12`, `ackley4_d25`, `hartmann6_d30_pinned`, `dense_geo_d30`, `dense_flat_d30` | `configs/synthetic/*.yaml` | *(synthetic)* | 30 / 12 / 25 / 30 / 30 / 30 | `-1 * f` |
| `booth` | `configs/booth.yaml` | *(synthetic)* | 2 | `-1 * booth` |
| `tb_rc` | `configs/tb_rc.yaml` | Virtuoso/Maestro | 2 | `cost` |

D is the number of searched parameters. The synthetic problems need no simulator and run anywhere:
[the examples](examples/index.md) use them. `miller` and `ota5t` are transistor-level *templates*: they
carry no process data and need your PDK, see [Adapting `miller` and `ota5t` to your PDK](#adapting-to-your-pdk).
A circuit of your own is a `spec` problem imported from a Maestro testbench (see below) or a `Problem` subclass. Objective strings that start with `-1 *` are minimised
(Ax always maximises).

**Backend** is `Spectre` for a `SpectreProblem` (renders a netlist template
from `problems/netlists/*.scs` and runs Spectre directly — fast, disposable
work directories, no Virtuoso needed at run time) or `Virtuoso/Maestro` for
a `VirtuosoProblem` (drives a live, already-open ADE Assembler session
through virtuoso-bridge — needed when the circuit only exists as a Virtuoso
cellview).

## `miller` — Miller-compensated two-stage OTA (raw W/L)

A 5T first stage (NMOS input pair, PMOS mirror, NMOS tail) feeding a PMOS
common-source second stage with an NMOS current-source load, RC Miller
compensation (`cc`/`rz`) from the output back to the first stage's output.
12 parameters (`w_in`/`l_in`, `w_mir`/`l_mir`, `w_tail`/`l_tail`,
`w_s2`/`l_s2`, `w_l2`, `cc`, `rz`, `ibias`; `vcm` is fixed, not searched), BO
searching total width per role (`bopac.sizing.split_fingers` turns that
into finger width × count).

The testbench (`netlists/miller_cl_tb.scs`, DUT subckt shared with the aux
deck via `netlists/miller_ota.scs`) runs `stb`/`ac`/`dc` for the closed-loop
gain/GBW/phase margin (unity-gain feedback through an `iprobe`), a `tran`
large-signal step response, and a closed-loop `noise` analysis: the
objective is `settleTime` (minimized, hence `-1 * settleTime`), the worse
of `settleRise`/`settleFall` from the step response's own settling behavior
— unlike `fMax` (still logged, diagnostic-only) it's sensitive to
ringing/overshoot from a low phase margin too, so `pm` isn't a separate
`outcome_constraint` anymore; `gain`/`gbw`/`power` still are, so BO can't
buy a fast settle by collapsing gain or overdriving power. A separate
open-loop aux deck (`netlists/miller_pz_tb.scs`) runs a `pz` analysis every
trial and reports `pz_gap_pct` (how well the Rz-Cc zero cancels the second
pole), `cmrr_db`, `psrr_db`, and an open-loop `noise_out_v_hz` (a proxy for
the closed-loop noise reading above) as diagnostics, logged but not
currently gated on.

## Adapting `miller` and `ota5t` to your PDK {#adapting-to-your-pdk}

The netlists of the two transistor-level problems (`problems/netlists/*.scs`) contain no process data: the
model library, its corner section, the device model names and any extra per-instance parameters are
placeholders that bopac expands into every deck it simulates. They come from
`tech/<technology>/tech.yaml`, which is git-ignored like all vendor data (`$BOPAC_TECH_DIR` and
`$BOPAC_TECH` select the directory and the technology, see [the settings file](environment.md)):

```yaml
spectre_model_path: /path/to/pdk/spectre/models   # root of the model library, $SPECTRE_MODEL_PATH
model_lib: pdk.lib.scs        # library file inside it, $BOPAC_MODEL_LIB
model_section: tt             # corner section of that library, $BOPAC_MODEL_SECTION
nmos: nfet_lvt                # NMOS / PMOS model names, $BOPAC_NMOS / $BOPAC_PMOS
pmos: pfet_lvt
mos_params: "m=1"             # appended to every transistor instance, $BOPAC_MOS_PARAMS
```

`spectre_model_path` can also be set in a campaign config. Without a `tech.yaml` the stand-ins `nfet`,
`pfet`, `models.scs` and `tt` are used and Spectre stops with a "model not found" error. The same file
supplies the device names and the model path of `bopac-gmid`.

Things to check before a first run: the supply voltage (`_VDD` in `miller.py` / `ota5t.py` and the
testbench's `V1` source), the search bounds and the bias current ranges, which suit a low-voltage nanometre CMOS
process, and the instance parameters your model needs. `mos_params` is one string appended to every
instance, so parameters that depend on a transistor's own size (diffusion areas, say) are not covered:
copy the netlist, edit it and point `netlist_path:` at it, or write a `spec` config from your own Maestro
testbench. The problems were developed against a commercial PDK; the test suite stubs the simulator, and the
templates have not been run against an open PDK.

## `ota5t` — single-stage 5-transistor OTA

The smaller, first-built sibling of `miller`: one differential pair, one
mirror load, one tail source (no second stage, no compensation network).
Same `stb`-based closed-loop metrics, objective `gbw`. Useful as a fast
sanity check of the pipeline (new metric, new board feature, ...) before
running it against the bigger `miller` deck.

## `miller_analytic` — closed-form stand-in for `miller`

Same 12 parameters, bounds, log scaling, metrics, objective and constraints as `miller`, but evaluated from
hand-analysis equations in microseconds, with a few percent feasible volume and floored measurements "off a
cliff" like the real circuit. It exists to test the surrogate (lengthscale priors, dropout, TuRBO) on something
structurally like a circuit at zero simulation cost; `_rough` adds roughness and small hard-fail patches, `_log`
puts `log_settleTime` into the objective and `_logc` models the heavy-tailed constraint metrics in log space. The
model is described in the module docstring of `src/bopac/problems/miller_analytic.py`; it is *not* the real
circuit, so its optimum is not the real optimum.

## Synthetic benchmarks with known ground truth

`hartmann6_d30`, `hartmann6_d12`, `ackley4_d25`, `hartmann6_d30_pinned`, `dense_geo_d30` and `dense_flat_d30`
(`src/bopac/problems/synthetic.py`) embed a standard test function of k active dimensions into D `[0, 1]`
parameters `x00 ...`; the active positions are a fixed seeded permutation, the other dimensions have exactly
no effect. Each has a second metric `c` with the constraint `c <= 1.5` (`<= 0.5` for the pinned variant, where
one dimension dominates the objective and its optimum sits on the constraint), the known optimum and
the per-dimension importance. They were built for the dropout study (`scripts/synthetic_study.py`): sparse
(`hartmann6_*`, `ackley4_d25`), pinned and dense (`dense_geo_d30`: geometrically decaying importance,
`dense_flat_d30`: all 30 equal) cases.

## `booth` — synthetic offline problem

The 2-D Booth test function, no simulator involved at all. Exercises the
full campaign pipeline (Ax loop, run-journal artifacts, dashboard export)
without needing Spectre or Virtuoso, and doubles as the template to copy
when wiring up a new circuit `Problem`.

## `tb_rc` — RC testbench (migration reference)

A minimal two-parameter (`x`, `y`) Virtuoso/Maestro problem maximizing a
`cost` output, migrated from an earlier ad hoc optimization script. Mostly
useful as a minimal `VirtuosoProblem` reference.


## `spec` -- a circuit defined in YAML (no subclass)

`problem: spec` builds a `SpectreProblem` from a `spec:` block in the config
(`src/bopac/problems/spec.py`; `tests/data/oscillator_problem.yaml` is a worked
example): a Maestro-exported Spectre netlist, the BO parameters
(`name`, `bounds`, `scale: log|linear`), optional `derived:` netlist values
(`w_p_um: "w_n_um * pmos_ratio"`, arithmetic only), `fingers:`, `gmid:`, `drop:`,
`fixed:`, and `measurements:` -- OCEAN expressions evaluated on the raw results by a
small pool of persistent `ocean` processes (`bopac/ocean.py`; `ocean_workers` and `ocean_eval_timeout` -- seconds before one
evaluation is given up, default 180 -- in the config; each holds an ADE Assembler licence). `objective` /
`outcome_constraints` are the usual top-level keys; `spec.notes` holds your comments on
parameters. A Maestro-exported netlist carries its own model includes; `spectre_model_path` (or
`tech.yaml`) only fills `$SPECTRE_MODEL_PATH` references. Raw Spectre output goes to the [scratch directory](environment.md#scratch-space-for-temporary-files) and is
deleted after each evaluation unless `spectre_work_dir` is set; the `save` statement is
narrowed to the signals the expressions read (raw 85 -> 4.6 MB, identical results) unless an
expression needs more (`OP(...)`).

**Every enabled measurement is recorded** for each trial (`trials.jsonl`,
`diagnostics.parquet`, the board's Diagnostics tab); only the objective and the
constraints are handed to the model. A measurement that reads nothing at a point is
absent from that trial's row (the New tab's test point lists them).

**Failure handling.** A measurement that is nil becomes its `floor`, by default a value on
the infeasible side of every constraint using it; an objective metric without a constraint
must give a `floor:` (checked in `setup()`) -- unless `bo.floored: drop`, where the New tab fills in a sentinel (`floor_auto: true`; see board.md). A point where Spectre ran but nothing measured
reports its floors (it is *not* abandoned, so the model learns the region is bad). A required
metric that is nil in all of the first 20 trials aborts the run -- that is a mistranslated name,
not a bad design. Expressions that would wedge the OCEAN reader (unbalanced parentheses, an
unclosed string, a `;`) and reserved or non-identifier names are rejected up front.

**Operating points.** `OP("/I0/N0" "gm")`-style expressions work on a standalone run: Maestro's
instance paths are rewritten to the raw's dotted names, `gmoverid` becomes `abs(gm/id)` and
`vdsat` is the raw's `vdssat`. `bopac-new` and the New tab's **Add operating points** button
add, for every MOS device (found by walking the netlist's sub-circuits; local includes are
followed), `region_<inst>`, `satmargin_<inst>` (|Vds| - |Vdssat|; negative = not in saturation)
and `gmid_<inst>` -- the names the Diagnostics tab already plots -- plus optionally `id`, `gm`,
`gds`, `vgs`, `vth`. They are added by default at import for every netlist with MOS devices. If the
netlist does not write operating-point info (a pss-only Maestro export, say) the run inserts a
`dcOpInfo info what=oppoint where=rawfile` analysis before the first analysis -- Spectre reports
the DC operating point whichever analysis follows, so no change to the Maestro setup is needed.
Checked against `miller`'s Python diagnostics: 24 of 24 values identical.

**Operators on constraints and the objective.** A constraint (or the objective) can apply an
operator to a metric first -- `log`, `log10`, `db20` (20 log10), `sqrt`, `abs` -- so the GP
models and bounds e.g. `log(f_osc)`: pick the operator in the New tab's constraint row, type
the bound in the metric's *own* units (`f_osc >= 11e9`; it is converted to `ln(11e9)` for you) and
the derived measurement (`log_f_osc = log(f_osc)`, with its failure floor) is created for you. The
config records `spec.transforms: {log_f_osc: {fn: log, of: f_osc}}`, so loading it shows the
operator again and a re-save is stable; a hand-edited derived expression is kept as a plain
measurement. `abs` bounds are in the metric's units (|metric|). A bound outside the operator's
domain (`log` of a non-positive number) is a validation error, and the objective's failure floor
must be inside the domain too.

**Finger split.** `fingers: {w_n_um: [wf_n_um, nf_n]}` (optionally a third element, the target
finger width in um; a spec-level `finger_um:` sets the default, 1 um otherwise) makes the
optimiser search the *total* width and split it each trial into `n = max(1, round(W /
finger_um))` fingers of `W / n` (`bopac.sizing.split_fingers`): the space stays continuous
and the finger count is never a BO variable. In the New tab, pick the finger-width and
finger-count variables and press **Combine into total width**: both stop being parameters,
a searched log-scale total takes their place (bounds `[W0/3, 3 W0]` from Maestro's values,
flagged for review) and the target finger width defaults to Maestro's own, so the nominal
point is reproduced exactly (checked on an oscillator testbench: nominal point, all 9 metrics match).

**gm/ID.** `gmid:` derives device widths from gm/ID instead of searching them (the
`gmid_<group>` / `l_<group>` / current convention of the [naming guide](naming.md)): each group takes a
gm/ID, a length and a current, inverts the LUT (`GmidLut.by_gmid`, built with `bopac-gmid`) at
`vds_frac` x `vdd`, and produces a total width that feeds `derived:` / `fingers:`; `like:` shares
another group's bias point. Out-of-range / ill-conditioned / clamped flags are reported as
diagnostics. In the New tab the preferred route is *combine, then convert*: **Combine into total
width** first, then **Convert to gm/ID** on the combined `w_<x>` -- it stops being searched and is
derived from gm/ID, L and a current, and its finger split is kept (a plain `wf_<x>` can also be
converted directly, which combines it first). See the module docstring of `src/bopac/problems/spec.py` for the YAML.

`extract: pkg.module:function` (with `extra_psf: [...]`) instead of
`measurements:` keeps the Python path: the function gets the parsed PSF dict.

Start one from an open Maestro testbench:

```bash
uv run bopac-new --from-maestro my_lib tb_vco --name my_vco
uv run bopac-run --config configs/my_vco.yaml --eval   # Maestro's nominal point vs its results
uv run bopac-new --check-bridge                        # virtuoso-bridge, Maestro, Spectre, OCEAN
```

A Maestro variable that is swept (`1u 2u 3u`, `1u, 2u`, a SKILL list) enters as its first value, the
nominal point.

`bopac-new` exports the OCEAN script, the Nominal-corner netlist (of each chosen test), a schematic
screenshot and Maestro's last-run values into `specs/<name>/` and writes
`configs/<name>.yaml` with every guess marked `# REVIEW` (bounds, searched vs
fixed, floors, objective). It refuses to touch a `specs/<name>/` that a config uses, that holds
extra or edited files, or a config it did not write; the unedited residue of an import that was
never saved (no config refers to it) is simply replaced by the next import of that name. The
board's **New** tab edits the same file with tables, live validation, the one-step finger split
and gm/ID conversion (`docs/board.md`). Maestro expressions use schematic paths (`"/g1"`,
`"/V2/MINUS"`); they are rewritten to the names in a standalone raw (`"g1"`, `"V2:p"`), and what
cannot be translated (MOS terminal currents) is listed as `# UNTRANSLATED`.
A current into a **pin of a sub-circuit instance** (`IDC("/I0/VDD")`, with `I0 (...) ota` and `VDD` a
port of `ota`) is named by the pin's *position*: Spectre saves it as `I0:4` for the 4th port, so that is
what the import writes (it reads the sub-circuit's port order from the netlist; Maestro's own netlist
carries the matching `save I0:4`). Other instance paths without a terminal are guessed as the
element's own current (`I0.R1:p`). **Reload from Maestro** re-translates a measurement whose
expression is still exactly an older import's translation (never one you edited), and says so.

### Seeding the Maestro nominal

A config saved by the New tab carries `seed_points: [<Maestro's
nominal design>]` (marked `spec.seed_nominal: true`, regenerated on every save, never overriding a
`seed_points` you wrote yourself; skipped when the nominal is incomplete or outside the bounds).
The survey simulates it with the Sobol points, so a survey in which no random point works
(a VCO whose oscillation never starts) still has one valid design. Switch it off with the
*seed the Maestro nominal* run setting (`spec.seed_nominal: false`). If *every* trial's Spectre run
fails, the campaign stops with an error that says so (and points to the bounds / `seed_points`)
instead of blaming the signal names.

### Several Maestro tests per campaign

A testbench often has more than one test (an operating point, a stability analysis, a transient ...),
each with its own netlist and outputs. `--also-test <name>` (repeatable) or `--all-tests` imports more
than the primary test (`--test`, default the first); the New tab has a *further tests* picker next to
**Import from Maestro**. Every trial then simulates each test's netlist and evaluates each test's
measurements on its own results:

```yaml
spec:
  name: my_ldo
  netlist: specs/my_ldo/netlist.scs              # the primary test
  tests:                                          # further tests of the same testbench
    - {name: stb, netlist: specs/my_ldo/netlist_stb.scs}
  maestro: {source: lib/tb, test: tran}           # names the primary test ("main" if absent)
  measurements:
    - {name: vout, expr: "...", floor: 0.0}       # primary test (the default)
    - {name: pm, expr: "...", floor: 0.0, test: stb}
```

Measurement names are unique across the campaign (an import prefixes a clash with its test's
name, `stb_gain`), a measurement can only read measurements of its own test, and every test needs at
least one. The tests run one after another (the points of each batch in parallel), so licences are
not multiplied by the number of tests; each test has its own work directory. A test that left no
output only floors its own metrics (the other tests still count); a point is abandoned when *no*
test produced output, and the "never measured" error names the failing tests. `cache_version` covers
every test's netlist.

Limits: the DC pre-screen (`prescreen:`) screens on the *primary* test's DC-only deck (a skipped point skips every test); operating-point helpers
(`OP(...)`, the **Add operating points** button), layout warnings and finger/gm/ID helpers read the
*primary* test's netlist; a Maestro test-level variable that differs between tests is not modelled
(every test gets the campaign's value for the variables it overrides).

# Naming conventions

Cross-problem naming rules for `src/bopac/problems/*.py` -- short, and just
an answer to "what do I call this parameter?" the next time a problem is added.

## Transistor sizing

- **`w_<group>`** — BO parameter, *total* device width (um), log-scaled.
  BO always searches total width, never a fixed finger count times a
  bounded per-finger width — a per-finger width bounded directly caps the
  achievable total well below what a single wide finger could reach.
- **`wf_<group>` / `nf_<group>`** — the derived per-finger width and finger
  count that actually reach the netlist or cellview. `bopac.sizing.split_fingers`
  computes `nf = round(w_total / FINGER_UM)` fingers of `wf = w_total / nf`
  each, applied via the problem's `_netlist_params` (`SpectreProblem`) or
  `_size_params` (`VirtuosoProblem`) hook. **Never make `wf_<group>` the BO
  parameter name** — a parameter that means total width but is named like a
  per-finger one gets written to a field nothing reads.
  - Exception: a group with a genuinely fixed finger count (no split, e.g.
    an LC tank's devices) can use `wf_<group>` as the BO parameter
    directly — it really is searching a per-finger width there, `nf_<group>`
    just isn't a BO variable. The name should always match what's actually
    being searched.
  - `split_fingers`'s `finger_of` dict takes either form: `{"w_<group>":
    "n_<group>"}` when the per-finger width can stay under the BO
    parameter's own name (a hand-written netlist whose per-finger token
    already happens to be `w_<group>`, e.g. `ota5t`/`miller`), or
    `{"w_<group>": ("wf_<group>", "nf_<group>")}` when the target needs a
    different name too (a Virtuoso cellview's CDF fields, by Cadence's own
    "FingerWidth" convention) — `split_fingers` writes
    straight to that pair and drops `w_<group>`, so no separate rename step
    is needed either way.
- **`l_<group>`** — channel length (um), log-scaled, passed straight
  through unsplit.
- **`gmid_<group>`** — BO parameter, gm/ID (1/V) in place of `w_<group>`,
  used when a group's width is *derived* via gm/ID LUT inversion
  (`bopac.gmid.GmidLut.by_gmid`) rather than searched directly. Linear
  scale, not log (matches `notebooks/gmid.py`'s slider defaults — gm/ID
  isn't log-scaled anywhere else in this codebase either, e.g. `vcm`/
  `ibias`). Always paired with that group's own `l_<group>`; the problem's
  `_size_params` converts `(gmid_<group>, l_<group>, current)` to a total
  width before the usual `w_<group>` finger split. A group whose bias point
  is electrically tied to another's (shares gate node + `L` — e.g.
  a stage-2 sink sharing the tail's operating point) has no
  independent design freedom, so it gets a free current parameter (e.g.
  `i_s2`) instead of its own `gmid_<group>`/`l_<group>` pair, and its width
  is derived by reusing the tied group's own `by_gmid` result at the new
  current.

## Passives

- **`c_<name>`** — capacitance in **fF**.
- **`r_<name>`** — resistance in **kOhm**.

Always log-scaled, always the cellview/netlist variable's exact name (no
silent unit conversion beyond the fF/kOhm choice above — that rescale
happens symbolically in the netlist/CDF expression, e.g. `c = c_cm * 1e-15`).

## Why bother

Ax's GP wants natural units and log spacing for anything spanning decades;
matching the schematic's own variable names end to end (via the
`_netlist_params`/`_size_params` hook) means a parameter name typo shows up
immediately as "swept but nothing moves" instead of silently doing nothing —
`grep` the cellview for the exact BO parameter name if in doubt.

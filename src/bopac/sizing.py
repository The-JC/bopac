"""BO-parameter -> netlist-parameter transforms shared across problems.

BO searches in units and variables that keep a GP well conditioned --
widths in micrometers, caps in picofarads, *total* device width rather than
a per-finger width plus a discrete finger count. A `Problem` composes these
helpers in `_netlist_params` / `_size_params` to map an Ax parameterisation
onto the overrides its netlist or cellview expects. Unit rescaling itself
(um -> m, pF -> F) is done symbolically in the netlist (`w=w_dp*1e-6`,
`c=cc*1e-12`); this module only handles the structural transforms. Naming
convention: `docs/agents/convention.md`.
"""

from __future__ import annotations

from collections.abc import Mapping

#: Nominal per-finger width (um): finger count = round(total_width / this).
FINGER_UM = 1.0

#: Geometry grid (um): every simulated width / length is snapped to 1 nm. Sub-nm
#: differences can't be drawn and are far below model accuracy, so resolving
#: them only costs simulations (and cache misses) -- see `quantize_geometry`.
GRID_UM = 1e-3

#: `l_*` / `w_*` names that are *not* lengths -- a unit suffix other than um
#: (e.g. a tank inductance `l_tank_pH`).
_NON_LENGTH_SUFFIXES = ("_pH", "_nH", "_uH", "_fF", "_pF", "_nF", "_ohm", "_kohm")


def is_geometry(name: str) -> bool:
    """A netlist parameter holding a width or length in um, by the naming
    convention (`docs/agents/convention.md`): ``w_*`` / ``wf_*`` / ``l_*``,
    unless it carries a non-length unit suffix."""
    return name.startswith(("w_", "wf_", "l_")) and not name.endswith(_NON_LENGTH_SUFFIXES)


def quantize_geometry(
    params: dict[str, float], grid_um: float | None = GRID_UM
) -> dict[str, float]:
    """``params`` with every geometry value (`is_geometry`) snapped to the
    ``grid_um`` grid (never below one grid step); everything else untouched.
    ``grid_um`` None / 0 disables it. Applied to the *per-finger* width after
    `split_fingers` -- what is actually drawn."""
    if not grid_um:
        return dict(params)
    out: dict[str, float] = {}
    for name, value in params.items():
        if (is_geometry(name) and isinstance(value, (int, float))
                and not isinstance(value, bool)):
            snapped = max(round(value / grid_um), 1) * grid_um
            out[name] = round(snapped, 9)   # a clean float, no 0.08000000000000002
        else:
            out[name] = value
    return out

#: `finger_of` value: either the finger-count target name (per-finger width
#: stays under the same key as the BO total), or an explicit
#: ``(wf_name, n_name)`` pair when the per-finger width needs a different
#: target name too (e.g. a Virtuoso cellview's `wf_<group>` for a BO `w_<group>`).
FingerTarget = str | tuple[str, str]


def split_fingers(
    parameters: dict[str, float],
    finger_of: Mapping[str, FingerTarget],
    *,
    finger_um: float = FINGER_UM,
) -> dict[str, float]:
    """Split each BO *total*-width variable named in ``finger_of`` into the
    per-finger width and finger count the netlist/cellview wants:
    ``n = max(1, round(W_total / finger_um))`` fingers of ``W_total / n``
    each, so device width ``wf_* * n_*`` is preserved. Keys not in
    ``finger_of`` (lengths, currents, caps, ...) pass through untouched.

    ``finger_of[w_name]`` is either ``n_name`` (the per-finger width lands
    back under ``w_name`` -- the target's own per-finger variable happens to
    share the BO parameter's name, e.g. a hand-written Spectre netlist that
    just calls it ``w_dp`` too) or ``(wf_name, n_name)`` (the per-finger
    width moves to a differently-named target and ``w_name`` itself is
    dropped -- e.g. Cadence's cellview convention names it ``wf_<group>``
    while BO's total-width parameter is ``w_<group>``, per `docs/agents/convention.md`).

    Finger count is not itself a BO variable -- the search space stays
    continuous; the only cost is small kinks in the objective where the
    count steps, and those move S/D parasitics, not gm.
    """
    out = dict(parameters)
    for w_name, target in finger_of.items():
        if w_name not in out:
            continue
        wf_name, n_name = target if isinstance(target, tuple) else (w_name, target)
        w_total = out[w_name]
        n = max(1, round(w_total / finger_um))
        out[n_name] = n
        out[wf_name] = w_total / n
        if wf_name != w_name:
            del out[w_name]
    return out

"""``bopac-maestro`` -- push a finished run's best sizing into an open ADE
Maestro session (via virtuoso_bridge), so you can inspect / re-simulate the
optimised design in Virtuoso.

    bopac-maestro results/miller_gbw_20260903-210000        # set the design vars
    bopac-maestro results/miller_gbw_... --run              # + run, print outputs
    bopac-maestro results/miller_gbw_... --dry-run          # just show what it would set

Open the testbench (e.g. `miller_cl_tb`) in ADE Assembler first. The design
variables come from ``best.yaml``'s ``netlist_parameters`` (the finger-split
sizing bopac actually simulated), renamed per the problem's
``maestro_var_names`` map -- edit that on the Problem subclass if your
cellview uses different variable names.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from bopac import term

# netlist knobs that aren't schematic design variables
_NOT_A_DESIGN_VAR = {"stb_stop", "cl"}


def _resolve(run_dir: Path) -> tuple[dict, str]:
    best_path = run_dir / "best.yaml"
    if not best_path.is_file():
        raise SystemExit(
            f"{best_path} not found -- the run produced no feasible best, or it "
            "predates this file."
        )
    best = yaml.safe_load(best_path.read_text()) or {}
    manifest_path = run_dir / "manifest.json"
    problem = ""
    if manifest_path.is_file():
        problem = json.loads(manifest_path.read_text()).get("problem", "")
    return best, problem


def sizing_to_maestro_vars(sizing: dict, problem_name: str) -> dict[str, str]:
    """The `{maestro_var_name: value_str}` mapping to `maeSetVar`, from a
    netlist-ready sizing dict (whatever a `Problem`'s own `_netlist_params`
    produced -- `best.yaml`'s `netlist_parameters`, or `--eval`'s own point).
    Renamed per the problem's `maestro_var_names`; testbench-only knobs
    (`stb_stop`, `cl`) are dropped since they aren't real schematic design
    variables. Shared by `main` (best.yaml path) and `bopac.cli`'s `--eval
    --push-maestro` (a live point, no run directory involved)."""
    # the problem registry pulls in Ax / torch -- only paid when a sizing is renamed, so
    # importing this module (the board does, via `bopac.backannotate`) stays cheap
    from bopac.problems import PROBLEMS

    cls = PROBLEMS.get(problem_name)
    rename: dict[str, str] = dict(cls.maestro_var_names) if cls is not None else {}
    out: dict[str, str] = {}
    for raw_key, value in sizing.items():
        key = str(raw_key)
        if key not in _NOT_A_DESIGN_VAR:
            out[rename.get(key, key)] = f"{value:g}"
    return out


def _variables(best: dict, problem_name: str) -> dict[str, str]:
    """The `{maestro_var_name: value_str}` mapping to `maeSetVar`, from
    `best.yaml`'s `netlist_parameters` (the actual finger-split sizing bopac
    simulated) -- falling back to the raw BO `parameters` (unsplit total
    widths) with a warning for an older run predating that field."""
    sizing = best.get("netlist_parameters")
    if not sizing:
        sizing = best.get("parameters") or {}
        if sizing:
            print(term.warn(
                "best.yaml has no `netlist_parameters` (run predates that field) -- "
                "pushing the BO search variables (total widths, no finger split). "
                "Re-run the campaign for the exact simulated sizing."
            ))
    if not sizing:
        raise SystemExit("best.yaml has no parameters -- nothing to push.")
    return sizing_to_maestro_vars(sizing, problem_name)


def main() -> int:
    """`bopac-maestro` entry point: resolve a run directory's best sizing,
    print it, and -- unless `--dry-run` -- push it into the open Maestro
    session (optionally running it and comparing outputs against bopac's
    own measured values, with `--run`)."""
    p = argparse.ArgumentParser(
        prog="bopac-maestro",
        description="push a finished run's best sizing into an open ADE Maestro session",
    )
    p.add_argument("run_dir", type=Path, help="results/<problem>_<objective>_<timestamp>/")
    p.add_argument("--run", action="store_true",
                   help="also run the simulation and read the outputs back")
    p.add_argument("--dry-run", action="store_true",
                   help="print the variables, don't connect to Virtuoso")
    p.add_argument("--port", type=int, default=65085, help="virtuoso_bridge port")
    p.add_argument("--timeout", type=int, default=300, help="--run: seconds to wait")
    args = p.parse_args()

    best, problem_name = _resolve(args.run_dir)
    variables = _variables(best, problem_name)

    print(term.info(f"Design variables from {args.run_dir.name}"
                    f"{f'  ({problem_name})' if problem_name else ''}:"))
    for k, v in variables.items():
        print(f"  {k:<14} {v}")
    measured = best.get("measured") or {}
    ref = ", ".join(f"{k}={measured[k]:g}" for k in ("gbw", "gain", "pm", "power")
                    if k in measured)
    if ref:
        print(term.dim(f"\nbopac measured here: {ref}"))

    if args.dry_run:
        return 0

    from bopac import virtuoso  # imported here so --dry-run needs no bridge

    client, session = virtuoso.connect(args.port)
    if not args.run:
        virtuoso.set_design_variables(client, variables)
        print(term.ok(f"\nSet {len(variables)} design variable(s) in the open Maestro "
                      "session. Run it from the GUI to compare."))
        return 0

    print(term.dim("\nRunning the simulation..."))
    outputs = virtuoso.simulate(client, session, variables, timeout=args.timeout)
    if not outputs:
        print(term.warn("Simulation finished but no outputs were read -- add output "
                        "expressions (gbw / gain / pm / ...) to the Maestro state."))
        return 0
    print(term.ok("\nMaestro outputs  (vs bopac's measured value):"))
    for k, v in outputs.items():
        bopac_v = measured.get(k)
        if isinstance(bopac_v, (int, float)) and bopac_v:
            err = (v - bopac_v) / abs(bopac_v)
            note = f"   bopac {bopac_v:g}  ({err:+.1%})"
        elif isinstance(bopac_v, (int, float)):
            note = f"   bopac {bopac_v:g}"
        else:
            note = ""
        print(f"  {k:<14} {v:g}{term.dim(note)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

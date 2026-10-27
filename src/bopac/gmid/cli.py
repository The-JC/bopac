"""``bopac-gmid`` -- build gm/ID LUTs from device-type YAML configs.

    bopac-gmid --config configs/gmid/nfet.yaml [--out lut/] [--workers N]
    bopac-gmid --all [--config-dir configs/gmid/]     # every non-example *.yaml
    bopac-gmid --config ... --dry-run                 # print the plan, don't sim

``rich`` (dev dep) gives a progress bar + live status table; without it the
CLI falls back to plain line-per-run prints.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from bopac import term
from bopac.gmid import sweep
from bopac.gmid.config import GmidConfig, MosRun

_RICH = importlib.util.find_spec("rich") is not None


def _discover_configs(args: argparse.Namespace) -> list[Path]:
    """Resolve `--config`/`--all` into the list of config paths to build.
    `--all` skips `*.example.yaml` files -- those are templates meant to be
    copied, not built directly."""
    if args.all:
        return sorted(
            p for p in args.config_dir.glob("*.yaml") if not p.name.endswith(".example.yaml")
        )
    if not args.config:
        raise SystemExit("bopac-gmid: pass --config <file> or --all")
    return [args.config]


def _print_plan(configs: list[tuple[Path, GmidConfig]]) -> int:
    """`--dry-run`: print each config's grid shape and run count without
    touching Spectre, so a config typo shows up before burning simulator
    time."""
    total = 0
    for path, cfg in configs:
        shape = cfg.grid_shape
        print(term.info(f"\n{path}  ->  lut/{cfg.model}.h5"))
        print(f"  device      {cfg.device_name} ({cfg.type})")
        print(f"  corners     {list(cfg.corners)}")
        print(f"  temps       {list(cfg.temps)} C")
        print(f"  L           {[f'{v:.3g}' for v in cfg.L]}")
        print(f"  vsb         {list(cfg.vsb)}")
        print(f"  VGS x VDS   {shape[5]} x {shape[4]} pts/run "
              f"({cfg.vgs.start}..{cfg.vgs.stop} / {cfg.vds.start}..{cfg.vds.stop})")
        print(f"  LUT shape   {shape}  (L,vsb,corner,temp,vds,vgs)")
        print(term.paint(f"  {cfg.n_runs} Spectre run(s)", "bold"))
        total += cfg.n_runs
    print(term.paint(f"\nTotal: {total} Spectre run(s) across {len(configs)} config(s)", "bold"))
    return 0


# A reporter is a callable ``(model, run, status, elapsed) -> None`` plus a
# context manager wrapping the whole build. `_progress` picks the rich one
# when the package is importable, else the plain line-per-run printer.
Reporter = Callable[[str, MosRun, str, float], None]


@contextmanager
def _plain_progress(total: int):
    """Fallback `Reporter` for when `rich` isn't installed: one line per
    finished run instead of the live table."""
    state = {"done": 0}

    def report(model: str, run: MosRun, status: str, elapsed: float) -> None:
        state["done"] += 1
        mark = term.ok("ok") if status == "ok" else term.bad(status)
        print(f"[{state['done']:>4}/{total}] {model} {run.corner} "
              f"L={run.L:.3g} vsb={run.vsb:.2g} T={run.temp:g}  {mark}  ({elapsed:.1f}s/run)")

    yield report


@contextmanager
def _rich_progress(total: int):
    """`Reporter` backed by a `rich` live progress bar plus a rolling table
    of the last 12 finished runs. Imports `rich` lazily so the module still
    loads (and `_plain_progress` still works) when it isn't installed."""
    from rich.console import Console, Group
    from rich.live import Live
    from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
    from rich.table import Table

    console = Console()
    bar = Progress(
        TextColumn("[bold]gm/ID LUTs"), BarColumn(), MofNCompleteColumn(),
        TimeElapsedColumn(), console=console,
    )
    task = bar.add_task("runs", total=total)
    rows: deque[tuple[str, str, str, str, str]] = deque(maxlen=12)

    def render() -> Group:
        table = Table(expand=False)
        for col in ("device", "corner", "L", "vsb", "status"):
            table.add_column(col)
        for dev, corner, length, vsb, status in rows:
            colour = "green" if status == "ok" else "red"
            table.add_row(dev, corner, length, vsb, f"[{colour}]{status}[/]")
        return Group(bar, table)

    with Live(render(), console=console, refresh_per_second=8) as live:
        def report(model: str, run: MosRun, status: str, elapsed: float) -> None:
            bar.advance(task)
            rows.append((model, run.corner, f"{run.L:.3g}", f"{run.vsb:.2g}", status))
            live.update(render())

        yield report


def _characterize_all(
    configs: list[tuple[Path, GmidConfig]], out: Path, workers: int, keep: Path | None
) -> int:
    """Build and save every config's LUT, printing a per-model summary and
    running `GmidLut.check()` on each. Returns 1 (nonzero exit) if any run
    failed to converge or a built LUT fails its sanity check, so a CI/cron
    invocation notices a bad characterization without parsing the log."""
    out.mkdir(parents=True, exist_ok=True)
    total = sum(cfg.n_runs for _, cfg in configs)
    progress = _rich_progress if _RICH else _plain_progress
    failures = 0
    with progress(total) as report:
        for _, cfg in configs:
            lut = sweep.characterize(
                cfg,
                workers=workers,
                keep_dir=(keep / cfg.model) if keep is not None else None,
                on_progress=lambda run, status, elapsed, _m=cfg.model: report(
                    _m, run, status, elapsed
                ),
            )
            dest = lut.save(out / f"{cfg.model}.h5")
            nc = lut.meta.get("non_converged", [])
            failures += len(nc)
            total_pts = lut.data["gm"].size
            populated = int(np.isfinite(lut.data["gm"]).sum())
            print(term.paint(f"\n{cfg.model}: wrote {dest}", "bold"))
            print(f"  grid {lut.grid_shape}  ({populated}/{total_pts} points populated)")
            if nc:
                corners = sorted({r["corner"] for r in nc})
                print(term.warn(f"  {len(nc)} non-converged run(s); corners: {corners}"))
            problems = lut.check()
            if problems:
                failures += 1
                print(term.bad("  sanity check FAILED:"))
                for p in problems:
                    print(term.bad(f"    - {p}"))
            else:
                print(term.ok("  sanity check: data behaves like a real device"))
    return 1 if failures else 0


def _probe(cfg: GmidConfig, keep: Path) -> int:
    """Run ONE grid point, keep its dir, and dump everything needed to map
    the PSF: the Spectre log tail, the kept files, and every parsed trace
    name + length. The first stop when a real run misbehaves."""
    keep.mkdir(parents=True, exist_ok=True)
    run = sweep.cfg_first_run(cfg)
    print(term.info(
        f"probe: {cfg.model}  {run.corner} L={run.L:.3g} vsb={run.vsb:.2g} T={run.temp:g}"
    ))
    result = sweep.run_one(cfg, run, keep_dir=keep)

    print(term.paint("\n-- status --", "bold"))
    print(f"  ok={getattr(result, 'ok', None)}  status={getattr(result, 'status', None)}")
    if getattr(result, "errors", None):
        print(f"  errors={result.errors}")

    log = (getattr(result, "metadata", {}) or {}).get("spectre_log", "")
    if log:
        print(term.paint("\n-- spectre log (tail) --", "bold"))
        print("\n".join(log.splitlines()[-40:]))

    run_dir = next(keep.rglob("point_0000"), keep)
    print(term.paint(f"\n-- files under {run_dir} --", "bold"))
    for p in sorted(run_dir.rglob("*"))[:60]:
        print(f"  {p.relative_to(run_dir)}")

    data = getattr(result, "data", {}) or {}
    flat = sweep._flat_traces(data)
    print(term.paint(f"\n-- {len(flat)} parsed traces (name: length) --", "bold"))
    for k in sorted(flat)[:80]:
        v = flat[k]
        n = getattr(v, "__len__", lambda: "?")() if not isinstance(v, (int, float)) else 1
        print(f"  {k}: {n}")
    md = getattr(result, "metadata", {}) or {}
    print(term.paint(f"\n-- metadata keys: {sorted(md)} --", "bold"))
    return 0


def main() -> int:
    """`bopac-gmid` entry point: parse args, then dispatch to `--dry-run`,
    `--probe`, or a full characterization build (in that priority order)."""
    parser = argparse.ArgumentParser(prog="bopac-gmid")
    parser.add_argument("--config", type=Path, help="one device-type YAML")
    parser.add_argument(
        "--all", action="store_true", help="every non-example config in --config-dir"
    )
    parser.add_argument("--config-dir", type=Path, default=Path("configs/gmid"))
    parser.add_argument("--out", type=Path, default=None,
                        help="LUT output directory (default: the technology's lut/, else ./lut)")
    parser.add_argument("--workers", type=int, default=4, help="concurrent Spectre jobs per corner")
    parser.add_argument("--dry-run", action="store_true", help="print the run plan and exit")
    parser.add_argument(
        "--keep", type=Path, metavar="DIR",
        help="keep every run's netlist + point.log + point.raw/ under DIR for inspection",
    )
    parser.add_argument(
        "--probe", type=Path, metavar="DIR",
        help="run ONE grid point into DIR and dump the log + parsed trace names (debug)",
    )
    args = parser.parse_args()

    paths = _discover_configs(args)
    if not paths:
        print(term.warn(f"no configs found under {args.config_dir}"))
        return 1
    configs = [(p, GmidConfig.from_yaml(p)) for p in paths]

    if args.dry_run:
        return _print_plan(configs)

    if args.probe:
        return _probe(configs[0][1], args.probe)

    if not _RICH:
        print(term.dim("(install `rich` for a progress bar; plain output for now)"))
    t0 = time.perf_counter()
    from bopac.tech import lut_dir

    out = args.out or lut_dir() or Path("lut")
    rc = _characterize_all(configs, out, args.workers, args.keep)
    print(term.dim(f"\ndone in {time.perf_counter() - t0:.1f}s"))
    if args.keep:
        print(term.dim(f"run dirs kept under {args.keep}"))
    return rc


if __name__ == "__main__":
    sys.exit(main())

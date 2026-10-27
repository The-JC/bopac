"""Run the characterization grid and assemble a `GmidLut`.

Two nested loops (see docs/agents/gmid-lut-spec.md):

* **inner** -- one Spectre run sweeps ``VGS x VDS`` natively (the ``sweep {
  dc }`` block in ``mos_tb.scs``), saving the operating point at every step;
* **outer** -- Python iterates ``corner x temp x L x vsb``, rendering and
  running one netlist per combination, in parallel per corner via
  ``spectre.simulate_netlists``.

``reshape_run`` turns one run's parsed PSF into ``(vds, vgs)`` arrays;
``assemble_lut`` stacks every run into the N-D LUT. Only ``assemble_lut`` /
``reshape_run`` are unit-tested offline (with synthetic PSF dicts) -- the
Spectre-driving ``characterize`` needs a real binary + PDK.
"""

from __future__ import annotations

import re
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from bopac import spectre, tech, term
from bopac.gmid.config import GmidConfig, MosRun
from bopac.gmid.lut import DATA_KEYS, GmidLut

_TEMPLATE_PATH = Path(__file__).parent / "netlists" / "mos_tb.scs"

# The DUT instance name in mos_tb.scs.
_DUT = "M0"

# !! GUESSED -- Spectre BSIM operating-point parameter names as they appear
# !! after the instance path in the saved PSF traces (``M0:<param>``). The
# !! ``dcOpInfo``/sweep prefix the PSF parser prepends is matched loosely by
# !! ``_find_trace`` (``*M0:<param>``), so only the parameter spellings here
# !! need checking against a real run of your model library.
# !! Update this map, nothing else.
_OP_PARAM: dict[str, tuple[str, ...]] = {
    "id": ("ids", "id"),
    "gm": ("gm",),
    "gds": ("gds",),
    "gmb": ("gmbs", "gmb", "gmbps"),
    "vth": ("vth", "vth0", "vthreshold"),
    "vdsat": ("vdssat", "vdsat", "vds_sat"),  # models differ in the spelling
    "cgg": ("cgg",),
    "cgd": ("cgd", "cdg"),
}

# Quantities that flip sign for a p-device in Spectre's convention; stored as
# magnitudes so the LUT / charts are polarity-free (verify #3).
_MAGNITUDE_KEYS = frozenset({"id", "gm", "gds", "gmb", "vth", "vdsat"})

ProgressFn = Callable[[MosRun, str, float], None]


# ---------------------------------------------------------------------------
# PSF -> per-run arrays
# ---------------------------------------------------------------------------


def _flat_traces(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Recursively flatten a parsed-PSF structure to ``{dotted key: array}``.
    Handles both a flat ``{signal: array}`` dict and a nested
    ``{analysis: {signal: array}}`` / list-of-dicts layout."""
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
            if isinstance(v, (dict, list, tuple)) and not _is_numeric_seq(v):
                out.update(_flat_traces(v, key))
            else:
                out[str(k)] = v
                out[key] = v
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(_flat_traces(v, f"{prefix}[{i}]"))
    return out


def _is_numeric_seq(v: Any) -> bool:
    try:
        return np.asarray(v, dtype=float).ndim >= 1 and not isinstance(v, dict)
    except (TypeError, ValueError):
        return False


def _find_trace(flat: dict[str, Any], params: tuple[str, ...]) -> np.ndarray | None:
    """First PSF trace whose key ends with ``M0:<param>`` (any parser prefix),
    for any spelling in ``params``."""
    for param in params:
        for sep in (":", "."):
            want = f"{_DUT}{sep}{param}".lower()
            for key, val in flat.items():
                if key.lower() == want or key.lower().endswith(want):
                    arr = np.asarray(val, dtype=float).ravel()
                    if arr.size:
                        return arr
    return None


def reshape_run(result: Any, cfg: GmidConfig) -> dict[str, np.ndarray]:
    """One Spectre run -> ``{data_key: array of shape (nvds, nvgs)}``.

    The netlist's `sw1 sweep { dc1 dc }` block gives virtuoso_bridge a
    ``result.metadata['sweep_points']`` == ``{VDS step (1-based): {signal:
    the inner VGS sweep}}``. Fallbacks cover a flat ``nvds*nvgs`` / ``nvgs``
    trace if a Spectre build lays it out differently.
    """
    nvgs = cfg.vgs.values().size
    nvds = cfg.vds.values().size

    points = getattr(result, "metadata", {}).get("sweep_points") or {}
    if points:
        rows: list[dict[str, Any]] = [_flat_traces(points[i]) for i in sorted(points)]
    else:
        rows = [_flat_traces(getattr(result, "data", {}) or {})]

    out: dict[str, np.ndarray] = {}
    for key, spellings in _OP_PARAM.items():
        per_row = [_find_trace(row, spellings) for row in rows]
        found = [a for a in per_row if a is not None]
        if not found:
            tried = " / ".join(f"*{_DUT}:{s}" for s in spellings)
            present = sorted({k for row in rows for k in row})
            devlike = [k for k in present if _DUT.lower() in k.lower() or ":" in k]
            sample = devlike or present
            raise KeyError(
                f"no PSF trace for {key!r} (looked for {tried}). "
                f"{len(present)} traces in the run; "
                f"{'device-like' if devlike else 'first'} keys: {sample[:60]}. "
                f"Map the real spelling into sweep.py::_OP_PARAM (and check the "
                f"`save` lines in mos_tb.scs) -- see docs/agents/gmid-lut-spec.md."
            )
        if len(found) == len(rows) and len(rows) == nvds:
            grid = np.vstack([np.resize(a, nvgs) for a in found])
        else:
            flat = np.concatenate(found)
            if flat.size < nvgs:
                raise KeyError(
                    f"{key!r} came back as {flat.size} point(s), expected a "
                    f"{nvds}x{nvgs} VDS x VGS grid (or at least {nvgs} for one "
                    f"VGS sweep). The sweep in mos_tb.scs isn't producing a "
                    f"swept output -- run with --keep DIR and check point.log / "
                    f"point.raw. See docs/agents/gmid-lut-spec.md."
                )
            if flat.size == nvds * nvgs:
                grid = flat.reshape(nvds, nvgs)
            elif flat.size == nvgs:
                grid = np.tile(flat, (nvds, 1))
            else:
                grid = np.resize(flat, (nvds, nvgs))
        if key in _MAGNITUDE_KEYS:
            grid = np.abs(grid)
        out[key] = grid
    return out


def assemble_lut(
    cfg: GmidConfig,
    per_run: dict[MosRun, dict[str, np.ndarray]],
    *,
    non_converged: list[MosRun] | None = None,
) -> GmidLut:
    """Stack per-run ``(vds, vgs)`` arrays into the full N-D LUT
    (axis order :data:`bopac.gmid.lut.DIM_ORDER`). Missing runs stay NaN."""
    shape = cfg.grid_shape
    data = {k: np.full(shape, np.nan) for k in DATA_KEYS}
    li = {v: i for i, v in enumerate(cfg.L)}
    si = {v: i for i, v in enumerate(cfg.vsb)}
    ci = {v: i for i, v in enumerate(cfg.corners)}
    ti = {v: i for i, v in enumerate(cfg.temps)}
    for run, arrays in per_run.items():
        idx = (li[run.L], si[run.vsb], ci[run.corner], ti[run.temp])
        for k in DATA_KEYS:
            data[k][idx[0], idx[1], idx[2], idx[3], :, :] = arrays[k]

    meta: dict[str, Any] = {
        "pdk_path": cfg.spectre_model_path or "",
        "device": cfg.device_name,
        "vgs": [cfg.vgs.start, cfg.vgs.stop, cfg.vgs.step],
        "vds": [cfg.vds.start, cfg.vds.stop, cfg.vds.step],
        "non_converged": [
            {"corner": r.corner, "temp": r.temp, "L": r.L, "vsb": r.vsb}
            for r in (non_converged or [])
        ],
    }
    return GmidLut(
        model=cfg.model,
        type=cfg.type,
        w=cfg.w,
        nf=cfg.nf,
        L=np.asarray(cfg.L, dtype=float),
        vsb=np.asarray(cfg.vsb, dtype=float),
        corner=np.asarray(cfg.corners, dtype=object).astype(str),
        temp=np.asarray(cfg.temps, dtype=float),
        vds=cfg.vds.values(),
        vgs=cfg.vgs.values(),
        data=data,
        meta=meta,
    )


# ---------------------------------------------------------------------------
# Driving Spectre
# ---------------------------------------------------------------------------


def _const_overrides(cfg: GmidConfig) -> dict[str, float]:
    """Config-wide netlist params baked into the per-corner netlist."""
    return {
        "wch": cfg.w,
        "nf": cfg.nf,
        "sgn": cfg.sign,
        "vgs_start": cfg.vgs.start,
        "vgs_stop": cfg.vgs.stop,
        "vgs_step": cfg.vgs.step,
        "vds_start": cfg.vds.start,
        "vds_stop": cfg.vds.stop,
        "vds_step": cfg.vds.step,
    }


def render_corner_netlist(cfg: GmidConfig, corner: str) -> str:
    """``mos_tb.scs`` with ``$CORNER`` / ``$DEVICE`` resolved and the
    config-wide params baked in; per-run ``lch`` / ``vsb`` / ``tempc`` are
    still ``spectre.render_netlist`` substitution points. Exposed for the
    ``mos_tb.scs`` render test."""
    text = spectre.render_netlist(
        _TEMPLATE_PATH,
        _const_overrides(cfg),
        env={"CORNER": corner, "DEVICE": cfg.device_name},
    )
    if re.search(r"\$(CORNER|DEVICE)\b", text):
        raise RuntimeError("mos_tb.scs still has an unresolved $CORNER/$DEVICE token")
    return text


def _run_overrides(run: MosRun) -> dict[str, float]:
    return {"lch": run.L, "vsb": run.vsb, "tempc": run.temp}


def cfg_first_run(cfg: GmidConfig) -> MosRun:
    """The first outer-grid point -- used by ``bopac-gmid --probe``."""
    return cfg.runs()[0]


def _netlist_env(cfg: GmidConfig) -> dict[str, str]:
    """The ``$VAR``s ``mos_tb.scs`` resolves at run time: the technology placeholders and,
    unless the config switched it off, the PDK model root."""
    env = tech.netlist_env()
    if cfg.spectre_model_path:
        env["SPECTRE_MODEL_PATH"] = cfg.spectre_model_path
    return env


def run_one(cfg: GmidConfig, run: MosRun, *, keep_dir: Path | None = None) -> Any:
    """Render + run a single grid point, returning the raw `SimulationResult`
    (no reshaping). Used by ``--probe``."""
    env = _netlist_env(cfg)
    text = render_corner_netlist(cfg, run.corner)
    with tempfile.NamedTemporaryFile("w", suffix=".scs", delete=False) as tf:
        tf.write(text)
        netlist = Path(tf.name)
    try:
        return spectre.simulate_netlist(
            netlist, _run_overrides(run), env=env, timeout=cfg.timeout, work_dir=keep_dir
        )
    finally:
        netlist.unlink(missing_ok=True)


def characterize(
    cfg: GmidConfig,
    *,
    workers: int = 4,
    on_progress: ProgressFn | None = None,
    keep_dir: Path | None = None,
) -> GmidLut:
    """Run the whole grid and return the assembled LUT.

    Needs a real Spectre + PDK. Points that fail to converge are skipped
    (left NaN in the LUT) and recorded in ``lut.meta['non_converged']``; a
    broken *setup* (missing binary / PDK / license) aborts via
    ``spectre.raise_for_environment_error``.

    ``keep_dir`` keeps every run's rendered netlist + ``point.log`` +
    ``point.raw/`` under ``<keep_dir>/<corner>/point_NNNN/`` for inspection
    (otherwise each runs in a private temp dir that is deleted).
    """
    env = _netlist_env(cfg)
    per_run: dict[MosRun, dict[str, np.ndarray]] = {}
    non_converged: list[MosRun] = []

    for corner in cfg.corners:
        corner_runs = [r for r in cfg.runs() if r.corner == corner]
        text = render_corner_netlist(cfg, corner)
        with tempfile.NamedTemporaryFile(
            "w", suffix=".scs", prefix=f"gmid_{cfg.model}_{corner}_", delete=False
        ) as tf:
            tf.write(text)
            netlist = Path(tf.name)
        t0 = time.perf_counter()
        corner_keep = None
        if keep_dir is not None:
            corner_keep = Path(keep_dir) / corner
            corner_keep.mkdir(parents=True, exist_ok=True)
            (corner_keep / "netlist.scs").write_text(text)
        try:
            results = spectre.simulate_netlists(
                netlist,
                [_run_overrides(r) for r in corner_runs],
                env=env,
                max_workers=workers,
                timeout=cfg.timeout,
                work_dir=corner_keep,
            )
        finally:
            netlist.unlink(missing_ok=True)
        share = (time.perf_counter() - t0) / max(1, len(corner_runs))

        for run, result in zip(corner_runs, results, strict=True):
            spectre.raise_for_environment_error(result, netlist)
            if not getattr(result, "ok", False):
                non_converged.append(run)
                print(term.bad(f"  {run.corner} L={run.L:.3g} vsb={run.vsb:.2g}: "
                               f"Spectre failed ({result.errors})"))
                if on_progress:
                    on_progress(run, "failed", share)
                continue
            try:
                per_run[run] = reshape_run(result, cfg)
            except KeyError as exc:
                non_converged.append(run)
                print(term.bad(f"  {run.corner} L={run.L:.3g}: {exc}"))
                if on_progress:
                    on_progress(run, "failed", share)
                continue
            if on_progress:
                on_progress(run, "ok", share)

    return assemble_lut(cfg, per_run, non_converged=non_converged)

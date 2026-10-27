"""gm/ID lookup-table builder and query API (Stage-2 infrastructure).

* `GmidConfig` -- YAML characterization contract (bias / geometry / corner grid).
* `characterize` -- run the Spectre grid, return a `GmidLut`.
* `GmidLut` -- the on-disk (HDF5) table plus `lookup` / `by_gmid` / `grid`.

The `bopac-gmid` CLI builds the LUTs; `notebooks/gmid.py` explores them and
does the hand 5T-OTA gm/ID sizing.
"""

from __future__ import annotations

from bopac.gmid.config import Axis, GmidConfig, MosRun
from bopac.gmid.lut import DATA_KEYS, DIM_ORDER, GmidLut
from bopac.gmid.sweep import assemble_lut, characterize, reshape_run

__all__ = [
    "DATA_KEYS",
    "DIM_ORDER",
    "Axis",
    "GmidConfig",
    "GmidLut",
    "MosRun",
    "assemble_lut",
    "characterize",
    "reshape_run",
]

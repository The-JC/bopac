"""`GmidLut`: the on-disk lookup table plus the sizing-time query API.

Storage is one HDF5 file per device type (``lut/<model>.h5``) so a MATLAB
``h5read`` / ``h5dump`` opens it too:

  ``/coords/{L,vsb,corner,temp,vds,vgs}``  -- 1-D coordinate axes
  ``/data/{id,gm,gds,gmb,vth,vdsat,cgg,cgd}`` -- gzip-compressed N-D arrays,
        axis order given by the root ``dim_order`` attr ("L,vsb,corner,temp,vds,vgs")
  root ``attrs`` -- ``model type w nf pdk_path created dim_order``

Queries interpolate multilinearly by successive 1-D linear passes over the
numeric axes (identical to ``RegularGridInterpolator(method="linear")`` but
without its "every axis needs >= 2 points" restriction -- the ``vsb`` /
``corner`` / ``temp`` axes are routinely singletons). ``corner`` is
categorical (index match); ``temp`` snaps to the nearest sampled value.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np

DIM_ORDER: tuple[str, ...] = ("L", "vsb", "corner", "temp", "vds", "vgs")

# Operating-point quantities every LUT carries (minimal set: enough for
# gm/ID sizing + a first-order fT). Caps are the two that matter for the
# input-pair / mirror poles.
DATA_KEYS: tuple[str, ...] = ("id", "gm", "gds", "gmb", "vth", "vdsat", "cgg", "cgd")

_TINY = 1e-30


def _lerp(x: np.ndarray, arr: np.ndarray, value: float, axis: int = 0) -> tuple[np.ndarray, bool]:
    """Linear-interpolate ``arr`` along ``axis`` at coordinate ``value``.

    ``x`` must be ascending. A singleton axis collapses to its only slice.
    Out-of-range values are clipped; the returned flag says whether any
    clipping happened.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 1:
        return np.take(arr, 0, axis=axis), not np.isclose(value, x[0])
    lo, hi = float(x[0]), float(x[-1])
    oob = value < lo or value > hi
    v = min(max(value, lo), hi)
    j = int(np.searchsorted(x, v))
    j = min(max(j, 1), x.size - 1)
    x0, x1 = float(x[j - 1]), float(x[j])
    w = 0.0 if x1 == x0 else (v - x0) / (x1 - x0)
    left = np.take(arr, j - 1, axis=axis)
    right = np.take(arr, j, axis=axis)
    return left * (1.0 - w) + right * w, oob


@dataclass
class GmidLut:
    model: str
    type: str
    w: float
    nf: int
    L: np.ndarray
    vsb: np.ndarray
    corner: np.ndarray  # 1-D array of str
    temp: np.ndarray
    vds: np.ndarray
    vgs: np.ndarray
    data: dict[str, np.ndarray]  # each shape == grid_shape, axis order DIM_ORDER
    meta: dict[str, Any] = field(default_factory=dict)

    # -- shape / sanity -----------------------------------------------------

    @property
    def grid_shape(self) -> tuple[int, ...]:
        return (
            self.L.size, self.vsb.size, self.corner.size,
            self.temp.size, self.vds.size, self.vgs.size,
        )

    def __post_init__(self) -> None:
        """Guard against a caller (or a bug in `assemble_lut`) handing over a
        data array that doesn't match the declared coordinate axes -- an
        interpolation over a mis-shaped array would fail confusingly (or
        silently return garbage) far from here otherwise."""
        for k, arr in self.data.items():
            if arr.shape != self.grid_shape:
                raise ValueError(
                    f"data[{k!r}] has shape {arr.shape}, expected {self.grid_shape} "
                    f"(axis order {DIM_ORDER})"
                )

    def check(self) -> list[str]:
        """Physical-plausibility checks on the built table -- returns a list
        of human-readable problems, empty when the data behaves like a real
        transistor. Catches an empty LUT, the "one operating point tiled
        across the whole grid" failure (a broken sweep), and data that
        doesn't move monotonically the way ``by_gmid`` assumes. Called by
        ``bopac-gmid`` after a build."""
        issues: list[str] = []
        idd, gm = self.data["id"], self.data["gm"]
        finite = np.isfinite(idd)
        if not finite.any():
            return ["LUT is entirely empty -- no run produced usable data"]
        frac = float(finite.mean())
        if frac < 0.5:
            issues.append(f"only {frac:.0%} of the grid is populated")
        if np.isinf(idd[finite]).any():
            issues.append("infinite values in id")

        with np.errstate(divide="ignore", invalid="ignore"):
            gm_id = np.where(np.abs(idd) > 1e-18, gm / np.abs(idd), np.nan)
        id_max = float(np.nanmax(np.abs(idd)))
        on = np.isfinite(gm_id) & (np.abs(idd) > 1e-3 * id_max)
        if on.any():
            gmid_peak = float(np.nanmax(gm_id[on]))
            if gmid_peak > 60.0:
                issues.append(
                    f"gm/ID peaks at {gmid_peak:.0f} 1/V where the device is on "
                    f"(physical ceiling ~40) -- check the id/gm trace mapping"
                )

        n_cols = n_flat = n_id_drop = n_gmid_rise = 0
        for idx in np.ndindex(*idd.shape[:-1]):  # each VGS sweep
            vi = idd[idx][np.isfinite(idd[idx])]
            if vi.size < 3:
                continue
            n_cols += 1
            span = float(np.ptp(vi))
            if span < 1e-15:
                n_flat += 1
                continue
            if float(np.diff(vi).min()) < -0.02 * span:
                n_id_drop += 1
            gi = gm_id[idx][np.isfinite(gm_id[idx])]
            if gi.size >= 3 and gi[-1] > gi[0] + 1.0:
                n_gmid_rise += 1

        if n_flat:
            issues.append(
                f"{n_flat}/{n_cols} VGS sweeps are perfectly flat -- the sweep "
                f"isn't running (one operating point tiled across the grid)"
            )
        if n_id_drop > 0.1 * max(n_cols, 1):
            issues.append(f"id falls with VGS in {n_id_drop}/{n_cols} sweeps")
        if n_gmid_rise > 0.1 * max(n_cols, 1):
            issues.append(
                f"gm/ID rises with VGS in {n_gmid_rise}/{n_cols} sweeps -- "
                f"by_gmid assumes it falls monotonically"
            )
        return issues

    # -- persistence ------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Write this table to `path` as the HDF5 layout documented at the top
        of this module (plain coordinate/data datasets + scalar attrs), so a
        non-Python consumer (MATLAB's h5read) can read it without knowing
        anything about `GmidLut`. Anything in `meta` beyond `pdk_path`/
        `created` is stashed as a JSON attr -- ignored outside Python."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        str_dt = h5py.string_dtype("utf-8")
        with h5py.File(path, "w") as f:
            coords = f.create_group("coords")
            coords.create_dataset("L", data=np.asarray(self.L, dtype=float))
            coords.create_dataset("vsb", data=np.asarray(self.vsb, dtype=float))
            coords.create_dataset("temp", data=np.asarray(self.temp, dtype=float))
            coords.create_dataset("vds", data=np.asarray(self.vds, dtype=float))
            coords.create_dataset("vgs", data=np.asarray(self.vgs, dtype=float))
            coords.create_dataset(
                "corner", data=np.asarray(self.corner, dtype=object), dtype=str_dt
            )
            grp = f.create_group("data")
            for k in DATA_KEYS:
                grp.create_dataset(
                    k, data=np.asarray(self.data[k], dtype=float),
                    compression="gzip", compression_opts=4,
                )
            f.attrs["model"] = self.model
            f.attrs["type"] = self.type
            f.attrs["w"] = float(self.w)
            f.attrs["nf"] = int(self.nf)
            f.attrs["pdk_path"] = str(self.meta.get("pdk_path", ""))
            f.attrs["created"] = str(
                self.meta.get("created")
                or datetime.now(tz=UTC).isoformat(timespec="seconds")
            )
            f.attrs["dim_order"] = ",".join(DIM_ORDER)
            # Anything else (extra config keys) as a JSON blob -- ignored by
            # MATLAB, handy for provenance in Python.
            f.attrs["meta_json"] = json.dumps(
                {k: v for k, v in self.meta.items() if k not in ("pdk_path", "created")},
                default=str,
            )
        return path

    @classmethod
    def load(cls, path: str | Path) -> GmidLut:
        """Inverse of `save`: read the HDF5 file back into a `GmidLut`. The
        `corner` axis round-trips through `h5py`'s string dtype, which can
        come back as either `bytes` or `str` depending on the h5py version
        that wrote the file, so both are decoded explicitly."""
        from bopac.tech import resolve_lut

        path = resolve_lut(path)
        with h5py.File(path, "r") as f:
            coords = f["coords"]
            corner_raw = np.asarray(coords["corner"][()])  # type: ignore[index]
            corner = np.array(
                [c.decode() if isinstance(c, bytes) else str(c) for c in corner_raw]
            )
            data = {k: np.asarray(f["data"][k][()]) for k in DATA_KEYS}  # type: ignore[index]
            meta: dict[str, Any] = {
                "pdk_path": f.attrs.get("pdk_path", ""),
                "created": f.attrs.get("created", ""),
                "dim_order": f.attrs.get("dim_order", ",".join(DIM_ORDER)),
            }
            blob = f.attrs.get("meta_json")
            if blob:
                meta.update(json.loads(str(blob)))
            return cls(
                model=str(f.attrs.get("model", path.stem)),
                type=str(f.attrs.get("type", "n")),
                w=float(f.attrs.get("w", 1e-6)),  # type: ignore[arg-type]
                nf=int(f.attrs.get("nf", 1)),  # type: ignore[arg-type]
                L=np.asarray(coords["L"][()]),  # type: ignore[index]
                vsb=np.asarray(coords["vsb"][()]),  # type: ignore[index]
                corner=corner,
                temp=np.asarray(coords["temp"][()]),  # type: ignore[index]
                vds=np.asarray(coords["vds"][()]),  # type: ignore[index]
                vgs=np.asarray(coords["vgs"][()]),  # type: ignore[index]
                data=data,
                meta=meta,
            )

    # -- axis resolution -------------------------------------------------

    def _corner_index(self, corner: str | None) -> int:
        if corner is None:
            return 0
        hits = np.where(self.corner == corner)[0]
        if hits.size == 0:
            raise KeyError(f"corner {corner!r} not in LUT (have {list(self.corner)})")
        return int(hits[0])

    def _temp_index(self, temp: float | None) -> int:
        if temp is None:
            return 0
        return int(np.argmin(np.abs(self.temp - float(temp))))

    def _slice(self, ci: int, ti: int) -> dict[str, np.ndarray]:
        """Every data array reduced to ``(L, vsb, vds, vgs)`` at one corner/temp."""
        return {k: v[:, :, ci, ti, :, :] for k, v in self.data.items()}

    # -- point lookup --------------------------------------------------

    def lookup(
        self,
        *,
        L: float,
        vds: float,
        vgs: float,
        vsb: float = 0.0,
        corner: str | None = None,
        temp: float | None = None,
    ) -> dict[str, float]:
        """Operating point at one (L, vds, vgs, vsb) bias. Out-of-range axes
        are clipped and ``oob`` is set."""
        ci, ti = self._corner_index(corner), self._temp_index(temp)
        sl = self._slice(ci, ti)
        out: dict[str, float] = {}
        oob = False
        for k, arr in sl.items():
            a, o1 = _lerp(self.L, arr, L, axis=0)
            a, o2 = _lerp(self.vsb, a, vsb, axis=0)
            a, o3 = _lerp(self.vds, a, vds, axis=0)
            a, o4 = _lerp(self.vgs, a, vgs, axis=0)
            out[k] = float(a)
            oob = oob or o1 or o2 or o3 or o4
        out["gm_id"] = out["gm"] / out["id"] if abs(out["id"]) > _TINY else float("nan")
        out["oob"] = float(oob)
        return out

    # -- curves-vs-VGS at a fixed (L, vds, vsb) ------------------------

    def _raw_curves(
        self, *, L: float, vds: float, vsb: float, ci: int, ti: int
    ) -> tuple[dict[str, np.ndarray], bool]:
        """Every raw data key reduced to a 1-D curve over the vgs axis, at a
        fixed (L, vds, vsb, corner, temp). Shared by `by_gmid` and `grid`."""
        sl = self._slice(ci, ti)
        curves: dict[str, np.ndarray] = {}
        oob = False
        for k, arr in sl.items():
            a, o1 = _lerp(self.L, arr, L, axis=0)
            a, o2 = _lerp(self.vsb, a, vsb, axis=0)
            a, o3 = _lerp(self.vds, a, vds, axis=0)  # -> (vgs,)
            curves[k] = np.asarray(a, dtype=float)
            oob = oob or o1 or o2 or o3
        return curves, oob

    @staticmethod
    def _derived_curves(
        curves: dict[str, np.ndarray], w: float, vgs: np.ndarray
    ) -> dict[str, np.ndarray]:
        """gm/ID sizing-chart quantities derived from the raw op-point curves:
        gm/ID, ID/W, fT (= gm / 2*pi*Cgg), gm/gds (intrinsic gain proxy),
        gm/Cgd and Vov = VGS - Vth. Denominators near zero are replaced with
        NaN rather than dividing by (near-)zero, so a dead operating point
        propagates as NaN instead of a huge bogus ratio."""
        idc = np.abs(curves["id"])
        gm = np.abs(curves["gm"])
        safe_id = np.where(idc > _TINY, idc, np.nan)
        safe_cgg = np.where(np.abs(curves["cgg"]) > _TINY, np.abs(curves["cgg"]), np.nan)
        safe_gds = np.where(np.abs(curves["gds"]) > _TINY, np.abs(curves["gds"]), np.nan)
        safe_cgd = np.where(np.abs(curves["cgd"]) > _TINY, np.abs(curves["cgd"]), np.nan)
        return {
            **curves,
            "gmid": gm / safe_id,
            "id_w": idc / w,
            "ft": gm / (2.0 * np.pi * safe_cgg),
            "gm_gds": gm / safe_gds,
            "gm_cgd": gm / safe_cgd,
            "vov": vgs - curves["vth"],
        }

    def by_gmid(
        self,
        gm_id: float,
        *,
        L: float,
        vds: float,
        vsb: float = 0.0,
        corner: str | None = None,
        temp: float | None = None,
    ) -> dict[str, float]:
        """Invert the monotone ``VGS -> gm/ID`` curve at a fixed (L, vds, vsb)
        and return the design quantities at that bias.

        gm/ID falls monotonically as VGS rises, so the curve is invertible;
        it flattens deep in weak inversion, where the inversion is
        ill-conditioned -- ``ill_conditioned`` flags that. ``oob`` is set if
        the requested gm/ID is outside the sampled range (result clipped).
        """
        ci, ti = self._corner_index(corner), self._temp_index(temp)
        raw, oob = self._raw_curves(L=L, vds=vds, vsb=vsb, ci=ci, ti=ti)
        d = self._derived_curves(raw, self.w, self.vgs)
        gmid = d["gmid"]
        vgs = self.vgs

        good = np.isfinite(gmid)
        gmid_g, vgs_g = gmid[good], vgs[good]
        order = np.argsort(gmid_g)  # ascending gm/ID == descending VGS
        gmid_s, vgs_s = gmid_g[order], vgs_g[order]

        lo, hi = float(gmid_s[0]), float(gmid_s[-1])
        target = min(max(gm_id, lo), hi)
        vgs_sol = float(np.interp(target, gmid_s, vgs_s))

        out: dict[str, float] = {"vgs": vgs_sol}
        for k in ("id", "gm", "gds", "gmb", "cgg", "cgd", "vth", "vdsat"):
            out[k] = float(np.interp(vgs_sol, vgs, np.asarray(d[k], dtype=float)))
        for k in ("gmid", "id_w", "ft", "gm_gds", "gm_cgd", "vov"):
            out[k] = float(np.interp(vgs_sol, vgs, np.asarray(d[k], dtype=float)))
        out["id"], out["gm"] = abs(out["id"]), abs(out["gm"])
        out["oob"] = float(oob or gm_id < lo or gm_id > hi)
        out["ill_conditioned"] = float(target >= 0.95 * hi)
        return out

    def at_vgs(
        self,
        vgs: float,
        *,
        L: float,
        vds: float,
        vsb: float = 0.0,
        corner: str | None = None,
        temp: float | None = None,
    ) -> dict[str, float]:
        """The same design quantities as `by_gmid` (``gmid``, ``id_w``,
        ``ft``, ...) at a given gate voltage instead of a target gm/ID -- for
        a current-mirror follower, which shares its reference's VGS but can
        have its own L. `by_gmid`'s output ``vgs`` fed back in at the same L
        reproduces its operating point. ``oob`` is set when ``vgs`` (or an
        axis) is outside the characterized range."""
        ci, ti = self._corner_index(corner), self._temp_index(temp)
        raw, oob = self._raw_curves(L=L, vds=vds, vsb=vsb, ci=ci, ti=ti)
        d = self._derived_curves(raw, self.w, self.vgs)
        grid = self.vgs
        out: dict[str, float] = {"vgs": float(vgs)}
        for k in ("id", "gm", "gds", "gmb", "cgg", "cgd", "vth", "vdsat",
                  "gmid", "id_w", "ft", "gm_gds", "gm_cgd", "vov"):
            out[k] = float(np.interp(vgs, grid, np.asarray(d[k], dtype=float)))
        out["id"], out["gm"] = abs(out["id"]), abs(out["gm"])
        out["oob"] = float(oob or vgs < float(grid[0]) or vgs > float(grid[-1]))
        out["ill_conditioned"] = 0.0
        return out

    def grid(
        self,
        y: str,
        *,
        vs: str = "gmid",
        L: float,
        vds: float,
        vsb: float = 0.0,
        corner: str | None = None,
        temp: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """One design-chart curve at a fixed (L, vds, vsb): ``(x, y)`` 1-D
        arrays with ``x`` = gm/ID (``vs="gmid"``) or VGS (``vs="vgs"``),
        sorted ascending in ``x``. Call once per L for a curve family."""
        ci, ti = self._corner_index(corner), self._temp_index(temp)
        raw, _ = self._raw_curves(L=L, vds=vds, vsb=vsb, ci=ci, ti=ti)
        d = self._derived_curves(raw, self.w, self.vgs)
        if y not in d:
            raise KeyError(f"unknown y {y!r}; choose from {sorted(d)}")
        if vs == "gmid":
            x = np.asarray(d["gmid"], dtype=float)
        elif vs == "vgs":
            x = np.asarray(self.vgs, dtype=float)
        else:
            raise ValueError(f"vs must be 'gmid' or 'vgs', got {vs!r}")
        yv = np.asarray(d[y], dtype=float)
        finite = np.isfinite(x) & np.isfinite(yv)
        x, yv = x[finite], yv[finite]
        order = np.argsort(x)
        return x[order], yv[order]

"""`GmidConfig`: the YAML contract for one device-type characterization.

A config expands to a grid of Spectre runs -- the *outer* loop over
``L x vsb x corner x temp`` (one netlist each) wrapped around the *inner*
native ``VGS x VDS`` sweep every run performs. `sweep.characterize` consumes
an instance of this; `cli` loads them from ``configs/gmid/<model>.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bopac import tech

# The PDK model root, the NMOS / PMOS model names and the corner section default
# to what `tech/<technology>/tech.yaml` says (`bopac.tech`); the config's
# `spectre_model_path`, `device` and `corners` keys override them.


@dataclass(frozen=True)
class Axis:
    """A ``start / stop / step`` sweep specification (inclusive of both ends
    when the step divides the span)."""

    start: float
    stop: float
    step: float

    @classmethod
    def from_obj(cls, obj: Any, name: str) -> Axis:
        """Build an `Axis` from the raw YAML mapping under `name` (e.g. the
        config's `vgs:` block). `name` is only used to make the error message
        point at the offending key when the mapping is missing or malformed."""
        if not isinstance(obj, dict):
            raise TypeError(f"{name!r} must be a mapping with start/stop/step, got {obj!r}")
        if {"start", "stop", "step"} - obj.keys():
            raise ValueError(f"{name!r} needs start/stop/step keys, got {sorted(obj)}")
        return cls(float(obj["start"]), float(obj["stop"]), float(obj["step"]))

    def values(self) -> np.ndarray:
        """The sampled points. ``stop`` is included with a small tolerance so
        e.g. ``0..0.8 step 0.01`` yields 81 points, not 80."""
        n = round((self.stop - self.start) / self.step)
        return self.start + self.step * np.arange(n + 1)

    def validate(self, name: str) -> None:
        """Raise if this axis can't be swept sanely: non-positive step,
        stop <= start, or a step that doesn't evenly divide the span (which
        would silently leave the top of the range unsampled)."""
        if self.step <= 0:
            raise ValueError(f"{name}.step must be > 0, got {self.step}")
        if self.stop <= self.start:
            raise ValueError(f"{name}: stop ({self.stop}) must exceed start ({self.start})")
        # A step that doesn't divide the span leaves the top of the range
        # unsampled -- almost always a typo in the config.
        rem = (self.stop - self.start) % self.step
        if min(rem, self.step - rem) > 1e-9 * self.step:
            raise ValueError(
                f"{name}.step ({self.step}) does not divide the span "
                f"[{self.start}, {self.stop}] evenly"
            )


@dataclass(frozen=True)
class MosRun:
    """One point of the outer grid == one Spectre invocation."""

    corner: str
    temp: float
    L: float
    vsb: float


@dataclass(frozen=True)
class GmidConfig:
    model: str
    type: str  # "n" | "p"
    corners: tuple[str, ...]
    temps: tuple[float, ...]
    w: float
    nf: int
    vgs: Axis
    vds: Axis
    L: tuple[float, ...]
    vsb: tuple[float, ...]
    device: str = ""
    spectre_model_path: str | None = None
    timeout: int = 300
    extra: dict[str, Any] = field(default_factory=dict)

    # -- construction ---------------------------------------------------------

    @classmethod
    def from_yaml(cls, path: str | Path) -> GmidConfig:
        raw = yaml.safe_load(Path(path).read_text())
        if not isinstance(raw, dict):
            raise TypeError(f"{path}: expected a top-level mapping, got {type(raw).__name__}")
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GmidConfig:
        """Build a validated config from a raw YAML mapping, filling in the
        documented defaults for anything omitted. Keys outside the known set
        are kept in `extra` rather than rejected, so a config can carry
        device-specific netlisting knobs (e.g. a body-tie option) that this
        dataclass doesn't need to know about."""
        d = dict(raw)
        if "spectre_model_path" in d:  # an explicit null switches the env off
            model_path = None if d["spectre_model_path"] is None else str(d["spectre_model_path"])
        else:
            model_path = tech.spectre_model_path()
        known = {
            "model", "type", "corners", "temps", "w", "nf", "vgs", "vds",
            "L", "vsb", "device", "spectre_model_path", "timeout",
        }
        cfg = cls(
            model=str(d.get("model", "")),
            type=str(d.get("type", "")).lower(),
            corners=tuple(d.get("corners", [tech.netlist_env()["BOPAC_MODEL_SECTION"]])),
            temps=tuple(float(t) for t in d.get("temps", [27])),
            w=float(d["w"]) if "w" in d else 1e-6,
            nf=int(d.get("nf", 1)),
            vgs=Axis.from_obj(d.get("vgs"), "vgs"),
            vds=Axis.from_obj(d.get("vds"), "vds"),
            L=tuple(float(v) for v in d.get("L", [])),
            vsb=tuple(float(v) for v in d.get("vsb", [0.0])),
            device=str(d.get("device", "")),
            spectre_model_path=model_path,
            timeout=int(d.get("timeout", 300)),
            extra={k: v for k, v in d.items() if k not in known},
        )
        cfg.validate()
        return cfg

    # -- validation ---------------------------------------------------------

    def validate(self) -> None:
        """Check the invariants `sweep.characterize` and the LUT builder rely
        on -- non-empty grids, physically sane bounds (`vsb >= 0`, `L > 0`),
        and a strictly-increasing grid for L/vsb/temps (the LUT's array axes
        are built in this order, so a non-monotonic grid would silently
        scramble the lookup)."""
        if not self.model:
            raise ValueError("config `model` must be a non-empty string")
        if self.type not in ("n", "p"):
            raise ValueError(f"config `type` must be 'n' or 'p', got {self.type!r}")
        if not self.corners:
            raise ValueError("config `corners` must list at least one model-lib section")
        if self.w <= 0:
            raise ValueError(f"config `w` must be > 0, got {self.w}")
        if self.nf < 1:
            raise ValueError(f"config `nf` must be >= 1, got {self.nf}")
        self.vgs.validate("vgs")
        self.vds.validate("vds")
        for name, grid in (("L", self.L), ("vsb", self.vsb), ("temps", self.temps)):
            if not grid:
                raise ValueError(f"config `{name}` must be non-empty")
            arr = np.asarray(grid, dtype=float)
            if np.any(np.diff(arr) <= 0):
                raise ValueError(f"config `{name}` must be strictly increasing, got {list(grid)}")
        if np.any(np.asarray(self.L) <= 0):
            raise ValueError(f"config `L` values must be > 0, got {list(self.L)}")
        if np.any(np.asarray(self.vsb) < 0):
            raise ValueError(f"config `vsb` values must be >= 0, got {list(self.vsb)}")

    # -- derived ----------------------------------------------------------

    @property
    def device_name(self) -> str:
        return self.device or tech.netlist_env()["BOPAC_NMOS" if self.type == "n" else "BOPAC_PMOS"]

    @property
    def sign(self) -> float:
        """Applied-voltage polarity: +1 for n, -1 for p. The testbench's
        sources scale by this so the swept ``vgs``/``vds`` params stay
        positive for both types."""
        return 1.0 if self.type == "n" else -1.0

    def runs(self) -> list[MosRun]:
        """Outer-grid expansion, in a stable order (corner, temp, L, vsb)."""
        return [
            MosRun(corner=c, temp=t, L=length, vsb=vsb)
            for c in self.corners
            for t in self.temps
            for length in self.L
            for vsb in self.vsb
        ]

    @property
    def n_runs(self) -> int:
        return len(self.corners) * len(self.temps) * len(self.L) * len(self.vsb)

    @property
    def grid_shape(self) -> tuple[int, int, int, int, int, int]:
        """Shape of every LUT data array: ``(L, vsb, corner, temp, vds, vgs)``."""
        return (
            len(self.L),
            len(self.vsb),
            len(self.corners),
            len(self.temps),
            len(self.vds.values()),
            len(self.vgs.values()),
        )

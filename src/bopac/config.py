"""Campaign-config loading: `extends:` layering and `survey: 2d`.

An experiment YAML may say ``extends: default`` (-> ``configs/default.yaml``,
next to the file itself) or ``extends: path/to/base.yaml``; the base is
deep-merged *under* the experiment (mappings merge key by key, anything else
-- scalars, lists -- is replaced). Opt-in: a config without ``extends`` loads
exactly as before, so existing campaigns are unaffected by changes to the
defaults file.

``survey`` may be an int or a multiplier of the search-space dimension,
``"2d"`` = 2 x (number of BO parameters), resolved by `resolve_survey` once
the problem (and any ``--fix``) is known.
"""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

_SURVEY_MULT = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*\*?\s*d\s*$", re.IGNORECASE)


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def _base_path(ref: str, relative_to: Path) -> Path:
    p = Path(ref)
    if p.suffix not in (".yaml", ".yml"):
        p = p.with_suffix(".yaml")
    return p if p.is_absolute() else relative_to.parent / p


def load_config(path: Path, *, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """The experiment YAML with its ``extends:`` chain merged underneath
    (the ``extends`` key itself is consumed)."""
    path = Path(path)
    if path.resolve() in _seen:
        raise ValueError(f"circular `extends:` involving {path}")
    cfg = yaml.safe_load(path.read_text()) or {}
    ref = cfg.pop("extends", None)
    if not ref:
        return cfg
    base_file = _base_path(str(ref), path)
    if not base_file.is_file():
        raise FileNotFoundError(f"{path}: `extends: {ref}` -> {base_file} not found")
    base = load_config(base_file, _seen=(*_seen, path.resolve()))
    return deep_merge(base, cfg)


def resolve_survey(value: int | float | str | None, n_params: int) -> int:
    """`survey:` -> a point count. An int passes through; ``"2d"`` / ``"2*d"``
    is that multiple of the number of BO parameters."""
    if value is None:
        return 0
    if isinstance(value, str):
        if value.strip().isdigit():
            return int(value)
        m = _SURVEY_MULT.match(value)
        if m is None:
            raise ValueError(f"survey must be an int or a multiple of d like '2d', got {value!r}")
        return max(1, round(float(m[1]) * n_params))
    return int(value)

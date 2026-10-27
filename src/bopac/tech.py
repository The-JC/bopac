"""Where technology (vendor) data lives, and which technology is in use.

Vendor data (gm/ID lookup tables, CDF limits, the PDK location and device names) is
git-ignored and sits in ``<tech dir>/<technology>/``: ``lut/<model>.h5``,
``cdf_limits.json``, ``tech.yaml``.

* tech dir: ``$BOPAC_TECH_DIR``, else ``./tech``;
* technology: ``$BOPAC_TECH`` (set it in ``~/.config/bopac/env``), else the only
  sub-directory of the tech dir.

A config or problem that names ``lut/<name>.h5`` finds it there; a path that exists as
given (a relative path from the working directory, or an absolute one) is used as is.

``tech.yaml`` tells the Spectre problems about the process, so no PDK detail lives in the
repository (all keys optional)::

    spectre_model_path: /path/to/pdk/spectre/models   # root of the model library
    model_lib: pdk.lib.scs      # model library file, relative to spectre_model_path
    model_section: tt           # corner section of that library
    nmos: nfet_lvt              # NMOS / PMOS model (cell) names
    pmos: pfet_lvt
    mos_params: "m=1 nfin=4"    # extra parameters appended to every transistor instance

The shipped example netlists use them as ``$SPECTRE_MODEL_PATH``, ``$BOPAC_MODEL_LIB``,
``$BOPAC_MODEL_SECTION``, ``$BOPAC_NMOS``, ``$BOPAC_PMOS`` and ``$BOPAC_MOS_PARAMS``.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

#: What a netlist placeholder expands to when ``tech.yaml`` does not set it: a stand-in
#: that makes Spectre fail with a clear "model not found" rather than simulate the wrong thing.
NETLIST_PLACEHOLDERS = {
    "BOPAC_NMOS": "nfet",
    "BOPAC_PMOS": "pfet",
    "BOPAC_MODEL_LIB": "models.scs",
    "BOPAC_MODEL_SECTION": "tt",
    "BOPAC_MOS_PARAMS": "",
}
_TECH_YAML_KEYS = {
    "nmos": "BOPAC_NMOS",
    "pmos": "BOPAC_PMOS",
    "model_lib": "BOPAC_MODEL_LIB",
    "model_section": "BOPAC_MODEL_SECTION",
    "mos_params": "BOPAC_MOS_PARAMS",
}


def tech_dir(root: Path | None = None) -> Path:
    env = os.environ.get("BOPAC_TECH_DIR")
    return Path(env) if env else Path(root or Path.cwd()) / "tech"


def tech_name(root: Path | None = None) -> str | None:
    """`$BOPAC_TECH`, else the single technology under the tech dir (None if ambiguous)."""
    env = os.environ.get("BOPAC_TECH")
    if env:
        return env
    d = tech_dir(root)
    subs = sorted(p.name for p in d.iterdir() if p.is_dir()) if d.is_dir() else []
    return subs[0] if len(subs) == 1 else None


def lut_dir(root: Path | None = None) -> Path | None:
    name = tech_name(root)
    return tech_dir(root) / name / "lut" if name else None


def tech_config(root: Path | None = None) -> dict:
    """``<tech dir>/<technology>/tech.yaml`` as a dict ({} when there is none)."""
    name = tech_name(root)
    f = tech_dir(root) / name / "tech.yaml" if name else None
    if f is None or not f.is_file():
        return {}
    data = yaml.safe_load(f.read_text())
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"{f}: expected a mapping of settings, got {type(data).__name__}")
    return data


def spectre_model_path(root: Path | None = None) -> str | None:
    """The ``spectre_model_path`` of ``tech.yaml``, if it names one."""
    path = tech_config(root).get("spectre_model_path")
    return str(path) if path else None


def netlist_env(root: Path | None = None) -> dict[str, str]:
    """The ``$BOPAC_*`` placeholders the example netlists use, from ``tech.yaml`` over the
    stand-ins in `NETLIST_PLACEHOLDERS`."""
    env = dict(NETLIST_PLACEHOLDERS)
    cfg = tech_config(root)
    for key, var in _TECH_YAML_KEYS.items():
        value = cfg.get(key)
        if value is not None:
            env[var] = str(value)
    return env


def resolve_lut(path: str | Path, root: Path | None = None) -> Path:
    """`path` if it exists, else `<tech dir>/<technology>/lut/<file name>` when that exists,
    else `path` unchanged (so the error names what the config asked for)."""
    p = Path(path)
    if p.exists():
        return p
    d = lut_dir(root)
    if d is not None and (d / p.name).exists():
        return d / p.name
    return p


def match_tech(tech_lib: str, root: Path | None = None) -> str | None:
    """The technology directory whose name matches a Virtuoso technology library name
    (case-insensitive, either contains the other; the longest name wins); None if none or a tie."""
    d = tech_dir(root)
    names = sorted(p.name for p in d.iterdir() if p.is_dir()) if d.is_dir() else []
    low = tech_lib.lower()
    hits = sorted((n for n in names if n.lower() in low or low in n.lower()), key=len, reverse=True)
    return hits[0] if len(hits) == 1 or (hits and len(hits[0]) > len(hits[1])) else None


def detect_from_bridge(lib: str, port: int | None = None) -> tuple[str | None, str | None]:
    """(technology library Virtuoso attaches to design library `lib`, matching technology
    directory or None), asked over virtuoso-bridge."""
    from virtuoso_bridge import VirtuosoClient

    from bopac.new import _default_port, valid_skill_name

    if not valid_skill_name(lib):
        raise ValueError(f"bad library name {lib!r}")
    out = VirtuosoClient.local(port=port or _default_port()).execute_skill(
        f'techGetTechLibName(ddGetObj("{lib}"))').output
    name = (out or "").strip().strip('"')
    if not name or name == "nil":
        return None, None
    return name, match_tech(name)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m bopac.tech",
                                 description="show or set the technology in use")
    ap.add_argument("--from-lib", metavar="LIB",
                    help="ask Virtuoso (bridge) which technology design library LIB uses")
    ap.add_argument("--port", type=int, help="virtuoso-bridge port (default: env file / bridge)")
    ap.add_argument("--save", action="store_true",
                    help="store the detected technology as BOPAC_TECH in the env file")
    a = ap.parse_args(argv)
    print(f"tech dir: {tech_dir()}   technology: {tech_name() or '(none or ambiguous)'}")
    print(f"luts: {lut_dir()}")
    if a.from_lib:
        lib, tech = detect_from_bridge(a.from_lib, a.port)
        print(f"Virtuoso technology library of {a.from_lib}: {lib}  ->  tech dir: {tech}")
        if a.save:
            if not tech:
                print("not saved: no unique matching directory under the tech dir")
                return 1
            from bopac import _envfile

            print(f"saved BOPAC_TECH={tech} in {_envfile.set_value('BOPAC_TECH', tech)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

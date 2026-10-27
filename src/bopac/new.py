"""``bopac-new`` -- turn an open Maestro testbench into a runnable campaign config.

    bopac-new --from-maestro my_lib tb_vco --name vco_ocean

Through virtuoso_bridge (read-only on your session) this exports:

  * the OCEAN XL script (`axlWriteOceanScriptLCV`): output expressions,
    design-variable values, analyses  -> `specs/<name>/maestro.ocn`
  * the standalone Spectre netlist for the Nominal corner
    (`maeCreateNetlistForCorner`)       -> `specs/<name>/netlist.scs`
  * a schematic screenshot, taken in a temporary window so the view you
    have open isn't touched              -> `specs/<name>/schematic.png`
  * any spec / last-run values Maestro holds (`read_results`) -> comments
    and `spec.reference`

and writes `configs/<name>.yaml` (`extends: default`, a `problem: spec`
block) through the same draft model the board's New tab edits
(`bopac.draft`). Everything it had to guess is flagged `# REVIEW` -- parameter
bounds, which variables are searched vs fixed, measurement failure floors,
and the objective. Existing `specs/<name>/` directories and hand-written
configs are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bopac import term
from bopac.draft import (
    ImportedTest,
    MaestroImport,
    SaveError,
    initial_draft,
    save,
    valid_name,
)

_STR = r'"((?:[^"\\]|\\.)*)"'
_SI = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "k": 1e3, "M": 1e6, "G": 1e9}


def _unq(s: str) -> str:
    return s.replace('\\"', '"').replace("\\\\", "\\")


def _num(text: str) -> float | None:
    t = text.strip().strip('"')
    m = re.fullmatch(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*([fpunmkMG]?)", t)
    return float(m[1]) * _SI.get(m[2], 1.0) if m else None


def _first_value(text: str) -> str:
    """A swept variable ("1u 2u 3u", "1u, 2u") stands for its first value: the nominal point."""
    parts = re.split(r"[\s,]+", text.strip())
    return parts[0] if parts and parts[0] else text


def parse_ocean_script(text: str) -> dict[str, Any]:
    """Tests, per-test output expressions, global variable values from an
    `axlWriteOceanScriptLCV` script."""
    tests: dict[str, list[dict[str, str | None]]] = {}
    current: str | None = None
    for line in text.splitlines():
        m = re.match(rf"\s*ocnxlBeginTest\(\s*{_STR}", line)
        if m:
            current = _unq(m[1])
            tests[current] = []
            continue
        if re.match(r"\s*ocnxlEndTest", line):
            current = None
            continue
        m = re.match(rf"\s*ocnxlOutputExpr\(\s*{_STR}(.*)", line)
        if m and current is not None:
            name = re.search(rf"\?name\s+{_STR}", m[2])
            tests[current].append({"expr": _unq(m[1]), "name": _unq(name[1]) if name else None})
    variables: dict[str, str] = {}
    value = rf"(?:'?\(\s*|list\(\s*)?{_STR}"  # "1u", "1u 2u", '("1u" "2u"), list("1u" "2u")
    for m in re.finditer(rf"ocnxlSweepVar\(\s*{_STR}\s+(?:{value})", text):
        variables[_unq(m[1])] = _first_value(_unq(m[2]))
    return {"tests": tests, "variables": variables}


def parse_spec_string(spec: str) -> tuple[str, float] | None:
    """Maestro spec text (`> 60`, `<= 5m`, `>= 1e-3`) -> (op, bound)."""
    m = re.match(r"\s*(<=|>=|<|>)\s*(\S+)", spec or "")
    if not m:
        return None
    v = _num(m[2])
    return (m[1], v) if v is not None else None


def _default_port() -> int:
    if os.environ.get("VB_REMOTE_PORT", "").strip().isdigit():   # shell or ~/.config/bopac/env
        return int(os.environ["VB_REMOTE_PORT"])
    env = Path.home() / ".virtuoso-bridge" / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            if line.strip().startswith("VB_REMOTE_PORT="):
                return int(line.split("=", 1)[1].strip())
    return 65432


def _fetch(client: Any, remote: str, local: Path) -> None:
    """Remote -> local; a plain copy when Virtuoso shares our filesystem."""
    if Path(remote).exists():
        shutil.copyfile(remote, local)
    else:
        client.download_file(remote, str(local))


def screenshot(client: Any, lib: str, cell: str, out: Path, view: str = "schematic") -> bool:
    """Whole-schematic PNG via a temporary read-only window (zoom-fit, then
    closed) -- the user's own open window and its view are not touched."""
    tmp = f"/tmp/bopac_shot_{int(time.time())}.png"
    opened = client.execute_skill(
        f'progn(_bopac_w=geOpen(?lib "{lib}" ?cell "{cell}" ?view "{view}" '
        '?viewType "schematic" ?mode "r") hiSetCurrentWindow(_bopac_w) '
        "schZoomFit(1.0 0.9) hiRedraw(_bopac_w) _bopac_w~>windowNum)"
    )
    if not (opened.output or "").strip() or (opened.output or "").strip() == "nil":
        return False
    time.sleep(3)
    client.execute_skill(
        f'progn(hiRedraw(_bopac_w) hiWindowSaveImage(?target _bopac_w ?path "{tmp}" '
        '?format "png" ?toplevel nil) hiCloseWindow(_bopac_w) _bopac_w=nil t)'
    )
    try:
        _fetch(client, tmp, out)
    except OSError:
        return False
    return out.is_file()


def _skill_strings(raw: str) -> list[str]:
    """`("a" "b" "c")` -> ['a', 'b', 'c']."""
    return re.findall(r'"([^"]*)"', raw or "")


def list_libraries(port: int) -> list[str]:
    """Library names known to the running Virtuoso (for autocomplete)."""
    from virtuoso_bridge import VirtuosoClient

    out = VirtuosoClient.local(port=port).execute_skill(
        "mapcar(lambda((l) l~>name) ddGetLibList())").output
    return sorted(_skill_strings(out or ""))


def list_cells(port: int, lib: str, view: str = "maestro") -> list[str]:
    """Cells of `lib` that have a `view` (default: a Maestro setup)."""
    from virtuoso_bridge import VirtuosoClient

    if not valid_skill_name(lib):
        return []
    out = VirtuosoClient.local(port=port).execute_skill(
        f'mapcar(lambda((c) c~>name) setof(c ddGetObj("{lib}")~>cells '
        f'ddGetObj("{lib}" c~>name "{view}")))').output
    return sorted(_skill_strings(out or ""))


def list_tests(port: int, lib: str, cell: str, view: str = "maestro") -> list[str]:
    """Test names of a Maestro setup, from its OCEAN export (a few seconds)."""
    from virtuoso_bridge import VirtuosoClient

    if not (valid_skill_name(lib) and valid_skill_name(cell)):
        return []
    client = VirtuosoClient.local(port=port)
    remote = f"/tmp/bopac_tests_{int(time.time() * 1000)}.ocn"
    client.execute_skill(f'axlWriteOceanScriptLCV("{remote}" "{lib}" "{cell}" "{view}")')
    local = Path(f"{remote}.local")
    try:
        _fetch(client, remote, local)
        return list(parse_ocean_script(local.read_text())["tests"])
    except OSError:
        return []
    finally:
        local.unlink(missing_ok=True)
        Path(remote).unlink(missing_ok=True)


def valid_skill_name(name: str) -> bool:
    """Library / cell names go into SKILL strings: letters, digits, `_ - . $` only."""
    return bool(re.fullmatch(r"[A-Za-z0-9_.$-]{1,80}", name or ""))


class SpecDirExistsError(FileExistsError):
    pass


#: files an import writes into `specs/<name>/`; anything else in there was put there by hand
_IMPORT_FILES = {"maestro.ocn", "netlist.scs", "schematic.png", ".bopac-import"}
_MARKER = ".bopac-import"


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def configs_using(root: Path, name: str) -> list[str]:
    """Configs under `<root>/configs/` that refer to `specs/<name>/` (their netlist)."""
    needle = f"specs/{name}/"
    out = []
    for f in sorted((Path(root) / "configs").glob("*.yaml")):
        try:
            if needle in f.read_text():
                out.append(f.name)
        except OSError:
            continue
    return out


def _test_file(test: str) -> str:
    """The netlist file name of a further Maestro test."""
    return "netlist_" + re.sub(r"[^A-Za-z0-9_.-]", "_", test) + ".scs"


def is_leftover_import(root: Path, name: str) -> bool:
    """Is `specs/<name>/` just the residue of an import nobody saved (so it may be replaced)?
    Yes only if no config refers to it, it holds nothing but the files an import writes, and
    the netlist is still the one the import wrote (the marker records its hash; a directory
    from before the marker existed has none and is judged by its file names alone). Anything
    else -- a referenced netlist, an extra file, an edited netlist -- is protected."""
    d = Path(root) / "specs" / name
    if not d.is_dir() or configs_using(root, name):
        return False
    marker = d / _MARKER
    info: dict = {}
    if marker.is_file():
        try:
            info = json.loads(marker.read_text())
        except (OSError, ValueError):
            return False
    extra = info.get("extra") or {}          # {test: {"file": ..., "sha1": ...}}
    allowed = _IMPORT_FILES | {e.get("file", "") for e in extra.values()}
    if {p.name for p in d.iterdir()} - allowed:
        return False
    if marker.is_file() and (d / "netlist.scs").is_file():
        try:
            if info.get("netlist_sha1") != _sha1(d / "netlist.scs"):
                return False
            return all((d / e["file"]).is_file() and _sha1(d / e["file"]) == e["sha1"]
                       for e in extra.values())
        except (OSError, KeyError):
            return False
    return True


def _client(port: int):
    from virtuoso_bridge import VirtuosoClient

    return VirtuosoClient.local(port=port)


def _matching_session(client, lib: str, cell: str) -> str:
    """The open Maestro session that *is* `lib/cell`. `find_open_session` takes the first open
    one, which can be another testbench (its netlist export would be the wrong circuit)."""
    from bopac import backannotate as ba

    sessions = ba.list_sessions(client)
    match = next((s for s in sessions if (s.lib, s.cell) == (lib, cell)), None)
    if match is None:
        open_ = ", ".join(f"{s.lib}/{s.cell}" for s in sessions) or "none"
        raise RuntimeError(
            f"{lib}/{cell} is not open in ADE Assembler (open sessions: {open_}): open its "
            "Maestro view first")
    return match.id


def fetch_maestro(
    lib: str, cell: str, *, name: str, port: int, test: str | None = None, view: str = "maestro",
    root: Path, schem_view: str = "schematic", force: bool = False,
    extra_tests: Sequence[str] = (), all_tests: bool = False,
) -> MaestroImport:
    """Read-only on the open Maestro session: export the OCEAN script, the Nominal-corner
    netlist of the primary test (and of every further test in `extra_tests`, or of all of them
    with `all_tests`), a schematic screenshot and last-run values into `specs/<name>/`
    (`netlist.scs` for the primary test, `netlist_<test>.scs` for the others). The session used
    is the one that *is* `lib/cell`. Refuses to touch an existing `specs/<name>/` unless
    `force` -- that directory may hold a curated netlist."""
    from virtuoso_bridge.virtuoso.maestro.reader import read_results

    if not valid_name(name):
        raise SaveError(f"invalid name {name!r}: letters, digits and _ only")
    spec_dir = Path(root) / "specs" / name
    # an earlier import that was never saved (cancelled, or the page was closed) is only
    # unedited import files nobody uses: this import replaces it -- once its own export worked
    replace = spec_dir.is_dir() and is_leftover_import(root, name)
    if spec_dir.exists() and not force and not replace:
        users = configs_using(root, name)
        why = (f"it is used by {', '.join(users)}" if users
               else "it holds files that were not written by an import (or an edited netlist)")
        raise SpecDirExistsError(f"{spec_dir} exists and {why} -- pick another name")
    client = _client(port)
    session = _matching_session(client, lib, cell)

    stamp = int(time.time() * 1000)
    tmp_remote = f"/tmp/bopac_new_{stamp}"
    client.execute_skill(f'axlWriteOceanScriptLCV("{tmp_remote}.ocn" "{lib}" "{cell}" "{view}")')
    ocn_text_path = Path(f"{tmp_remote}.local.ocn")
    _fetch(client, f"{tmp_remote}.ocn", ocn_text_path)
    ocn_text = ocn_text_path.read_text()
    ocn_text_path.unlink(missing_ok=True)
    parsed = parse_ocean_script(ocn_text)
    if not parsed["tests"]:
        raise SystemExit(f"no tests found in {lib}/{cell}/{view}")
    test = test or next(iter(parsed["tests"]))
    wanted = list(dict.fromkeys([test, *(parsed["tests"] if all_tests else extra_tests)]))
    for t in wanted:
        if t not in parsed["tests"]:
            raise SystemExit(f"test {t!r} not in {list(parsed['tests'])}")
        if not valid_skill_name(t):
            raise SystemExit(f"test name {t!r}: letters, digits and _ - . $ only")

    exported: dict[str, tuple[str, Path]] = {}
    for i, t in enumerate(wanted):
        remote = f"/tmp/bopac_nl_{stamp}_{i}"
        out = client.execute_skill(
            f'maeCreateNetlistForCorner("{t}" "Nominal" "{remote}" ?session "{session}")')
        src = Path(remote) / "netlist" / "input.scs"
        if not src.exists():
            raise SystemExit(f"netlist export of test {t!r} failed ({out.output!r}); "
                             f"expected {src}")
        exported[t] = (remote, src)

    if replace:
        shutil.rmtree(spec_dir)
    created = not spec_dir.exists()
    spec_dir.mkdir(parents=True, exist_ok=True)
    extras = [t for t in wanted if t != test]
    try:
        (spec_dir / "maestro.ocn").write_text(ocn_text)
        shutil.copyfile(exported[test][1], spec_dir / "netlist.scs")
        for t in extras:
            shutil.copyfile(exported[t][1], spec_dir / _test_file(t))
        (spec_dir / _MARKER).write_text(json.dumps({
            "imported_from": f"{lib}/{cell}", "test": test,
            "netlist_sha1": _sha1(spec_dir / "netlist.scs"),
            "extra": {t: {"file": _test_file(t), "sha1": _sha1(spec_dir / _test_file(t))}
                      for t in extras},
        }))
        for remote, _src in exported.values():
            shutil.rmtree(remote, ignore_errors=True)
        shot_ok = screenshot(client, lib, cell, spec_dir / "schematic.png", schem_view)
    except BaseException:
        if created:  # do not leave a half-filled directory that blocks the retry
            shutil.rmtree(spec_dir, ignore_errors=True)
        raise

    specs: dict[str, str] = {}
    reference: dict[str, float] = {}
    try:
        res = read_results(client, session or "", lib, cell)
        pt = (res.get("points") or [{}])[0]
        for oname, o in (pt.get("outputs") or {}).items():
            v = _num(str(o.get("value", "")))
            if v is not None:
                reference[oname] = v
            if parse_spec_string(str(o.get("spec", ""))):
                specs[oname] = str(o["spec"])
    except Exception as exc:  # noqa: BLE001 - no completed run: reference is optional
        print(term.dim(f"  no previous run results to use as reference ({exc!r:.80})"))

    return MaestroImport(
        name=name, source=f"{lib}/{cell}", test=test, tests=list(parsed["tests"]),
        variables=parsed["variables"], outputs=parsed["tests"][test],
        netlist_rel=f"specs/{name}/netlist.scs",
        netlist_text=(spec_dir / "netlist.scs").read_text(),
        reference=reference, specs=specs,
        screenshot=spec_dir / "schematic.png" if shot_ok else None,
        replaced_leftover=replace,
        extra=[ImportedTest(t, f"specs/{name}/{_test_file(t)}",
                            (spec_dir / _test_file(t)).read_text(), parsed["tests"][t])
               for t in extras],
    )


def main() -> int:
    ap = argparse.ArgumentParser(prog="bopac-new", description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--from-maestro", nargs=2, metavar=("LIB", "CELL"))
    ap.add_argument("--check-bridge", action="store_true",
                    help="only check that virtuoso-bridge, Spectre and OCEAN work")
    ap.add_argument("--name", help="config / spec name (default: CELL)")
    ap.add_argument("--test", help="the primary Maestro test (default: the first)")
    ap.add_argument("--also-test", action="append", default=[], metavar="TEST",
                    help="a further Maestro test to run in every trial (repeatable)")
    ap.add_argument("--all-tests", action="store_true",
                    help="use every test of the Maestro setup")
    ap.add_argument("--view", default="maestro")
    ap.add_argument("--port", type=int, default=None,
                    help="virtuoso_bridge port (default: VB_REMOTE_PORT, ~/.virtuoso-bridge/.env)")
    ap.add_argument("--root", type=Path, default=Path.cwd(), help="repo root (default: cwd)")
    a = ap.parse_args()
    if a.check_bridge:
        from bopac import bridge

        steps = [*bridge.check(a.port), *bridge.check_tools(cached=False)]
        for st in steps:
            line = f"{st.name}" + (f": {st.detail}" if st.detail else "")
            print(term.ok(line) if st.ok else term.bad(line))
            if not st.ok and st.fix:
                print(term.info(f"  fix: {st.fix}"))
        return 0 if bridge.ok(steps) else 1
    if not a.from_maestro:
        ap.error("--from-maestro LIB CELL is required (or --check-bridge)")
    lib, cell = a.from_maestro
    name = a.name or cell
    try:
        imp = fetch_maestro(lib, cell, name=name, port=a.port or _default_port(), test=a.test,
                            view=a.view, root=a.root, extra_tests=a.also_test,
                            all_tests=a.all_tests)
        draft = initial_draft(imp, a.root)
        cfg = save(draft, a.root)
    except (SaveError, SpecDirExistsError) as exc:
        print(term.bad(str(exc)))
        return 1
    print(term.ok(f"Wrote {cfg}"))
    print(f"  netlist     {a.root / imp.netlist_rel}")
    print(f"  expressions {a.root / 'specs' / name / 'maestro.ocn'}")
    print(f"  schematic   {'saved' if imp.screenshot else 'NOT captured'}: "
          f"{a.root / 'specs' / name / 'schematic.png'}")
    untranslated = [m.name for m in draft.measurements if m.problems]
    if untranslated:
        print(term.warn(
            f"  {len(untranslated)} expression(s) could not be translated: {untranslated}"))
    print(term.info("Next: edit the REVIEW items (objective, bounds, floors) -- or in the board's "
                    f"New tab -- then\n  bopac-run --config configs/{name}.yaml --eval"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

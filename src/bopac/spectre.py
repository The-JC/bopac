"""Direct Spectre netlist simulation, no live Virtuoso/Maestro session needed.

Renders design-variable overrides into a static netlist's `parameters`
statement and runs it via virtuoso_bridge's standalone Spectre wrapper.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from virtuoso_bridge.models import ExecutionStatus, SimulationResult
from virtuoso_bridge.spectre.parsers import _spectre_psf_scan_root, parse_spectre_psf_ascii
from virtuoso_bridge.spectre.runner import SpectreSimulator, spectre_mode_args

from bopac.scratch import scratch_dir

__all__ = [
    "SimulationResult", "SpectreEnvironmentError", "raise_for_environment_error",
    "render_netlist", "simulate_netlist", "simulate_netlists", "spectre_log",
    "spectre_mode_args",
]


class SpectreEnvironmentError(RuntimeError):
    """Spectre failed for a reason that will recur identically on every run:
    the executable isn't on PATH, the netlist can't be read, an ``include``d
    model/PDK file is missing, or the license check failed.

    This is distinct from a point-specific failure (convergence, timeout, a
    crash at one operating point), which invalidates a single trial but not
    the whole campaign. Callers driving a BO loop should let this propagate
    and abort -- retrying thousands of trials against a broken setup is
    pointless -- while still tolerating point-specific failures per trial.
    """


# Matched (case-insensitively, as substrings) against the short phrases
# virtuoso_bridge's SpectreSimulator already classifies its errors into
# (see spectre/runner.py: _build_simulation_result / _run_local). Anything
# here means "setup is broken", not "this operating point didn't solve".
_ENVIRONMENT_ERROR_MARKERS = (
    "executable not found",  # "Spectre executable not found: spectre"
    "file not found",        # missing include/model file, or missing netlist
    "netlist read error",    # "netlist read error (missing include or syntax)"
    "license error",
)


def raise_for_environment_error(result: SimulationResult, netlist_path: Path) -> None:
    """Raise :class:`SpectreEnvironmentError` if *result* failed for a reason
    that isn't specific to the simulated operating point. No-op otherwise
    (including for point-specific failures like convergence or timeout).
    """
    for err in result.errors:
        if any(marker in err.lower() for marker in _ENVIRONMENT_ERROR_MARKERS):
            raise SpectreEnvironmentError(
                f"Spectre could not run {netlist_path}: {err!r}. This affects "
                f"every trial, not just this operating point -- check that "
                f"`spectre` is on PATH, the PDK is installed, and the include "
                f"paths in the netlist (e.g. $SPECTRE_MODEL_PATH) resolve."
            )


def _parameters_statement_end(text: str) -> int:
    """Char offset just past the netlist's `parameters` statement, following
    backslash-newline continuations. -1 if there is no such statement."""
    match = re.search(r"^[ \t]*parameters\b", text, re.MULTILINE)
    if match is None:
        return -1
    i = text.find("\n", match.start())
    while i != -1 and text[i - 1] == "\\":
        i = text.find("\n", i + 1)
    return len(text) if i == -1 else i + 1


def parameter_names(netlist_text: str) -> set[str]:
    """Names declared in the netlist's `parameters` statement (with or without
    a default value), following backslash-newline continuations."""
    m = re.search(r"^[ \t]*parameters\b", netlist_text, re.MULTILINE)
    if m is None:
        return set()
    end = _parameters_statement_end(netlist_text)
    body = netlist_text[m.end():end].replace("\\\n", " ")
    return set(re.findall(r"([A-Za-z_]\w*)(?==|\s|$)", body))


def has_oppoint(netlist_text: str) -> bool:
    """Does the netlist write operating-point info into the raw (what OCEAN's `OP()` reads)?"""
    return bool(re.search(
        r"\binfo\b[^\n]*\bwhat=oppoint\b|\boppoint\s*=\s*(rawfile|logfile)", netlist_text))


_ANALYSIS_STMT = re.compile(
    r"^[ \t]*\S+[ \t]*(?:\([^)]*\))?[ \t]*"
    r"(?:pss|tran|ac|dc|noise|pnoise|stb|sp|xf|pac|pxf|pz|hb|hbac|hbnoise|envlp|qpss|sens"
    r"|dcmatch|acmatch)\b",
    re.MULTILINE,
)
OPPOINT_STATEMENT = "dcOpInfo info what=oppoint where=rawfile"


def with_oppoint_info(netlist_text: str) -> str:
    """The netlist with an operating-point `info` analysis added (before the first analysis)
    unless it already writes one. Spectre reports the DC operating point whichever analysis
    follows, even a `pss`-only deck -- so `OP()` measurements work on any testbench without
    changing the Maestro setup."""
    if has_oppoint(netlist_text):
        return netlist_text
    m = _ANALYSIS_STMT.search(netlist_text)
    if m is None:
        return netlist_text.rstrip("\n") + "\n" + OPPOINT_STATEMENT + "\n"
    return netlist_text[: m.start()] + OPPOINT_STATEMENT + "\n" + netlist_text[m.start():]


def render_netlist(
    template_path: Path,
    overrides: dict[str, float],
    *,
    env: dict[str, str] | None = None,
) -> str:
    """Return template_path's text with each override applied to the netlist's
    `parameters` statement.

    A parameter declared *with* a default (e.g. `w_dp=1`) is rewritten in
    place (`w_dp=3.2`) -- the `name=value` token is unique, so a direct text
    substitution is enough and the body's symbolic references (`w=w_dp*1e-6`)
    are left alone. A parameter declared *without* a value (e.g. the finger
    counts in `parameters n_dp n_tail n_mirror ...`) gets an appended
    `parameters <name>=<value>` line right after the original statement;
    Spectre uses the last definition.

    ``env`` expands ``$VAR``/``${VAR}`` references in the text (typically
    the PDK path in `include "$SPECTRE_MODEL_PATH/..."`). Doing this here,
    at render time, makes the include path absolute in the netlist itself,
    so it resolves regardless of whether the Spectre launcher (e.g. a SEPP
    wrapper) forwards the environment to the simulator process.

    ``$BOPAC_NETLIST_DIR`` is always available (no caller opt-in needed),
    bound to ``template_path``'s own directory -- lets a netlist
    ``include "$BOPAC_NETLIST_DIR/some_shared_file.scs"`` a sibling file
    (e.g. a subckt shared between a main deck and an aux deck) without
    hardcoding an absolute path. Necessary because `simulate_netlist` writes
    the *rendered text* into a fresh temp work directory -- a plain relative
    `include "some_shared_file.scs"` would resolve against that temp dir,
    not `template_path`'s directory, and silently fail to find the file.
    Such a sibling include is inlined (one level, before the ``$VAR``
    expansion), so the ``$VAR``s of the shared file (the technology
    placeholders of `bopac.tech`) are expanded too; a sibling that does not
    exist is left as an include line for Spectre to report.
    """
    template_path = Path(template_path)
    env = {"BOPAC_NETLIST_DIR": str(template_path.resolve().parent), **(env or {})}
    text = template_path.read_text()
    for name, value in overrides.items():
        # `name=value` already present -> rewrite in place. The token is
        # unique to the `parameters` statement, so this never touches the
        # body's symbolic references (`w=w_dp*1e-6`).
        assigned = re.compile(rf"\b{re.escape(name)}=[^\s\\]+")
        text, count = assigned.subn(f"{name}={value}", text)
        if count:
            continue
        # `name` declared without a value in the `parameters` statement
        # (e.g. `parameters n_dp n_tail n_mirror ...`) -> give it one, in
        # place, staying inside the statement.
        end = _parameters_statement_end(text)
        bare = re.compile(rf"\b{re.escape(name)}\b(?!\s*=)")
        head, count = bare.subn(f"{name}={value}", text[:end], count=1)
        if count:
            text = head + text[end:]
            continue
        raise ValueError(f"parameter {name!r} not found in netlist {template_path}")

    text = _SIBLING_INCLUDE.sub(
        lambda m: _read_sibling(Path(env["BOPAC_NETLIST_DIR"]) / m[1]) or m[0], text,
    )
    for var, val in env.items():
        pattern = rf"\$\{{{re.escape(var)}\}}|\${re.escape(var)}\b"
        text = re.sub(pattern, val.replace("\\", r"\\"), text)
    return text


# `include "$BOPAC_NETLIST_DIR/x.scs"` (or `${BOPAC_NETLIST_DIR}`) on a line of its own
_SIBLING_INCLUDE = re.compile(
    r'^[ \t]*include[ \t]+"\$\{?BOPAC_NETLIST_DIR\}?/([^"/]+)"[ \t]*$', re.MULTILINE,
)


def _read_sibling(path: Path) -> str | None:
    return path.read_text().rstrip("\n") if path.is_file() else None


# Spectre's own log lands here inside the work directory (netlist stem is
# always "point"; see `_NETLIST_STEM`). `+log` writes it; the raw-output
# `logFile` is a fallback if that's somehow absent.
_NETLIST_STEM = "point"


def spectre_log(result: SimulationResult) -> str | None:
    """Return the captured Spectre log text for *result*, if any.

    Populated by :func:`simulate_netlist` (``capture_log=True``, the
    default) into ``result.metadata['spectre_log']`` -- convenient to print
    when a trial fails, since the work directory is otherwise deleted.
    """
    return result.metadata.get("spectre_log")


def _read_spectre_log(work_dir: Path) -> str | None:
    for candidate in (
        work_dir / f"{_NETLIST_STEM}.log",
        work_dir / f"{_NETLIST_STEM}.raw" / "logFile",
    ):
        if candidate.is_file():
            return candidate.read_text(errors="replace")
    return None


def _parse_spectre_psf_fast(
    psf_path: Path, signals: Sequence[str] | None = None
) -> SimulationResult:
    """Rust-backed equivalent of `virtuoso_bridge.spectre.parsers.
    parse_spectre_psf_ascii` that reads *either* PSF format -- ASCII
    (`-format psfascii`) or binary (`-format psfbin`), detected from the
    file's content -- via the `bopac_psf` extension (`rust/bopac_psf/`).
    Same file-existence/empty-content error shapes as the original.

    Exists so a bounded-memory parse is available without touching
    `virtuoso_bridge` itself -- see `SpectreProblem`'s
    `spectre_fast_psf_parser=` / `spectre_psf_format=` kwargs. `bopac_psf`
    errors (a corrupt/truncated binary file, or a -- never expected --
    internal panic, converted at the pyo3 boundary) are caught below and
    turned into the same `ExecutionStatus.ERROR` shape a read failure
    produces, so a single bad PSF file abandons one trial, not the campaign.

    Return shape matches `parse_spectre_psf_ascii` -- a swept signal is a
    plain `list` (of `float` or `complex`), a scalar a plain `float`/`str`
    (or `complex`, binary only), struct fields flattened to `"name:field"`.
    ``signals`` restricts `data` to those names (plus the sweep variable);
    for a binary file the rest are skipped without being decoded.
    """
    if not psf_path.exists():
        return SimulationResult(
            status=ExecutionStatus.ERROR,
            errors=[f"PSF file not found: {psf_path}"],
        )

    try:
        import bopac_psf
    except ImportError as exc:
        return SimulationResult(
            status=ExecutionStatus.ERROR,
            errors=[
                (
                    "spectre_fast_psf_parser=True (or spectre_psf_format=psfbin) but the "
                    f"bopac_psf Rust extension isn't installed ({exc}); see "
                    "rust/bopac_psf/README.md (`uv sync --extra fast-psf`, or "
                    "`maturin develop` in that directory)."
                )
            ],
        )

    if not hasattr(bopac_psf, "parse_psf_file"):
        return SimulationResult(
            status=ExecutionStatus.ERROR,
            errors=[(
                "the installed bopac_psf extension is out of date (built before PSF "
                "binary support); rebuild it: `uv sync --extra fast-psf "
                "--reinstall-package bopac_psf` (or `maturin develop --release` in "
                "rust/bopac_psf)."
            )],
        )

    try:
        data, header, _is_binary = bopac_psf.parse_psf_file(
            psf_path, list(signals) if signals is not None else None
        )
    except OSError as exc:
        return SimulationResult(
            status=ExecutionStatus.ERROR,
            errors=[f"Failed to read PSF file: {exc}"],
        )
    except Exception as exc:  # noqa: BLE001 -- one bad file, not the campaign
        return SimulationResult(
            status=ExecutionStatus.ERROR,
            errors=[f"bopac_psf failed to parse {psf_path}: {exc!r}"],
        )
    if not data and not header and not psf_path.read_bytes().strip():
        return SimulationResult(
            status=ExecutionStatus.ERROR,
            errors=["PSF file is empty"],
        )

    metadata: dict = {}
    if header:
        metadata["psf_header"] = header
    status = ExecutionStatus.SUCCESS if data else ExecutionStatus.FAILURE
    return SimulationResult(status=status, data=data, metadata=metadata)


#: Backwards-compatible name -- it now reads binary PSF too.
_parse_spectre_psf_ascii_fast = _parse_spectre_psf_fast

#: `-format` values `simulate_netlist` accepts. `psfbin` output can only be
#: read by `bopac_psf` (virtuoso_bridge only parses ASCII).
PSF_FORMATS = ("psfascii", "psfbin")


def _record_psf_errors(result: SimulationResult, f: Path, parsed: SimulationResult) -> None:
    """Keep a per-file PSF parse failure visible (`result.warnings`, printed
    by `SpectreProblem` when a point is abandoned) instead of the file just
    silently contributing nothing."""
    for e in parsed.errors:
        result.warnings.append(f"PSF parse of {f.name} failed: {e}")


def _parse_psf_directory_fast(output_dir: Path, errors: list[str] | None = None) -> dict:
    """`virtuoso_bridge.spectre.parsers.parse_psf_ascii_directory`'s merge
    conventions (transient unprefixed, `dc_`/`ac_` prefixes, `<stem>_` for
    `*.info` and non-standard `*.dc`), parsed with `bopac_psf` so it works
    on binary (`psfbin`) output too -- `SpectreSimulator` only runs its own
    directory parse for `psfascii`."""
    merged: dict = {}
    if not output_dir.is_dir():
        return merged
    root = _spectre_psf_scan_root(output_dir)

    def data_of(f: Path) -> dict:
        parsed = _parse_spectre_psf_fast(f)
        if errors is not None:
            errors.extend(f"PSF parse of {f.name} failed: {e}" for e in parsed.errors)
        return parsed.data or {}

    def first(candidates: Sequence[str], pattern: str | None = None) -> Path | None:
        for c in candidates:
            if (root / c).is_file():
                return root / c
        hits = sorted(root.glob(pattern)) if pattern else []
        return hits[0] if hits else None

    if tran := first(("tran.tran.tran", "tran.tran"), "*.tran.tran"):
        merged.update(data_of(tran))

    dc = first(("dc.dc", "dcOp.dc", "spectre.dc"))
    if dc is not None and (d := data_of(dc)):
        merged.update({f"dc_{k}": v for k, v in d.items()})
    else:
        for f in sorted(root.glob("*.dc")):
            if f.name in ("dc.dc", "dcOp.dc") or not (d := data_of(f)):
                continue
            stem = f.stem.replace(".", "_")
            merged.update({f"{stem}_{k}": v for k, v in d.items()})
            break

    if ac := first(("ac.ac", "ac.ac.ac"), "*.ac.ac"):
        merged.update({f"ac_{k}": v for k, v in data_of(ac).items()})

    for f in sorted(root.rglob("*.info")):
        prefix = f.stem.replace(".", "_")
        merged.update({f"{prefix}_{k}": v for k, v in data_of(f).items()})
    return merged


def _merge_extra_psf(
    result: SimulationResult,
    run_dir: Path,
    patterns: Sequence[str],
    *,
    fast_psf_parser: bool = False,
) -> None:
    """Parse PSF files matching `patterns` (globs, searched under the run's raw
    output dir) that `parse_psf_ascii_directory` doesn't pick up on its own --
    `stb.stb` above all -- and merge their traces into `result.data`, prefixed
    by the file stem (`stb.stb` -> `stb_loopGain`, `stb_freq`).

    ``fast_psf_parser`` (opt-in, off by default -- see `SpectreProblem.
    spectre_fast_psf_parser`) switches this call site only to the
    Rust-backed `_parse_spectre_psf_ascii_fast`; `SpectreSimulator.
    run_simulation`'s own internal PSF parsing (third-party code, out of
    scope) is unaffected either way."""
    if not patterns:
        return
    parse = _parse_spectre_psf_fast if fast_psf_parser else parse_spectre_psf_ascii
    roots: list[Path] = []
    reported = (result.metadata or {}).get("output_dir")
    if reported:
        roots.append(Path(reported))
    roots += [run_dir / f"{_NETLIST_STEM}.raw", run_dir / f"{_NETLIST_STEM}.psf", run_dir]
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for pat in patterns:
            for f in sorted(root.rglob(pat)):
                if f in seen or not f.is_file():
                    continue
                seen.add(f)
                parsed = parse(f)
                _record_psf_errors(result, f, parsed)
                if not parsed.data:
                    continue
                stem = f.stem.replace(".", "_")
                for k, v in parsed.data.items():
                    result.data[f"{stem}_{k}"] = v


#: `result.metadata` key holding `simulate_netlist`'s per-stage wall times
#: (seconds): ``render`` (netlist templating), ``spectre`` (the Spectre
#: subprocess itself), ``vb_parse`` (virtuoso_bridge's own pure-Python
#: psfascii directory parse inside `run_simulation` -- still runs even with
#: ``fast_psf_parser``, which only covers ``extra_psf``), ``psf_parse``
#: (bopac's own reads: `bopac_psf` for psfbin / ``extra_psf``, or
#: virtuoso_bridge's parser for ``extra_psf`` without ``fast_psf_parser``).
TIMINGS_KEY = "bopac_timings"


def _run_spectre_timed(
    netlist_path: Path,
    run_dir: Path,
    *,
    psf_format: str,
    timeout: int,
    spectre_args: Sequence[str],
) -> tuple[SimulationResult, dict[str, float]]:
    """`SpectreSimulator.local(...).run_simulation(netlist_path)`, split into
    its two halves so each can be timed: the Spectre subprocess, then
    virtuoso_bridge's own PSF directory parse (pure Python for psfascii --
    worth seeing separately). The stock local simulator's `_run_local` is
    exactly these two private calls plus the `VB_CADENCE_CSHRC` lookup
    below, and records no timings itself. Anything else -- a remote
    simulator, a test double, or a virtuoso_bridge upgrade that renamed
    either private -- goes through the opaque public call, all billed to
    ``spectre``."""
    simulator = SpectreSimulator.local(
        timeout=timeout, output_format=psf_format, work_dir=run_dir,
        spectre_args=list(spectre_args),
    )
    def _opaque() -> tuple[SimulationResult, dict[str, float]]:
        t = time.perf_counter()
        result = simulator.run_simulation(netlist_path)
        return result, {"spectre": time.perf_counter() - t, "vb_parse": 0.0}

    try:
        from virtuoso_bridge.spectre.runner import SpectreSimulator as _StockSimulator
        from virtuoso_bridge.spectre.runner import (
            _build_simulation_result,
            _run_spectre_local,
        )
    except ImportError:
        return _opaque()
    if type(simulator) is not _StockSimulator or getattr(simulator, "_remote_host", None):
        return _opaque()

    t = time.perf_counter()
    run_result = _run_spectre_local(
        netlist=netlist_path.resolve(),
        params={},
        spectre_cmd=simulator._spectre_cmd,
        spectre_args=simulator._spectre_args,
        timeout=timeout,
        work_dir=run_dir,
        output_format=psf_format,
        cadence_cshrc=os.environ.get("VB_CADENCE_CSHRC", "").strip() or None,
    )
    t_spectre = time.perf_counter() - t
    if not run_result.success:
        result = SimulationResult(
            status=ExecutionStatus.ERROR,
            errors=[run_result.error or "Spectre execution failed"],
        )
        return result, {"spectre": t_spectre, "vb_parse": 0.0}
    t = time.perf_counter()
    result = _build_simulation_result(run_result, psf_format)
    return result, {"spectre": t_spectre, "vb_parse": time.perf_counter() - t}


def simulate_netlist(
    template_path: Path,
    overrides: dict[str, float],
    *,
    timeout: int = 300,
    env: dict[str, str] | None = None,
    work_dir: str | Path | None = None,
    capture_log: bool = True,
    extra_psf: Sequence[str] = (),
    spectre_args: Sequence[str] = (),
    fast_psf_parser: bool = False,
    psf_format: str = "psfascii",
    parse_psf: bool = True,
) -> SimulationResult:
    """Render template_path with overrides and run it via Spectre directly.

    By default each call uses a fresh temp work directory that is deleted
    afterwards, so raw Spectre output (which can be sizeable) doesn't
    accumulate across hundreds of BO trials. Pass ``work_dir`` to run in a
    directory that is kept instead -- the rendered netlist, ``point.log``
    and the full ``point.raw/`` are left there for inspection.

    ``capture_log`` (on by default) reads Spectre's log into
    ``result.metadata['spectre_log']`` before any cleanup, so it is
    available even for the temp-directory case; retrieve it with
    :func:`spectre_log`.

    ``env`` resolves ``$VAR`` references in the netlist (e.g.
    ``SPECTRE_MODEL_PATH`` for a PDK-relative model library): each is
    expanded directly into the rendered text *and* exported to the child
    process's environment, so the include resolves no matter how the
    Spectre binary is launched. The exports persist in ``os.environ`` after
    the call -- fine for a single-backend campaign, where every trial needs
    the same PDK.

    ``extra_psf`` names glob patterns for raw PSF files the standard
    directory parser skips (e.g. ``("*.stb",)`` for a stability analysis);
    their traces are merged into ``result.data`` stem-prefixed before any
    temp-dir cleanup.

    ``spectre_args`` are extra Spectre CLI flags, e.g. ``spectre_mode_args
    ("mx")`` (``from virtuoso_bridge.spectre.runner import
    spectre_mode_args``) for the Spectre X ``+preset=mx +mt`` engine instead
    of classic -- see ``SpectreProblem``'s ``spectre_mode=`` kwarg, which is
    the usual way to reach this.

    ``fast_psf_parser`` (opt-in, off by default) switches ``extra_psf``'s
    parsing to the Rust-backed `bopac_psf` extension instead of
    `virtuoso_bridge`'s pure-Python parser -- see `_merge_extra_psf` and
    `SpectreProblem.spectre_fast_psf_parser`, the usual way to reach this.
    The "standard" (non-``extra_psf``) PSF parsing inside
    `SpectreSimulator.run_simulation` is unaffected either way.

    ``psf_format`` is Spectre's ``-format``: ``"psfascii"`` (default) or
    ``"psfbin"`` -- binary PSF is several times smaller and faster to write
    and parse, but only `bopac_psf` can read it, so ``"psfbin"`` implies
    ``fast_psf_parser`` and replaces virtuoso_bridge's directory parse with
    `_parse_psf_directory_fast` (same merged key names).

    ``parse_psf=False`` skips every bopac-side PSF read (the ``psfbin``
    directory parse and ``extra_psf``): the caller reads the raw directory
    itself -- `result.metadata["output_dir"]` -- e.g. OCEAN
    (`bopac.ocean`), so it needs ``work_dir`` to keep the raw around.
    """
    if psf_format not in PSF_FORMATS:
        raise ValueError(f"psf_format must be one of {PSF_FORMATS}, got {psf_format!r}")
    binary = psf_format == "psfbin"
    if env:
        os.environ.update(env)
    t0 = time.perf_counter()
    rendered = render_netlist(Path(template_path), overrides, env=env)
    t_render = time.perf_counter() - t0

    def _run(run_dir: Path) -> SimulationResult:
        netlist_path = run_dir / f"{_NETLIST_STEM}.scs"
        netlist_path.write_text(rendered)
        result, timings = _run_spectre_timed(
            netlist_path, run_dir, psf_format=psf_format, timeout=timeout,
            spectre_args=spectre_args,
        )
        t = time.perf_counter()
        if parse_psf:
            if binary:
                reported = (result.metadata or {}).get("output_dir")
                raw = Path(reported) if reported else run_dir / f"{_NETLIST_STEM}.raw"
                result.data.update(_parse_psf_directory_fast(raw, result.warnings))
            _merge_extra_psf(
                result, run_dir, extra_psf, fast_psf_parser=fast_psf_parser or binary
            )
        timings["psf_parse"] = time.perf_counter() - t
        if capture_log:
            log = _read_spectre_log(run_dir)
            if log is not None:
                result.metadata["spectre_log"] = log
        timings["render"] = t_render
        result.metadata[TIMINGS_KEY] = timings
        return result

    if work_dir is not None:
        run_dir = Path(work_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        return _run(run_dir)
    with scratch_dir("bopac_spectre_") as tmp_dir:
        return _run(Path(tmp_dir))


def simulate_netlists(
    template_path: Path,
    overrides_list: list[dict[str, float]],
    *,
    timeout: int = 300,
    env: dict[str, str] | None = None,
    max_workers: int = 4,
    work_dir: str | Path | None = None,
    capture_log: bool = True,
    extra_psf: Sequence[str] = (),
    spectre_args: Sequence[str] = (),
    fast_psf_parser: bool = False,
    psf_format: str = "psfascii",
    parse_psf: bool = True,
) -> list[SimulationResult]:
    """Render and run several parameter points concurrently.

    Each point goes through :func:`simulate_netlist` on its own thread;
    Spectre runs as a subprocess so ``max_workers`` of them execute in
    genuine parallel. Results come back in the same order as
    ``overrides_list``. With ``work_dir`` set, each point is kept in its own
    ``<work_dir>/point_NNNN/`` subdirectory; otherwise each uses a private
    temp dir that is deleted afterwards (the Spectre log is still captured
    into ``result.metadata`` first -- see :func:`spectre_log`).
    """
    if not overrides_list:
        return []
    if env:
        os.environ.update(env)
    base = Path(work_dir) if work_dir is not None else None
    results: list[SimulationResult | None] = [None] * len(overrides_list)

    def _one(i: int) -> None:
        point_dir = base / f"point_{i:04d}" if base is not None else None
        results[i] = simulate_netlist(
            template_path,
            overrides_list[i],
            timeout=timeout,
            env=env,
            work_dir=point_dir,
            capture_log=capture_log,
            extra_psf=extra_psf,
            spectre_args=spectre_args,
            fast_psf_parser=fast_psf_parser,
            psf_format=psf_format,
            parse_psf=parse_psf,
        )

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        list(pool.map(_one, range(len(overrides_list))))
    return results  # type: ignore[return-value]

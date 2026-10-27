"""Pre-build BoTorch's fused qLogEHVI C++ kernel so multi-objective (`ehvi` /
`nehvi`) runs get the ~3x acquisition speedup.

BoTorch JIT-compiles that kernel on first use, but on a box whose default
``c++`` predates C++20 (e.g. GCC 8.5) or whose base Python has no dev
headers, the build fails every run and it silently falls back to pure
Python. `ensure_fused_kernel()` finds a working toolchain, builds the
``.so`` once, and drops it in ``site-packages`` so ``import
logei_fused_ext`` wins from then on -- no compiler, no per-run cost.

`run_campaign` calls it best-effort for a MOO run; `bopac-build-ext` runs it
explicitly. Set ``BOPAC_NO_CPPEXT=1`` to skip. All best-effort: any failure
just leaves BoTorch on its (correct, slower) Python path.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sysconfig
from pathlib import Path

# newer g++ that the IIS boxes ship outside the default PATH, best first
_CXX_CANDIDATES = (
    "/opt/rh/gcc-toolset-13/root/usr/bin/g++",
    "/opt/rh/gcc-toolset-12/root/usr/bin/g++",
    "/usr/sepp/bin/g++-14.2.0",
    "/usr/sepp/bin/g++-13.2.0",
)


def _compiles_cxx20(cxx: str) -> bool:
    """Whether `cxx` accepts `-std=c++20` on a throwaway `int main(){}` --
    `-fsyntax-only` so this is a fast compiler-capability probe, not an
    actual build. False on any error (missing binary, timeout, ...)."""
    try:
        r = subprocess.run(
            [cxx, "-std=c++20", "-x", "c++", "-fsyntax-only", "-"],
            input="int main(){}", text=True, capture_output=True, timeout=20, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def _find_cxx() -> str | None:
    """A C++20-capable compiler: the default `c++` on PATH if it qualifies,
    else the first of `_CXX_CANDIDATES` (newer toolchains some IIS boxes
    ship outside the default PATH) that exists and passes the same check."""
    default = shutil.which("c++")
    if default and _compiles_cxx20(default):
        return default
    return next((c for c in _CXX_CANDIDATES if Path(c).exists() and _compiles_cxx20(c)), None)


def _find_python_headers() -> str | None:
    """A dir containing ``Python.h``: the venv's own include if it has one,
    else a uv-managed standalone CPython of the same minor version."""
    inc = sysconfig.get_path("include")
    if inc and (Path(inc) / "Python.h").is_file():
        return inc
    minor = f"{sysconfig.get_python_version()}"  # e.g. "3.12"
    roots = [Path.home() / ".local/share/uv/python", Path.home() / ".pyenv/versions"]
    for root in roots:
        cands = sorted(root.glob(f"*{minor}*/include/python{minor}*"), reverse=True)
        for p in cands:
            if (p / "Python.h").is_file():
                return str(p)
    return None


def _site_packages() -> Path:
    import site

    return Path(site.getsitepackages()[0])


def ensure_fused_kernel(*, verbose: bool = False) -> str:
    """Return 'present' | 'built' | 'skipped:<reason>'. Never raises."""
    if os.environ.get("BOPAC_NO_CPPEXT"):
        return "skipped:BOPAC_NO_CPPEXT"
    try:
        import logei_fused_ext  # noqa: F401  # pyright: ignore[reportMissingImports]

        return "present"
    except ImportError:
        pass

    try:
        from botorch.acquisition.multi_objective import logei as _mo_logei
    except Exception:  # noqa: BLE001
        return "skipped:no-botorch"
    src = Path(_mo_logei.__file__).parents[2] / "csrc" / "logei_fused.cpp"
    if not src.is_file():
        return "skipped:no-source"

    cxx = _find_cxx()
    headers = _find_python_headers()
    if cxx is None and headers == sysconfig.get_path("include"):
        return "skipped:no-cxx20-compiler"
    if headers is None:
        return "skipped:no-python-headers"

    env = dict(os.environ)
    if cxx:
        env["CXX"] = cxx
        cc = cxx.rsplit("g++", 1)[0] + "gcc"
        if Path(cc).exists():
            env["CC"] = cc
        env["PATH"] = str(Path(cxx).parent) + os.pathsep + env.get("PATH", "")
    os.environ.update({k: env[k] for k in ("CXX", "CC", "PATH") if k in env})

    try:
        from torch.utils.cpp_extension import load as _load_ext

        mod = _load_ext(
            name="logei_fused_ext",
            sources=[str(src)],
            extra_cflags=["-O3", "-march=native"],
            extra_include_paths=[headers] if headers != sysconfig.get_path("include") else None,
            verbose=verbose,
        )
    except Exception as exc:  # noqa: BLE001
        return f"skipped:build-failed ({str(exc).splitlines()[0][:120]})"

    built_path = getattr(mod, "__file__", None)
    if not built_path:
        return "built:cache-only (no module path)"
    built = Path(built_path)
    dest = _site_packages() / built.name
    try:
        shutil.copy2(built, dest)
    except OSError as exc:
        return f"built:cache-only ({exc})"
    return "built"


def main() -> int:
    """`bopac-build-ext` -- build the kernel and report."""
    print(f"fused qLogEHVI kernel: {ensure_fused_kernel(verbose=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

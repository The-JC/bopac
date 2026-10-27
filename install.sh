#!/usr/bin/env bash
# One-shot setup for a fresh bopac checkout. Safe to re-run any time (e.g.
# after `git pull` adds a new optional dependency) -- everything here is
# idempotent.
#
# Usage:
#   ./install.sh            # base install + saas + fast-psf (if a Rust
#                            # toolchain is on PATH)
#   ./install.sh --dev       # also pytest/ruff/pyright/jupyter/marimo/maturin
#   ./install.sh --minimal   # base install only, skip saas and fast-psf
#   ./install.sh --no-scratch  # keep the venv inside the checkout (see below)
#
# Where the venv goes: with torch it is several GB (a CUDA wheel set alone more), so
# when a local /scratch/$USER exists the venv is created at
# /scratch/$USER/venvs/<checkout name> and ./.venv becomes a symlink to it, keeping
# the home quota free; uv's download cache goes to /scratch/$USER/uv_cache for the
# same reason. $BOPAC_VENV_DIR picks another location, --no-scratch (or no
# /scratch/$USER) keeps a plain in-checkout .venv. /scratch is host-local while the
# checkout may sit on a shared home: run this script once on every host that runs
# campaigns -- there the symlink already exists and only the target is created.
#
# What this replaces: `uv sync --extra <a> --extra <b> ...` run by hand --
# easy to get wrong, since `uv sync` *reconciles* the venv to exactly the
# extras passed in a single invocation (running it twice with different
# single extras silently uninstalls whatever the first call added and the
# second didn't repeat) -- this script always issues one combined `uv sync`
# call with every extra it decided to include.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

dev=false
minimal=false
no_scratch=false
for arg in "$@"; do
    case "$arg" in
        --dev) dev=true ;;
        --minimal) minimal=true ;;
        --no-scratch) no_scratch=true ;;
        *) echo "unknown flag: $arg (expected --dev, --minimal and/or --no-scratch)" >&2; exit 1 ;;
    esac
done

if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv not found on PATH." >&2
    echo "Install it first: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

# --- venv and uv cache on local scratch ---------------------------------------------
scratch_base=/scratch/${USER:-$(id -un)}
venv_target=""
if ! $no_scratch; then
    if [[ -n "${BOPAC_VENV_DIR:-}" ]]; then
        venv_target=$BOPAC_VENV_DIR
    elif [[ -d $scratch_base && -w $scratch_base ]]; then
        venv_target=$scratch_base/venvs/$(basename "$PWD")
    fi
    if [[ -d $scratch_base && -w $scratch_base && -z "${UV_CACHE_DIR:-}" ]]; then
        export UV_CACHE_DIR=$scratch_base/uv_cache
    fi
fi

if [[ -n $venv_target ]]; then
    if [[ -L .venv ]]; then
        # Already linked (maybe by another host's run): keep its target, and recreate
        # the directory when this host's scratch lacks it.
        venv_target=$(readlink .venv)
    elif [[ -e .venv ]]; then
        # A real in-checkout venv has absolute paths baked in and cannot be moved;
        # set it aside rather than delete it, it may still serve running jobs.
        if [[ -e .venv.old ]]; then
            echo "ERROR: .venv is a real directory and .venv.old already exists." >&2
            echo "Remove .venv.old (or .venv) once nothing uses it, then re-run." >&2
            exit 1
        fi
        mv .venv .venv.old
        echo "Moved the existing .venv to .venv.old -- delete it once no job uses it."
    fi
    mkdir -p "$venv_target"
    [[ -L .venv ]] || ln -s "$venv_target" .venv
    echo "venv: .venv -> $venv_target"
else
    echo "venv: .venv inside the checkout"
fi
[[ -n "${UV_CACHE_DIR:-}" ]] && echo "uv cache: $UV_CACHE_DIR"

extras=()
reinstall=()

if $minimal; then
    echo "--minimal: base install only (no saas, no fast-psf)."
else
    # saas: bo: {model: saas} (fully-Bayesian NUTS via Ax's SAASBO) -- pure
    # Python (jax/numpyro), no special host prerequisite, cheap to include
    # by default.
    extras+=(--extra saas)

    # fast-psf: rust/bopac_psf, the Rust-backed PSF ASCII parser, opt-in via
    # SpectreProblem(spectre_fast_psf_parser=True). Needs a Rust toolchain
    # (cargo/rustc) *and* maturin on the syncing host to build from source
    # (see rust/bopac_psf/README.md) -- skip cleanly, not a hard failure,
    # if neither is available; the rest of bopac works fine without it.
    if command -v cargo >/dev/null 2>&1 && command -v rustc >/dev/null 2>&1; then
        echo "Rust toolchain found -- will build the fast PSF parser (rust/bopac_psf)."
        # `uv tool install` is idempotent (no-ops if already installed at a
        # compatible version); needed on PATH for uv's maturin build backend
        # to find when it builds bopac_psf from the local path source below.
        uv tool install maturin --quiet >/dev/null 2>&1 \
            || uv tool upgrade maturin --quiet >/dev/null 2>&1 \
            || true
        extras+=(--extra fast-psf)
        # uv doesn't notice Rust source changes in the editable path dep
        # (same version number), so a `git pull` would keep a stale build --
        # always rebuild it.
        reinstall=(--reinstall-package bopac_psf)
    else
        echo "No Rust toolchain (cargo/rustc) found on PATH -- skipping the fast PSF parser."
        echo "  Install Rust (https://rustup.rs) and re-run this script to enable it later,"
        echo "  or build+install a prebuilt wheel per rust/bopac_psf/README.md on a host"
        echo "  that has cargo/rustc, then just 'pip install' the wheel elsewhere."
    fi
fi

if $dev; then
    extras+=(--extra dev)
fi

echo "uv sync ${extras[*]:-} ${reinstall[*]:-}"
uv sync "${extras[@]}" "${reinstall[@]}"

echo
echo "Verifying the install..."
uv run python -c "import bopac; print('  bopac: OK')"
if [[ " ${extras[*]:-} " == *" --extra fast-psf "* ]]; then
    uv run python -c "
import bopac_psf
r = bopac_psf.parse_psf_ascii_content('VALUE\n\"x\" 1.0\nEND\n')
assert r == {'x': 1.0}, r
assert hasattr(bopac_psf, 'parse_psf_file'), 'stale bopac_psf build (no PSF binary support)'
print('  bopac_psf (fast PSF parser, ASCII + binary): OK')
"
fi
if [[ " ${extras[*]:-} " == *" --extra saas "* ]]; then
    uv run python -c "import numpyro, jax; print('  saas (jax/numpyro): OK')"
fi

echo
echo "Done. Try:"
echo "  uv run bopac-run --config configs/booth.yaml"
echo "  uv run bopac-board"
if [[ -n $venv_target ]]; then
    echo
    echo "To keep later uv calls off the home quota and from re-resolving this venv, put"
    echo "in your shell rc (tcsh: setenv):"
    echo "  export UV_CACHE_DIR=${UV_CACHE_DIR:-<a local-disk directory>}"
    echo "  export UV_NO_SYNC=1"
fi

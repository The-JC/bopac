# bopac_psf

Rust port of `virtuoso_bridge.spectre.parsers`' Spectre PSF ASCII parsing
internals (`_parse_psf_ascii_header`, `_parse_psf_ascii_content`,
`_parse_psf_swept_data`, `_parse_psf_non_swept_data`,
`_parse_psf_struct_types`, `_parse_psf_scalar`), built with
[`pyo3`](https://pyo3.rs)/[`maturin`](https://www.maturin.rs) into a normal
importable Python extension module (`import bopac_psf`).

## Why this exists

The third-party pure-Python parser has no size guard and builds Python
lists/dicts line-by-line with regex matching. On 2026-09-22 a real bopac
campaign hit a PSF file that grew to ~9.5GB (a pathological pss/pnoise
point); parsing it drove the process to 119GB RSS and it never finished.
Every Python `float`/`complex`/list/dict entry the old parser builds carries
CPython's per-object heap overhead (tens of bytes per value, GC bookkeeping,
hash-table slots for dict entries); a huge delta-compressed sweep file turns
into a correspondingly huge graph of small Python objects. This crate parses
the exact same file shape into plain, fixed-size Rust enums held in flat
`Vec`/`IndexMap`s -- memory scales with the data itself, not with Python's
per-object overhead multiplied across it -- and is only converted to Python
objects once, for the final result dict.

This is a **bug-compatible port**, not a rewrite: every regex, every
break-vs-continue distinction, every "looks like a bug but isn't" quirk in
the original (documented inline in `src/*.rs`) is reproduced deliberately.
See `src/swept.rs` and `src/non_swept.rs` for the specifics.

## Scope

- **PSF ASCII** (`-format psfascii`): `parse_psf_ascii_content` /
  `parse_psf_ascii_header` -- the bug-compatible port described above.
- **PSF binary** (`-format psfbin`): `parse_psf_binary(bytes, signals=None)`
  -> `(data, header)`, in `src/binary.rs`, a port of the reader in
  [libpsf](https://github.com/henjo/libpsf). Same `data` shapes as the ASCII
  parser (a list per swept trace, scalars otherwise, struct fields flattened
  to `"name:field"`); `header` keeps native `int`/`float`/`str` values.
  `signals=` restricts the output to those traces (plus the sweep
  variable) and skips decoding the rest -- the binary layout has fixed
  per-trace offsets, so unwanted traces cost nothing.
- `parse_psf_file(path, signals=None)` -> `(data, header, is_binary)` reads
  either format from disk (detected by the binary `Clarissa` trailer) with
  the GIL released.

Not supported: psfxl, PSF binary array-typed values, multi-dimensional
(nested) sweeps. Directory-scanning/file-discovery stays in Python
(`bopac.spectre._parse_psf_directory_fast`).

Measured on libpsf's `timeSweep` (145 signals x 323 points, the same data
written both ways): binary 606 kB vs. ASCII 2.1 MB; parse 2.5 ms (binary)
vs. 64 ms (this crate's ASCII parser) vs. 161 ms (virtuoso_bridge's Python
parser); 0.1 ms for one signal via `signals=`.

## Real-file benchmarks

Two real Spectre PSF ASCII files from an actual oscillator campaign,
parsed end-to-end by each stack:

| File size | `virtuoso_bridge` (Python) | `bopac_psf` (Rust) | Memory reduction |
|---|---|---|---|
| 166.5 MB | 1203.8 MB peak, 9.85 s | 635.1 MB peak, ~5.3 s | 1.90x |
| 246.1 MB | 1761.4 MB peak, 13.9 s | 923.1 MB peak, ~7.6 s | 1.91x |

And PSF ASCII vs. PSF binary on the *same* simulation (one real
oscillator trial's `pss.tran.pss`, run once with `spectre_psf_format:
psfascii` and once with `psfbin` -- confirmed to parse to identical data,
down to ASCII's own text-truncated precision, 121/121 traces matching):

| Parser | Format | File size | Time | Peak RSS |
|---|---|---|---|---|
| `virtuoso_bridge` (Python) | ASCII | 224.1 MB | ~20.0 s | ~1.6 GB |
| `bopac_psf` (Rust) | ASCII | 224.1 MB | ~9.2 s | ~847 MB |
| `bopac_psf` (Rust) | binary | 40.7 MB | ~0.43 s | ~333 MB |

Binary is ~5.5x smaller on disk (Spectre's own encoding choice, not this
crate) and ~21x faster to parse than this crate's own ASCII parser on the
identical underlying data -- no text tokenising/float-parsing, fixed-width
fields the reader can seek straight to. `virtuoso_bridge` can't read
`psfbin` at all, so there's no Python row for it. Set `spectre_psf_format:
psfbin` on a `SpectreProblem` to use it (implies `spectre_fast_psf_parser:
true`, since this crate is the only parser that reads binary).

## Licensing

`src/binary.rs` is derived from libpsf and is therefore licensed
**LGPL-3.0-or-later** (`LICENSES/LGPL-3.0.txt`); everything else in this
crate is MIT. The built extension is a combined work under both, which is
why `Cargo.toml` says `MIT AND LGPL-3.0-or-later`. The binary test fixtures
in the repository's `tests/data/psfbin/` are libpsf's own example files
(see the README there).

## Building

### For local development (editing the crate, running its own tests)

```bash
cargo test --no-default-features   # pure-Rust unit tests, no Python/libpython needed
```

`--no-default-features` (equivalently, no `--features python`) is required
for `cargo test` to work at all: the `python` feature turns on pyo3's
`extension-module` feature, which deliberately doesn't link libpython --
fine for a `.so` Python `dlopen`s, fatal for a standalone `cargo test`
binary. See the `[features]` comment in `Cargo.toml`.

### Building the actual Python extension

```bash
# one-time: a Rust toolchain (cargo/rustc) and maturin
uv tool install maturin   # or: pip install maturin

cd rust/bopac_psf
maturin develop --release          # builds + installs into the current venv
python -c "import bopac_psf; print(bopac_psf.parse_psf_ascii_content('VALUE\n\"x\" 1.0\nEND\n'))"
```

### From bopac's own `pyproject.toml` (the intended day-to-day path)

This crate is wired in as a **local path dependency** of bopac itself (see
the root `pyproject.toml`'s `[project.optional-dependencies]` /
`[tool.uv.sources]`), not a separate PyPI/git package:

```bash
uv sync --extra fast-psf
```

`uv` builds this crate from source via its `maturin` PEP 517 backend, which
means the host running `uv sync --extra fast-psf` needs a Rust toolchain
(`cargo`/`rustc`) and `maturin` available -- fine for a dev/campaign host,
not necessarily fine for a deployment host that should only ever need
`pip install` a prebuilt wheel.

### Producing a prebuilt wheel (no Rust toolchain needed to install it)

```bash
cd rust/bopac_psf
maturin build --release            # writes target/wheels/bopac_psf-*.whl
pip install target/wheels/bopac_psf-*.whl   # on any host, no cargo/rustc needed
```

Ship that wheel (e.g. via an internal package index, or just the file
itself) to hosts that must not need a Rust toolchain; `bopac`'s own install
never requires it unless `spectre_fast_psf_parser=True` is actually used,
since the wrapper (`bopac.spectre._parse_spectre_psf_ascii_fast`) imports
`bopac_psf` lazily and raises a clear, catchable error if it isn't
installed.

## Testing

- `cargo test --no-default-features` -- the parsing core's own unit tests
  (edge cases: NaN-fill for a signal missing from an early step, GROUP
  indirection, complex traces, STRUCT-typed data, blank-line/malformed
  truncation, ...).
- `tests/test_bopac_psf_fast_parser.py` (repo root `tests/`) --
  differential tests against the existing `virtuoso_bridge` Python parser,
  including on real Spectre-generated PSF files.

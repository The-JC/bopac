//! `bopac_psf` -- Rust port of `virtuoso_bridge.spectre.parsers`' PSF ASCII
//! parsing internals (`_parse_psf_ascii_header`, `_parse_psf_ascii_content`,
//! `_parse_psf_swept_data`, `_parse_psf_non_swept_data`,
//! `_parse_psf_struct_types`, `_parse_psf_scalar`).
//!
//! Built (see `Cargo.toml`) so the pure-parsing core here has *no* pyo3
//! dependency -- `cargo test` runs the full unit-test suite below as a
//! plain Rust library, no Python/libpython involved. The `python` Cargo
//! feature (on only for maturin builds, see `pyproject.toml`) adds
//! `pymod.rs`, the actual `#[pymodule]` that bopac's Python wrapper
//! (`bopac.spectre._parse_spectre_psf_ascii_fast`) imports.
//!
//! `binary` reads Spectre's PSF *binary* format (`-format psfbin`). It is a
//! port of libpsf and therefore LGPL-3.0-or-later; the rest of the crate is
//! MIT. See `LICENSES/`.

pub mod binary;
pub mod header;
pub mod model;
pub mod non_swept;
pub mod sections;
pub mod swept;

#[cfg(feature = "python")]
mod pymod;

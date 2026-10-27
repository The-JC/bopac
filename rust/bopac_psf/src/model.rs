//! Value types returned by the parser -- deliberately plain, fixed-size Rust
//! enums (no pyo3 dependency here), mirroring the *shapes* Python's
//! `_parse_psf_ascii_content` returns: a `float`, a `complex`, a `str`, or a
//! `list` of `float | complex` for a swept trace.
//!
//! Why this matters for the original incident: a Python `float` object is a
//! ~24-byte heap allocation, a `complex` ~32+ bytes, and every `list`/`dict`
//! entry carries its own pointer + refcount + (for dicts) hash-table
//! overhead on top. A 9.5GB PSF ASCII file turning into tens/hundreds of
//! millions of such objects is exactly what drove the parser to 119GB RSS.
//! `PsfScalar`/`PsfValue` below are plain enums stored inline in
//! `Vec`/`IndexMap` -- no per-value heap allocation, no GC, no interpreter
//! object headers -- so total memory scales with the data itself, not with
//! Python's per-object overhead multiplied across it.

use indexmap::IndexMap;

/// One value inside a swept trace's series, or one STRUCT field value.
#[derive(Clone, Debug, PartialEq)]
pub enum PsfScalar {
    Float(f64),
    Complex(f64, f64),
}

/// One top-level value in the parsed PSF dict.
#[derive(Clone, Debug, PartialEq)]
pub enum PsfValue {
    Float(f64),
    /// A complex scalar -- only produced by the binary reader (a non-swept
    /// complex value; the ASCII parser has no such shape).
    Complex(f64, f64),
    Str(String),
    /// A swept trace's per-step series (including the sweep variable's own
    /// time/frequency vector). Elements can be a mix of `Float` (missing
    /// values before a signal's first appearance, always filled with a
    /// *float* NaN -- see `swept::parse_swept_data`) and `Complex` (once the
    /// signal has appeared as a complex-valued entry).
    List(Vec<PsfScalar>),
}

/// The parsed PSF dict: signal/parameter name -> value. `IndexMap` (not
/// `HashMap`) so insertion order is preserved, matching Python `dict`'s
/// order-preserving semantics closely enough for byte-for-byte parity in
/// diagnostics/serialization, even though callers index by key.
pub type PsfDict = IndexMap<String, PsfValue>;

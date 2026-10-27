//! pyo3 bindings. Kept separate from the pure-Rust parsing core (see
//! `lib.rs`) and gated behind the `python` Cargo feature so `cargo test`
//! never needs libpython.
//!
//! Panic safety: every entry point wraps the actual parse in
//! `std::panic::catch_unwind` and converts a caught panic into a plain
//! `PyRuntimeError` -- a normal `Exception` subclass on the Python side.
//! This matters because pyo3's own default panic->exception conversion
//! produces a `PanicException`; catching it here ourselves guarantees the
//! Python wrapper's `except Exception` (see `bopac.spectre
//! ._parse_spectre_psf_ascii_fast`) actually catches it, rather than a
//! malformed/truncated PSF file taking down the whole Spectre campaign.

// pyo3 0.22's `#[pyfunction]` expansion trips this on `PyResult` returns
// (a macro false positive, fixed upstream in later pyo3 releases).
#![allow(clippy::useless_conversion)]

use crate::binary::{self, PropValue, Properties};
use crate::model::{PsfScalar, PsfValue};
use crate::{header, sections};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyList};
use std::panic::{self, AssertUnwindSafe};
use std::sync::Once;

static INSTALL_QUIET_PANIC_HOOK: Once = Once::new();

/// Suppress the default "thread panicked at ..." stderr dump -- every panic
/// is converted into a normal `PyErr` below, so a caller printing the
/// resulting exception doesn't also get raw Rust panic spam on stderr.
fn install_quiet_panic_hook() {
    INSTALL_QUIET_PANIC_HOOK.call_once(|| {
        panic::set_hook(Box::new(|_| {}));
    });
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic in bopac_psf".to_string()
    }
}

/// A numpy-array representation for swept (list-valued) signals was tried
/// and measured (see git history / the session report around this commit)
/// -- on the two real production-shaped files it was a small, reproducible
/// *regression* against this plain-list version (transient cost of an
/// extra flat-`Vec` copy out of the parsed `Vec<PsfScalar>` before handing
/// off to numpy), and it only clearly won on an adversarial synthetic
/// shape (few signals, tens of millions of steps) that isn't what real
/// Spectre output looks like. Reverted back to plain Python objects per
/// values-cross-the-boundary-as scalars; a from-scratch flat-typed-storage
/// version (skip `PsfScalar`'s tagged union entirely for swept data) is a
/// legitimate, deliberately-deferred follow-up, not this.
fn scalar_to_py(py: Python<'_>, v: PsfScalar) -> PyResult<PyObject> {
    Ok(match v {
        PsfScalar::Float(f) => f.into_py(py),
        PsfScalar::Complex(re, im) => PyComplex::from_doubles_bound(py, re, im).into_py(py),
    })
}

/// Consumes `v` (rather than borrowing it) so a `List`'s backing `Vec` is
/// converted element-by-element and dropped here, instead of staying alive
/// (fully duplicated in Python-object form) until the whole result dict has
/// been converted. See `dict_to_py` for why this matters.
fn value_to_py(py: Python<'_>, v: PsfValue) -> PyResult<PyObject> {
    Ok(match v {
        PsfValue::Float(f) => f.into_py(py),
        PsfValue::Complex(re, im) => PyComplex::from_doubles_bound(py, re, im).into_py(py),
        PsfValue::Str(s) => s.into_py(py),
        PsfValue::List(items) => {
            let list = PyList::empty_bound(py);
            for it in items {
                list.append(scalar_to_py(py, it)?)?;
            }
            list.into_py(py)
        }
    })
}

/// Consumes `d` (rather than borrowing it): each `(key, value)` pair is
/// converted and its Rust-side memory freed *before* the next one is
/// built, rather than the whole native `PsfDict` staying resident
/// alongside the Python dict being built from it. For a file whose parsed
/// result is itself huge (many signals x many steps -- the same shape that
/// caused the original incident), holding both full representations at
/// once would otherwise make peak memory roughly *native cost + Python
/// cost* instead of whichever is larger; this keeps it bounded by the
/// larger of "native `PsfDict`" and "largest single converted value",
/// which is what actually matters for a 9.5GB-class file with millions of
/// values under one or a few keys.
fn dict_to_py(py: Python<'_>, d: crate::model::PsfDict) -> PyResult<PyObject> {
    let out = PyDict::new_bound(py);
    for (k, v) in d {
        out.set_item(k, value_to_py(py, v)?)?;
    }
    Ok(out.into_py(py))
}

fn header_to_py(
    py: Python<'_>,
    h: &std::collections::HashMap<String, String>,
) -> PyResult<PyObject> {
    let out = PyDict::new_bound(py);
    for (k, v) in h {
        out.set_item(k, v)?;
    }
    Ok(out.into_py(py))
}

/// Equivalent to `virtuoso_bridge.spectre.parsers._parse_psf_ascii_content`:
/// dispatches to the swept or non-swept parser based on which
/// HEADER/TYPE/SWEEP/TRACE/VALUE/END section markers are present, and
/// returns the same shape -- `dict[str, float | complex | str | list]`.
#[pyfunction]
fn parse_psf_ascii_content(py: Python<'_>, content: &str) -> PyResult<PyObject> {
    install_quiet_panic_hook();
    match panic::catch_unwind(AssertUnwindSafe(|| sections::parse_content(content))) {
        Ok(data) => dict_to_py(py, data),
        Err(payload) => Err(PyRuntimeError::new_err(format!(
            "bopac_psf: internal parser panic on malformed/unexpected PSF ASCII input \
             (this should never happen -- please report it as a bopac_psf bug): {}",
            panic_message(payload)
        ))),
    }
}

/// Equivalent to `virtuoso_bridge.spectre.parsers._parse_psf_ascii_header`.
#[pyfunction]
fn parse_psf_ascii_header(py: Python<'_>, content: &str) -> PyResult<PyObject> {
    install_quiet_panic_hook();
    match panic::catch_unwind(AssertUnwindSafe(|| header::parse_header(content))) {
        Ok(h) => header_to_py(py, &h),
        Err(payload) => Err(PyRuntimeError::new_err(format!(
            "bopac_psf: internal header-parser panic (this should never happen -- \
             please report it as a bopac_psf bug): {}",
            panic_message(payload)
        ))),
    }
}

fn props_to_py(py: Python<'_>, props: Properties) -> PyResult<PyObject> {
    let out = PyDict::new_bound(py);
    for (k, v) in props {
        match v {
            PropValue::Str(s) => out.set_item(k, s)?,
            PropValue::Int(i) => out.set_item(k, i)?,
            PropValue::Double(d) => out.set_item(k, d)?,
        }
    }
    Ok(out.into_py(py))
}

/// Run `f` with panics converted to `PyRuntimeError` and parse errors to
/// `PyValueError` (a corrupt/truncated binary file is an ordinary error).
fn guarded<T>(what: &str, f: impl FnOnce() -> Result<T, binary::PsfError>) -> PyResult<T> {
    install_quiet_panic_hook();
    match panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(PyValueError::new_err(format!("bopac_psf: {what}: {e}"))),
        Err(payload) => Err(PyRuntimeError::new_err(format!(
            "bopac_psf: internal panic in {what} (please report it as a bopac_psf bug): {}",
            panic_message(payload)
        ))),
    }
}

/// Parse a Spectre PSF *binary* (`psfbin`) file's bytes. Returns
/// `(data, header)` -- `data` has the same shape as
/// `parse_psf_ascii_content`'s (a list per swept trace, scalars otherwise,
/// struct fields flattened to `"name:field"`); `header` keeps native
/// `int`/`float`/`str` property values. `signals`, if given, restricts
/// `data` to those names (plus the sweep variable) and skips decoding the
/// rest entirely.
#[pyfunction]
#[pyo3(signature = (content, signals=None))]
fn parse_psf_binary(
    py: Python<'_>,
    content: &[u8],
    signals: Option<Vec<String>>,
) -> PyResult<(PyObject, PyObject)> {
    let parsed = guarded("PSF binary parse", || {
        binary::parse(content, signals.as_deref())
    })?;
    Ok((
        dict_to_py(py, parsed.data)?,
        props_to_py(py, parsed.header)?,
    ))
}

/// Parse a PSF file from disk in either format, detected from its content
/// (a binary file ends with the `Clarissa` trailer). Returns
/// `(data, header, is_binary)`. The GIL is released while reading and
/// parsing, so several files can be parsed from Python threads at once.
#[pyfunction]
#[pyo3(signature = (path, signals=None))]
fn parse_psf_file(
    py: Python<'_>,
    path: std::path::PathBuf,
    signals: Option<Vec<String>>,
) -> PyResult<(PyObject, PyObject, bool)> {
    let bytes = py
        .allow_threads(|| std::fs::read(&path))
        .map_err(|e| PyOSError::new_err(format!("{}: {e}", path.display())))?;
    if binary::is_psf_binary(&bytes) {
        let parsed = py.allow_threads(|| {
            guarded("PSF binary parse", || {
                binary::parse(&bytes, signals.as_deref())
            })
        })?;
        return Ok((
            dict_to_py(py, parsed.data)?,
            props_to_py(py, parsed.header)?,
            true,
        ));
    }
    let text = String::from_utf8_lossy(&bytes);
    let (data, head) = py.allow_threads(|| {
        guarded("PSF ASCII parse", || {
            let mut data = sections::parse_content(&text);
            if let Some(keep) = signals.as_deref() {
                retain_signals(&mut data, keep);
            }
            Ok((data, header::parse_header(&text)))
        })
    })?;
    Ok((dict_to_py(py, data)?, header_to_py(py, &head)?, false))
}

/// `signals=` for an ASCII file: the swept parser always emits the sweep
/// variable first, and it is kept like the binary reader keeps it.
fn retain_signals(data: &mut crate::model::PsfDict, keep: &[String]) {
    let sweep = match data.first() {
        Some((k, PsfValue::List(_))) => Some(k.clone()),
        _ => None,
    };
    data.retain(|k, _| Some(k) == sweep.as_ref() || keep.iter().any(|s| s == k));
}

#[pymodule]
fn bopac_psf(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parse_psf_ascii_content, m)?)?;
    m.add_function(wrap_pyfunction!(parse_psf_ascii_header, m)?)?;
    m.add_function(wrap_pyfunction!(parse_psf_binary, m)?)?;
    m.add_function(wrap_pyfunction!(parse_psf_file, m)?)?;
    Ok(())
}

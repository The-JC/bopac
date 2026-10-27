//! Spectre PSF *binary* (`-format psfbin`) reader.
//!
//! SPDX-License-Identifier: LGPL-3.0-or-later
//!
//! A Rust port of the reader in libpsf (<https://github.com/henjo/libpsf>,
//! Copyright (C) Henrik Johansson, GNU LGPL v3 or later -- see
//! `LICENSES/LGPL-3.0.txt` in this crate). The on-disk layout below (chunk
//! ids, section table, windowed vs. simple sweep value blocks, struct
//! types) follows `psffile.cc`, `psfsections.cc`, `psftype.cc`,
//! `psfgroup.cc`, `psfsweepvalue.cc` and `psfnonsweepvalue.cc`. Unlike the
//! C++ original every read is bounds-checked and returns a `PsfError`
//! instead of reading past the buffer, so a truncated/corrupt file (e.g. a
//! simulator killed mid-write) is an error, never a crash.
//!
//! Layout summary (all integers/doubles big-endian):
//!
//! ```text
//! file   := section* toc "Clarissa" u32(datasize)
//! toc    := (u32 section_id, u32 abs_offset)*      -- ids: 0 HEADER 1 TYPE
//!                                                     2 SWEEP 3 TRACE 4 VALUE
//! string := u32 len, bytes, pad to 4
//! prop   := u32 kind(33 str|34 i32|35 f64), string name, value
//! ```
//!
//! Output uses the same shapes as the ASCII parser (`PsfDict`): a swept
//! file maps the sweep variable and every trace to a `List`, a non-swept
//! file maps each value to a scalar, and struct-typed values are flattened
//! to `"<name>:<field>"` keys (the ASCII parser's dcOpInfo convention).

use crate::model::{PsfDict, PsfScalar, PsfValue};
use indexmap::IndexMap;
use std::collections::HashMap;
use std::fmt;

const SECTION_HEADER: u32 = 0;
const SECTION_TYPE: u32 = 1;
const SECTION_SWEEP: u32 = 2;
const SECTION_TRACE: u32 = 3;
const SECTION_VALUE: u32 = 4;

const CHUNK_MAJOR_SECTION: u32 = 21;
const CHUNK_MINOR_SECTION: u32 = 22;
const CHUNK_DATATYPE: u32 = 16;
const CHUNK_GROUP: u32 = 17;
const CHUNK_STRUCT_END: u32 = 18;
const CHUNK_ZEROPAD: u32 = 20;
const CHUNK_VALUE_SECTION_END: u32 = 15;
const CHUNK_HEADER_END: u32 = 1;
const CHUNK_SWEEP_END: u32 = 3;
const PROP_STRING: u32 = 33;
const PROP_INT: u32 = 34;
const PROP_DOUBLE: u32 = 35;

const TYPEID_INT8: u32 = 1;
const TYPEID_STRING: u32 = 2;
const TYPEID_INT32: u32 = 5;
const TYPEID_DOUBLE: u32 = 11;
const TYPEID_COMPLEXDOUBLE: u32 = 12;
const TYPEID_STRUCT: u32 = 16;

const MAGIC: &[u8; 8] = b"Clarissa";

#[derive(Debug, Clone, PartialEq)]
pub struct PsfError(pub String);

impl fmt::Display for PsfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PsfError {}

type Result<T> = std::result::Result<T, PsfError>;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(PsfError(msg.into()))
}

/// A header / property value.
#[derive(Clone, Debug, PartialEq)]
pub enum PropValue {
    Str(String),
    Int(i32),
    Double(f64),
}

pub type Properties = IndexMap<String, PropValue>;

/// True when `buf` ends with the PSF binary trailer (`"Clarissa"` + u32).
pub fn is_psf_binary(buf: &[u8]) -> bool {
    buf.len() >= 12 && &buf[buf.len() - 12..buf.len() - 4] == MAGIC
}

// ------------------------------------------------------------------ reader

#[derive(Clone, Copy)]
struct Buf<'a> {
    data: &'a [u8],
}

impl<'a> Buf<'a> {
    fn bytes(&self, pos: usize, n: usize) -> Result<&'a [u8]> {
        pos.checked_add(n)
            .and_then(|end| self.data.get(pos..end))
            .ok_or_else(|| PsfError(format!("truncated PSF: read of {n} bytes at offset {pos}")))
    }

    fn u32(&self, pos: usize) -> Result<u32> {
        let b = self.bytes(pos, 4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&self, pos: usize) -> Result<i32> {
        Ok(self.u32(pos)? as i32)
    }

    fn f64(&self, pos: usize) -> Result<f64> {
        let b = self.bytes(pos, 8)?;
        Ok(f64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    /// `(string, bytes consumed)` -- length-prefixed, padded to 4 bytes.
    fn string(&self, pos: usize) -> Result<(String, usize)> {
        let len = self.u32(pos)? as usize;
        let raw = self.bytes(pos + 4, len)?;
        let padded = (len + 3) & !3;
        Ok((String::from_utf8_lossy(raw).into_owned(), 4 + padded))
    }

    fn expect(&self, pos: usize, chunk: u32, what: &str) -> Result<()> {
        let got = self.u32(pos)?;
        if got != chunk {
            return err(format!(
                "unexpected chunk {got} at offset {pos} (expected {chunk}, {what})"
            ));
        }
        Ok(())
    }
}

/// Property block: consecutive properties until a non-property chunk id.
fn read_properties(b: Buf<'_>, mut pos: usize, props: &mut Properties) -> Result<usize> {
    let start = pos;
    while let Ok(kind @ PROP_STRING..=PROP_DOUBLE) = b.u32(pos) {
        let (name, n) = b.string(pos + 4)?;
        pos += 4 + n;
        let value = match kind {
            PROP_STRING => {
                let (s, n) = b.string(pos)?;
                pos += n;
                PropValue::Str(s)
            }
            PROP_INT => {
                pos += 4;
                PropValue::Int(b.i32(pos - 4)?)
            }
            _ => {
                pos += 8;
                PropValue::Double(b.f64(pos - 8)?)
            }
        };
        props.insert(name, value);
    }
    Ok(pos - start)
}

// ------------------------------------------------------------------- types

#[derive(Debug, Clone)]
enum Kind {
    Int8,
    Int32,
    Double,
    Complex,
    Str,
    Struct(Vec<TypeDef>),
}

#[derive(Debug, Clone)]
struct TypeDef {
    name: String,
    kind: Kind,
    props: Properties,
}

impl TypeDef {
    /// Fixed on-disk size, or None for a variable-length (string) type.
    fn datasize(&self) -> Option<usize> {
        match &self.kind {
            Kind::Int8 | Kind::Int32 => Some(4),
            Kind::Double => Some(8),
            Kind::Complex => Some(16),
            Kind::Str => None,
            Kind::Struct(members) => members.iter().map(TypeDef::datasize).sum(),
        }
    }
}

/// `DataTypeDef::deserialize` -> `(id, def, bytes consumed)`.
fn read_typedef(b: Buf<'_>, pos0: usize, depth: usize) -> Result<(u32, TypeDef, usize)> {
    if depth > 32 {
        return err("PSF struct types nested too deeply");
    }
    let mut pos = pos0;
    b.expect(pos, CHUNK_DATATYPE, "type definition")?;
    let id = b.u32(pos + 4)?;
    let (name, n) = b.string(pos + 8)?;
    pos += 8 + n;
    let _array_type = b.u32(pos)?;
    let type_id = b.u32(pos + 4)?;
    pos += 8;
    let kind = match type_id {
        TYPEID_INT8 => Kind::Int8,
        TYPEID_INT32 => Kind::Int32,
        TYPEID_DOUBLE => Kind::Double,
        TYPEID_COMPLEXDOUBLE => Kind::Complex,
        TYPEID_STRING => Kind::Str,
        TYPEID_STRUCT => {
            let mut members = Vec::new();
            loop {
                match b.u32(pos)? {
                    CHUNK_STRUCT_END => {
                        pos += 4;
                        break;
                    }
                    CHUNK_DATATYPE => {
                        let (_, member, n) = read_typedef(b, pos, depth + 1)?;
                        members.push(member);
                        pos += n;
                    }
                    other => return err(format!("unexpected chunk {other} in struct definition")),
                }
            }
            Kind::Struct(members)
        }
        other => return err(format!("unsupported PSF data type id {other} ({name})")),
    };
    let mut props = Properties::new();
    pos += read_properties(b, pos, &mut props)?;
    Ok((id, TypeDef { name, kind, props }, pos - pos0))
}

/// A decoded value -- struct members stay nested until output flattening.
#[derive(Debug, Clone)]
enum Value {
    Float(f64),
    Complex(f64, f64),
    Str(String),
    Struct(Vec<(String, Value)>),
}

/// `DataTypeDef::deserialize_data` -> `(value, bytes consumed)`.
fn read_value(b: Buf<'_>, pos: usize, def: &TypeDef) -> Result<(Value, usize)> {
    Ok(match &def.kind {
        // libpsf: `*((int8_t *)buf + 3)` -- the low byte of a BE word.
        Kind::Int8 => (Value::Float(f64::from(b.bytes(pos, 4)?[3] as i8)), 4),
        Kind::Int32 => (Value::Float(f64::from(b.i32(pos)?)), 4),
        Kind::Double => (Value::Float(b.f64(pos)?), 8),
        Kind::Complex => (Value::Complex(b.f64(pos)?, b.f64(pos + 8)?), 16),
        Kind::Str => {
            let (s, n) = b.string(pos)?;
            (Value::Str(s), n)
        }
        Kind::Struct(members) => {
            let mut fields = Vec::with_capacity(members.len());
            let mut n = 0;
            for m in members {
                let (v, k) = read_value(b, pos + n, m)?;
                fields.push((m.name.clone(), v));
                n += k;
            }
            (Value::Struct(fields), n)
        }
    })
}

/// Fixed-size scalar read for the swept hot loop (no allocation).
#[inline]
fn read_scalar(b: Buf<'_>, pos: usize, kind: &Kind) -> Result<PsfScalar> {
    Ok(match kind {
        Kind::Int8 => PsfScalar::Float(f64::from(b.bytes(pos, 4)?[3] as i8)),
        Kind::Int32 => PsfScalar::Float(f64::from(b.i32(pos)?)),
        Kind::Double => PsfScalar::Float(b.f64(pos)?),
        Kind::Complex => PsfScalar::Complex(b.f64(pos)?, b.f64(pos + 8)?),
        _ => return err("non-scalar type in scalar read"),
    })
}

// ---------------------------------------------------------------- sections

/// `DataTypeRef` (a sweep or trace declaration).
#[derive(Debug, Clone)]
struct TypeRef {
    id: u32,
    name: String,
    type_id: u32,
}

fn read_typeref(b: Buf<'_>, pos0: usize) -> Result<(TypeRef, usize)> {
    let mut pos = pos0;
    b.expect(pos, CHUNK_DATATYPE, "type reference")?;
    let id = b.u32(pos + 4)?;
    let (name, n) = b.string(pos + 8)?;
    pos += 8 + n;
    let type_id = b.u32(pos)?;
    pos += 4;
    let mut props = Properties::new();
    pos += read_properties(b, pos, &mut props)?;
    Ok((TypeRef { id, name, type_id }, pos - pos0))
}

#[derive(Debug, Clone)]
enum Trace {
    Single(TypeRef),
    Group(Vec<TypeRef>),
}

/// Parsed file: header properties + either swept traces or scalar values.
#[derive(Debug)]
pub struct PsfBinary {
    pub header: Properties,
    pub data: PsfDict,
}

struct Ctx<'a> {
    b: Buf<'a>,
    header: Properties,
    types: HashMap<u32, TypeDef>,
}

impl Ctx<'_> {
    fn typedef(&self, id: u32) -> Result<&TypeDef> {
        self.types
            .get(&id)
            .ok_or_else(|| PsfError(format!("reference to undefined PSF type id {id}")))
    }

    fn header_int(&self, key: &str) -> Option<i64> {
        match self.header.get(key)? {
            PropValue::Int(i) => Some(i64::from(*i)),
            PropValue::Double(d) => Some(*d as i64),
            PropValue::Str(s) => s.trim().parse().ok(),
        }
    }
}

/// Section table: `section id -> (start, end)` absolute offsets.
fn read_toc(b: Buf<'_>) -> Result<HashMap<u32, (usize, usize)>> {
    let size = b.data.len();
    if !is_psf_binary(b.data) {
        return err("not a PSF binary file (missing \"Clarissa\" trailer)");
    }
    let datasize = b.u32(size - 4)? as usize;
    let toc_bytes = size
        .checked_sub(datasize + 12)
        .ok_or_else(|| PsfError("corrupt PSF section table size".into()))?;
    let nsections = toc_bytes / 8;
    let toc = size - 12 - nsections * 8;
    let mut entries = Vec::with_capacity(nsections);
    for i in 0..nsections {
        entries.push((b.u32(toc + 8 * i)?, b.u32(toc + 8 * i + 4)? as usize));
    }
    let mut out = HashMap::new();
    for (i, &(id, off)) in entries.iter().enumerate() {
        let end = entries.get(i + 1).map_or(size, |e| e.1);
        if off >= size {
            return err(format!("PSF section {id} offset {off} beyond end of file"));
        }
        out.insert(id, (off, end));
    }
    Ok(out)
}

/// `SimpleContainer::deserialize` header: returns (first child pos, endpos).
fn simple_container(b: Buf<'_>, pos: usize) -> Result<(usize, usize)> {
    b.expect(pos, CHUNK_MAJOR_SECTION, "section")?;
    Ok((pos + 8, b.u32(pos + 4)? as usize))
}

/// `IndexedContainer::deserialize` header: returns (first child pos,
/// end of children). The trailing index chunk is not needed.
fn indexed_container(b: Buf<'_>, pos: usize) -> Result<(usize, usize)> {
    b.expect(pos, CHUNK_MAJOR_SECTION, "section")?;
    b.expect(pos + 8, CHUNK_MINOR_SECTION, "indexed sub-section")?;
    Ok((pos + 16, b.u32(pos + 12)? as usize))
}

fn read_header(b: Buf<'_>, pos: usize) -> Result<Properties> {
    let (mut pos, end) = simple_container(b, pos)?;
    let mut props = Properties::new();
    while pos < end {
        match b.u32(pos)? {
            CHUNK_HEADER_END => break,
            PROP_STRING..=PROP_DOUBLE => pos += read_properties(b, pos, &mut props)?,
            other => return err(format!("unexpected chunk {other} in PSF header")),
        }
    }
    Ok(props)
}

fn read_types(b: Buf<'_>, pos: usize) -> Result<HashMap<u32, TypeDef>> {
    let (mut pos, end) = indexed_container(b, pos)?;
    let mut types = HashMap::new();
    while pos < end {
        let (id, def, n) = read_typedef(b, pos, 0)?;
        types.insert(id, def);
        pos += n;
    }
    Ok(types)
}

fn read_sweeps(b: Buf<'_>, pos: usize) -> Result<Vec<TypeRef>> {
    let (mut pos, end) = simple_container(b, pos)?;
    let mut sweeps = Vec::new();
    while pos < end {
        match b.u32(pos)? {
            CHUNK_SWEEP_END => break,
            CHUNK_DATATYPE => {
                let (r, n) = read_typeref(b, pos)?;
                sweeps.push(r);
                pos += n;
            }
            other => return err(format!("unexpected chunk {other} in PSF sweep section")),
        }
    }
    Ok(sweeps)
}

fn read_traces(b: Buf<'_>, pos: usize) -> Result<Vec<Trace>> {
    let (mut pos, end) = indexed_container(b, pos)?;
    let mut traces = Vec::new();
    while pos < end {
        match b.u32(pos)? {
            CHUNK_DATATYPE => {
                let (r, n) = read_typeref(b, pos)?;
                traces.push(Trace::Single(r));
                pos += n;
            }
            CHUNK_GROUP => {
                let (_, n) = b.string(pos + 8)?;
                let mut p = pos + 8 + n;
                let count = b.u32(p)? as usize;
                p += 4;
                let mut members = Vec::with_capacity(count.min(1 << 16));
                for _ in 0..count {
                    let (r, n) = read_typeref(b, p)?;
                    members.push(r);
                    p += n;
                }
                traces.push(Trace::Group(members));
                pos = p;
            }
            other => return err(format!("unexpected chunk {other} in PSF trace section")),
        }
    }
    Ok(traces)
}

fn insert_value(out: &mut PsfDict, name: &str, v: Value) {
    match v {
        Value::Float(f) => {
            out.insert(name.to_string(), PsfValue::Float(f));
        }
        Value::Complex(re, im) => {
            out.insert(name.to_string(), PsfValue::Complex(re, im));
        }
        Value::Str(s) => {
            out.insert(name.to_string(), PsfValue::Str(s));
        }
        Value::Struct(fields) => {
            for (field, fv) in fields {
                insert_value(out, &format!("{name}:{field}"), fv);
            }
        }
    }
}

fn read_nonswept_values(ctx: &Ctx<'_>, pos: usize, want: &dyn Fn(&str) -> bool) -> Result<PsfDict> {
    let b = ctx.b;
    let (mut pos, end) = indexed_container(b, pos)?;
    let mut out = PsfDict::new();
    while pos < end {
        b.expect(pos, CHUNK_DATATYPE, "non-swept value")?;
        let (name, n) = b.string(pos + 8)?;
        pos += 8 + n;
        let def = ctx.typedef(b.u32(pos)?)?;
        pos += 4;
        let (v, n) = read_value(b, pos, def)?;
        pos += n;
        let mut props = Properties::new();
        pos += read_properties(b, pos, &mut props)?;
        if want(&name) {
            insert_value(&mut out, &name, v);
        }
    }
    Ok(out)
}

/// One output column of a swept file: the trace's value offset inside a
/// point/window, its type, and where its (flattened) series go.
struct Column<'t> {
    offset: usize,
    def: &'t TypeDef,
    /// Leaf (offset within the value, kind, output series index); a
    /// non-struct trace has exactly one leaf at 0.
    leaves: Vec<(usize, &'t Kind, usize)>,
}

fn struct_leaves<'t>(
    def: &'t TypeDef,
    prefix: &str,
    base: usize,
    names: &mut Vec<String>,
    out: &mut Vec<(usize, &'t Kind, usize)>,
) -> Result<usize> {
    match &def.kind {
        Kind::Struct(members) => {
            let mut off = 0;
            for m in members {
                off += struct_leaves(m, &format!("{prefix}:{}", m.name), base + off, names, out)?;
            }
            Ok(off)
        }
        Kind::Str => err(format!("string-typed trace {prefix} in a swept PSF file")),
        kind => {
            out.push((base, kind, names.len()));
            names.push(prefix.to_string());
            Ok(def.datasize().unwrap_or(0))
        }
    }
}

fn read_swept_values(
    ctx: &Ctx<'_>,
    sweeps: &[TypeRef],
    traces: &[Trace],
    pos: usize,
    section_end: usize,
    want: &dyn Fn(&str) -> bool,
) -> Result<PsfDict> {
    let b = ctx.b;
    let sweep = sweeps
        .first()
        .ok_or_else(|| PsfError("swept PSF file without a sweep variable".into()))?;
    let sweep_def = ctx.typedef(sweep.type_id)?;
    let sweep_size = sweep_def
        .datasize()
        .ok_or_else(|| PsfError("variable-length sweep variable".into()))?;
    let npoints = ctx.header_int("PSF sweep points").unwrap_or(0).max(0) as usize;
    let window = ctx
        .header_int("PSF window size")
        .filter(|w| *w > 0)
        .map(|w| w as usize);

    b.expect(pos, CHUNK_MAJOR_SECTION, "value section")?;
    let end = (b.u32(pos + 4)? as usize)
        .min(section_end)
        .min(b.data.len());
    let mut pos = pos + 8;
    if window.is_some() {
        b.expect(pos, CHUNK_ZEROPAD, "window padding")?;
        pos += 8 + b.u32(pos + 4)? as usize;
    }

    // Offsets of each trace inside a point (simple) / a window block.
    let mut names: Vec<String> = Vec::new();
    let mut columns: Vec<Column<'_>> = Vec::new();
    let mut valuesize = 0usize;
    let mut add_column = |r: &TypeRef, offset: usize, names: &mut Vec<String>| -> Result<usize> {
        let def = ctx.typedef(r.type_id)?;
        let mut leaves = Vec::new();
        let size = if want(&r.name) {
            let size = struct_leaves(def, &r.name, 0, names, &mut leaves)?;
            columns.push(Column {
                offset,
                def,
                leaves,
            });
            size
        } else {
            def.datasize()
                .ok_or_else(|| PsfError(format!("variable-length trace {}", r.name)))?
        };
        Ok(size)
    };
    for t in traces {
        match (t, window) {
            (Trace::Group(members), Some(w)) => {
                for r in members {
                    add_column(r, valuesize, &mut names)?;
                    valuesize += w;
                }
            }
            (Trace::Single(_), Some(_)) => {
                return err("ungrouped trace in a windowed PSF file");
            }
            (Trace::Single(r), None) => {
                // libpsf: a trace whose type is the sweep's own ("key" ==
                // "sweep") has no value slot (waveform-family index files).
                let def = ctx.typedef(r.type_id)?;
                if matches!(def.props.get("key"), Some(PropValue::Str(k)) if k == "sweep") {
                    continue;
                }
                valuesize += 8 + add_column(r, valuesize + 8, &mut names)?;
            }
            (Trace::Group(members), None) => {
                let mut off = valuesize + 8;
                for r in members {
                    off += add_column(r, off, &mut names)?;
                }
                valuesize = off;
            }
        }
    }

    let cap = npoints.min(end.saturating_sub(pos) / sweep_size.max(1));
    let mut sweep_vals: Vec<PsfScalar> = Vec::with_capacity(cap);
    let mut series: Vec<Vec<PsfScalar>> =
        (0..names.len()).map(|_| Vec::with_capacity(cap)).collect();

    let mut i = 0usize;
    while i < npoints && pos + 4 <= end {
        let chunk = b.u32(pos)?;
        if chunk == CHUNK_VALUE_SECTION_END {
            break;
        }
        if chunk != CHUNK_DATATYPE {
            return err(format!(
                "unexpected chunk {chunk} in PSF value section at {pos}"
            ));
        }
        match window {
            Some(w) => {
                let n = (b.u32(pos + 4)? & 0xffff) as usize;
                pos += 8;
                for k in 0..n {
                    sweep_vals.push(read_scalar(b, pos + k * sweep_size, &sweep_def.kind)?);
                }
                let valuebuf = pos + n * sweep_size;
                for col in &columns {
                    let size = col.def.datasize().unwrap_or(0);
                    // values are right-aligned in their window
                    let start = valuebuf
                        + col.offset
                        + w.checked_sub(n * size).ok_or_else(|| {
                            PsfError(format!(
                                "PSF window of {n} points overflows window size {w}"
                            ))
                        })?;
                    for k in 0..n {
                        for &(off, kind, idx) in &col.leaves {
                            series[idx].push(read_scalar(b, start + k * size + off, kind)?);
                        }
                    }
                }
                pos = valuebuf + valuesize;
                i += n.max(1);
            }
            None => {
                // point := chunk(16) sweep_id value trace_values
                let id = b.u32(pos + 4)?;
                if id != sweep.id {
                    return err(format!(
                        "PSF sweep point with id {id}, expected {}",
                        sweep.id
                    ));
                }
                pos += 8;
                sweep_vals.push(read_scalar(b, pos, &sweep_def.kind)?);
                let valuebuf = pos + sweep_size;
                for col in &columns {
                    for &(off, kind, idx) in &col.leaves {
                        series[idx].push(read_scalar(b, valuebuf + col.offset + off, kind)?);
                    }
                }
                pos = valuebuf + valuesize;
                i += 1;
            }
        }
    }

    let mut out = PsfDict::with_capacity(names.len() + 1);
    out.insert(sweep.name.clone(), PsfValue::List(sweep_vals));
    for (name, s) in names.into_iter().zip(series) {
        out.insert(name, PsfValue::List(s));
    }
    Ok(out)
}

/// Parse a whole PSF binary file. `signals`, when given, restricts the
/// output to those trace/value names (the sweep variable is always kept):
/// unwanted swept traces are skipped without being decoded at all.
pub fn parse(buf: &[u8], signals: Option<&[String]>) -> Result<PsfBinary> {
    let b = Buf { data: buf };
    let toc = read_toc(b)?;
    let section = |id| toc.get(&id).copied();

    let (hpos, _) =
        section(SECTION_HEADER).ok_or_else(|| PsfError("PSF file without a header".into()))?;
    let header = read_header(b, hpos)?;
    let types = match section(SECTION_TYPE) {
        Some((p, _)) => read_types(b, p)?,
        None => HashMap::new(),
    };
    let ctx = Ctx { b, header, types };

    let wanted: Option<std::collections::HashSet<&str>> =
        signals.map(|s| s.iter().map(String::as_str).collect());
    let want = |name: &str| wanted.as_ref().is_none_or(|w| w.contains(name));

    let data = match (section(SECTION_SWEEP), section(SECTION_VALUE)) {
        (_, None) => PsfDict::new(),
        (Some((sp, _)), Some((vp, vend))) => {
            let sweeps = read_sweeps(b, sp)?;
            let traces = match section(SECTION_TRACE) {
                Some((p, _)) => read_traces(b, p)?,
                None => Vec::new(),
            };
            read_swept_values(&ctx, &sweeps, &traces, vp, vend, &want)?
        }
        (None, Some((vp, _))) => read_nonswept_values(&ctx, vp, &want)?,
    };
    Ok(PsfBinary {
        header: ctx.header,
        data,
    })
}

/// Header properties only (cheap: skips types, traces and values).
pub fn parse_header(buf: &[u8]) -> Result<Properties> {
    let b = Buf { data: buf };
    let toc = read_toc(b)?;
    let (hpos, _) = toc
        .get(&SECTION_HEADER)
        .copied()
        .ok_or_else(|| PsfError("PSF file without a header".into()))?;
    read_header(b, hpos)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal big-endian PSF writer, enough to build test files.
    #[derive(Default)]
    pub(crate) struct W(Vec<u8>);

    impl W {
        fn u32(&mut self, v: u32) -> &mut Self {
            self.0.extend_from_slice(&v.to_be_bytes());
            self
        }
        fn f64(&mut self, v: f64) -> &mut Self {
            self.0.extend_from_slice(&v.to_be_bytes());
            self
        }
        fn str(&mut self, s: &str) -> &mut Self {
            self.u32(s.len() as u32);
            self.0.extend_from_slice(s.as_bytes());
            while !self.0.len().is_multiple_of(4) {
                self.0.push(0);
            }
            self
        }
        fn pos(&self) -> u32 {
            self.0.len() as u32
        }
        fn patch(&mut self, at: u32, v: u32) {
            self.0[at as usize..at as usize + 4].copy_from_slice(&v.to_be_bytes());
        }
        fn prop_int(&mut self, k: &str, v: i32) -> &mut Self {
            self.u32(PROP_INT).str(k).u32(v as u32)
        }
        fn prop_str(&mut self, k: &str, v: &str) -> &mut Self {
            self.u32(PROP_STRING).str(k).str(v)
        }
        /// Open a section; returns the endpos placeholder offset.
        fn open(&mut self, indexed: bool) -> (u32, Option<u32>) {
            self.u32(CHUNK_MAJOR_SECTION);
            let end = self.pos();
            self.u32(0);
            let sub = indexed.then(|| {
                self.u32(CHUNK_MINOR_SECTION);
                let s = self.pos();
                self.u32(0);
                s
            });
            (end, sub)
        }
        fn close(&mut self, (end, sub): (u32, Option<u32>)) {
            let p = self.pos();
            if let Some(s) = sub {
                self.patch(s, p);
                // empty index chunk
                self.u32(19).u32(0);
            }
            let p = self.pos();
            self.patch(end, p);
        }
        fn typedef(&mut self, id: u32, name: &str, type_id: u32) -> &mut Self {
            self.u32(CHUNK_DATATYPE)
                .u32(id)
                .str(name)
                .u32(0)
                .u32(type_id)
        }
        fn typeref(&mut self, id: u32, name: &str, type_id: u32) -> &mut Self {
            self.u32(CHUNK_DATATYPE).u32(id).str(name).u32(type_id)
        }
        fn finish(mut self, toc: &[(u32, u32)]) -> Vec<u8> {
            let data_end = self.pos();
            for &(id, off) in toc {
                self.u32(id).u32(off);
            }
            self.0.extend_from_slice(MAGIC);
            self.u32(data_end);
            self.0
        }
    }

    fn header(w: &mut W, points: i32, window: Option<i32>) -> u32 {
        let at = w.pos();
        let s = w.open(false);
        w.prop_str("PSFversion", "1.1").prop_int("PSF sweeps", 1);
        w.prop_int("PSF sweep points", points);
        if let Some(win) = window {
            w.prop_int("PSF window size", win);
        }
        w.u32(CHUNK_HEADER_END);
        w.close(s);
        at
    }

    /// Simple (non-windowed) sweep: time + a double + a complex trace.
    fn simple_swept() -> Vec<u8> {
        let mut w = W::default();
        let h = header(&mut w, 3, None);
        let t = w.pos();
        let s = w.open(true);
        w.typedef(1, "sweep", TYPEID_DOUBLE)
            .prop_str("key", "sweep");
        w.typedef(2, "V", TYPEID_DOUBLE);
        w.typedef(3, "Vc", TYPEID_COMPLEXDOUBLE);
        w.close(s);
        let sw = w.pos();
        let s = w.open(false);
        w.typeref(10, "time", 1).u32(CHUNK_SWEEP_END);
        w.close(s);
        let tr = w.pos();
        let s = w.open(true);
        w.typeref(20, "a", 2).typeref(21, "c", 3);
        w.close(s);
        let v = w.pos();
        let s = w.open(false);
        for i in 0..3 {
            w.u32(CHUNK_DATATYPE).u32(10).f64(i as f64);
            w.u32(CHUNK_DATATYPE).u32(20).f64(10.0 + i as f64);
            w.u32(CHUNK_DATATYPE).u32(21).f64(i as f64).f64(-(i as f64));
        }
        w.u32(CHUNK_VALUE_SECTION_END);
        w.close(s);
        w.finish(&[
            (SECTION_HEADER, h),
            (SECTION_TYPE, t),
            (SECTION_SWEEP, sw),
            (SECTION_TRACE, tr),
            (SECTION_VALUE, v),
        ])
    }

    #[test]
    fn simple_sweep_round_trips() {
        let buf = simple_swept();
        assert!(is_psf_binary(&buf));
        let p = parse(&buf, None).unwrap();
        let keys: Vec<&str> = p.data.keys().map(String::as_str).collect();
        assert_eq!(keys, ["time", "a", "c"]);
        let PsfValue::List(a) = &p.data["a"] else {
            panic!()
        };
        assert_eq!(
            a,
            &[
                PsfScalar::Float(10.0),
                PsfScalar::Float(11.0),
                PsfScalar::Float(12.0)
            ]
        );
        let PsfValue::List(c) = &p.data["c"] else {
            panic!()
        };
        assert_eq!(c[2], PsfScalar::Complex(2.0, -2.0));
        assert_eq!(p.header.get("PSF sweep points"), Some(&PropValue::Int(3)));
    }

    #[test]
    fn signal_filter_keeps_sweep_and_requested_only() {
        let p = parse(&simple_swept(), Some(&["c".to_string()])).unwrap();
        let keys: Vec<&str> = p.data.keys().map(String::as_str).collect();
        assert_eq!(keys, ["time", "c"]);
    }

    #[test]
    fn windowed_sweep_right_aligns_partial_windows() {
        // window of 32 bytes = 4 doubles; 6 points -> windows of 4 and 2.
        let mut w = W::default();
        let h = header(&mut w, 6, Some(32));
        let t = w.pos();
        let s = w.open(true);
        w.typedef(1, "sweep", TYPEID_DOUBLE);
        w.close(s);
        let sw = w.pos();
        let s = w.open(false);
        w.typeref(10, "time", 1).u32(CHUNK_SWEEP_END);
        w.close(s);
        let tr = w.pos();
        let s = w.open(true);
        w.u32(CHUNK_GROUP).u32(99).str("group").u32(2);
        w.typeref(20, "x", 1).typeref(21, "y", 1);
        w.close(s);
        let v = w.pos();
        let s = w.open(false);
        w.u32(CHUNK_ZEROPAD).u32(4).u32(0);
        let mut k = 0;
        for n in [4usize, 2] {
            w.u32(CHUNK_DATATYPE)
                .u32(((6 - k - n) as u32) << 16 | n as u32);
            for j in 0..n {
                w.f64((k + j) as f64);
            }
            for base in [100.0, 200.0] {
                for _ in 0..(4 - n) {
                    w.f64(f64::NAN); // left padding
                }
                for j in 0..n {
                    w.f64(base + (k + j) as f64);
                }
            }
            k += n;
        }
        w.u32(CHUNK_VALUE_SECTION_END);
        w.close(s);
        let buf = w.finish(&[
            (SECTION_HEADER, h),
            (SECTION_TYPE, t),
            (SECTION_SWEEP, sw),
            (SECTION_TRACE, tr),
            (SECTION_VALUE, v),
        ]);
        let p = parse(&buf, None).unwrap();
        let PsfValue::List(y) = &p.data["y"] else {
            panic!()
        };
        let want: Vec<PsfScalar> = (0..6).map(|i| PsfScalar::Float(200.0 + i as f64)).collect();
        assert_eq!(y, &want);
        let PsfValue::List(t) = &p.data["time"] else {
            panic!()
        };
        assert_eq!(t.len(), 6);
    }

    #[test]
    fn nonswept_struct_values_flatten() {
        let mut w = W::default();
        let h = w.pos();
        let s = w.open(false);
        w.prop_int("PSF sweeps", 0).u32(CHUNK_HEADER_END);
        w.close(s);
        let t = w.pos();
        let s = w.open(true);
        w.typedef(1, "float", TYPEID_DOUBLE);
        w.typedef(2, "mos", TYPEID_STRUCT);
        w.typedef(0, "gm", TYPEID_DOUBLE)
            .typedef(0, "region", TYPEID_INT32);
        w.u32(CHUNK_STRUCT_END);
        w.typedef(3, "name", TYPEID_STRING);
        w.close(s);
        let v = w.pos();
        let s = w.open(true);
        w.u32(CHUNK_DATATYPE).u32(1).str("vdd").u32(1).f64(1.8);
        w.prop_str("units", "V");
        w.u32(CHUNK_DATATYPE)
            .u32(2)
            .str("M0")
            .u32(2)
            .f64(1e-3)
            .u32(2);
        w.u32(CHUNK_DATATYPE).u32(3).str("mode").u32(3).str("abc");
        w.close(s);
        let buf = w.finish(&[(SECTION_HEADER, h), (SECTION_TYPE, t), (SECTION_VALUE, v)]);
        let p = parse(&buf, None).unwrap();
        assert_eq!(p.data["vdd"], PsfValue::Float(1.8));
        assert_eq!(p.data["M0:gm"], PsfValue::Float(1e-3));
        assert_eq!(p.data["M0:region"], PsfValue::Float(2.0));
        assert_eq!(p.data["mode"], PsfValue::Str("abc".into()));
    }

    #[test]
    fn every_truncation_is_an_error_not_a_panic() {
        let buf = simple_swept();
        for cut in 0..buf.len() {
            let _ = parse(&buf[..cut], None);
            let _ = parse_header(&buf[..cut]);
        }
        // and corruption anywhere in the body
        for i in 0..buf.len() - 12 {
            let mut bad = buf.clone();
            bad[i] ^= 0xff;
            let _ = parse(&bad, None);
        }
    }

    #[test]
    fn non_psf_bytes_are_rejected() {
        assert!(parse(b"HEADER\n\"PSFversion\" \"1.00\"\n", None).is_err());
        assert!(!is_psf_binary(b""));
    }
}

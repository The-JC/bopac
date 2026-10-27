//! Port of `_parse_psf_ascii_content`'s section-marker scan and dispatch.
//!
//! Python:
//! ```python
//! def _parse_psf_ascii_content(content: str) -> dict[str, Any]:
//!     lines = content.splitlines()
//!     n = len(lines)
//!     sections: dict[str, int] = {}
//!     for i, line in enumerate(lines):
//!         stripped = line.strip()
//!         if stripped in ("HEADER", "TYPE", "SWEEP", "TRACE", "VALUE", "END"):
//!             sections[stripped] = i
//!     if "VALUE" not in sections:
//!         return {}
//!     if "SWEEP" in sections:
//!         return _parse_psf_swept_data(lines, n, sections)
//!     return _parse_psf_non_swept_data(lines, n, sections)
//! ```
//!
//! `sections[stripped] = i` overwrites on a repeated marker, so a dict with
//! (pathologically) more than one `VALUE`/`END`/etc. line keeps the *last*
//! occurrence's index -- ported as-is via a plain overwrite-on-insert map.

use crate::model::PsfDict;
use crate::{non_swept, swept};
use std::collections::HashMap;

pub type Sections = HashMap<&'static str, usize>;

fn marker(stripped: &str) -> Option<&'static str> {
    match stripped {
        "HEADER" => Some("HEADER"),
        "TYPE" => Some("TYPE"),
        "SWEEP" => Some("SWEEP"),
        "TRACE" => Some("TRACE"),
        "VALUE" => Some("VALUE"),
        "END" => Some("END"),
        _ => None,
    }
}

pub fn find_sections(lines: &[&str]) -> Sections {
    let mut sections = Sections::new();
    for (i, line) in lines.iter().enumerate() {
        if let Some(m) = marker(line.trim()) {
            sections.insert(m, i);
        }
    }
    sections
}

pub fn parse_content(content: &str) -> PsfDict {
    // `Lines`'s own `size_hint` can't know the line count without scanning
    // for '\n' anyway, so `collect()` would otherwise grow this via
    // repeated capacity-doubling -- for a huge file (millions of lines)
    // that alone can transiently allocate close to 2x the final size. A
    // single byte-scan (fast, no allocation) to get an exact count avoids
    // it entirely.
    let line_count = content.as_bytes().iter().filter(|&&b| b == b'\n').count() + 1;
    let mut lines: Vec<&str> = Vec::with_capacity(line_count);
    lines.extend(content.lines());
    let n = lines.len();
    let sections = find_sections(&lines);

    if !sections.contains_key("VALUE") {
        return PsfDict::new();
    }
    if sections.contains_key("SWEEP") {
        swept::parse_swept_data(&lines, n, &sections)
    } else {
        non_swept::parse_non_swept_data(&lines, n, &sections)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_value_section_is_empty() {
        assert!(parse_content("HEADER\n\"x\" \"1\"\n").is_empty());
    }
}

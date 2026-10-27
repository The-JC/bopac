//! Port of `_parse_psf_non_swept_data`, `_parse_psf_struct_types`, and
//! `_parse_psf_scalar` -- operating-point / `.info`-style data: flat
//! `"name" value` pairs, typed values (`"M0:gm" "S" 1.906e-04 PROP(...)`),
//! and STRUCT-typed per-instance data (`"M0" "mos" ( <gm> <vth> ... )`,
//! expanded to flat `M0:gm`, `M0:vth`, ... using field names declared in
//! the TYPE section).

use crate::model::{PsfDict, PsfValue};
use crate::sections::Sections;
use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::HashMap;

static RE_STRUCT_OPEN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r#"^"([^"]+)"\s+"([^"]+)"\s+\($"#).unwrap());
static RE_TYPED: Lazy<Regex> =
    Lazy::new(|| Regex::new(r#"^"([^"]+)"\s+(?:"[^"]+"\s+)([-+0-9.eE]+)"#).unwrap());
static RE_NUM: Lazy<Regex> = Lazy::new(|| Regex::new(r#"^"([^"]+)"\s+([-+0-9.eE]+)"#).unwrap());
static RE_LEGACY: Lazy<Regex> = Lazy::new(|| Regex::new(r#"^"([^"]+)"\s+(\S+)"#).unwrap());
static RE_STRUCT_TYPE_OPEN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r#"^"([^"]+)"\s+STRUCT\($"#).unwrap());
static RE_STRUCT_MEMBER: Lazy<Regex> =
    Lazy::new(|| Regex::new(r#"^"([^"]+)"\s+[A-Z]+(?:\s+[A-Z]+)?(?:\s+PROP\()?$"#).unwrap());

fn line_at<'a>(lines: &[&'a str], i: usize) -> Option<&'a str> {
    lines.get(i).copied()
}

/// Port of `_parse_psf_struct_types`: ordered member names per STRUCT type
/// declared in the TYPE section. `depth` tracks paren nesting the same way
/// the Python original does, including the off-by-one-looking quirk where
/// the `STRUCT(` open line itself is *not* run through the paren-count
/// update (it `continue`s immediately after presetting `depth = 1`).
pub fn parse_struct_types(
    lines: &[&str],
    start: usize,
    end: usize,
) -> HashMap<String, Vec<String>> {
    let mut structs: HashMap<String, Vec<String>> = HashMap::new();
    let mut current_type: Option<String> = None;
    let mut depth: i64 = 0;

    for i in start..end {
        let Some(line) = line_at(lines, i) else { break };
        let stripped = line.trim();

        if current_type.is_none() {
            if let Some(cap) = RE_STRUCT_TYPE_OPEN.captures(stripped) {
                let name = cap[1].to_string();
                structs.insert(name.clone(), Vec::new());
                current_type = Some(name);
                depth = 1;
            }
            continue;
        }

        if depth == 1 {
            if let Some(cap) = RE_STRUCT_MEMBER.captures(stripped) {
                if let Some(ty) = &current_type {
                    if let Some(fields) = structs.get_mut(ty) {
                        fields.push(cap[1].to_string());
                    }
                }
            }
        }

        let opens = stripped.matches('(').count() as i64;
        let closes = stripped.matches(')').count() as i64;
        depth += opens - closes;
        if depth <= 0 {
            current_type = None;
            depth = 0;
        }
    }

    structs
}

/// Port of `_parse_psf_scalar`: one scalar from a STRUCT value line,
/// preserving quoted strings vs floats (falls back to the raw string if
/// it's neither quoted nor a valid float -- never panics/errors).
pub fn parse_scalar(raw: &str) -> PsfValue {
    let value = raw.trim();
    if value.len() >= 2 {
        if let Some(inner) = value.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
            return PsfValue::Str(inner.to_string());
        }
    }
    match value.parse::<f64>() {
        Ok(f) => PsfValue::Float(f),
        Err(_) => PsfValue::Str(value.to_string()),
    }
}

pub fn parse_non_swept_data(lines: &[&str], n: usize, sections: &Sections) -> PsfDict {
    let mut data: PsfDict = PsfDict::new();

    // `sections.get("TYPE", 0) + 1` in the original -- if TYPE is absent,
    // this scans from line index 1, not 0. Ported as-is.
    let type_start = sections.get("TYPE").copied().unwrap_or(0) + 1;
    let type_end = sections.get("VALUE").copied().unwrap_or(n);
    let struct_fields = parse_struct_types(lines, type_start, type_end);

    let value_start = sections.get("VALUE").copied().unwrap_or(n) + 1;
    let value_end = sections.get("END").copied().unwrap_or(n);

    // A manual index, not a `for i in start..end` loop -- because after a
    // STRUCT block is consumed, the Python original's `continue` only
    // advances its own `for i in range(value_start, value_end)` loop
    // variable by exactly 1 (NOT to the closing-paren line), re-scanning
    // the struct's own bare-value lines as (harmless, since they don't
    // start with a quote) top-level VALUE entries. Ported exactly: `i`
    // here always advances by 1 per iteration, never jumps to `j`.
    let mut i = value_start;
    while i < value_end {
        let Some(line) = line_at(lines, i) else { break };
        let stripped = line.trim();
        if stripped.is_empty() || stripped == "END" {
            break;
        }

        if let Some(cap) = RE_STRUCT_OPEN.captures(stripped) {
            let instance = cap[1].to_string();
            let type_name = cap[2].to_string();
            if let Some(fields) = struct_fields.get(&type_name) {
                let mut values: Vec<PsfValue> = Vec::new();
                let mut j = i + 1;
                while j < value_end {
                    let Some(vline) = line_at(lines, j) else {
                        break;
                    };
                    let vstripped = vline.trim();
                    if vstripped == ")" || vstripped.starts_with(") PROP(") {
                        break;
                    }
                    if !vstripped.is_empty() {
                        values.push(parse_scalar(vstripped));
                    }
                    j += 1;
                }
                for (field, value) in fields.iter().zip(values) {
                    data.insert(format!("{instance}:{field}"), value);
                }
                i += 1;
                continue;
            }
            // Type not registered in struct_fields -- falls through to the
            // typed/num/legacy checks below on this *same* line, matching
            // `if m_struct and m_struct.group(2) in struct_fields:` gating
            // only the struct branch, not an early return.
        }

        if let Some(cap) = RE_TYPED.captures(stripped) {
            let name = cap[1].to_string();
            if let Ok(f) = cap[2].parse::<f64>() {
                data.insert(name, PsfValue::Float(f));
            }
            i += 1;
            continue;
        }

        if let Some(cap) = RE_NUM.captures(stripped) {
            let name = cap[1].to_string();
            if let Ok(f) = cap[2].parse::<f64>() {
                data.insert(name, PsfValue::Float(f));
            }
            i += 1;
            continue;
        }

        if let Some(cap) = RE_LEGACY.captures(stripped) {
            let name = cap[1].to_string();
            let raw_value = &cap[2];
            match raw_value.parse::<f64>() {
                Ok(f) => {
                    data.insert(name, PsfValue::Float(f));
                }
                Err(_) => {
                    data.insert(name, PsfValue::Str(raw_value.trim_matches('"').to_string()));
                }
            }
        }
        i += 1;
    }

    data
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sections::find_sections;

    fn parse(content: &str) -> PsfDict {
        let lines: Vec<&str> = content.lines().collect();
        let n = lines.len();
        let sections = find_sections(&lines);
        parse_non_swept_data(&lines, n, &sections)
    }

    #[test]
    fn flat_typed_and_untyped_values() {
        let content = concat!(
            "HEADER\nVALUE\n\"M0:gm\" \"S\" 1.906e-04 PROP(\"units\" \"A/V\")\n",
            "\"plainNum\" 3.5\nEND\n"
        );
        let data = parse(content);
        assert_eq!(data["M0:gm"], PsfValue::Float(1.906e-04));
        assert_eq!(data["plainNum"], PsfValue::Float(3.5));
    }

    #[test]
    fn legacy_string_fallback_when_not_a_float() {
        let content = "VALUE\n\"mode\" \"S\"\nEND\n";
        let data = parse(content);
        assert_eq!(data["mode"], PsfValue::Str("S".to_string()));
    }

    #[test]
    fn struct_typed_instance_data_expands_to_flat_keys() {
        // Mirrors the shape of a real dcOpInfo.info file.
        let content = concat!(
            "TYPE\n\"bsimimg\" STRUCT(\n\"gm\" FLOAT DOUBLE PROP(\n\"units\" \"A/V\"\n)\n",
            "\"vth\" FLOAT DOUBLE PROP(\n\"units\" \"V\"\n)\n)\n",
            "VALUE\n\"M0\" \"bsimimg\" (\n9.4e-05\n4.27e-01\n)\n\"M1\" \"bsimimg\" (\n1.0e-04\n5.0e-01\n)\nEND\n"
        );
        let data = parse(content);
        assert_eq!(data["M0:gm"], PsfValue::Float(9.4e-05));
        assert_eq!(data["M0:vth"], PsfValue::Float(4.27e-01));
        assert_eq!(data["M1:gm"], PsfValue::Float(1.0e-04));
        assert_eq!(data["M1:vth"], PsfValue::Float(5.0e-01));
    }

    #[test]
    fn unregistered_struct_type_falls_back_to_legacy_string() {
        let content = "TYPE\nVALUE\n\"M0\" \"mos\" (\n1.0\n)\nEND\n";
        let data = parse(content);
        // "mos" isn't a declared STRUCT type -> struct branch doesn't fire;
        // falls through to the legacy regex, which grabs the *next* token
        // ('"mos"') and stores it (quote-stripped) as a plain string.
        assert_eq!(data["M0"], PsfValue::Str("mos".to_string()));
    }

    #[test]
    fn blank_line_in_value_section_breaks_parsing() {
        let content = "VALUE\n\"a\" 1.0\n\n\"b\" 2.0\nEND\n";
        let data = parse(content);
        assert_eq!(data["a"], PsfValue::Float(1.0));
        assert!(!data.contains_key("b"));
    }

    #[test]
    fn struct_types_depth_tracking_on_real_shaped_type_section() {
        let content = concat!(
            "TYPE\n\"bsimimg\" STRUCT(\n\"id\" FLOAT DOUBLE PROP(\n\"units\" \"A\"\n",
            "\"description\" \"Drain current\"\n)\n\"gm\" FLOAT DOUBLE PROP(\n\"units\" \"A/V\"\n)\n)\nVALUE\nEND\n"
        );
        let lines: Vec<&str> = content.lines().collect();
        let structs = parse_struct_types(&lines, 1, 9);
        assert_eq!(structs["bsimimg"], vec!["id".to_string(), "gm".to_string()]);
    }
}

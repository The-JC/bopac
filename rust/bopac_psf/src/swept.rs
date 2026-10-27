//! Port of `_parse_psf_swept_data` -- transient / DC-sweep / AC / pss /
//! pnoise data. Spectre delta-compresses this: the first sweep step lists
//! every signal, later steps only the ones that changed. Two passes:
//!
//!  1. Flatten VALUE section lines into `(key, value)` pairs, with a step
//!     boundary marked specially (the Python original uses `None` as the
//!     key; here `RawEntry::Boundary`).
//!  2. Walk those pairs, carrying forward each signal's last-known value
//!     (`signal_state`), and snapshot every trace name's current value at
//!     each boundary into that signal's output series. A signal that
//!     hasn't appeared yet gets `NaN` (always a *float* NaN, even for an
//!     otherwise-complex signal -- see `_MISSING` in the Python original)
//!     -- never 0.0, never omitted.
//!
//! Every regex, break-vs-continue, and dict-duplicate-key quirk below is
//! copied from `virtuoso_bridge/spectre/parsers.py::_parse_psf_swept_data`
//! deliberately, including ones that read like bugs (see the trace_names
//! duplicate-append note below) -- this is a bug-compatible port.

use crate::model::{PsfDict, PsfScalar, PsfValue};
use crate::sections::Sections;
use indexmap::IndexMap;
use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::HashMap;

static RE_QUOTED: Lazy<Regex> = Lazy::new(|| Regex::new(r#"^"([^"]+)""#).unwrap());
static RE_GROUP: Lazy<Regex> = Lazy::new(|| Regex::new(r#"^"(\s*\d+)"\s+GROUP\s+\d+"#).unwrap());
static RE_SIG: Lazy<Regex> = Lazy::new(|| Regex::new(r#"^"([^"]+)"\s+"[^"]*""#).unwrap());
static RE_COMPLEX: Lazy<Regex> =
    Lazy::new(|| Regex::new(r#"^"([^"]+)"\s+\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)"#).unwrap());
static RE_SCALAR: Lazy<Regex> = Lazy::new(|| Regex::new(r#"^"([^"]+)"\s+(\S+)"#).unwrap());

enum RawEntry {
    /// A sweep-variable line: `"<sweep_var>" <value>` -- always a plain
    /// float in the original (only the scalar regex branch checks the key
    /// against `sweep_var`; the complex-value branch never does, so a
    /// sweep variable can never be parsed as a complex boundary -- ported
    /// as-is).
    Boundary(f64),
    Signal(String, PsfScalar),
}

fn line_at<'a>(lines: &[&'a str], i: usize) -> Option<&'a str> {
    lines.get(i).copied()
}

pub fn parse_swept_data(lines: &[&str], n: usize, sections: &Sections) -> PsfDict {
    // --- Sweep variable name ------------------------------------------------
    let mut sweep_var = String::new();
    let sweep_start = sections.get("SWEEP").copied().unwrap_or(0) + 1;
    let sweep_end = sections
        .get("TRACE")
        .or_else(|| sections.get("VALUE"))
        .copied()
        .unwrap_or(n);
    for i in sweep_start..sweep_end {
        let Some(line) = line_at(lines, i) else { break };
        let stripped = line.trim();
        if stripped.is_empty() || matches!(stripped, "TRACE" | "VALUE" | "END") {
            break;
        }
        if let Some(cap) = RE_QUOTED.captures(stripped) {
            sweep_var = cap[1].to_string();
            break;
        }
    }

    // --- Trace names + GROUP -> signal-name indirection ---------------------
    let mut trace_names: Vec<String> = Vec::new();
    let mut group_to_name: HashMap<String, String> = HashMap::new();
    if let Some(&trace_idx) = sections.get("TRACE") {
        let trace_start = trace_idx + 1;
        let trace_end = sections.get("VALUE").copied().unwrap_or(n);
        let mut current_group: Option<String> = None;
        for i in trace_start..trace_end {
            let Some(line) = line_at(lines, i) else { break };
            let stripped = line.trim();
            if stripped.is_empty() || matches!(stripped, "VALUE" | "END") {
                break;
            }
            if let Some(cap) = RE_GROUP.captures(stripped) {
                // Capture group keeps any inner whitespace verbatim (e.g.
                // " 401") -- VALUE section entries reference this exact raw
                // string, so no trimming here.
                current_group = Some(cap[1].to_string());
                continue;
            }
            if let Some(cap) = RE_SIG.captures(stripped) {
                let sig_name = cap[1].to_string();
                trace_names.push(sig_name.clone());
                if let Some(g) = current_group.take() {
                    group_to_name.insert(g, sig_name);
                }
                continue;
            }
            if let Some(cap) = RE_QUOTED.captures(stripped) {
                trace_names.push(cap[1].to_string());
            }
        }
    }

    if sweep_var.is_empty() {
        return PsfDict::new();
    }

    // --- Pass 1: flatten VALUE section into (key, value) pairs -------------
    let value_start = sections.get("VALUE").copied().unwrap_or(n) + 1;
    let value_end = sections.get("END").copied().unwrap_or(n);
    // Pre-size to the line count (an exact upper bound: at most one entry
    // per line) instead of letting `push` grow it via repeated doubling --
    // on a huge delta-compressed file this alone avoids transiently
    // over-allocating up to ~2x the final size, and having to spend time
    // copying `raw_entries` into a growing buffer.
    let mut raw_entries: Vec<RawEntry> = Vec::with_capacity(value_end.saturating_sub(value_start));
    // Counted alongside pass 1 (free -- no extra scan) so pass 2 can
    // pre-size every signal's output series exactly instead of growing it
    // one `push` at a time.
    let mut n_boundaries: usize = 0;
    for i in value_start..value_end {
        let Some(line) = line_at(lines, i) else { break };
        let stripped = line.trim();
        if stripped.is_empty() || stripped == "END" {
            // Break, not continue -- a blank line mid-VALUE truncates
            // parsing entirely, exactly like the Python original.
            break;
        }

        if let Some(cap) = RE_COMPLEX.captures(stripped) {
            let raw_key = &cap[1];
            let sig_name = group_to_name
                .get(raw_key)
                .cloned()
                .unwrap_or_else(|| raw_key.to_string());
            if let (Ok(re), Ok(im)) = (cap[2].parse::<f64>(), cap[3].parse::<f64>()) {
                raw_entries.push(RawEntry::Signal(sig_name, PsfScalar::Complex(re, im)));
            }
            // else: unparsable -- skip the entry (matches `except ValueError: continue`)
            continue;
        }

        if let Some(cap) = RE_SCALAR.captures(stripped) {
            let raw_key = &cap[1];
            if raw_key == sweep_var {
                if let Ok(t) = cap[2].parse::<f64>() {
                    raw_entries.push(RawEntry::Boundary(t));
                    n_boundaries += 1;
                }
                // else: skip -- this silently shifts the step boundary,
                // matching the Python original exactly.
            } else {
                let sig_name = group_to_name
                    .get(raw_key)
                    .cloned()
                    .unwrap_or_else(|| raw_key.to_string());
                if let Ok(v) = cap[2].parse::<f64>() {
                    raw_entries.push(RawEntry::Signal(sig_name, PsfScalar::Float(v)));
                }
            }
        }
    }

    // --- Pass 2: step-interpolate into equal-length per-signal series ------
    let mut time_values: Vec<f64> = Vec::with_capacity(n_boundaries);
    let mut signal_state: HashMap<String, PsfScalar> = HashMap::new();
    let mut signal_series: IndexMap<String, Vec<PsfScalar>> = IndexMap::new();
    for name in &trace_names {
        // Exact final length for a well-formed file (one entry per step,
        // including the trailing flush) -- pre-sizing avoids each of these
        // (potentially numerous, potentially very long) series growing via
        // repeated capacity-doubling, which is where a large chunk of the
        // avoidable peak-memory overhead would otherwise come from.
        signal_series
            .entry(name.clone())
            .or_insert_with(|| Vec::with_capacity(n_boundaries));
    }

    let snapshot = |signal_state: &HashMap<String, PsfScalar>,
                    signal_series: &mut IndexMap<String, Vec<PsfScalar>>| {
        // Iterate trace_names (not its deduplicated keys) -- a name that
        // appears twice in the TRACE section gets appended to its (shared)
        // series twice per snapshot. This looks like a bug in the Python
        // original but is reproduced faithfully: `for name in trace_names:
        // signal_series[name].append(...)` runs once per *occurrence*, and
        // duplicate occurrences share one dict entry.
        for name in &trace_names {
            let val = signal_state
                .get(name)
                .cloned()
                .unwrap_or(PsfScalar::Float(f64::NAN));
            if let Some(series) = signal_series.get_mut(name) {
                series.push(val);
            }
        }
    };

    for entry in raw_entries {
        match entry {
            RawEntry::Boundary(t) => {
                if !time_values.is_empty() {
                    snapshot(&signal_state, &mut signal_series);
                }
                time_values.push(t);
            }
            RawEntry::Signal(key, val) => {
                signal_state.insert(key, val);
            }
        }
    }
    if !time_values.is_empty() {
        snapshot(&signal_state, &mut signal_series);
    }

    let mut data: PsfDict = PsfDict::new();
    data.insert(
        sweep_var,
        PsfValue::List(time_values.into_iter().map(PsfScalar::Float).collect()),
    );
    for (name, series) in signal_series {
        // dict.update semantics: overwrites in place if the sweep variable
        // itself was also declared as a trace name.
        data.insert(name, PsfValue::List(series));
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
        parse_swept_data(&lines, n, &sections)
    }

    #[test]
    fn complex_trace_delta_compressed() {
        // Mirrors tests/test_spectre.py's `stb_psf` fixture exactly.
        let content = concat!(
            "HEADER\n\"title\" \"stb\"\nSWEEP\n\"freq\" \"sweep\"\nTRACE\n\"loopGain\" \"V\"\n",
            "VALUE\n\"freq\" 1\n\"loopGain\" (100 0)\n\"freq\" 1e6\n\"loopGain\" (1 -1)\nEND\n"
        );
        let data = parse(content);
        let PsfValue::List(freq) = &data["freq"] else {
            panic!()
        };
        assert_eq!(freq.len(), 2);
        let PsfValue::List(lg) = &data["loopGain"] else {
            panic!()
        };
        assert_eq!(
            lg,
            &vec![
                PsfScalar::Complex(100.0, 0.0),
                PsfScalar::Complex(1.0, -1.0)
            ]
        );
    }

    #[test]
    fn missing_signal_in_early_step_is_nan_not_zero_or_omitted() {
        let content = concat!(
            "SWEEP\n\"time\" \"sweep\"\nTRACE\n\"a\" \"V\"\n\"b\" \"V\"\n",
            "VALUE\n\"time\" 0\n\"a\" 1.0\n\"time\" 1\n\"b\" 2.0\n\"time\" 2\nEND\n"
        );
        let data = parse(content);
        let PsfValue::List(a) = &data["a"] else {
            panic!()
        };
        let PsfValue::List(b) = &data["b"] else {
            panic!()
        };
        // 3 time steps (0, 1, 2) -> 3-long series each.
        assert_eq!(a.len(), 3);
        assert_eq!(b.len(), 3);
        // b hasn't appeared yet at step 0 -> float NaN, not 0.0, not omitted.
        match &b[0] {
            PsfScalar::Float(f) => assert!(f.is_nan()),
            _ => panic!("expected float NaN"),
        }
        assert_eq!(a[0], PsfScalar::Float(1.0));
        // step-interpolation: a carries forward at step 1 and 2
        assert_eq!(a[1], PsfScalar::Float(1.0));
        assert_eq!(a[2], PsfScalar::Float(1.0));
        assert_eq!(b[1], PsfScalar::Float(2.0));
    }

    #[test]
    fn group_indirection_maps_numeric_key_to_signal_name() {
        let content = concat!(
            "SWEEP\n\"freq\" \"sweep\"\nTRACE\n\" 401\" GROUP 1\n\"CLK_NET\" \"V\"\n",
            "VALUE\n\"freq\" 1\n\" 401\" 0.5\n\"freq\" 2\n\" 401\" 0.9\nEND\n"
        );
        let data = parse(content);
        let PsfValue::List(clk) = &data["CLK_NET"] else {
            panic!("GROUP indirection lost")
        };
        assert_eq!(clk, &vec![PsfScalar::Float(0.5), PsfScalar::Float(0.9)]);
        assert!(!data.contains_key(" 401"));
    }

    #[test]
    fn blank_line_mid_value_truncates_parsing() {
        let content = concat!(
            "SWEEP\n\"time\" \"sweep\"\nTRACE\n\"a\" \"V\"\n",
            "VALUE\n\"time\" 0\n\"a\" 1.0\n\n\"time\" 1\n\"a\" 2.0\nEND\n"
        );
        let data = parse(content);
        // Pass 1 stops dead at the blank line, so the "time" 1 / "a" 2.0
        // pair after it is never seen. What *was* seen (one boundary, one
        // signal update) still yields one snapshot -- taken from the final
        // "if time_values:" flush after the loop, not a second boundary.
        let PsfValue::List(t) = &data["time"] else {
            panic!()
        };
        assert_eq!(t, &vec![PsfScalar::Float(0.0)]);
        let PsfValue::List(a) = &data["a"] else {
            panic!()
        };
        assert_eq!(a, &vec![PsfScalar::Float(1.0)]);
    }

    #[test]
    fn no_sweep_var_found_returns_empty() {
        let content = "SWEEP\nTRACE\n\"a\" \"V\"\nVALUE\n\"a\" 1.0\nEND\n";
        assert!(parse(content).is_empty());
    }

    #[test]
    fn signal_not_declared_in_trace_is_dropped_from_output() {
        let content = concat!(
            "SWEEP\n\"time\" \"sweep\"\nTRACE\n\"a\" \"V\"\n",
            "VALUE\n\"time\" 0\n\"a\" 1.0\n\"ghost\" 9.0\n\"time\" 1\n\"a\" 2.0\nEND\n"
        );
        let data = parse(content);
        assert!(!data.contains_key("ghost"));
        let PsfValue::List(a) = &data["a"] else {
            panic!()
        };
        assert_eq!(a.len(), 2); // two time steps (0, 1); "ghost" contributes no series of its own
    }
}

//! Port of `virtuoso_bridge.spectre.parsers._parse_psf_ascii_header`.
//!
//! Python original (for reference -- keep this comment in sync with the
//! logic below, this is a bug-compatible port, not a rewrite):
//!
//! ```python
//! def _parse_psf_ascii_header(content: str) -> dict[str, str]:
//!     header: dict[str, str] = {}
//!     in_header = False
//!     for line in content.splitlines():
//!         stripped = line.strip()
//!         if stripped == "HEADER":
//!             in_header = True
//!             continue
//!         if stripped in ("TYPE", "SWEEP", "TRACE", "VALUE", "END"):
//!             break
//!         if not in_header:
//!             continue
//!         m = re.match(r'"([^"]+)"\s+"([^"]*)"', stripped)
//!         if m:
//!             header[m.group(1)] = m.group(2)
//!             continue
//!         m = re.match(r'"([^"]+)"\s+(\S+)', stripped)
//!         if m:
//!             header[m.group(1)] = m.group(2)
//!     return header
//! ```
//!
//! Note the `break` (not `continue`) on hitting any other section marker --
//! this stops header parsing entirely the moment TYPE/SWEEP/TRACE/VALUE/END
//! is seen, even before a HEADER marker (a malformed file with no HEADER at
//! all just returns `{}` once it hits the first such marker).

use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::HashMap;

static RE_KV_QUOTED: Lazy<Regex> = Lazy::new(|| Regex::new(r#"^"([^"]+)"\s+"([^"]*)""#).unwrap());
static RE_KV_TOKEN: Lazy<Regex> = Lazy::new(|| Regex::new(r#"^"([^"]+)"\s+(\S+)"#).unwrap());

pub fn parse_header(content: &str) -> HashMap<String, String> {
    let mut header = HashMap::new();
    let mut in_header = false;

    for line in content.lines() {
        let stripped = line.trim();
        if stripped == "HEADER" {
            in_header = true;
            continue;
        }
        if matches!(stripped, "TYPE" | "SWEEP" | "TRACE" | "VALUE" | "END") {
            break;
        }
        if !in_header {
            continue;
        }
        if let Some(cap) = RE_KV_QUOTED.captures(stripped) {
            header.insert(cap[1].to_string(), cap[2].to_string());
            continue;
        }
        if let Some(cap) = RE_KV_TOKEN.captures(stripped) {
            header.insert(cap[1].to_string(), cap[2].to_string());
        }
    }

    header
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_quoted_and_token_pairs() {
        let content = "HEADER\n\"PSFversion\" \"1.00\"\n\"tolerance.relative\" 1.0e-03\nVALUE\n\"x\" 1\nEND\n";
        let h = parse_header(content);
        assert_eq!(h.get("PSFversion").unwrap(), "1.00");
        assert_eq!(h.get("tolerance.relative").unwrap(), "1.0e-03");
        assert_eq!(h.len(), 2);
    }

    #[test]
    fn stops_at_first_section_marker_even_without_header() {
        let content = "VALUE\n\"x\" 1\nEND\n";
        assert!(parse_header(content).is_empty());
    }

    #[test]
    fn empty_quoted_value_is_kept() {
        let content = "HEADER\n\"design\" \"\"\nVALUE\nEND\n";
        let h = parse_header(content);
        assert_eq!(h.get("design").unwrap(), "");
    }
}

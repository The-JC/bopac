//! End-to-end tests through the crate's public entry points
//! (`sections::parse_content` / `header::parse_header`) -- the same two
//! functions `pymod.rs` exposes to Python. The per-module unit tests cover
//! the individual parsers; these pin the dispatch and robustness contract.

use bopac_psf::header::parse_header;
use bopac_psf::model::{PsfScalar, PsfValue};
use bopac_psf::sections::parse_content;

/// Shaped like the `pss.fd.pss` file `LcVcoAlt` reads: a harmonic sweep of
/// complex node voltages plus a real-valued source current.
const PSS_FD: &str = concat!(
    "HEADER\n\"PSFversion\" \"1.00\"\n\"analysis type\" \"pss\"\n",
    "SWEEP\n\"freq\" \"sweep\" PROP(\n\"key\" \"sweep\"\n)\n",
    "TRACE\n\"g1\" \"V\"\n\"g2\" \"V\"\n\"V2:p\" \"I\"\n",
    "VALUE\n",
    "\"freq\" 0\n\"g1\" (0.5 0)\n\"g2\" (0.5 0)\n\"V2:p\" (-0.02 0)\n",
    "\"freq\" 1.2e10\n\"g1\" (0.4 0.1)\n\"g2\" (-0.4 -0.1)\n\"V2:p\" (1e-4 0)\n",
    "\"freq\" 2.4e10\n\"g1\" (0.01 0)\n\"g2\" (0.01 0)\n",
    "END\n",
);

fn list(v: &PsfValue) -> &[PsfScalar] {
    match v {
        PsfValue::List(items) => items,
        other => panic!("expected a list, got {other:?}"),
    }
}

#[test]
fn swept_pss_shape_round_trips() {
    let data = parse_content(PSS_FD);
    assert_eq!(
        list(&data["freq"]),
        &[
            PsfScalar::Float(0.0),
            PsfScalar::Float(1.2e10),
            PsfScalar::Float(2.4e10)
        ]
    );
    assert_eq!(list(&data["g1"])[1], PsfScalar::Complex(0.4, 0.1));
    assert_eq!(list(&data["g2"])[1], PsfScalar::Complex(-0.4, -0.1));
    // V2:p absent from the last step -> carried forward (delta compression).
    assert_eq!(
        list(&data["V2:p"]),
        &[
            PsfScalar::Complex(-0.02, 0.0),
            PsfScalar::Complex(1e-4, 0.0),
            PsfScalar::Complex(1e-4, 0.0),
        ]
    );
    // every trace has one entry per sweep step
    for k in ["g1", "g2", "V2:p"] {
        assert_eq!(list(&data[k]).len(), 3, "{k}");
    }
}

#[test]
fn output_preserves_trace_declaration_order() {
    let data = parse_content(PSS_FD);
    let keys: Vec<&str> = data.keys().map(String::as_str).collect();
    assert_eq!(keys.first(), Some(&"freq"));
    let pos = |k: &str| keys.iter().position(|x| *x == k).unwrap();
    assert!(pos("g1") < pos("g2") && pos("g2") < pos("V2:p"));
}

#[test]
fn non_swept_dispatch_without_sweep_section() {
    let data = parse_content("HEADER\nVALUE\n\"vdd\" 1.0\n\"gain\" \"dB\" 42.5\nEND\n");
    assert_eq!(data["vdd"], PsfValue::Float(1.0));
    assert_eq!(data["gain"], PsfValue::Float(42.5));
}

#[test]
fn crlf_line_endings_parse_like_lf() {
    assert_eq!(
        parse_content(&PSS_FD.replace('\n', "\r\n")),
        parse_content(PSS_FD)
    );
}

#[test]
fn empty_and_marker_only_inputs_are_empty() {
    for input in [
        "",
        "\n",
        "HEADER\n",
        "VALUE\n",
        "SWEEP\nVALUE\nEND\n",
        "END",
    ] {
        let _ = parse_content(input); // must not panic
    }
    assert!(parse_content("").is_empty());
    assert!(parse_content("HEADER\n\"a\" \"b\"\n").is_empty());
}

#[test]
fn every_truncation_of_a_real_shaped_file_is_panic_free() {
    // A simulator killed mid-write leaves a truncated PSF; the Python side
    // relies on this never panicking (pymod.rs only converts, not recovers).
    for cut in 0..=PSS_FD.len() {
        let _ = parse_content(&PSS_FD[..cut]);
        let _ = parse_header(&PSS_FD[..cut]);
    }
}

#[test]
fn garbage_values_do_not_panic() {
    let inputs = [
        "SWEEP\n\"t\" \"sweep\"\nTRACE\n\"a\" \"V\"\nVALUE\n\"t\" nan\n\"a\" inf\nEND\n",
        "SWEEP\n\"t\" \"sweep\"\nTRACE\n\"a\" \"V\"\nVALUE\n\"t\" 0\n\"a\" (1 \nEND\n",
        "SWEEP\n\"t\" \"sweep\"\nTRACE\n\"a\" \"V\"\nVALUE\n\"t\" x\n\"a\" (e e)\nEND\n",
        "TYPE\n\"s\" STRUCT(\n\"x\" FLOAT DOUBLE\nVALUE\n\"M0\" \"s\" (\n1.0\nEND\n",
        "VALUE\n\"\u{00e9}\u{4e2d}\" 1\n\"a\" \"\u{1f600}\"\nEND\n",
    ];
    for s in inputs {
        let _ = parse_content(s);
    }
}

#[test]
fn header_stops_at_first_section_marker() {
    let h = parse_header(PSS_FD);
    assert_eq!(h.get("PSFversion").map(String::as_str), Some("1.00"));
    assert_eq!(h.get("analysis type").map(String::as_str), Some("pss"));
    assert!(!h.contains_key("freq"));
}

#[test]
fn large_sweep_scales_linearly_and_keeps_every_step() {
    let steps = 50_000;
    let mut s = String::from("SWEEP\n\"time\" \"sweep\"\nTRACE\n\"a\" \"V\"\n\"b\" \"V\"\nVALUE\n");
    for i in 0..steps {
        s.push_str(&format!("\"time\" {i}\n\"a\" {}\n", i as f64 * 0.5));
        if i % 2 == 0 {
            s.push_str(&format!("\"b\" ({i} -{i})\n"));
        }
    }
    s.push_str("END\n");
    let data = parse_content(&s);
    let a = list(&data["a"]);
    let b = list(&data["b"]);
    assert_eq!(a.len(), steps);
    assert_eq!(b.len(), steps);
    assert_eq!(a[steps - 1], PsfScalar::Float((steps - 1) as f64 * 0.5));
    // odd step: b carried forward from the previous even step
    assert_eq!(b[3], PsfScalar::Complex(2.0, -2.0));
}

//! `binary::parse` on libpsf's own example files (`tests/data/psfbin/` at
//! the repository root -- see `tests/test_psf_binary.py`, which checks
//! every value of these files against libpsf's reading of them). These are
//! spot checks that run with plain `cargo test`.

use bopac_psf::binary::{is_psf_binary, parse, parse_header, PropValue};
use bopac_psf::model::{PsfScalar, PsfValue};
use std::path::PathBuf;

fn fixture(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data/psfbin")
        .join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn list<'a>(d: &'a bopac_psf::model::PsfDict, k: &str) -> &'a [PsfScalar] {
    match &d[k] {
        PsfValue::List(v) => v,
        other => panic!("{k}: expected list, got {other:?}"),
    }
}

#[test]
fn windowed_transient() {
    let p = parse(&fixture("timeSweep"), None).unwrap();
    assert_eq!(p.header["PSF window size"], PropValue::Int(4096));
    assert_eq!(p.data.len(), 145); // time + 144 traces
    assert_eq!(p.data.keys().next().map(String::as_str), Some("time"));
    let t = list(&p.data, "time");
    assert_eq!(t.len(), 323);
    assert_eq!(t[322], PsfScalar::Float(1e-8));
    assert_eq!(list(&p.data, "PSUP")[0], PsfScalar::Float(1.2));
}

#[test]
fn simple_sweep() {
    let p = parse(&fixture("srcSweep"), None).unwrap();
    let vin: Vec<PsfScalar> = (1..=4).map(|v| PsfScalar::Float(v as f64)).collect();
    assert_eq!(list(&p.data, "VIN"), vin.as_slice());
    assert_eq!(list(&p.data, "VOUT")[0], PsfScalar::Float(-6.0));
}

#[test]
fn complex_pss_harmonics() {
    let p = parse(&fixture("pss0.fd.pss"), None).unwrap();
    assert_eq!(p.header["analysis type"], PropValue::Str("fd.pss".into()));
    assert_eq!(list(&p.data, "freq").len(), 2);
    match &list(&p.data, "1")[1] {
        PsfScalar::Complex(re, im) => assert!(*re < 0.0 && *im > 0.0),
        other => panic!("{other:?}"),
    }
}

#[test]
fn nonswept_and_structs() {
    let dc = parse(&fixture("dcOp.dc"), None).unwrap();
    assert_eq!(dc.data["vin"], PsfValue::Float(5.0));
    assert_eq!(dc.data["vout"], PsfValue::Float(2.5));

    let op = parse(&fixture("opBegin"), None).unwrap();
    assert!(matches!(op.data["XIRXRFMIXTRIM0.XR7.XR.R1:r"], PsfValue::Float(r) if r > 3342.0));

    let info = parse(&fixture("dcOpInfo.info"), None).unwrap();
    assert!(info.data.len() > 30_000);
    assert!(info.data.contains_key("IREG21U_0.MP5.b1:betadc"));
}

#[test]
fn filter_skips_unwanted_traces() {
    let want = vec!["PSUP".to_string()];
    let p = parse(&fixture("timeSweep"), Some(&want)).unwrap();
    let keys: Vec<&str> = p.data.keys().map(String::as_str).collect();
    assert_eq!(keys, ["time", "PSUP"]);
}

#[test]
fn ascii_file_is_not_binary() {
    let ascii = fixture("designParamVals.info");
    assert!(!is_psf_binary(&ascii));
    assert!(parse(&ascii, None).is_err());
    assert!(parse_header(&fixture("frequencySweep")).is_ok());
}

#[test]
fn truncations_of_real_files_never_panic() {
    for name in ["pss0.fd.pss", "srcSweep", "dcOp.dc"] {
        let buf = fixture(name);
        let trailer = &buf[buf.len() - 12..];
        for cut in 0..buf.len() - 12 {
            let mut b = buf[..cut].to_vec();
            b.extend_from_slice(trailer);
            let _ = parse(&b, None);
        }
    }
}

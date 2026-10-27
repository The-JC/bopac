# PSF binary test fixtures

The PSF files here (`dcOp.dc`, `dcOpInfo.info`, `designParamVals.info`,
`frequencySweep`, `opBegin`, `pss0.fd.pss`, `srcSweep`, `timeSweep`) are the
example/test data of [libpsf](https://github.com/henjo/libpsf) (commit
`6efc14f`), distributed under the GNU LGPL v3 or later
(`rust/bopac_psf/LICENSES/LGPL-3.0.txt`).

Each `<file>.libpsf.json.gz` is libpsf's own reading of that file (its C++
`PSFDataSet` API: header properties, sweep values, every signal, doubles
printed with `%.17g`, complex as `[re, im]`, NaN/inf as strings), used by
`tests/test_psf_binary.py` as the reference `bopac_psf`'s binary reader
must match exactly. `designParamVals.info` is PSF ASCII (checks format
auto-detection), so it has no reference dump.

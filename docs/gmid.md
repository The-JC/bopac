# gm/ID device characterization (`bopac.gmid`)

Sweep a single transistor in Spectre across bias / length / corner, store
the operating point as a lookup table, and use it either for hand gm/ID
design or as the sizing backend for a gm/ID-reparameterized `Problem` (see
[problems.md](problems.md)). Mirrors the classic Murmann /
gmIdNeoKit flow.

**Needs a real Spectre + PDK.** Unlike the rest of the test suite, the
characterization step actually runs Spectre — on a machine without it,
`bopac-gmid` can't produce a LUT (the Python API and the notebook still
work fine against LUTs built elsewhere and copied in).

## 1. Describe the device

One YAML per device type in `configs/gmid/`. Copy the template and edit:

```bash
cp configs/gmid/nfet.example.yaml configs/gmid/nfet.yaml
```

Field-by-field reference: [configs.md](configs.md#gmid-characterization-configs-configsgmidyaml).
Real configs are **git-ignored** (PDK-specific); only the `*.example.yaml`
template is committed. The LUT files (`lut/*.h5`) are ignored too — gm/ID
data never goes in git.

## 2. Build the LUT

```bash
uv run bopac-gmid --config configs/gmid/nfet.yaml
```

Writes `lut/nfet.h5` (HDF5 — also readable from MATLAB `h5read`/`h5dump`).

| flag | meaning |
|---|---|
| `--all` | build every non-example config in `configs/gmid/` |
| `--config-dir DIR` | where `--all` looks (default `configs/gmid`) |
| `--dry-run` | print the run plan (how many Spectre jobs) and exit |
| `--workers N` | concurrent Spectre jobs per corner (default 4) |
| `--out DIR` | LUT output directory (default `lut/`) |
| `--keep DIR` | keep every run's netlist, `point.log` and `point.raw/` under `DIR` for inspection |
| `--probe DIR` | run ONE grid point into `DIR` and dump the log and the parsed trace names (debugging a netlist or a PSF key mapping) |

Progress shows as a live bar + table if `rich` is installed, otherwise one
line per run. A build ends with a sanity check (an empty LUT, `id`/`gm`
that never move across the `VGS` sweep, gm/ID exceeding the physical
ceiling, ...) — read its output; a build that "succeeds" but fails the
check has a broken netlist or PSF key mapping, not usable data.

### `L` grid density matters more than it looks

`GmidLut` interpolates **linearly** between adjacent `L` grid points for
every quantity it returns (`id`, `gm`, `gds`, `vth`, ...). A grid that's
sparse exactly where a downstream `Problem`'s `l_<group>` search actually
lands will systematically bias the sizing it proposes — not fail loudly,
just be quietly wrong. Before widening a `Problem`'s `l_<group>` bounds,
check the LUT's own `L` grid actually reaches that far (`GmidLut.load(...).L`)
and is reasonably dense across the range that matters, not just spanning
it at the two endpoints. A good default: log-uniform spacing across the
active range (e.g. ~20 points from 20 nm to 2 µm, ratio ≈1.27 between
points) rather than the coarser, unevenly-spaced grid a first pass tends to
produce — cheap to build (LUT points are pure table lookups downstream, no
simulation cost added later) and meaningfully cuts interpolation error.

## 3. Explore and size

```bash
uv run marimo run --headless -p 2719 notebooks/gmid.py    # read-only app
uv run marimo edit --headless -p 2719 notebooks/gmid.py   # to add charts
```

Port 2719 keeps it clear of `analyze.py` (2718, see the root README) so
both can run at once; add `-L 2719:localhost:2719` to the SSH tunnel.

- **Charts** — pick one or more LUTs, then the standard gm/ID plots
  (`gm/ID vs ID/W`, `fT vs gm/ID`, `gm/gds vs gm/ID`, `gm/ID vs VGS`) with L
  as the curve family and VDS / VSB / corner / temp selectors.
- **Sizing helper** — load an n-type and a p-type LUT, set per-role gm/ID
  targets plus bias current, load cap and gain/GBW targets; it returns each
  device's W, L, gm, ID, and a first-order gain/GBW/headroom check.

## 4. Use a LUT from Python

```python
from bopac.gmid import GmidLut

lut = GmidLut.load("lut/nfet.h5")

# size a device: given a target gm/ID and operating point -> design quantities
d = lut.by_gmid(gm_id=15.0, L=28e-9, vds=0.4)
w = i_d_target / d["id_w"]          # d also has ft, gm_gds, gm_cgd, vdsat, vov, ...

# raw operating-point lookup at an explicit bias
op = lut.lookup(L=28e-9, vds=0.4, vgs=0.5)     # id, gm, gds, cgg, ...

# one chart curve
gmid, idw = lut.grid("id_w", vs="gmid", L=28e-9, vds=0.4)
```

`by_gmid`'s return also flags `oob` (the query landed outside the LUT's
own bias/length range — clipped, not extrapolated) and `ill_conditioned`
(near a region where the gm/ID-vs-VGS curve isn't safely invertible). A
`Problem` that derives sizing from `by_gmid` (like a gm/ID-reparameterized circuit) tracks
both as per-trial diagnostics — worth checking if a campaign's incumbent
sizing looks physically implausible.

## More detail

The characterization netlist (`bopac/gmid/netlists/mos_tb.scs`), the PSF key-name mapping (`bopac/gmid/sweep.py`)
and the LUT file layout (`bopac/gmid/lut.py`) are documented in the module docstrings of `bopac.gmid`.

"""gm/ID design-chart explorer + 5T-OTA sizing helper (marimo).

    uv run marimo edit --headless notebooks/gmid.py     # develop
    uv run marimo run  --headless notebooks/gmid.py     # read-only app (tunnel the port)

Read-only over the LUTs `bopac-gmid` builds under `lut/*.h5`. This app never
characterizes -- run `bopac-gmid --config configs/gmid/<model>.yaml` first.

Section 1 draws the standard gm/ID charts (gm/ID vs ID/W, fT vs gm/ID,
gm/gds vs gm/ID, gm/ID vs VGS) with L as the curve family. Section 2 sizes a
single-stage 5T OTA from per-role gm/ID targets using `GmidLut.by_gmid`.
"""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import math
    import re
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go

    from bopac.gmid import GmidLut

    _SI = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3,
           "": 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}

    def si_parse(s: str) -> float:
        """'1p' -> 1e-12, '20u' -> 2e-5, '100M' -> 1e8. Raises on junk."""
        m = re.fullmatch(
            r"\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*([fpnuµmkKMGT]?)\s*", s or ""
        )
        if not m:
            raise ValueError(f"can't read {s!r} as a number (try e.g. 1p, 20u, 100M)")
        return float(m.group(1)) * _SI[m.group(2)]

    def si_fmt(x: float, unit: str = "") -> str:
        """1.4e9 -> '1.4 GHz'."""
        if not math.isfinite(x) or x == 0:
            return f"{x:g} {unit}".strip()
        e = max(-15, min(12, math.floor(math.log10(abs(x)) / 3) * 3))
        pfx = {-15: "f", -12: "p", -9: "n", -6: "µ", -3: "m",
               0: "", 3: "k", 6: "M", 9: "G", 12: "T"}[e]
        return f"{x / 10**e:.4g} {pfx}{unit}"

    return GmidLut, Path, go, math, mo, np, si_fmt, si_parse


@app.cell
def _(GmidLut, Path, mo):
    lut_paths = sorted(Path("lut").glob("*.h5"))
    luts = {p.stem: GmidLut.load(p) for p in lut_paths}

    header = mo.md("# bopac — gm/ID design charts") if luts else mo.md(
        "**No LUTs under `lut/`.** Build one first:\n\n"
        "```\nbopac-gmid --config configs/gmid/nfet.yaml\n```"
    )
    picker = mo.ui.multiselect(
        options=list(luts), value=list(luts)[:2], label="LUTs"
    )
    mo.vstack([header, picker])
    return luts, picker


@app.cell
def _(luts, mo, picker):
    mo.stop(not picker.value, mo.md("_select at least one LUT above._"))
    sel = {name: luts[name] for name in picker.value}
    ref = next(iter(sel.values()))

    chart = mo.ui.dropdown(
        ["gm/ID vs ID/W", "fT vs gm/ID", "gm/gds vs gm/ID", "gm/ID vs VGS"],
        value="gm/ID vs ID/W",
        label="chart",
    )
    _vlo, _vhi = float(ref.vds.min()), float(ref.vds.max())
    vds = mo.ui.slider(
        start=_vlo, stop=_vhi,
        value=float(ref.vds[len(ref.vds) // 2]),
        step=(_vhi - _vlo) / max(1, len(ref.vds) - 1) or 0.05,
        label="VDS (V)", show_value=True,
    )
    vsb = mo.ui.dropdown(
        [str(v) for v in ref.vsb], value=str(ref.vsb[0]), label="VSB (V)"
    )
    corner = mo.ui.dropdown(
        [str(c) for c in ref.corner], value=str(ref.corner[0]), label="corner"
    )
    temp = mo.ui.dropdown(
        [str(t) for t in ref.temp], value=str(ref.temp[0]), label="temp (C)"
    )
    mo.hstack([chart, vds, vsb, corner, temp], justify="start")
    return chart, corner, sel, temp, vds, vsb


@app.cell
def _(chart, corner, go, mo, np, sel, temp, vds, vsb):
    _spec = {
        "gm/ID vs ID/W": ("id_w", "gmid", "ID/W (A/m)", "gm/ID (1/V)", True, False),
        "fT vs gm/ID": ("ft", "gmid", "gm/ID (1/V)", "fT (Hz)", False, True),
        "gm/gds vs gm/ID": ("gm_gds", "gmid", "gm/ID (1/V)", "gm/gds", False, True),
        "gm/ID vs VGS": ("gmid", "vgs", "VGS (V)", "gm/ID (1/V)", False, False),
    }
    y_key, vs, xlab, ylab, logx, logy = _spec[chart.value]

    fig = go.Figure()
    for name, lut in sel.items():
        for length in lut.L:
            try:
                x, y = lut.grid(
                    y_key, vs=vs, L=float(length), vds=vds.value,
                    vsb=float(vsb.value), corner=corner.value, temp=float(temp.value),
                )
            except (KeyError, ValueError):
                continue
            if vs == "gmid" and y_key == "id_w":
                x, y = y, x  # gm/ID on the y-axis, ID/W on the x-axis
            fig.add_scatter(
                x=np.asarray(x), y=np.asarray(y), mode="lines",
                name=f"{name} L={length * 1e9:.0f}n",
            )
    fig.update_layout(
        xaxis_title=xlab, yaxis_title=ylab,
        xaxis_type="log" if logx else "linear",
        yaxis_type="log" if logy else "linear",
        legend_title="device / L", height=520,
    )
    mo.ui.plotly(fig)
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## 5T-OTA sizing helper

        First-order hand sizing of the single-stage 5T OTA (NMOS input pair,
        PMOS mirror load, NMOS tail). Needs an n-type and a p-type LUT loaded
        above. Estimates use ``GmidLut.by_gmid`` at the assumed per-role VDS.
        """
    )


@app.cell
def _(mo, sel):
    n_luts = {k: v for k, v in sel.items() if v.type == "n"}
    p_luts = {k: v for k, v in sel.items() if v.type == "p"}
    ready = bool(n_luts) and bool(p_luts)
    _note = mo.md("") if ready else mo.callout(
        mo.md("Load an **n-type** and a **p-type** LUT above to use the sizing helper."),
        kind="warn",
    )
    mo.vstack([_note])
    return n_luts, p_luts, ready


@app.cell
def _(mo, n_luts, p_luts, ready):
    mo.stop(not ready)

    vdd = mo.ui.number(0.3, 2.0, value=0.8, step=0.05, label="VDD (V)")
    cl = mo.ui.text(value="1p", label="CL")               # SI: 500f, 1p, 2.2p
    itail = mo.ui.text(value="20u", label="Itail")         # SI: 5u, 20u, 1m
    gbw_t = mo.ui.text(value="100M", label="target GBW")   # SI: 50M, 1G
    gain_t = mo.ui.number(10.0, 80.0, value=40.0, step=1.0, label="target A0 (dB)")

    gmid_in = mo.ui.slider(3.0, 25.0, value=15.0, step=0.5, label="gm/ID input", show_value=True)
    gmid_mir = mo.ui.slider(3.0, 25.0, value=10.0, step=0.5, label="gm/ID mirror", show_value=True)
    gmid_tail = mo.ui.slider(3.0, 25.0, value=8.0, step=0.5, label="gm/ID tail", show_value=True)

    _l_n = [str(v) for v in next(iter(n_luts.values())).L]
    _l_p = [str(v) for v in next(iter(p_luts.values())).L]
    _dn = _l_n[min(2, len(_l_n) - 1)]
    _dp = _l_p[min(2, len(_l_p) - 1)]
    l_in = mo.ui.dropdown(_l_n, value=_dn, label="L input (m)")
    l_mir = mo.ui.dropdown(_l_p, value=_dp, label="L mirror (m)")
    l_tail = mo.ui.dropdown(_l_n, value=_dn, label="L tail (m)")
    vds_frac = mo.ui.slider(
        0.2, 0.5, value=0.33, step=0.01, label="assumed VDS / VDD", show_value=True
    )

    mo.vstack([
        mo.hstack([vdd, cl, itail, gbw_t, gain_t], justify="start"),
        mo.hstack([gmid_in, gmid_mir, gmid_tail], justify="start"),
        mo.hstack([l_in, l_mir, l_tail, vds_frac], justify="start"),
    ])
    return (
        cl, gain_t, gbw_t, gmid_in, gmid_mir, gmid_tail, itail,
        l_in, l_mir, l_tail, vdd, vds_frac,
    )


@app.cell
def _(
    cl, gain_t, gbw_t, gmid_in, gmid_mir, gmid_tail, itail, l_in, l_mir, l_tail,
    math, mo, n_luts, p_luts, si_fmt, si_parse, vdd, vds_frac,
):
    _err = None
    try:
        cl_f = si_parse(cl.value)
        itail_f = si_parse(itail.value)
        gbw_target = si_parse(gbw_t.value)
    except ValueError as _e:
        _err = str(_e)
    mo.stop(_err is not None, mo.callout(mo.md(f"**{_err}**"), kind="danger"))

    n_lut = next(iter(n_luts.values()))
    p_lut = next(iter(p_luts.values()))
    l_ni = float(l_in.value)
    l_p = float(l_mir.value)
    l_nt = float(l_tail.value)
    vds_a = vds_frac.value * vdd.value

    id_pair = itail_f / 2.0

    inp = n_lut.by_gmid(gmid_in.value, L=l_ni, vds=vds_a)
    mir = p_lut.by_gmid(gmid_mir.value, L=l_p, vds=vds_a)
    tail = n_lut.by_gmid(gmid_tail.value, L=l_nt, vds=vds_a)

    def _row(role, op, idd, gm_id, length):
        gm = gm_id * idd
        width = idd / op["id_w"] if op["id_w"] else float("nan")
        return {
            "role": role, "W": si_fmt(width, "m"), "L": si_fmt(length, "m"),
            "ID": si_fmt(idd, "A"), "gm": si_fmt(gm, "S"),
            "gm/ID": gm_id, "Vdsat": si_fmt(abs(op["vdsat"]), "V"),
            "VGS": si_fmt(abs(op["vgs"]), "V"), "oob": bool(op["oob"]),
        }

    rows = [
        _row("input", inp, id_pair, gmid_in.value, l_ni),
        _row("mirror", mir, id_pair, gmid_mir.value, l_p),
        _row("tail", tail, itail_f, gmid_tail.value, l_nt),
    ]

    gm1 = gmid_in.value * id_pair
    gds1 = gm1 / inp["gm_gds"] if inp["gm_gds"] else 0.0
    gm3 = gmid_mir.value * id_pair
    gds3 = gm3 / mir["gm_gds"] if mir["gm_gds"] else 0.0
    a0 = gm1 / (gds1 + gds3) if (gds1 + gds3) > 0 else float("nan")
    a0_db = 20 * math.log10(a0) if a0 == a0 and a0 > 0 else float("nan")
    gbw = gm1 / (2 * math.pi * cl_f)
    headroom = vdd.value - (abs(tail["vdsat"]) + abs(inp["vdsat"]) + abs(mir["vdsat"]))

    def _flag(ok):
        return "  [ok]" if ok else "  [check]"

    checks = [
        f"- **GBW** ~ {si_fmt(gbw, 'Hz')}  (target {si_fmt(gbw_target, 'Hz')})"
        + _flag(gbw >= gbw_target),
        f"- **A0** ~ {a0_db:,.1f} dB  (target {gain_t.value:.0f} dB)"
        + _flag(a0_db >= gain_t.value),
        f"- **stack headroom** VDD - sum(Vdsat) ~ {si_fmt(headroom, 'V')}"
        + _flag(headroom > 0.05),
        (f"- **CL** {si_fmt(cl_f, 'F')} · **Itail** {si_fmt(itail_f, 'A')} · "
         f"assumed per-device VDS = {si_fmt(vds_a, 'V')}"),
    ]
    if any(r["oob"] for r in rows):
        checks.append("- [check] a gm/ID target is outside the LUT range (result clipped)")

    mo.vstack([
        mo.ui.table(rows, selection=None, label="sized devices"),
        mo.md("\n".join(checks)),
    ])
    return


if __name__ == "__main__":
    app.run()

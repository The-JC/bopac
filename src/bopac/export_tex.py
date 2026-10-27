"""Export the board's Plotly figures as native LaTeX (pgfplots) for a thesis.

The figures are *not* rebuilt: the Plotly figure `bopac.analysis` produces is
converted trace by trace, so the TeX plot is exactly what the board shows,
with every piece of text, the size, colours and line styles editable:

    fig = analysis.convergence_by_batch(runs)
    files = export_figure(fig, "conv", title="Convergence", labels={"bo": "BO (LogEI)"})
    write_files(files, "thesis/fig")          # conv.tex + conv-00.dat, ...

`conv.tex` is a `tikzpicture` fragment to `\\input` inside a `figure` (or a
complete `standalone` document with `standalone=True`). It only uses
pgfplots 1.5 features, plus the `groupplots` library for multi-row figures.
Supported: line/marker (`scatter`) traces incl. step lines and `fill="toself"`
bands, linear/log axes with ranges, line and rectangle shapes (survey marker,
reference lines), subplot grids. Anything else (bars, boxes, heatmaps, ...)
raises `UnsupportedFigureError` instead of producing a wrong plot.

Text taken from the figure is escaped; text you pass in (`title`, `labels`,
axis labels, `caption`) is LaTeX and used verbatim, so `$f_\\mathrm{GBW}$` works.
"""

from __future__ import annotations

import io
import math
import os
import re
import shlex
import sys
import warnings
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go

from bopac import analysis

__all__ = [
    "EXPORTABLE", "PALETTES", "TexOptions", "UnsupportedFigureError", "build_figure",
    "export_figure", "figure_to_pgfplots", "parse_run_names", "write_files", "zip_bytes",
]


class UnsupportedFigureError(ValueError):
    """The figure holds something that has no faithful pgfplots equivalent."""


#: named palettes; "dashboard" keeps the colours of the Plotly figure
PALETTES: dict[str, tuple[str, ...] | None] = {
    "dashboard": None,
    # Okabe-Ito, distinguishable under the common colour-vision deficiencies
    "colorblind": ("0072B2", "D55E00", "009E73", "CC79A7", "E69F00", "56B4E9", "000000",
                   "F0E442"),
    "grayscale": ("000000", "666666", "999999", "B3B3B3", "4D4D4D", "808080"),
}

_PGF_DASH = {
    "solid": None,
    "dot": "dotted",
    "dash": "dashed",
    "longdash": "dash pattern=on 8pt off 3pt",
    "dashdot": "dash pattern=on 5pt off 2pt on 1pt off 2pt",
    "longdashdot": "dash pattern=on 8pt off 2pt on 1pt off 2pt",
}
_DASH_CYCLE = ("solid", "dash", "dot", "dashdot", "longdash", "longdashdot")
_MARKS = {"circle": "*", "square": "square*", "diamond": "diamond*", "triangle-up": "triangle*",
          "x": "x", "cross": "+", "star": "star", "circle-open": "o", "square-open": "square",
          "diamond-open": "diamond", "triangle-up-open": "triangle"}
_CSS = {"black": "000000", "white": "ffffff", "red": "ff0000", "green": "008000",
        "blue": "0000ff", "gray": "808080", "grey": "808080", "orange": "ffa500",
        "purple": "800080", "cyan": "00ffff", "magenta": "ff00ff", "yellow": "ffff00",
        "brown": "a52a2a", "pink": "ffc0cb"}
_PLOTLY_COLORWAY = ("#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3",
                    "#FF6692", "#B6E880", "#FF97FF", "#FECB52")
_LEGEND_SUFFIX = re.compile(r"\s+\(n = \d+\)$")

_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}
#: figure text is UTF-8 (+-, <=, micro, ...); pdflatex without inputenc needs these as macros
_UNICODE = {
    "\u00b1": r"$\pm$", "\u2264": r"$\leq$", "\u2265": r"$\geq$", "\u00b7": r"$\cdot$",
    "\u00d7": r"$\times$", "\u00b5": r"$\mu$", "\u03bc": r"$\mu$", "\u03c3": r"$\sigma$",
    "\u0394": r"$\Delta$", "\u2192": r"$\to$", "\u2013": "--", "\u2014": "---",
    "\u2212": "-", "\u2026": r"\ldots{}", "\u00b0": r"$^\circ$", "\u03a9": r"$\Omega$",
    "\u03b1": r"$\alpha$", "\u03b2": r"$\beta$", "\u03b3": r"$\gamma$",
    "\u03bb": r"$\lambda$", "\u03c1": r"$\rho$",
}


@dataclass(frozen=True)
class TexOptions:
    """Everything that can be changed about the exported figure. `None` keeps
    what the Plotly figure has. LaTeX strings (`title`, `xlabel`, `labels`, ...)
    are used verbatim."""

    title: str | None = None            # "" = no title
    xlabel: str | None = None
    ylabel: str | None = None           # every panel of a multi-row figure
    panel_titles: Mapping[int, str] = field(default_factory=dict)   # 1-based panel number
    panel_ylabels: Mapping[int, str] = field(default_factory=dict)
    #: trace / legendgroup / batch name -> legend text. A key matching a
    #: legendgroup (or the name without its "(n = k)" suffix) keeps the suffix.
    labels: Mapping[str, str] = field(default_factory=dict)
    #: None = "north east" (single panel) / only panels with 2+ entries (multi-row);
    #: "none", "below", or any pgfplots `legend pos` value
    legend: str | None = None
    width: str | None = None            # e.g. "12cm", "0.9\\linewidth"
    height: str | None = None           # of the plot; of each panel in a multi-row figure
    palette: str | Sequence[str] = "dashboard"   # a PALETTES key or hex colours
    dashes: str = "keep"                # "keep" or "cycle" (one dash style per colour)
    line_width: float | None = None     # pt; None = Plotly width * 0.5
    marker_size: float | None = None    # pt radius; None = from Plotly
    font_size: str | None = None        # "small", "footnotesize", ...
    xlog: bool | None = None
    ylog: bool | None = None
    grid: bool = True
    bands: bool = True                  # the min-max (fill) bands
    survey: bool = True                 # the dotted survey line + its label
    data: str = "file"                  # "file" (.dat tables) or "inline"
    data_prefix: str = ""               # path of the .dat files as seen from the main .tex
    standalone: bool = False            # a complete document instead of a fragment
    caption: str | None = None          # wraps the picture in a figure environment
    fig_label: str | None = None
    placement: str = "htbp"
    axis_options: Sequence[str] = ()    # extra pgfplots axis keys, e.g. "scaled ticks=false"
    compat: str = "newest"              # \pgfplotsset{compat=...} of the standalone document
    #: dashboard compare link written to the header as `% Source:`; None = no link
    source_url: str | None = None
    yscale: float | None = None         # y data are multiplied by this (unit prefix of the label)
    #: option fields whose value was filled in automatically (marked in the header)
    auto: frozenset[str] = frozenset()
    #: extra `key: value` lines for the header (figure, metric, runs, command, ...)
    provenance: Mapping[str, str] = field(default_factory=dict)


# ----------------------------------------------------------------- helpers

def _tex(text: object) -> str:
    """Escape text that came from a figure (run names contain `_`, ...)."""
    s = re.sub(r"<br\s*/?>", " ", str(text))
    s = re.sub(r"</?[a-zA-Z][^>]*>", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return "".join(_ESCAPES.get(c) or _UNICODE.get(c, c) for c in s)


def _num(v: float) -> str:
    if not math.isfinite(v):
        return "nan"
    return f"{v:.9g}"


def _parse_color(c: object) -> tuple[str, float | None]:
    """`"#RRGGBB"`, `rgb()`, `rgba()` or a basic name -> (hex without `#`, alpha or None)."""
    s = str(c).strip().lower()
    if s in _CSS:
        return _CSS[s], None
    if m := re.fullmatch(r"#?([0-9a-f]{6})", s):
        return m.group(1).upper(), None
    if m := re.fullmatch(r"#([0-9a-f]{3})", s):
        return "".join(ch * 2 for ch in m.group(1)).upper(), None
    if m := re.fullmatch(r"rgba?\(([^)]*)\)", s):
        parts = [p.strip() for p in m.group(1).split(",")]
        if len(parts) in (3, 4):
            try:
                r, g, b = (int(float(p)) for p in parts[:3])
                alpha = float(parts[3]) if len(parts) == 4 else None
            except ValueError:
                pass
            else:
                return f"{r:02X}{g:02X}{b:02X}", alpha
    raise UnsupportedFigureError(f"colour {c!r} cannot be converted")


def _axis_key(axis_id: str) -> str:
    return "xaxis" + axis_id[1:] if axis_id[0] == "x" else "yaxis" + axis_id[1:]


def _floats(values: Any, what: str) -> np.ndarray:
    if values is None:
        return np.array([], dtype=float)
    try:
        arr = np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError) as e:
        raise UnsupportedFigureError(
            f"{what} holds non-numeric values (categorical or date axis)") from e
    return arr


@dataclass
class _Panel:
    xid: str
    yid: str
    traces: list[tuple[int, Any]] = field(default_factory=list)   # (index in fig.data, trace)
    row: int = 0
    col: int = 0
    xlog: bool = False
    ylog: bool = False
    xrange: tuple[float, float] | None = None
    yrange: tuple[float, float] | None = None
    title: str | None = None
    xlabel: str | None = None
    ylabel: str | None = None


class _Converter:
    def __init__(self, fig: go.Figure, name: str, opts: TexOptions):
        self.opts = opts
        self.name = name
        self.fig = self._filtered(fig)
        self.files: dict[str, str] = {}
        self.colors: dict[str, str] = {}            # hex -> LaTeX colour name
        self._src_colors: dict[str, int] = {}       # source hex -> first-seen index
        self._palette = self._resolve_palette(opts.palette)
        self._used_labels: set[str] = set()
        self._ntable = 0
        self.panels = self._build_panels()
        self._index_colors()

    # ---- preparation
    def _filtered(self, fig: go.Figure) -> go.Figure:
        fig = go.Figure(fig)
        if not self.opts.survey:
            fig.layout.shapes = tuple(
                s for s in fig.layout.shapes if s.line.color != analysis.SURVEY_LINE)
            fig.layout.annotations = tuple(
                a for a in fig.layout.annotations if not str(a.text).startswith("survey"))
        return fig

    @staticmethod
    def _resolve_palette(p: str | Sequence[str]) -> tuple[str, ...] | None:
        if isinstance(p, str):
            if p not in PALETTES:
                raise ValueError(f"unknown palette {p!r}; choose from {sorted(PALETTES)} "
                                 "or pass a list of hex colours")
            return PALETTES[p]
        return tuple(_parse_color(c)[0] for c in p)

    def _build_panels(self) -> list[_Panel]:
        fig = self.fig
        by_axes: dict[tuple[str, str], _Panel] = {}
        for idx, tr in enumerate(fig.data):   # Plotly colours by the overall trace index
            if tr.type not in ("scatter", "scattergl"):
                raise UnsupportedFigureError(
                    f"trace type {tr.type!r} ({tr.name or 'unnamed'}) has no pgfplots "
                    "conversion; supported are line/marker (scatter) traces. Bars, boxes, "
                    "heatmaps and 3D plots are not exported")
            if tr.visible in (False, "legendonly") or (
                    tr.fill == "toself" and not self.opts.bands):
                continue
            key = (tr.xaxis or "x", tr.yaxis or "y")
            by_axes.setdefault(key, _Panel(*key)).traces.append((idx, tr))
        if not by_axes:
            note = "; ".join(str(a.text) for a in fig.layout.annotations)
            raise UnsupportedFigureError(f"figure has no data to plot ({note or 'no traces'})")
        panels = list(by_axes.values())

        def dom(p: _Panel, letter: str) -> tuple[float, float]:
            d = fig.layout[_axis_key(p.xid if letter == "x" else p.yid)].domain
            return (float(d[0]), float(d[1])) if d else (0.0, 1.0)

        tops = sorted({round(dom(p, "y")[1], 3) for p in panels}, reverse=True)
        lefts = sorted({round(dom(p, "x")[0], 3) for p in panels})
        for p in panels:
            p.row = tops.index(round(dom(p, "y")[1], 3))
            p.col = lefts.index(round(dom(p, "x")[0], 3))
        panels.sort(key=lambda p: (p.row, p.col))

        for p in panels:
            xa, ya = fig.layout[_axis_key(p.xid)], fig.layout[_axis_key(p.yid)]
            for ax in (xa, ya):
                if ax.type in ("category", "date", "multicategory"):
                    raise UnsupportedFigureError(f"{ax.type} axes are not exported")
                if ax.overlaying:
                    raise UnsupportedFigureError("overlaid (secondary) axes are not exported")
            p.xlog = (xa.type == "log") if self.opts.xlog is None else self.opts.xlog
            p.ylog = (ya.type == "log") if self.opts.ylog is None else self.opts.ylog
            p.xrange = self._range(xa, was_log=xa.type == "log", now_log=p.xlog)
            p.yrange = self._range(ya, was_log=ya.type == "log", now_log=p.ylog)
            if p.yrange and self.opts.yscale:
                p.yrange = (p.yrange[0] * self.opts.yscale, p.yrange[1] * self.opts.yscale)
            p.xlabel = _tex(xa.title.text) if xa.title.text else None
            p.ylabel = _tex(ya.title.text) if ya.title.text else None
        self._link_x_ranges(panels)
        self._titles(panels, dom)
        return panels

    @staticmethod
    def _range(ax: Any, *, was_log: bool, now_log: bool) -> tuple[float, float] | None:
        r = ax.range
        if not r or ax.autorange is True or r[0] is None or r[1] is None or was_log != now_log:
            return None
        lo, hi = float(r[0]), float(r[1])
        return (10 ** lo, 10 ** hi) if was_log else (lo, hi)

    def _ys(self, v: float) -> float:
        return v * self.opts.yscale if self.opts.yscale else v

    def _link_x_ranges(self, panels: list[_Panel]) -> None:
        """Stacked panels that share an x axis in Plotly (`matches`) get one explicit x range,
        since pgfplots would otherwise scale each panel to its own data."""
        for col in {p.col for p in panels}:
            group = [p for p in panels if p.col == col]
            matched = any(self.fig.layout[_axis_key(p.xid)].matches for p in group)
            if len(group) < 2 or not matched or any(p.xrange for p in group):
                continue
            xs = [x for p in group for _, tr in p.traces
                  for x in _floats(tr.x, "x")[np.isfinite(_floats(tr.x, "x"))]]
            if xs and not any(p.xlog for p in group):
                for p in group:
                    p.xrange = (min(xs), max(xs))

    def _titles(self, panels: list[_Panel], dom: Any) -> None:
        self.main_title: str | None = None
        t = self.fig.layout.title.text
        subs = [a for a in self.fig.layout.annotations
                if a.xref == "paper" and a.yref == "paper" and a.xanchor == "center"
                and len(panels) > 1]
        for a in subs:
            best = min(panels, key=lambda p: abs(dom(p, "y")[1] - float(a.y)))
            if abs(dom(best, "y")[1] - float(a.y)) < 0.05 and best.title is None:
                best.title = _tex(a.text)
        if len(panels) == 1:
            panels[0].title = _tex(t) if t else None
        else:
            self.main_title = _tex(t) if t else None
        o = self.opts
        if o.title is not None:
            if len(panels) == 1:
                panels[0].title = o.title or None
            else:
                self.main_title = o.title or None
        bottom = max(p.row for p in panels)
        for p in panels:
            if o.xlabel is not None and p.row == bottom:
                p.xlabel = o.xlabel
            if o.ylabel is not None:
                p.ylabel = o.ylabel
        for k, p in enumerate(panels, 1):
            if k in o.panel_titles:
                p.title = o.panel_titles[k]
            if k in o.panel_ylabels:
                p.ylabel = o.panel_ylabels[k]

    # ---- colours
    def _trace_color(self, idx: int, tr: Any) -> str:
        c = tr.line.color if tr.line.color is not None else tr.marker.color
        if c is None:
            cw = self.fig.layout.template.layout.colorway or _PLOTLY_COLORWAY
            c = cw[idx % len(cw)]
        if not isinstance(c, str):
            raise UnsupportedFigureError(
                f"trace {tr.name!r} colours points individually (colour scale); not exported")
        return c

    def _index_colors(self) -> None:
        for p in self.panels:
            for idx, tr in p.traces:
                hexc = _parse_color(self._trace_color(idx, tr))[0]
                self._src_colors.setdefault(hexc, len(self._src_colors))
                if tr.fillcolor:
                    fhex = _parse_color(tr.fillcolor)[0]
                    self._src_colors.setdefault(fhex, len(self._src_colors))

    def _color(self, src: str, *, mapped: bool = True) -> str:
        """LaTeX colour name for the source colour `src` (after the palette)."""
        hexc = _parse_color(src)[0]
        if mapped and self._palette:
            hexc = self._palette[self._src_colors.get(hexc, 0) % len(self._palette)]
        return self.colors.setdefault(hexc, f"bpc{len(self.colors) + 1}")

    # ---- legend
    def _legend_text(self, tr: Any) -> str:
        lab = self.opts.labels
        name = str(tr.name)
        if name in lab:
            self._used_labels.add(name)
            return lab[name]
        suffix = _LEGEND_SUFFIX.search(name)
        for key in (tr.legendgroup, _LEGEND_SUFFIX.sub("", name)):
            if key and key in lab:
                self._used_labels.add(key)
                return lab[key] + (f" {suffix.group(0).strip()}" if suffix else "")
        return _tex(name)

    # ---- plots
    def _plot(self, idx: int, tr: Any, legend: bool) -> list[str]:
        o = self.opts
        mode = tr.mode or ("lines+markers" if tr.x is not None and len(tr.x) < 20 else "lines")
        if "text" in mode:
            raise UnsupportedFigureError(f"trace {tr.name!r} draws text labels; not exported")
        if tr.fill not in (None, "none", "toself"):
            raise UnsupportedFigureError(f"fill={tr.fill!r} (trace {tr.name!r}) is not exported")
        if tr.error_x.visible or tr.error_y.visible:
            raise UnsupportedFigureError(f"trace {tr.name!r} has error bars; not exported")
        x, y = _floats(tr.x, "x"), _floats(tr.y, "y")
        if tr.x is None:
            x = np.arange(len(y), dtype=float)
        panel = next(p for p in self.panels if any(t is tr for _, t in p.traces))
        if o.yscale:
            y = y * o.yscale
        if panel.xlog:
            x = np.where(x > 0, x, np.nan)
        if panel.ylog:
            y = np.where(y > 0, y, np.nan)
        base = self._trace_color(idx, tr)
        col = self._color(base)
        opacity = 1.0 if tr.opacity is None else float(tr.opacity)
        opts: list[str] = []
        fill = tr.fill == "toself"
        if fill:
            alpha = _parse_color(tr.fillcolor or base)[1]
            if alpha is None:
                alpha = 1.0 if tr.fillcolor else 0.5   # Plotly: the line colour at 50 %
            opts += [f"fill={self._color(tr.fillcolor or base)}",
                     f"fill opacity={_num(alpha * opacity)}"]
            keep = np.isfinite(x) & np.isfinite(y)
            x, y = x[keep], y[keep]
            width = float(tr.line.width) if tr.line.width is not None else 0.0
            opts.append("draw=none" if width == 0 else f"draw={col}")
        else:
            dash = tr.line.dash or "solid"
            if o.dashes == "cycle" and dash == "solid":
                dash = _DASH_CYCLE[self._src_colors.get(_parse_color(base)[0], 0)
                                   % len(_DASH_CYCLE)]
            if "lines" in mode:
                w = o.line_width if o.line_width is not None else (
                    0.5 * (2.0 if tr.line.width is None else float(tr.line.width)))
                opts += [f"color={col}", f"line width={_num(w)}pt"]
                if _PGF_DASH.get(dash):
                    opts.append(str(_PGF_DASH[dash]))
                elif dash not in _PGF_DASH:
                    opts.append("dashed")
                shape = tr.line.shape
                if shape == "hv":
                    opts.append("const plot mark left")
                elif shape == "vh":
                    opts.append("const plot mark right")
                elif shape == "spline":
                    opts.append("smooth")
                elif shape not in (None, "linear"):
                    raise UnsupportedFigureError(f"line shape {shape!r} is not exported")
            else:
                opts += ["only marks", f"color={col}"]
            if "markers" in mode:
                mk = _MARKS.get(tr.marker.symbol or "circle", "*")
                size = o.marker_size if o.marker_size is not None else (
                    0.75 * 0.5 * (6.0 if tr.marker.size is None else float(tr.marker.size)))
                mo = [f"fill={col}", f"draw={col}", "solid"]
                mop = tr.marker.opacity
                if mop is not None or opacity != 1.0:
                    f = (1.0 if mop is None else float(mop)) * opacity
                    mo += [f"fill opacity={_num(f)}", f"draw opacity={_num(f)}"]
                opts += [f"mark={mk}", f"mark size={_num(size)}pt",
                         "mark options={" + ", ".join(mo) + "}"]
            else:
                opts.append("mark=none")
            if opacity != 1.0 and "lines" in mode:
                opts.append(f"draw opacity={_num(opacity)}")
            if "lines" not in mode:
                keep = np.isfinite(x) & np.isfinite(y)
                x, y = x[keep], y[keep]
        if not legend:
            opts.append("forget plot")
        elif fill:
            opts.append("area legend")
        return [", ".join(opts), *self._data(x, y)]

    def _data(self, x: np.ndarray, y: np.ndarray) -> list[str]:
        """[`coordinates {..}` or `table[..]{file}`] for one trace."""
        if self.opts.data == "inline":
            pts = " ".join(f"({_num(a)},{_num(b)})" for a, b in zip(x, y, strict=True))
            return [f"coordinates {{{pts}}}"]
        fname = f"{self.name}-{self._ntable:02d}.dat"
        self._ntable += 1
        rows = "".join(f"{_num(a)} {_num(b)}\n" for a, b in zip(x, y, strict=True))
        self.files[fname] = "x y\n" + rows
        return [f"table[x=x, y=y] {{{self.opts.data_prefix}{fname}}}"]

    # ---- shapes / annotations
    def _panel_of(self, *refs: str) -> _Panel | None:
        for ref in refs:
            m = re.fullmatch(r"([xy]\d*)(?: domain)?", ref)
            if m:
                for p in self.panels:
                    if m.group(1) in (p.xid, p.yid):
                        return p
        return None

    def _point(self, panel: _Panel, xref: str, x: float, yref: str, y: float) -> str:
        xdom = xref == "paper" or xref.endswith("domain")
        ydom = yref == "paper" or yref.endswith("domain")
        xs = "1" if panel.xlog else "0"
        ys = "1" if panel.ylog else "0"
        xpart = f"rel axis cs:{_num(x)},0" if xdom else f"axis cs:{_num(x)},{ys}"
        ypart = (f"rel axis cs:0,{_num(y)}" if ydom
                 else f"axis cs:{xs},{_num(self._ys(y))}")
        return f"({{{xpart}}}|-{{{ypart}}})"

    def _shape_lines(self, panel: _Panel) -> list[str]:
        out: list[str] = []
        for s in self.fig.layout.shapes:
            if self._panel_of(s.xref or "x", s.yref or "y") is not panel:
                continue
            if s.type not in ("line", "rect"):
                raise UnsupportedFigureError(f"shape type {s.type!r} is not exported")
            xr, yr = s.xref or "x", s.yref or "y"
            p0 = self._point(panel, xr, s.x0, yr, s.y0)
            p1 = self._point(panel, xr, s.x1, yr, s.y1)
            lc = s.line.color or "#444444"
            st = [f"draw={self._color(lc, mapped=False)}",
                  f"line width={_num(0.5 * float(s.line.width or 2.0))}pt"]
            if _PGF_DASH.get(s.line.dash or "solid"):
                st.append(str(_PGF_DASH[s.line.dash]))
            if s.type == "line":
                out.append(f"\\draw[{', '.join(st)}] {p0} -- {p1};")
                continue
            if s.fillcolor:
                a = _parse_color(s.fillcolor)[1]
                op = (1.0 if a is None else a) * (1.0 if s.opacity is None else float(s.opacity))
                st = [f"fill={self._color(s.fillcolor, mapped=False)}",
                      f"fill opacity={_num(op)}", *(["draw=none"] if not s.line.width else st)]
            out.append(f"\\path[{', '.join(st)}] {p0} rectangle {p1};")
        return out

    def _annotation_lines(self, panel: _Panel) -> list[str]:
        out: list[str] = []
        for a in self.fig.layout.annotations:
            xr, yr = a.xref or "paper", a.yref or "paper"
            if xr == "paper" or a.showarrow or self._panel_of(xr, yr) is not panel:
                if xr != "paper" and a.showarrow:
                    warnings.warn(f"annotation {a.text!r} with an arrow is not exported",
                                  stacklevel=3)
                continue
            vert = {"top": "north", "bottom": "south"}.get(a.yanchor or "", "")
            hor = {"left": "west", "right": "east"}.get(a.xanchor or "", "")
            anchor = f"{vert} {hor}".strip() or "center"
            color = self._color(a.font.color or "#8a91a3", mapped=False)
            out.append(f"\\node[anchor={anchor}, inner sep=1pt, font=\\scriptsize, "
                       f"text={color}] at {self._point(panel, xr, a.x, yr, a.y)} "
                       f"{{{_tex(a.text)}}};")
        return out

    # ---- axis environment
    def _axis_opts(self, p: _Panel, multi: bool, last_row: int) -> list[str]:
        o = self.opts
        opts: list[str] = []
        if p.title:
            opts.append(f"title={{{p.title}}}")
        if p.xlabel:
            opts.append(f"xlabel={{{p.xlabel}}}")
        if p.ylabel:
            opts.append(f"ylabel={{{p.ylabel}}}")
        if p.xlog:
            opts.append("xmode=log")
        if p.ylog:
            opts.append("ymode=log")
        for lim, rng in (("x", p.xrange), ("y", p.yrange)):
            if rng:
                opts += [f"{lim}min={_num(rng[0])}", f"{lim}max={_num(rng[1])}"]
        if multi and p.row != last_row and (
                self.fig.layout[_axis_key(p.xid)].showticklabels is False):
            opts.append("xticklabels={}")
        if self._legend_for(p, multi):
            if o.legend == "below":
                opts.append("legend style={at={(0.5,-0.25)}, anchor=north, legend columns=-1}")
            else:
                opts.append(f"legend pos={o.legend or 'north east'}")
        return opts

    def _legend_for(self, p: _Panel, multi: bool) -> bool:
        o = self.opts
        if o.legend == "none":
            return False
        entries = [t for _, t in p.traces if t.showlegend is not False and t.name]
        return bool(entries) and (o.legend is not None or not multi or len(entries) >= 2)

    def _body(self, multi: bool) -> list[str]:
        o = self.opts
        last_row = max(p.row for p in self.panels)
        ncols = max(p.col for p in self.panels) + 1
        common = [f"width={o.width}", f"height={o.height}", "unbounded coords=jump",
                  "legend cell align=left"]
        if o.grid:
            common += ["grid=major", "grid style={gray!25}"]
        if o.font_size:
            common += [f"font=\\{o.font_size}", f"legend style={{font=\\{o.font_size}}}"]
        common += list(o.axis_options)
        by_cell = {(p.row, p.col): p for p in self.panels}
        lines: list[str] = []
        if multi:
            sep = "1.6cm" if any(p.title for p in self.panels) else "0.8cm"
            group = (f"group style={{group size={ncols} by {last_row + 1}, vertical sep={sep}, "
                     "horizontal sep=2cm, group name=plots}")
            lines.append("\\begin{groupplot}[\n  " + ",\n  ".join([group, *common]) + "\n]")
            cells = [(r, c) for r in range(last_row + 1) for c in range(ncols)]
        else:
            cells = [(self.panels[0].row, self.panels[0].col)]
        for cell in cells:
            p = by_cell.get(cell)
            if multi:
                opts = ["group/empty plot"] if p is None else self._axis_opts(p, True, last_row)
                lines.append("\\nextgroupplot[" + ", ".join(opts) + "]")
            elif p is not None:
                lines.append("\\begin{axis}[\n  " + ",\n  ".join(
                    [*common, *self._axis_opts(p, False, last_row)]) + "\n]")
            if p is None:
                continue
            for idx, tr in p.traces:
                legend = self._legend_for(p, multi) and tr.showlegend is not False and bool(tr.name)
                head, data = self._plot(idx, tr, legend)
                tail = " -- cycle;" if tr.fill == "toself" else ";"
                lines.append(f"\\addplot[{head}]\n  {data}{tail}")
                if legend:
                    lines.append(f"\\addlegendentry{{{self._legend_text(tr)}}}")
            lines += self._shape_lines(p) + self._annotation_lines(p)
        if multi:
            lines.append("\\end{groupplot}")
            if self.main_title:
                gap = "2.6em" if any(p.title for p in self.panels if p.row == 0) else "1.2em"
                lines.append(f"\\path (plots c1r1.north west) -- (plots c{ncols}r1.north east)"
                             f" node[midway, above={gap}] {{{self.main_title}}};")
        else:
            lines.append("\\end{axis}")
        return lines

    def unused_labels(self) -> list[str]:
        return sorted(set(self.opts.labels) - self._used_labels)


# ------------------------------------------------------------------ public API

def _comment(text: object) -> str:
    """One TeX comment line: newlines and control characters cannot end the comment."""
    s = str(text).replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\n")
    s = "".join(c if c.isprintable() else " " for c in s)
    return "% " + s + "\n"


def compare_url(names: Sequence[str], results_dir: str | Path | None = None,
                base: str | None = None) -> tuple[str, str]:
    """`(url, note)`: the compare-page link of `names`, built like the board builds it. The board
    serves `results/` on 6006 and `results_synthetic/` on 6007; `base` or `$BOPAC_BOARD_URL`
    override that. With neither and an unrecognised results directory the port is a guess and
    `note` says so."""
    note = ""
    root = base or os.environ.get("BOPAC_BOARD_URL")
    if root:
        root = root.rstrip("/")
    else:
        leaf = Path(results_dir).resolve().name if results_dir else ""
        port = {"results": 6006, "results_synthetic": 6007}.get(leaf)
        root = f"http://127.0.0.1:{port or 6006}"
        if port is None:
            note = ("board port unknown (6006 circuits, 6007 synthetic); set BOPAC_BOARD_URL "
                    "or pass the real link")
    return f"{root}/compare?runs={','.join(names)}", note


def _version_info() -> list[tuple[str, str]]:
    import importlib.metadata
    import subprocess

    out: list[tuple[str, str]] = []
    try:
        out.append(("bopac version", importlib.metadata.version("bopac")))
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                           text=True, timeout=5, check=False, cwd=Path(__file__).parent)
        if r.returncode == 0 and r.stdout.strip():
            out.append(("git commit", r.stdout.strip()))
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def _header(o: TexOptions, name: str) -> str:
    """Provenance comment block: the source link, then every setting as `% key: value`."""
    import datetime

    head = _comment(f"Source: {o.source_url or '(none)'}")
    head += _comment(f"Written by bopac.export_tex (file {name}); re-run instead of editing.")
    palette = o.palette if isinstance(o.palette, str) else ",".join(o.palette)
    cfg: list[tuple[str, object]] = [
        *o.provenance.items(),
        ("title", "(figure's own)" if o.title is None else o.title or "(none)"),
        ("xlabel", o.xlabel), ("ylabel", o.ylabel),
        ("panel titles", dict(o.panel_titles) or None),
        ("panel ylabels", dict(o.panel_ylabels) or None),
        ("labels", "; ".join(f"{k} = {v}" for k, v in o.labels.items()) or None),
        ("legend", o.legend), ("palette", palette), ("dashes", o.dashes),
        ("width", o.width), ("height", o.height), ("line width", o.line_width),
        ("marker size", o.marker_size), ("font size", o.font_size), ("y scale", o.yscale),
        ("xlog", o.xlog), ("ylog", o.ylog), ("grid", o.grid), ("bands", o.bands),
        ("survey marker", o.survey), ("data", o.data), ("data prefix", o.data_prefix),
        ("standalone", o.standalone), ("caption", o.caption), ("figure label", o.fig_label),
        ("axis options", "; ".join(o.axis_options) or None),
        ("created", datetime.datetime.now().astimezone().isoformat(timespec="seconds")),
        *_version_info(),
    ]
    field_of = {"title": "title", "xlabel": "xlabel", "ylabel": "ylabel", "width": "width",
                "height": "height", "xlog": "xlog", "ylog": "ylog", "bands": "bands",
                "survey marker": "survey", "caption": "caption", "figure label": "fig_label",
                "y scale": "yscale"}
    return head + "".join(
        _comment(f"{k}: {v}" + ("  [auto]" if field_of.get(k) in o.auto else ""))
        for k, v in cfg if v is not None)


def _fragment(conv: _Converter) -> tuple[str, bool]:
    multi = len(conv.panels) > 1
    body = conv._body(multi)
    colors = [f"\\definecolor{{{n}}}{{HTML}}{{{h}}}" for h, n in conv.colors.items()]
    inner = "\n".join("  " + ln for ln in [*colors, *"\n".join(body).splitlines()])
    return "\\begin{tikzpicture}\n" + inner + "\n\\end{tikzpicture}\n", multi


def export_figure(fig: go.Figure, name: str = "figure", opts: TexOptions | None = None,
                  **kw: Any) -> dict[str, str]:
    """Convert `fig` to `{filename: text}`: `<name>.tex` plus (with `data="file"`) one
    `<name>-NN.dat` table per trace. Keyword arguments are `TexOptions` fields."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError(f"figure name {name!r}: use letters, digits, '_', '-', '.'")
    o = replace(opts or TexOptions(), **kw)
    if o.data not in ("file", "inline"):
        raise ValueError("data must be 'file' or 'inline'")
    if o.dashes not in ("keep", "cycle"):
        raise ValueError("dashes must be 'keep' or 'cycle'")
    if o.dashes == "keep" and o.palette == "grayscale":
        o = replace(o, dashes="cycle")   # greys alone are hard to tell apart
    conv = _Converter(fig, name, o)
    multi = len(conv.panels) > 1
    o = replace(o, width=o.width or ("12cm" if o.standalone else "0.9\\linewidth"),
                height=o.height or ("3.6cm" if multi else "6.5cm"))
    conv.opts = o
    tikz, multi = _fragment(conv)
    for key in conv.unused_labels():
        warnings.warn(f"label {key!r} matches no legend entry", stacklevel=2)
    uses = ["\\usepackage{pgfplots}", "\\pgfplotsset{compat=1.18}"]
    if multi:
        uses.append("\\usepgfplotslibrary{groupplots}")
    si = "\\si{" in tikz or "\\si{" in (o.caption or "")
    if si:
        uses.append("\\usepackage{siunitx}")
    head = _header(o, name) + "% Preamble: " + "  ".join(uses) + "\n"
    if o.data == "file":
        head += (f"% Data: {o.data_prefix}{name}-NN.dat (path as seen from the main .tex; "
                 "set with --data-prefix)\n")
    if o.standalone:
        pre = ["\\documentclass[border=5pt]{standalone}", "\\usepackage{pgfplots}",
               f"\\pgfplotsset{{compat={o.compat}}}"]
        if multi:
            pre.append("\\usepgfplotslibrary{groupplots}")
        if si:
            pre.append("\\usepackage{siunitx}")
        text = head + "\n".join(pre) + "\n\\begin{document}\n" + tikz + "\\end{document}\n"
    elif o.caption is not None or o.fig_label is not None:
        text = head + (f"\\begin{{figure}}[{o.placement}]\n  \\centering\n"
                       + "".join("  " + ln + "\n" for ln in tikz.splitlines())
                       + (f"  \\caption{{{o.caption}}}\n" if o.caption is not None else "")
                       + (f"  \\label{{{o.fig_label}}}\n" if o.fig_label else "")
                       + "\\end{figure}\n")
    else:
        text = head + tikz
    return {f"{name}.tex": text, **conv.files}


def figure_to_pgfplots(fig: go.Figure, **kw: Any) -> str:
    """The self-contained `tikzpicture` (data inline) for `fig`; keyword arguments are
    `TexOptions` fields."""
    kw.setdefault("data", "inline")
    return export_figure(fig, "figure", **kw)["figure.tex"]


def write_files(files: Mapping[str, str], out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for fname, text in files.items():
        (out / fname).write_text(text, encoding="utf-8")
        paths.append(out / fname)
    return paths


def zip_bytes(files: Mapping[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for fname, text in files.items():
            z.writestr(fname, text)
    return buf.getvalue()


# ------------------------------------------------------------------ runs -> figure

#: analysis functions known to convert; any other `analysis` figure function is still tried
#: (and raises `UnsupportedFigureError` when it holds bars, boxes, heatmaps, ...)
EXPORTABLE = (
    "convergence", "convergence_by_batch", "feasibility", "metric_over_trials_compare",
    "model_uncertainty", "model_uncertainty_compare", "objective_over_time",
)


def parse_run_names(spec: str | Sequence[str]) -> list[str]:
    """`"a,b,c"`, several such strings, or a board compare URL (`.../compare?runs=a,b`)
    -> unique run names in order."""
    from urllib.parse import parse_qs, urlparse

    parts = [spec] if isinstance(spec, str) else list(spec)
    names: list[str] = []
    for part in parts:
        if "runs=" in part:
            part = ",".join(parse_qs(urlparse(part).query).get("runs", []))
        for n in part.split(","):
            if n.strip() and n.strip() not in names:
                names.append(n.strip())
    return names


def load_runs(names: Sequence[str], results_dir: str | Path) -> list[Any]:
    from bopac.board import data

    if not names:
        raise ValueError("no runs given")
    return [data.get_run(n, results_dir) for n in names]


def build_figure(names: Sequence[str], results_dir: str | Path, fn_name: str, *,
                 metric: str | None = None, clip_outliers: bool = False,
                 runs: Sequence[Any] | None = None, **fn_kwargs: Any) -> go.Figure:
    """The board's figure `analysis.<fn_name>` for these runs, built the way the compare page
    builds it (no PNG stamp; optionally the "ignore outliers" clipping)."""
    import inspect

    fn = getattr(analysis, fn_name, None)
    if fn_name.startswith("_") or not callable(fn):
        raise ValueError(f"unknown figure {fn_name!r}; try one of: {', '.join(EXPORTABLE)}")
    runs = list(runs) if runs is not None else load_runs(names, results_dir)
    if metric is not None:
        fn_kwargs["metric"] = metric
    params = list(inspect.signature(fn).parameters)
    with analysis.no_stamp():
        if params and params[0] == "run":
            if len(runs) != 1:
                raise ValueError(f"{fn_name} plots one run; got {len(runs)}")
            fig = fn(runs[0], **fn_kwargs)
        else:
            fig = fn(runs, **fn_kwargs)
    if not isinstance(fig, go.Figure):
        raise TypeError(f"{fn_name} does not return a figure")
    return analysis.clip_outliers(go.Figure(fig)) if clip_outliers else fig


# ------------------------------------------------------------------ CLI

def _pairs(items: Sequence[str], what: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for it in items:
        key, sep, val = it.partition("=")
        if not sep or not key:
            raise SystemExit(f"{what} expects KEY=TEXT, got {it!r}")
        out[key] = val
    return out


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import ast

    ap = argparse.ArgumentParser(
        prog="bopac-export-tex",
        description="Export a board figure as pgfplots (LaTeX). Text options are LaTeX, "
                    "used verbatim. See docs/export-tex.md.",
    )
    ap.add_argument("runs", nargs="*", help="run names (comma-separated, as in the compare "
                    "URL) or a board compare URL")
    ap.add_argument("--fig", default="convergence_by_batch", help="bopac.analysis function")
    ap.add_argument("--metric", help="metric, for metric_over_trials_compare")
    ap.add_argument("--kw", action="append", default=[], metavar="KEY=VALUE",
                    help="extra keyword for the analysis function (Python literal)")
    ap.add_argument("--results", default="results", help="results dir (as bopac-board --results)")
    ap.add_argument("--out", default="figures", help="output directory")
    ap.add_argument("--name", help="file stem (default: from --fig/--metric)")
    ap.add_argument("--clip-outliers", action="store_true", help="the board's ignore-outliers")
    ap.add_argument("--list", action="store_true", help="list known figure functions")
    t = ap.add_argument_group("text")
    t.add_argument("--title")
    t.add_argument("--no-title", action="store_true")
    t.add_argument("--xlabel")
    t.add_argument("--ylabel")
    t.add_argument("--label", action="append", default=[], metavar="BATCH=TEXT",
                   help="legend entry text (repeatable); a batch name or a trace name")
    t.add_argument("--panel-title", action="append", default=[], metavar="N=TEXT")
    t.add_argument("--panel-ylabel", action="append", default=[], metavar="N=TEXT")
    t.add_argument("--legend", help="none, below, or a pgfplots legend pos (north east, ...)")
    t.add_argument("--caption")
    t.add_argument("--fig-label", help="\\label of the figure environment")
    t.add_argument("--placement", default="htbp")
    s = ap.add_argument_group("style")
    s.add_argument("--width", help="e.g. 12cm, 0.9\\linewidth")
    s.add_argument("--height", help="of the plot (of each panel in multi-row figures)")
    s.add_argument("--palette", default="dashboard",
                   help=f"{', '.join(PALETTES)} or comma-separated hex colours")
    s.add_argument("--dashes", choices=("keep", "cycle"), default="keep")
    s.add_argument("--line-width", type=float, help="pt")
    s.add_argument("--marker-size", type=float, help="pt")
    s.add_argument("--font-size", help="small, footnotesize, ...")
    s.add_argument("--xlog", action=argparse.BooleanOptionalAction, default=None)
    s.add_argument("--ylog", action=argparse.BooleanOptionalAction, default=None)
    s.add_argument("--no-grid", action="store_true")
    s.add_argument("--no-bands", action="store_true", help="drop the min-max bands")
    s.add_argument("--no-survey", action="store_true", help="drop the survey line")
    s.add_argument("--axis-opt", action="append", default=[], metavar="KEY=VALUE",
                   help="extra pgfplots axis option, e.g. 'scaled ticks=false'")
    o = ap.add_argument_group("output")
    o.add_argument("--inline", action="store_true", help="data inside the .tex, no .dat files")
    o.add_argument("--data-prefix", default="", help="path of the .dat files from the main "
                   ".tex, e.g. fig/")
    o.add_argument("--standalone", action="store_true", help="a complete compilable document")
    o.add_argument("--no-auto", action="store_true", help="do not fill title, labels, legend "
                   "names, caption and units automatically")
    o.add_argument("--no-units", action="store_true", help="no siunitx units / data rescaling "
                   "in axis labels")
    o.add_argument("--figure-env", action="store_true", help="wrap in a figure environment with "
                   "the automatic caption and label")
    o.add_argument("--yscale", type=float, help="multiply y data (automatic from the unit)")
    o.add_argument("--board-url", help="board base URL for the header's compare link "
                   "(default $BOPAC_BOARD_URL, else by results dir: 6006 / 6007)")
    o.add_argument("--compat", default="newest", help="pgfplots compat of --standalone")
    a = ap.parse_args(argv)

    if a.list:
        print("\n".join(EXPORTABLE))
        return 0
    names = parse_run_names(a.runs)
    kw: dict[str, Any] = {}
    for k, v in _pairs(a.kw, "--kw").items():
        try:
            kw[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            kw[k] = v
    palette: str | list[str] = a.palette
    if a.palette not in PALETTES:
        palette = [c for c in a.palette.split(",") if c]
    stem = a.name or "_".join(x for x in (a.fig, a.metric) if x)
    given = next((r for r in a.runs if "runs=" in r), None)
    url, note = (given, "") if given else compare_url(names, a.results, a.board_url)
    prov = {
        "figure": a.fig, "metric": a.metric, "kwargs": "; ".join(a.kw) or None,
        "runs": ", ".join(names), "results dir": a.results,
        "clip outliers": a.clip_outliers, "source note": note or None,
        "command": "bopac-export-tex " + shlex.join(
            sys.argv[1:] if argv is None else [str(x) for x in argv]),
    }
    user: dict[str, Any] = {
        "title": "" if a.no_title else a.title, "xlabel": a.xlabel, "ylabel": a.ylabel,
        "caption": a.caption, "fig_label": a.fig_label, "width": a.width, "height": a.height,
        "xlog": a.xlog, "ylog": a.ylog, "bands": False if a.no_bands else None,
        "survey": False if a.no_survey else None, "yscale": a.yscale,
        "labels": _pairs(a.label, "--label"),
    }
    fixed: dict[str, Any] = {
        "panel_titles": {int(k): v for k, v in _pairs(a.panel_title, "--panel-title").items()},
        "panel_ylabels": {int(k): v for k, v in _pairs(a.panel_ylabel, "--panel-ylabel").items()},
        "legend": a.legend, "palette": palette, "dashes": a.dashes,
        "line_width": a.line_width, "marker_size": a.marker_size, "font_size": a.font_size,
        "grid": not a.no_grid, "axis_options": tuple(a.axis_opt),
        "data": "inline" if a.inline else "file", "data_prefix": a.data_prefix,
        "standalone": a.standalone, "compat": a.compat, "placement": a.placement,
        "source_url": url,
        "provenance": {k: str(v) for k, v in prov.items() if v not in (None, "")},
    }
    try:
        from bopac.export_auto import context_from_runs, merge_options

        runs = load_runs(names, a.results)
        fig = build_figure(names, a.results, a.fig, metric=a.metric, runs=runs,
                           clip_outliers=a.clip_outliers, **kw)
        opts, _ = merge_options(fig, context_from_runs(runs, a.fig, a.metric), user,
                                si=not a.no_units, auto=not a.no_auto,
                                figure_env=a.figure_env, **fixed)
        files = export_figure(fig, re.sub(r"[^A-Za-z0-9_.-]", "_", stem), opts)
    except (UnsupportedFigureError, ValueError, TypeError, OSError) as e:
        print(f"bopac-export-tex: {e}", file=sys.stderr)
        return 2
    for p in write_files(files, a.out):
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

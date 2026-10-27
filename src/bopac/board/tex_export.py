"""The compare page's "Export to LaTeX" popup: pick a figure and the fields (title, axis labels,
legend names, caption, label, size, flags) fill themselves from it (`bopac.export_auto`); edit
any of them, or reset to auto, and download a zip with the pgfplots `.tex` and its data tables
(`bopac.export_tex`; docs/export-tex.md). The figure is built exactly as the page builds it, so
the "ignore outliers" switch applies."""

from __future__ import annotations

import shlex
from dataclasses import replace

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback, dcc, html
from dash.exceptions import PreventUpdate

from bopac import export_tex

OPEN, MODAL, CLOSE, GO, DOWNLOAD, ERROR, RESET = (
    "tex-open", "tex-modal", "tex-close", "tex-go", "tex-download", "tex-error", "tex-reset",
)
#: compare-page components this popup reads
RUNS_STORE, OUTLIER_SWITCH = "compare-run-names", "compare-ro-switch"

_FLAGS = {
    "bands": "min-max bands", "survey": "survey line", "xlog": "log x axis",
    "ylog": "log y axis", "no_title": "no title (the caption has it)",
    "no_units": "no siunitx units in axis labels",
    "inline": "data inside the .tex (no .dat files)", "standalone": "complete document "
    "(compiles on its own)",
}
#: the flags `prefill` sets from the figure; the others are the user's own choice
_AUTO_FLAGS = ("bands", "survey", "xlog", "ylog")
_FIGS = ("convergence", "convergence_by_batch", "feasibility")
#: text inputs the popup fills from the figure: `prefill` key -> component id
FIELD_IDS = {
    "title": "tex-title", "xlabel": "tex-xlabel", "ylabel": "tex-ylabel", "width": "tex-width",
    "height": "tex-height", "labels": "tex-labels", "caption": "tex-caption",
    "fig_label": "tex-label",
}


def figure_options(metrics: list[str], objective: str | None = None) -> list[dict]:
    """Dropdown entries: value `fn` or `fn:metric` (the per-metric over-trials figure)."""
    opts = [{"label": fn, "value": fn} for fn in _FIGS]
    opts += [{"label": f"{m} over trials", "value": f"metric_over_trials_compare:{m}"}
             for m in metrics if m != objective]
    return opts


def split_figure(value: str) -> tuple[str, str | None]:
    fn, _, metric = value.partition(":")
    return fn, metric or None


def parse_labels(text: str | None) -> dict[str, str]:
    """One `KEY=Display text` per line (blank lines and lines without `=` are skipped)."""
    out: dict[str, str] = {}
    for line in (text or "").splitlines():
        key, sep, val = line.partition("=")
        if sep and key.strip():
            out[key.strip()] = val.strip()
    return out


def _built(names, results_dir, figure: str, ignore_outliers: bool):
    from bopac.export_auto import context_from_runs

    fn, metric = split_figure(figure)
    runs = export_tex.load_runs(names, results_dir)
    fig = export_tex.build_figure(names, results_dir, fn, metric=metric, runs=runs,
                                  clip_outliers=ignore_outliers)
    return fn, metric, fig, context_from_runs(runs, fn, metric)


def prefill(names: list[str], results_dir, figure: str, *, ignore_outliers: bool = False,
            no_units: bool = False) -> dict:
    """The popup's field values for `figure` (`FIELD_IDS` keys, plus `flags`: the checked
    figure-state boxes), derived from the figure itself (`bopac.export_auto`). Raises like
    `export_zip` for figures that cannot be exported."""
    from bopac.export_auto import auto_fields

    _, _, fig, ctx = _built(names, results_dir, figure, ignore_outliers)
    export_tex.export_figure(fig, "check", data="inline")    # refuse unsupported figures early
    a = auto_fields(fig, ctx, si=not no_units)
    return {
        "title": a.get("title", ""), "xlabel": a.get("xlabel", ""), "ylabel": a.get("ylabel", ""),
        "width": a["width"], "height": a["height"],
        "labels": "\n".join(f"{k}={v}" for k, v in a.get("labels", {}).items()),
        "caption": a.get("caption", ""), "fig_label": a.get("fig_label", ""),
        "flags": [k for k in _AUTO_FLAGS if a.get(k)],
    }


def _cli_args(given: dict) -> list[str]:
    out: list[str] = []
    for k, v in given.items():
        if k == "title":
            out += ["--title", v] if v else ["--no-title"]
        elif k in ("xlabel", "ylabel", "width", "height", "caption", "yscale"):
            out += [f"--{k}", str(v)]
        elif k == "fig_label":
            out += ["--fig-label", v]
        elif k == "labels":
            out += [f"--label={a}={b}" for a, b in v.items()]
        elif k in ("xlog", "ylog"):
            out.append(f"--{'' if v else 'no-'}{k}")
        elif k in ("bands", "survey") and not v:
            out.append(f"--no-{k}")
    return out


def export_zip(names: list[str], results_dir, figure: str, *, ignore_outliers: bool = False,
               title: str | None = None, xlabel: str | None = None, ylabel: str | None = None,
               labels: str | None = None, width: str | None = None, height: str | None = None,
               caption: str | None = None, fig_label: str | None = None,
               palette: str = "dashboard", flags: list[str] | None = None,
               data_prefix: str = "", page_url: str | None = None) -> tuple[bytes, str]:
    """`(zip bytes, file name)` for the popup's form values. A blank field takes the automatic
    value (`bopac.export_auto`), a filled one wins; a caption or label makes a figure
    environment, neither a bare picture. `flags` (None = automatic) lists the checked boxes of
    `_FLAGS`. Raises `export_tex.UnsupportedFigureError` / `ValueError` with a readable
    message."""
    from bopac.export_auto import merge_options

    fn, metric, fig, ctx = _built(names, results_dir, figure, ignore_outliers)
    stem = "_".join(x for x in (fn, metric) if x).replace(" ", "_")
    url, note = (page_url, "") if page_url and "runs=" in page_url else (
        export_tex.compare_url(names, results_dir))
    on = None if flags is None else set(flags)
    user = {
        "title": "" if on and "no_title" in on else (title or None),
        "xlabel": xlabel or None, "ylabel": ylabel or None, "width": width or None,
        "height": height or None, "caption": caption or None, "fig_label": fig_label or None,
        "labels": parse_labels(labels),
        **({} if on is None else {k: k in on for k in _AUTO_FLAGS}),
    }
    prov = {
        "figure": fn, "metric": metric, "runs": ", ".join(names),
        "results dir": str(results_dir), "clip outliers": ignore_outliers,
        "source note": note or None, "exported from": "board popup",
    }
    no_units = bool(on and "no_units" in on)
    opts, given = merge_options(
        fig, ctx, user, si=not no_units, palette=palette,
        data="inline" if on and "inline" in on else "file", data_prefix=data_prefix or "",
        standalone=bool(on and "standalone" in on), source_url=url, provenance=prov)
    cmd = ["bopac-export-tex", url, "--fig", fn, *(["--metric", metric] if metric else []),
           *_cli_args(given), *(["--palette", palette] if palette != "dashboard" else []),
           *(["--data-prefix", data_prefix] if data_prefix else []),
           *(["--clip-outliers"] if ignore_outliers else []),
           *(["--no-units"] if no_units else [])]
    opts = replace(opts, provenance={
        **opts.provenance, "command": shlex.join(cmd) + f"  (add --results {results_dir})"})
    files = export_tex.export_figure(
        fig, "".join(c if c.isalnum() or c in "_-" else "_" for c in stem), opts)
    return export_tex.zip_bytes(files), f"{stem}_tex.zip"


def open_button():
    return dbc.Button("Export to LaTeX…", id=OPEN, color="info", outline=True, size="sm")


def _field(label: str, cid: str, placeholder: str = "", md: int = 6, **kw):
    return dbc.Col([
        html.Label(label, className="picker-label"),
        dbc.Input(id=cid, type="text", placeholder=placeholder, debounce=True, **kw),
    ], md=md, class_name="mb-2")


def modal(fig_options: list[dict]):
    return html.Div([
        dbc.Modal(
            [
                dbc.ModalHeader(dbc.ModalTitle("Export to LaTeX (pgfplots)")),
                dbc.ModalBody([
                    html.Div("The fields are filled from the figure; edit any of them (text is "
                             "LaTeX, e.g. $f_\\mathrm{GBW}$) or press reset to auto. Blank "
                             "fields are filled automatically on download. The ignore-outliers "
                             "switch applies.", className="text-muted small mb-2"),
                    dbc.Row([
                        dbc.Col([
                            html.Label("figure", className="picker-label"),
                            dcc.Dropdown(id="tex-fig", options=fig_options, clearable=False,
                                         value=fig_options[0]["value"] if fig_options else None),
                        ], md=9),
                        dbc.Col(dbc.Button("reset to auto", id=RESET, size="sm", outline=True,
                                           color="secondary", className="mt-4"), md=3),
                    ], class_name="mb-2"),
                    dbc.Row([
                        _field("title", "tex-title"),
                        _field("x label", "tex-xlabel"),
                        _field("y label", "tex-ylabel"),
                        _field("data path in the thesis", "tex-prefix", "fig/"),
                        _field("width", "tex-width"),
                        _field("height", "tex-height"),
                        _field("caption (empty: no figure environment)", "tex-caption", md=12),
                        _field("\\label", "tex-label"),
                    ]),
                    html.Label("legend names (one KEY=text per line; KEY is a batch or run name)",
                               className="picker-label"),
                    dbc.Textarea(id="tex-labels", rows=3, className="mb-2"),
                    html.Label("palette", className="picker-label"),
                    dcc.Dropdown(id="tex-palette", clearable=False, value="dashboard",
                                 options=list(export_tex.PALETTES), className="mb-2"),
                    dbc.Checklist(id="tex-flags", value=[],
                                  options=[{"label": v, "value": k} for k, v in _FLAGS.items()]),
                    dbc.Alert(id=ERROR, color="danger", is_open=False, className="mt-2 mb-0"),
                ]),
                dbc.ModalFooter([
                    dbc.Button("download .zip", id=GO, size="sm", color="primary"),
                    dbc.Button("close", id=CLOSE, size="sm", color="secondary", outline=True),
                ]),
            ],
            id=MODAL, is_open=False, size="lg", scrollable=True,
        ),
        dcc.Download(id=DOWNLOAD),
    ])


def _results_dir():
    from bopac.board import app as _app

    return _app.results_dir()


@callback(
    Output(MODAL, "is_open"),
    Input(OPEN, "n_clicks"),
    Input(CLOSE, "n_clicks"),
    prevent_initial_call=True,
)
def _toggle(opened, closed):
    if dash.ctx.triggered_id == OPEN and opened:
        return True
    if dash.ctx.triggered_id == CLOSE and closed:
        return False
    raise PreventUpdate


@callback(
    *[Output(cid, "value") for cid in FIELD_IDS.values()],
    Output("tex-flags", "value"),
    Output(ERROR, "children", allow_duplicate=True),
    Output(ERROR, "is_open", allow_duplicate=True),
    Input(OPEN, "n_clicks"),
    Input("tex-fig", "value"),
    Input(RESET, "n_clicks"),
    State(RUNS_STORE, "data"),
    State(OUTLIER_SWITCH, "value"),
    State("tex-flags", "value"),
    prevent_initial_call=True,
)
def _prefill(opened, figure, reset, names, outliers, flags):
    """Fill every field from the selected figure when the popup opens, the figure changes or
    reset is pressed."""
    try:
        trig = dash.ctx.triggered_id
    except dash.exceptions.MissingCallbackContextException:   # called directly (tests)
        trig = None
    if not names or not figure or (trig == OPEN and not opened):
        raise PreventUpdate
    keep = [f for f in (flags or []) if f not in _AUTO_FLAGS]
    try:
        vals = prefill(names, _results_dir(), figure, ignore_outliers=bool(outliers),
                       no_units="no_units" in keep)
    except (export_tex.UnsupportedFigureError, ValueError, TypeError, OSError) as e:
        return *([dash.no_update] * (len(FIELD_IDS) + 1)), str(e), True
    return *[vals[k] for k in FIELD_IDS], [*vals["flags"], *keep], "", False


@callback(
    Output(DOWNLOAD, "data"),
    Output(ERROR, "children"),
    Output(ERROR, "is_open"),
    Input(GO, "n_clicks"),
    State(RUNS_STORE, "data"),
    State("tex-fig", "value"),
    State(OUTLIER_SWITCH, "value"),
    State("tex-title", "value"),
    State("tex-xlabel", "value"),
    State("tex-ylabel", "value"),
    State("tex-labels", "value"),
    State("tex-width", "value"),
    State("tex-height", "value"),
    State("tex-palette", "value"),
    State("tex-flags", "value"),
    State("tex-prefix", "value"),
    State("tex-caption", "value"),
    State("tex-label", "value"),
    State("_pages_location", "href"),
    prevent_initial_call=True,
)
def _download(clicks, names, figure, outliers, title, xlabel, ylabel, labels, width, height,
              palette, flags, prefix, caption, fig_label, href=None):
    if not clicks or not names or not figure:
        raise PreventUpdate
    try:
        blob, fname = export_zip(
            names, _results_dir(), figure, ignore_outliers=bool(outliers), title=title,
            xlabel=xlabel, ylabel=ylabel, labels=labels, width=width, height=height,
            caption=caption, fig_label=fig_label, palette=palette or "dashboard", flags=flags,
            data_prefix=prefix or "", page_url=href,
        )
    except (export_tex.UnsupportedFigureError, ValueError, TypeError, OSError) as e:
        return dash.no_update, str(e), True
    return dcc.send_bytes(blob, fname), "", False

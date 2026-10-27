"""`bopac.export_tex`: Plotly figure -> pgfplots. Hand-built figures pin each conversion rule;
a tiny synthetic results dir checks the real analysis figures and the CLI / board popup; a
pdflatex smoke test runs when a TeX installation with pgfplots exists."""

from __future__ import annotations

import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import plotly.graph_objects as go
import pytest
from plotly.subplots import make_subplots

from bopac import export_tex
from bopac.export_tex import UnsupportedFigureError, export_figure, figure_to_pgfplots
from test_analysis import _make_run, _write_pred_run

BLUE, RED = "#636EFA", "#EF553B"


def _fig() -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1, 2, 3], y=[1.0, 2.0, 4.0, 8.0], mode="lines", name="run_a",
                    line={"color": BLUE, "shape": "hv", "dash": "dash", "width": 2})
    fig.add_scatter(x=[0, 1, 2, 3], y=[2.0, 3.0, 5.0, 9.0], mode="lines", name="run_b",
                    line={"color": RED})
    fig.update_layout(title="Convergence", xaxis_title="trial", yaxis_title="best gbw")
    return fig


# ------------------------------------------------------------------ text

def test_text_from_the_figure_is_escaped_and_overrides_are_verbatim() -> None:
    tex = figure_to_pgfplots(_fig())
    assert r"\addlegendentry{run\_a}" in tex
    assert "title={Convergence}" in tex and "xlabel={trial}" in tex
    tex = figure_to_pgfplots(_fig(), title=r"$f_\mathrm{GBW}$ (%)", ylabel=r"$\Delta$ gain")
    assert r"title={$f_\mathrm{GBW}$ (%)}" in tex and r"ylabel={$\Delta$ gain}" in tex
    assert "title=" not in figure_to_pgfplots(_fig(), title="")


def test_unicode_in_figure_text_becomes_latex() -> None:
    fig = _fig().update_layout(xaxis_title="within \u00b1 1.96 sd \u2264 5\u00b5<br>x")
    tex = figure_to_pgfplots(fig)
    assert r"within $\pm$ 1.96 sd $\leq$ 5$\mu$ x" in tex


def test_legend_labels_rename_hide_and_place() -> None:
    tex = figure_to_pgfplots(_fig(), labels={"run_a": "BO (LogEI)"})
    assert r"\addlegendentry{BO (LogEI)}" in tex and r"\addlegendentry{run\_b}" in tex
    assert r"\addlegendentry" not in figure_to_pgfplots(_fig(), legend="none")
    assert "legend pos=south east" in figure_to_pgfplots(_fig(), legend="south east")
    assert "legend columns=-1" in figure_to_pgfplots(_fig(), legend="below")
    with pytest.warns(UserWarning, match="matches no legend entry"):
        figure_to_pgfplots(_fig(), labels={"nope": "x"})


def test_batch_label_matches_legendgroup_and_keeps_the_sample_count() -> None:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[1, 2], name="bo_logei  (n = 3)", legendgroup="bo_logei",
                    line={"color": BLUE})
    assert r"\addlegendentry{BO (n = 3)}" in figure_to_pgfplots(fig, labels={"bo_logei": "BO"})
    full = figure_to_pgfplots(fig, labels={"bo_logei  (n = 3)": "BO only"})
    assert r"\addlegendentry{BO only}" in full


# ------------------------------------------------------------------ traces

def test_step_lines_dashes_and_colours() -> None:
    tex = figure_to_pgfplots(_fig())
    assert "const plot mark left" in tex                      # run_a, shape "hv"
    assert tex.count("const plot") == 1                       # run_b is linear
    assert "dashed" in tex
    assert r"\definecolor{bpc1}{HTML}{636EFA}" in tex
    assert "unbounded coords=jump" in tex


def test_untouched_trace_colours_follow_the_template_colorway() -> None:
    fig = go.Figure()
    for k in range(2):
        fig.add_scatter(x=[0, 1], y=[k, k + 1], mode="lines", name=f"r{k}")
    tex = figure_to_pgfplots(fig)
    assert "HTML}{636EFA}" in tex and "HTML}{EF553B}" in tex


def test_log_axes_and_ranges() -> None:
    fig = _fig().update_yaxes(type="log", range=[0, 1])   # Plotly: log10 of the limits
    tex = figure_to_pgfplots(fig)
    assert "ymode=log" in tex and "ymin=1," in tex
    assert "ymax=10" in tex
    assert "ymode=log" not in figure_to_pgfplots(fig, ylog=False)
    assert "xmode=log" in figure_to_pgfplots(_fig(), xlog=True)


def test_non_positive_points_are_dropped_on_a_log_axis_and_gaps_stay_gaps() -> None:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1, 2], y=[0.0, 5.0, None], mode="markers", name="m")
    fig.add_scatter(x=[0, 1, 2], y=[3.0, None, 4.0], mode="lines", name="l")
    fig.update_yaxes(type="log")
    files = export_figure(fig, "g")
    assert files["g-00.dat"] == "x y\n1 5\n"                  # markers: 0 (log) and NaN dropped
    assert files["g-01.dat"] == "x y\n0 3\n1 nan\n2 4\n"      # line: the gap is kept


def test_band_is_a_filled_polygon_that_stays_out_of_the_legend() -> None:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1, 1, 0], y=[1, 1, 2, 2], fill="toself", fillcolor=BLUE, opacity=0.15,
                    line={"width": 0}, showlegend=False, legendgroup="b")
    fig.add_scatter(x=[0, 1], y=[1.5, 1.5], mode="lines", name="b", legendgroup="b",
                    line={"color": BLUE, "width": 2})
    tex = figure_to_pgfplots(fig)
    assert "fill opacity=0.15" in tex and "draw=none" in tex and "forget plot" in tex
    assert r"-- cycle" in tex and tex.count(r"\addlegendentry") == 1
    nob = figure_to_pgfplots(fig, bands=False)
    assert "fill opacity" not in nob and r"-- cycle" not in nob


def test_rgba_fill_colour_gives_the_opacity() -> None:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1, 1], y=[0, 0, 1], fill="toself", fillcolor="rgba(28,154,173,0.18)")
    tex = figure_to_pgfplots(fig)
    assert "fill opacity=0.18" in tex and "HTML}{1C9AAD}" in tex


def test_markers_get_size_symbol_and_a_solid_style() -> None:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[1, 2], mode="markers+lines", name="p",
                    marker={"color": RED, "size": 8, "symbol": "square", "opacity": 0.5})
    tex = figure_to_pgfplots(fig)
    assert "mark=square*" in tex and "mark size=3pt" in tex and "solid" in tex
    assert "fill opacity=0.5" in tex
    assert "only marks" in figure_to_pgfplots(go.Figure(fig).update_traces(mode="markers"))


# ------------------------------------------------------------------ shapes

def test_vline_and_its_label_in_every_axis_unit() -> None:
    fig = _fig()
    fig.add_vline(x=1.5, line_dash="dot", line_color="#8a91a3", annotation_text="survey (2)")
    tex = figure_to_pgfplots(fig)
    assert r"({axis cs:1.5,0}|-{rel axis cs:0,0}) -- ({axis cs:1.5,0}|-{rel axis cs:0,1})" in tex
    assert "survey (2)" in tex and "dotted" in tex
    log = figure_to_pgfplots(fig.update_yaxes(type="log"))
    assert "{axis cs:1.5,1}" in log                           # y = 0 would be invalid on a log axis
    assert "survey (" not in figure_to_pgfplots(fig, survey=False)


def test_hline_and_rect_use_the_data_coordinate_of_their_own_axis() -> None:
    fig = _fig()
    fig.add_hline(y=0.95, line_dash="dot")
    fig.add_hrect(y0=2, y1=3, fillcolor="red", opacity=0.2, line_width=0)
    tex = figure_to_pgfplots(fig)
    assert r"({rel axis cs:0,0}|-{axis cs:0,0.95})" in tex
    assert r"rectangle" in tex and "fill opacity=0.2" in tex


# ------------------------------------------------------------------ data files

def test_data_goes_to_dat_files_with_a_prefix_or_inline() -> None:
    files = export_figure(_fig(), "conv", data_prefix="fig/")
    assert set(files) == {"conv.tex", "conv-00.dat", "conv-01.dat"}
    assert files["conv-00.dat"] == "x y\n0 1\n1 2\n2 4\n3 8\n"
    assert "table[x=x, y=y] {fig/conv-00.dat}" in files["conv.tex"]
    inline = export_figure(_fig(), "conv", data="inline")
    assert set(inline) == {"conv.tex"}
    assert "coordinates {(0,1) (1,2) (2,4) (3,8)}" in inline["conv.tex"]


def test_bad_names_and_options_are_rejected() -> None:
    with pytest.raises(ValueError, match="figure name"):
        export_figure(_fig(), "a/b")
    with pytest.raises(ValueError, match="palette"):
        export_figure(_fig(), "a", palette="nope")
    with pytest.raises(ValueError, match="data must"):
        export_figure(_fig(), "a", data="x")


def test_write_and_zip(tmp_path: Path) -> None:
    files = export_figure(_fig(), "z")
    paths = export_tex.write_files(files, tmp_path / "out")
    assert sorted(p.name for p in paths) == sorted(files)
    assert (tmp_path / "out" / "z-00.dat").read_text().startswith("x y")
    zf = zipfile.ZipFile(__import__("io").BytesIO(export_tex.zip_bytes(files)))
    assert sorted(zf.namelist()) == sorted(files)


# ------------------------------------------------------------------ palette / size / wrappers

def test_palettes_map_source_colours_in_first_seen_order() -> None:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[1, 2], mode="markers", marker={"color": BLUE}, name="a")
    fig.add_scatter(x=[0, 1], y=[1, 2], mode="lines", line={"color": BLUE}, showlegend=False)
    fig.add_scatter(x=[0, 1], y=[3, 4], mode="lines", line={"color": RED}, name="b")
    tex = figure_to_pgfplots(fig, palette="colorblind")
    assert "HTML}{0072B2}" in tex and "HTML}{D55E00}" in tex and "636EFA" not in tex
    assert tex.count("color=bpc1") == 2                       # marker + line stay paired
    assert "HTML}{AABBCC}" in figure_to_pgfplots(fig, palette=["#AABBCC", "112233"])


def test_grayscale_adds_dash_styles_to_tell_series_apart() -> None:
    tex = figure_to_pgfplots(_fig(), palette="grayscale")
    assert "HTML}{000000}" in tex and "HTML}{666666}" in tex
    assert "dashed" in tex and tex.count("dashed") >= 1
    cyc = figure_to_pgfplots(_fig().update_traces(line_dash="solid"), dashes="cycle")
    assert "dashed" in cyc


def test_size_font_and_extra_axis_options() -> None:
    tex = figure_to_pgfplots(_fig(), width="10cm", height="5cm", font_size="small",
                             axis_options=["scaled ticks=false"], grid=False, line_width=1.5)
    assert "width=10cm" in tex and "height=5cm" in tex and r"font=\small" in tex
    assert "scaled ticks=false" in tex and "grid=major" not in tex and "line width=1.5pt" in tex
    assert r"width=0.9\linewidth" in figure_to_pgfplots(_fig())


def test_figure_environment_and_standalone_document() -> None:
    tex = export_figure(_fig(), "c", caption="Caption.", fig_label="fig:c")["c.tex"]
    assert tex.index(r"\begin{figure}[htbp]") < tex.index(r"\begin{tikzpicture}")
    assert r"\caption{Caption.}" in tex and r"\label{fig:c}" in tex and r"\end{figure}" in tex
    sa = export_figure(_fig(), "c", standalone=True)["c.tex"]
    assert r"\documentclass[border=5pt]{standalone}" in sa and r"\begin{document}" in sa
    assert "width=12cm" in sa and "groupplots" not in sa
    assert r"\begin{figure}" not in sa
    assert r"\pgfplotsset{compat=newest}" in sa


# ------------------------------------------------------------------ multi-row figures

def _stacked() -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=["top", "bottom"])
    fig.add_scatter(x=[0, 1, 2], y=[1, 2, 3], name="a", row=1, col=1)
    fig.add_scatter(x=[0, 1, 4], y=[1, 2, 3], name="b", row=2, col=1)
    fig.add_scatter(x=[0, 1, 4], y=[2, 3, 4], name="c", row=2, col=1)
    fig.update_yaxes(type="log", row=2, col=1)
    fig.update_xaxes(title_text="trial", row=2, col=1)
    fig.add_vline(x=0.5, line_dash="dot")
    fig.update_layout(title="Both")
    return fig


def test_subplots_become_a_groupplot() -> None:
    tex = figure_to_pgfplots(_stacked())
    assert r"\begin{groupplot}" in tex and "group size=1 by 2" in tex
    assert tex.count(r"\nextgroupplot") == 2
    assert "title={top}" in tex and "title={bottom}" in tex and "ymode=log" in tex
    assert "node[midway, above=" in tex and "{Both}" in tex      # figure title above the group
    assert tex.count(r"\draw[") == 2                             # the vline in both panels
    assert "xmin=0" in tex and "xmax=4" in tex                   # shared x range
    assert r"\addlegendentry{a}" not in tex                      # one-entry panel: no legend
    assert r"\addlegendentry{c}" in tex
    assert r"\usepgfplotslibrary{groupplots}" in tex
    ov = figure_to_pgfplots(_stacked(), panel_titles={2: "Lower"}, title="", xlabel="n",
                            panel_ylabels={1: "u"}, legend="north west")
    assert "title={Lower}" in ov and "{Both}" not in ov and "xlabel={n}" in ov
    assert "ylabel={u}" in ov and r"\addlegendentry{a}" in ov


# ------------------------------------------------------------------ unsupported figures

@pytest.mark.parametrize(("fig", "msg"), [
    (go.Figure(go.Bar(x=["a"], y=[1], name="b")), "'bar'"),
    (go.Figure(go.Box(y=[1, 2, 3])), "'box'"),
    (go.Figure(go.Heatmap(z=[[1, 2], [3, 4]])), "'heatmap'"),
    (go.Figure().update_layout(annotations=[{"text": "no data here", "xref": "paper",
                                             "yref": "paper", "x": 0.5, "y": 0.5}]),
     "no data to plot .*no data here"),
    (go.Figure(go.Scatter(x=["a", "b"], y=[1, 2])), "non-numeric"),
    (go.Figure(go.Scatter(x=[1, 2], y=[1, 2], marker={"color": [1, 2]}, mode="markers")),
     "individually"),
    (go.Figure(go.Scatter(x=[1, 2], y=[1, 2], fill="tonexty")), "fill='tonexty'"),
    (go.Figure(go.Scatter(x=[1, 2], y=[1, 2], mode="text", text=["a", "b"])), "text labels"),
    (go.Figure(go.Scatter(x=[1, 2], y=[1, 2])).update_layout(xaxis_type="category"),
     "category axes"),
])
def test_unsupported_figures_fail_with_a_clear_message(fig: go.Figure, msg: str) -> None:
    with pytest.raises(UnsupportedFigureError, match=msg):
        figure_to_pgfplots(fig)


# ------------------------------------------------------------------ real figures

@pytest.fixture
def results(tmp_path: Path) -> Path:
    res = tmp_path / "results"
    for k in range(4):
        d = _make_run(res, name=f"ota5t_gbw_20260201-00000{k}")
        manifest = json.loads((d / "manifest.json").read_text())
        manifest["batch_id"] = "armA" if k < 2 else "armB"
        (d / "manifest.json").write_text(json.dumps(manifest))
    _write_pred_run(res, offset=1e7)
    return res


def _names(results: Path) -> list[str]:
    return sorted(p.name for p in results.iterdir() if p.name.startswith("ota5t_gbw_20260201"))


def test_convergence_by_batch_has_bands_batch_names_survey_and_labels(results: Path) -> None:
    fig = export_tex.build_figure(_names(results), results, "convergence_by_batch")
    assert not any(a.text and "survey" in a.text and a.xref == "paper" for a in
                   fig.layout.annotations)                    # not stamped like the PNG download
    files = export_figure(fig, "cb", labels={"armA": "BO"}, title="By batch")
    tex = files["cb.tex"]
    assert "fill opacity=0.15" in tex and r"-- cycle" in tex
    assert tex.count(r"\addlegendentry") == 2 and r"\addlegendentry{BO (n = 2)}" in tex
    assert r"\addlegendentry{armB (n = 2)}" in tex
    assert "const plot mark left" in tex and "survey (5)" in tex and "title={By batch}" in tex
    assert "fill opacity" not in export_figure(fig, "cb", bands=False)["cb.tex"]


def test_convergence_compare_and_metric_over_trials(results: Path) -> None:
    names = _names(results)[:2]
    tex = export_figure(export_tex.build_figure(names, results, "convergence"), "c")["c.tex"]
    assert tex.count(r"\addplot") == 2 and "const plot" in tex
    fig = export_tex.build_figure(names, results, "metric_over_trials_compare", metric="gain")
    tex = export_figure(fig, "m")["m.tex"]
    assert "only marks" in tex and tex.count("forget plot") == 2     # incumbent lines
    assert "ylabel={gain}" in tex


def test_clip_outliers_sets_axis_limits(results: Path) -> None:
    names = _names(results)[:2]
    plain = export_tex.build_figure(names, results, "metric_over_trials_compare", metric="gbw")
    clipped = export_tex.build_figure(names, results, "metric_over_trials_compare",
                                      metric="gbw", clip_outliers=True)
    assert "ymin=" not in export_figure(plain, "m")["m.tex"]
    assert "ymin=" in export_figure(clipped, "m")["m.tex"]


def test_single_run_model_uncertainty_is_a_groupplot(results: Path) -> None:
    fig = export_tex.build_figure(["ota5t_gbw_20260101-000000"], results, "model_uncertainty")
    tex = export_figure(fig, "mu")["mu.tex"]
    assert "group size=1 by 4" in tex and "one-step prediction RMSE" in tex
    assert tex.count(r"\nextgroupplot") == 4
    with pytest.raises(ValueError, match="plots one run"):
        export_tex.build_figure(_names(results), results, "model_uncertainty")


def test_bar_and_box_board_figures_are_refused(results: Path) -> None:
    for fn in ("sensitivity_compare", "objective_distribution_compare"):
        fig = export_tex.build_figure(_names(results)[:2], results, fn)
        with pytest.raises(UnsupportedFigureError):
            export_figure(fig, "x")


def test_unknown_figure_function(results: Path) -> None:
    with pytest.raises(ValueError, match="unknown figure"):
        export_tex.build_figure(_names(results), results, "_note")
    with pytest.raises(ValueError, match="no runs"):
        export_tex.build_figure([], results, "convergence")


# ------------------------------------------------------------------ CLI

def test_parse_run_names_accepts_lists_and_compare_urls() -> None:
    assert export_tex.parse_run_names("a, b,a") == ["a", "b"]
    assert export_tex.parse_run_names(["a,b", "c"]) == ["a", "b", "c"]
    assert export_tex.parse_run_names("http://localhost:6006/compare?runs=x,y&z=1") == ["x", "y"]


def test_cli_writes_the_files(results: Path, tmp_path: Path, capsys) -> None:
    out = tmp_path / "doc" / "fig"
    url = "http://localhost:6006/compare?runs=" + ",".join(_names(results))
    rc = export_tex.main([
        url, "--results", str(results), "--out", str(out), "--fig", "convergence_by_batch",
        "--title", r"$f_\mathrm{GBW}$", "--label", "armA=BO", "--palette", "colorblind",
        "--data-prefix", "fig/", "--width", "10cm", "--no-survey", "--caption", "C.",
        "--fig-label", "fig:x", "--ylog",
    ])
    assert rc == 0
    tex = (out / "convergence_by_batch.tex").read_text()
    assert r"title={$f_\mathrm{GBW}$}" in tex and r"\addlegendentry{BO (n = 2)}" in tex
    assert "width=10cm" in tex and "survey (" not in tex and "ymode=log" in tex
    assert "{fig/convergence_by_batch-00.dat}" in tex and r"\label{fig:x}" in tex
    assert (out / "convergence_by_batch-00.dat").is_file()
    assert "convergence_by_batch.tex" in capsys.readouterr().out


def test_cli_inline_standalone_and_metric_names(results: Path, tmp_path: Path) -> None:
    out = tmp_path / "o"
    names = ",".join(_names(results)[:2])
    rc = export_tex.main([names, "--results", str(results), "--out", str(out), "--fig",
                          "metric_over_trials_compare", "--metric", "gain", "--inline",
                          "--standalone", "--no-title"])
    assert rc == 0
    assert [p.name for p in out.iterdir()] == ["metric_over_trials_compare_gain.tex"]
    assert r"\documentclass" in (out / "metric_over_trials_compare_gain.tex").read_text()


def test_cli_reports_unsupported_figures_and_bad_input(results: Path, tmp_path: Path,
                                                       capsys) -> None:
    names = ",".join(_names(results)[:2])
    rc = export_tex.main([names, "--results", str(results), "--out", str(tmp_path / "o"),
                          "--fig", "sensitivity_compare"])
    assert rc == 2 and "has no pgfplots conversion" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()
    assert export_tex.main([names, "--results", str(results), "--fig", "nope",
                            "--out", str(tmp_path / "o")]) == 2
    with pytest.raises(SystemExit):
        export_tex.main([names, "--results", str(results), "--label", "no-equals-sign"])
    assert export_tex.main(["--list"]) == 0


# ------------------------------------------------------------------ board popup

def test_board_popup_zip_and_download_callback(results: Path) -> None:
    from bopac.board import app as board_app
    from bopac.board import tex_export

    names = _names(results)
    blob, fname = tex_export.export_zip(
        names, results, "convergence_by_batch", title="T", labels="armA = BO\n\nbad line",
        palette="colorblind", flags=["bands"], width="9cm")
    assert fname == "convergence_by_batch_tex.zip"
    z = zipfile.ZipFile(__import__("io").BytesIO(blob))
    tex = z.read("convergence_by_batch.tex").decode()
    assert "title={T}" in tex and "BO (n = 2)" in tex and "width=9cm" in tex
    assert "survey (" not in tex
    assert "convergence_by_batch-00.dat" in z.namelist()
    inline, _ = tex_export.export_zip(names, results, "metric_over_trials_compare:gain",
                                      flags=["inline", "standalone"])
    assert zipfile.ZipFile(__import__("io").BytesIO(inline)).namelist() == [
        "metric_over_trials_compare_gain.tex"]

    board_app.set_results_dir(results)
    args: list = [names, "convergence", False, "My title", "", "", "", "", "", "dashboard", [],
                  "fig/", "", ""]
    data, err, is_open = tex_export._download(1, *args)
    assert data["filename"] == "convergence_tex.zip" and not is_open and err == ""
    args[1] = "sensitivity_compare"
    data, err, is_open = tex_export._download(1, *args)
    assert is_open and "no pgfplots conversion" in err

    assert tex_export.parse_labels("a=b\n c = d e \nx") == {"a": "b", "c": "d e"}
    opts = tex_export.figure_options(["gbw", "gain"], "gbw")
    assert [o["value"] for o in opts][-1] == "metric_over_trials_compare:gain"
    assert not any("gbw" in o["value"] for o in opts)


def test_compare_page_has_the_export_popup(results: Path) -> None:
    from bopac.board import app as board_app
    from bopac.board.pages import compare

    board_app.set_results_dir(results)
    body = compare.layout(runs=",".join(_names(results)[:2]))
    ids: set[str] = set()

    def walk(node) -> None:
        cid = getattr(node, "id", None)
        if isinstance(cid, str):
            ids.add(cid)
        ch = getattr(node, "children", None)
        for c in ch if isinstance(ch, (list, tuple)) else [ch] if ch is not None else []:
            walk(c)

    walk(body)
    assert {"tex-open", "tex-modal", "tex-fig", "tex-go", "tex-download"} <= ids


# ------------------------------------------------------------------ real LaTeX

_HAVE_TEX = shutil.which("pdflatex") is not None and shutil.which("kpsewhich") is not None and (
    subprocess.run(["kpsewhich", "pgfplots.sty"], capture_output=True, text=True,
                   check=False).stdout.strip() != "")


def _compile(cwd: Path, tex: str) -> None:
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex],
                       cwd=cwd, capture_output=True, text=True, timeout=180, check=False)
    assert r.returncode == 0, r.stdout[-1500:]
    assert (cwd / tex).with_suffix(".pdf").is_file()


@pytest.mark.skipif(not _HAVE_TEX, reason="no pdflatex with pgfplots")
def test_exports_compile_standalone_and_via_input(results: Path, tmp_path: Path) -> None:
    names = _names(results)
    single = "ota5t_gbw_20260101-000000"
    figs = {
        "cb": export_tex.build_figure(names, results, "convergence_by_batch"),
        "mu": export_tex.build_figure([single], results, "model_uncertainty"),
        "mt": export_tex.build_figure(names[:2], results, "metric_over_trials_compare",
                                      metric="gain"),
    }
    # complete documents, compiled where they are written
    sa = tmp_path / "sa"
    for key, fig in figs.items():
        export_tex.write_files(export_figure(fig, key, standalone=True,
                                           labels={"armA": "$A$\nB"} if key == "cb" else {},
                                           title="Gain 50\\% {x}\n(second line)"), sa)
        _compile(sa, f"{key}.tex")
    # fragments `\input` from a main file one directory up, as in a thesis
    doc = tmp_path / "doc"
    for key, fig in figs.items():
        export_tex.write_files(export_figure(
            fig, key, data_prefix="fig/", caption="C.", fig_label=f"fig:{key}",
            source_url="http://127.0.0.1:6006/compare?runs=a,b&x=%20", title="T 100\\%\nnext"
            if key == "cb" else None), doc / "fig")
    (doc / "main.tex").write_text(
        "\\documentclass{article}\n\\usepackage{pgfplots}\n\\pgfplotsset{compat=1.5.1}\n"
        "\\usepgfplotslibrary{groupplots}\n\\begin{document}\n"
        + "".join(f"\\input{{fig/{k}.tex}}\n" for k in figs) + "\\end{document}\n")
    _compile(doc, "main.tex")


# ------------------------------------------------------------------ provenance header

def _header_lines(tex: str) -> list[str]:
    lines = tex.splitlines()
    end = next(i for i, ln in enumerate(lines) if ln.startswith("% Preamble"))
    return lines[:end]


def test_header_has_source_and_every_setting_in_all_output_modes() -> None:
    url = "http://localhost:6006/compare?runs=a,b&ro=1"
    modes: list[dict] = [{}, {"standalone": True}, {"caption": "C."}]
    for kw in modes:
        tex = export_figure(_fig(), "c", source_url=url, title="T", labels={"run_a": "A"},
                            palette="colorblind", width="9cm", ylog=True, bands=False,
                            survey=False, data_prefix="fig/", **kw,
                            provenance={"figure": "convergence", "command": "bopac-export-tex x"}
                            )["c.tex"]
        head = _header_lines(tex)
        assert head[0] == f"% Source: {url}"
        text = "\n".join(head)
        for want in ("% figure: convergence", "% command: bopac-export-tex x", "% title: T",
                     "% labels: run_a = A", "% palette: colorblind", "% width: 9cm",
                     "% ylog: True", "% bands: False", "% survey marker: False",
                     "% data prefix: fig/", "% standalone: ", "% created: 20"):
            assert want in text
    assert export_figure(_fig(), "c")["c.tex"].startswith("% Source: (none)")


def test_header_cannot_be_broken_by_newlines_or_percent() -> None:
    tex = export_figure(_fig(), "c", title="a\nb\r\nc 100%", labels={"x": "l1\nl2"},
                        provenance={"command": "bopac-export-tex --title 'a\nb'"})["c.tex"]
    head = _header_lines(tex)
    assert all(ln.startswith("%") for ln in head)
    assert "% title: a\\nb\\nc 100%" in head and "% labels: x = l1\\nl2" in head


def test_compare_url_reconstruction(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("BOPAC_BOARD_URL", raising=False)
    assert export_tex.compare_url(["a", "b"], tmp_path / "results") == (
        "http://127.0.0.1:6006/compare?runs=a,b", "")
    assert export_tex.compare_url(["a"], tmp_path / "results_synthetic")[0].startswith(
        "http://127.0.0.1:6007/")
    url, note = export_tex.compare_url(["a"], tmp_path / "elsewhere")
    assert "port unknown" in note and url.endswith("runs=a")
    assert export_tex.compare_url(["a"], None, "http://h:1/") == ("http://h:1/compare?runs=a", "")
    monkeypatch.setenv("BOPAC_BOARD_URL", "http://env:9")
    assert export_tex.compare_url(["a"], tmp_path)[0] == "http://env:9/compare?runs=a"


def test_cli_header_keeps_the_url_verbatim_or_reconstructs(results: Path, tmp_path: Path) -> None:
    url = "http://example:6007/compare?runs=" + ",".join(_names(results)[:2]) + "&foo=bar"
    out = tmp_path / "o"
    assert export_tex.main([url, "--results", str(results), "--out", str(out), "--fig",
                            "convergence", "--title", "50 %\nx"]) == 0
    head = _header_lines((out / "convergence.tex").read_text())
    assert head[0] == f"% Source: {url}"
    cmd = next(ln for ln in head if ln.startswith("% command: "))
    assert "bopac-export-tex" in cmd and "--fig convergence" in cmd
    assert any(ln == "% runs: " + ", ".join(_names(results)[:2]) for ln in head)
    assert export_tex.main([",".join(_names(results)[:2]), "--results", str(results), "--out",
                            str(out), "--fig", "convergence", "--board-url", "http://b:1"]) == 0
    assert (out / "convergence.tex").read_text().startswith(
        "% Source: http://b:1/compare?runs=" + ",".join(_names(results)[:2]))


def test_board_popup_header_uses_the_page_url(results: Path) -> None:
    from bopac.board import tex_export

    names = _names(results)
    page = "http://127.0.0.1:6006/compare?runs=" + ",".join(names) + "&x=1"
    blob, _ = tex_export.export_zip(names, results, "convergence", page_url=page,
                                    title="T", flags=[], ignore_outliers=True)
    z = zipfile.ZipFile(__import__("io").BytesIO(blob))
    head = _header_lines(z.read("convergence.tex").decode())
    assert head[0] == f"% Source: {page}"
    cmd = next(ln for ln in head if ln.startswith("% command: "))
    assert "--title T" in cmd and "--no-survey" in cmd and "--clip-outliers" in cmd
    blob, _ = tex_export.export_zip(names, results, "convergence")
    assert "% Source: http://127.0.0.1:" in _header_lines(
        zipfile.ZipFile(__import__("io").BytesIO(blob)).read("convergence.tex").decode())[0]


# ------------------------------------------------------------------ automatic fields

def test_metric_labels_use_siunitx_and_pick_the_prefix_from_the_data() -> None:
    import numpy as np

    from bopac import export_auto as auto

    label, scale = auto.axis_label("best feasible gbw", np.array([5e7, 9e7]))
    assert label == r"Best feasible gain-bandwidth product (\si{\mega\hertz})"
    assert scale == pytest.approx(1e-6)
    label, scale = auto.axis_label("settleTime", np.array([3e-9, 8e-9]))
    assert label == r"Settling time (\si{\nano\second})" and scale == pytest.approx(1e9)
    label, scale = auto.axis_label("iq_ua", np.array([20.0, 50.0]))      # logged in microamps
    assert label == r"Quiescent current (\si{\micro\ampere})" and scale is None
    assert auto.axis_label("power_cl", np.array([2e-4]))[0].endswith(r"(\si{\micro\watt})")
    assert auto.axis_label("gain", np.array([40.0]))[0] == r"DC gain (\si{\decibel})"
    assert auto.axis_label("cmrr_db", np.array([60.0]))[0].endswith(r"(\si{\decibel})")
    assert auto.axis_label("sr_rise", np.array([2e6]))[0].endswith(r"(\si{\mega\volt\per\second})")
    # unknown names fall back to the escaped raw text; log_ columns and no-unit mode drop units
    assert auto.axis_label("my_metric", np.array([1.0])) == (r"my\_metric", None)
    assert r"\si" not in auto.axis_label("log_gbw", np.array([1e7]))[0]
    assert r"\si" not in auto.axis_label("gbw", np.array([1e7]), si=False)[0]
    assert auto.axis_label("trial")[0] == "Trial"
    assert auto.metric_phrase("settleTime") == "settling time"
    assert auto.metric_info("foo_mhz") is not None and auto.metric_info("foo") is None


def test_legend_labels_are_cleaned_and_mapped() -> None:
    from bopac.export_auto import clean_label, clean_labels

    assert clean_label("dcmp5-miller-plain") == "Plain BO"
    assert clean_label("dcmp10-ldo-oldprior-paper") == "MI dropout (old prior)"
    assert clean_label("syn-miller_analytic-random") == "Random dropout"
    assert clean_label("tsa_iq-turbo") == "TuRBO"
    assert clean_label("miller_go-random_search") == "Random search"
    assert clean_label("dcmp5-miller-mi-rbf") == "MI dropout (default kernel)"
    assert clean_label("dcmp5-miller-rbf") == "default kernel"
    assert clean_label("ota5t_gbw_20260101-000000", ["ota5t"]) == "ota5t_gbw"
    assert clean_label("mycampaign-special") == "mycampaign, special"
    both = clean_labels(["dcmp5-miller-plain", "dcmp6-miller-plain", "dcmp5-miller-turbo"])
    assert both["dcmp5-miller-turbo"] == "TuRBO" and both["dcmp5-miller-plain"] != "Plain BO"


def _batch_fig(results: Path, fn: str = "convergence_by_batch", **kw):
    from bopac.export_auto import context_from_runs

    names = _names(results)
    runs = export_tex.load_runs(names, results)
    return export_tex.build_figure(names, results, fn, runs=runs, **kw), context_from_runs(
        runs, fn, kw.get("metric"))


def test_auto_fields_title_labels_caption_and_figure_state(results: Path) -> None:
    from bopac.export_auto import auto_fields

    fig, ctx = _batch_fig(results)
    a = auto_fields(fig, ctx)
    assert a["title"] == "ota5t: best feasible gain-bandwidth product"
    assert a["ylabel"] == r"Best feasible gain-bandwidth product (\si{\mega\hertz})"
    assert a["yscale"] == pytest.approx(1e-6) and a["xlabel"] == "Trial"
    assert a["fig_label"] == "fig:ota5t-convergence-by-batch"
    assert "armA, armB" in a["caption"] and "median over 2 seeds per batch" in a["caption"]
    assert "5 initial survey" in a["caption"]
    assert a["bands"] is True and a["survey"] is True and a["ylog"] is False
    assert a["width"] == r"0.9\linewidth" and a["height"] == "6.5cm"
    mot, mctx = _batch_fig(results, "metric_over_trials_compare", metric="gain")
    assert auto_fields(mot, mctx)["title"] == "ota5t: DC gain over trials"
    assert auto_fields(mot, mctx)["fig_label"] == "fig:ota5t-metric-over-trials-compare-gain"


def test_user_values_beat_auto_values_and_the_header_marks_the_difference(results: Path) -> None:
    from bopac.export_auto import merge_options

    fig, ctx = _batch_fig(results)
    opts, given = merge_options(fig, ctx, {"title": "Mine", "labels": {"armA": "BO"},
                                           "bands": False, "ylabel": None})
    assert opts.title == "Mine" and not opts.bands and opts.labels["armA"] == "BO"
    assert given == {"title": "Mine", "labels": {"armA": "BO"}, "bands": False}
    assert "ylabel" in opts.auto and "title" not in opts.auto and "caption" not in opts.auto
    tex = export_figure(fig, "f", opts)["f.tex"]
    head = _header_lines(tex)
    assert "% title: Mine" in head and "% bands: False" in head
    assert any(ln.startswith("% ylabel: Best feasible") and ln.endswith("[auto]") for ln in head)
    assert any(ln.startswith("% y scale: 1e-06") and ln.endswith("[auto]") for ln in head)
    assert "% labels: armA = BO" in head
    preamble = next(ln for ln in tex.splitlines() if ln.startswith("% Preamble"))
    assert r"\usepackage{siunitx}" in preamble and r"\si{\mega\hertz}" in tex
    # equal to the auto value counts as auto; a caption (user or --figure-env) adds the figure
    same, _ = merge_options(fig, ctx, {"title": "ota5t: best feasible gain-bandwidth product"})
    assert "title" in same.auto and same.caption is None
    env, _ = merge_options(fig, ctx, {}, figure_env=True)
    assert env.caption and env.fig_label == "fig:ota5t-convergence-by-batch"
    assert merge_options(fig, ctx, {}, auto=False)[0].title is None


def test_y_data_is_rescaled_with_the_unit_prefix(results: Path) -> None:
    from bopac.export_auto import merge_options

    fig, ctx = _batch_fig(results)
    opts, _ = merge_options(fig, ctx, {}, data="inline")
    tex = export_figure(fig, "f", opts)["f.tex"]
    assert ",50)" in tex                               # 5e7 Hz -> 50 MHz
    assert "y scale: 1e-06" in tex


def test_cli_fills_everything_automatically_and_user_values_win(results: Path,
                                                                tmp_path: Path) -> None:
    names = ",".join(_names(results))
    out = tmp_path / "o"
    base = [names, "--results", str(results), "--out", str(out), "--fig", "convergence_by_batch"]
    assert export_tex.main(base) == 0
    tex = (out / "convergence_by_batch.tex").read_text()
    assert "title={ota5t: best feasible gain-bandwidth product}" in tex
    assert r"\si{\mega\hertz}" in tex and r"\begin{figure}" not in tex
    assert (out / "convergence_by_batch-00.dat").read_text().splitlines()[1] == "4 50"
    assert export_tex.main([*base, "--no-title"]) == 0
    assert "title=" not in (out / "convergence_by_batch.tex").read_text()
    assert export_tex.main([*base, "--figure-env", "--ylabel", "Mine", "--label", "armA=A"]) == 0
    tex = (out / "convergence_by_batch.tex").read_text()
    assert r"\begin{figure}" in tex and r"\label{fig:ota5t-convergence-by-batch}" in tex
    assert "ylabel={Mine}" in tex and r"\addlegendentry{A (n = 2)}" in tex
    assert export_tex.main([*base, "--no-auto"]) == 0
    tex = (out / "convergence_by_batch.tex").read_text()
    assert "ylabel={best feasible gbw}" in tex and r"\si" not in tex
    assert export_tex.main([*base, "--no-units"]) == 0
    assert r"\si" not in (out / "convergence_by_batch.tex").read_text()


def test_popup_prefills_every_field_from_the_figure(results: Path) -> None:
    from bopac.board import app as board_app
    from bopac.board import tex_export

    names = _names(results)
    vals = tex_export.prefill(names, results, "convergence_by_batch")
    assert set(vals) == {*tex_export.FIELD_IDS, "flags"}
    assert vals["title"].startswith("ota5t: best feasible") and r"\si{" in vals["ylabel"]
    assert vals["width"] == r"0.9\linewidth" and vals["fig_label"].startswith("fig:ota5t")
    assert vals["flags"] == ["bands", "survey"]
    assert r"\si" not in tex_export.prefill(names, results, "convergence",
                                            no_units=True)["ylabel"]
    metric = tex_export.prefill(names, results, "metric_over_trials_compare:gain")
    assert metric["title"].endswith("DC gain over trials") and metric["flags"] == ["survey"]

    board_app.set_results_dir(results)
    out = tex_export._prefill(1, "convergence_by_batch", None, names, False, ["inline", "bands"])
    *fields, flags, err, is_open = out
    assert fields[0] == vals["title"] and fields[-1] == vals["fig_label"]
    assert flags == ["bands", "survey", "inline"] and err == "" and not is_open
    bad = tex_export._prefill(1, "sensitivity_compare", None, names, False, [])
    assert bad[-1] is True and "no pgfplots conversion" in bad[-2]

    # blank fields at download time are filled automatically; filled ones win
    blob, _ = tex_export.export_zip(names, results, "convergence_by_batch", ylabel="Mine",
                                    caption="Cap.", flags=["bands"])
    tex = zipfile.ZipFile(__import__("io").BytesIO(blob)).read("convergence_by_batch.tex").decode()
    assert "ylabel={Mine}" in tex and r"\caption{Cap.}" in tex
    assert "title={ota5t: best feasible" in tex and "survey (" not in tex
    assert "--ylabel Mine" in tex and "--no-survey" in tex


@pytest.mark.skipif(not _HAVE_TEX, reason="no pdflatex with pgfplots")
def test_automatic_export_with_siunitx_compiles(results: Path, tmp_path: Path) -> None:
    names = ",".join(_names(results))
    sa = tmp_path / "sa"
    assert export_tex.main([names, "--results", str(results), "--out", str(sa), "--fig",
                            "convergence_by_batch", "--standalone"]) == 0
    _compile(sa, "convergence_by_batch.tex")
    doc = tmp_path / "doc"
    assert export_tex.main([names, "--results", str(results), "--out", str(doc / "fig"),
                            "--fig", "metric_over_trials_compare", "--metric", "gain",
                            "--figure-env", "--data-prefix", "fig/"]) == 0
    (doc / "main.tex").write_text(
        "\\documentclass{article}\n\\usepackage{pgfplots,siunitx}\n"
        "\\pgfplotsset{compat=1.5.1}\n\\begin{document}\n"
        "\\input{fig/metric_over_trials_compare_gain.tex}\n\\end{document}\n")
    _compile(doc, "main.tex")

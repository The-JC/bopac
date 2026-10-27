# Export a LaTeX figure

`bopac-export-tex` turns a board figure into pgfplots code. This page exports the convergence plot of the four runs of
[Compare two strategies](compare-strategies.md) and compiles it; both variants below were run and compiled with
`pdflatex` (TeX Live 2011, pgfplots 1.5.1, siunitx, standalone). The full option list is in [LaTeX figures](../export-tex.md).

## A standalone document, to look at it

```
$ bopac-export-tex "miller_analytic_settleTime_20261015-081103,miller_analytic_settleTime_20261015-081103-2,miller_analytic_settleTime_20261015-081210,miller_analytic_settleTime_20261015-081215" \
      --results results_synthetic/compare --fig convergence_by_batch --out figures_demo --standalone \
      --palette colorblind --ylog --label "syn-miller_analytic-plain=Plain BO" \
      --label "syn-miller_analytic-random=Random dropout" --width 12cm --height 6cm
figures_demo/convergence_by_batch.tex
figures_demo/convergence_by_batch-00.dat
figures_demo/convergence_by_batch-01.dat
figures_demo/convergence_by_batch-02.dat
figures_demo/convergence_by_batch-03.dat
$ cd figures_demo && pdflatex convergence_by_batch.tex
...
Output written on convergence_by_batch.pdf (1 page, 35072 bytes).
```

The runs are the four run names (what the compare URL carries after `runs=`), `--results` is the directory they are in,
`--fig` is any figure function of `bopac.analysis` (`bopac-export-tex --list`), `--label KEY=TEXT` renames a legend entry (the key is the
batch name, which is `<prefix>-<problem>-<arm>` for a study) and `--standalone` writes a complete document. One `.dat` file per trace holds the
numbers; the `.tex` only holds the plot.

The `.tex` starts with a comment block that says where it came from, so a figure can be redone months later:

```
% Source: http://127.0.0.1:6006/compare?runs=miller_analytic_settleTime_20261015-081103,...
% Written by bopac.export_tex (file convergence_by_batch); re-run instead of editing.
% figure: convergence_by_batch
% results dir: results_synthetic/compare
% command: bopac-export-tex miller_analytic_settleTime_20261015-081103,... --fig convergence_by_batch --out ...
% title: miller\_analytic: best feasible settling time  [auto]
% ylabel: Best feasible settling time (\si{\nano\second})  [auto]
% labels: syn-miller_analytic-plain = Plain BO; syn-miller_analytic-random = Random dropout
% palette: colorblind
% ...
% Preamble: \usepackage{pgfplots}  \pgfplotsset{compat=1.18}  \usepackage{siunitx}
\documentclass[border=5pt]{standalone}
\usepackage{pgfplots}
...
    ylabel={Best feasible settling time (\si{\nano\second})},
    ymode=log,
...
  \addplot[color=bpc2, line width=1pt, const plot mark left, mark=none]
    table[x=x, y=y] {convergence_by_batch-01.dat};
  \addlegendentry{Plain BO (n = 2)}
```

Everything marked `[auto]` was derived from the figure: the title, the axis label with the unit chosen from the data
(`settleTime` is in seconds; the y data are multiplied by 10^9 and labelled `\si{\nano\second}`), the `(n = 2)` seed count,
the survey marker. Anything you pass (`--title`, `--ylabel`, ...) wins. The `Source:` line is a link that opens the
same comparison in the board when it is running on the port it names; `--board-url` or `$BOPAC_BOARD_URL` change it.

## For a thesis: a figure environment and a data prefix

```
$ bopac-export-tex "miller_analytic_settleTime_20261015-081103,...-081215" --results results_synthetic/compare \
      --fig convergence_by_batch --out thesis/fig --data-prefix fig/ --palette colorblind --ylog \
      --label "syn-miller_analytic-plain=Plain BO" --label "syn-miller_analytic-random=Random dropout" \
      --width '0.9\linewidth' --height 6cm \
      --caption 'Best feasible settling time, median and min--max over 2 seeds.' --fig-label fig:conv
```

(The run names are shortened with `...` in this listing; the command that was run has all four.) With a caption or a label
the file contains the `figure` environment, and `--data-prefix fig/` makes the plot read `table[x=x, y=y] {fig/convergence_by_batch-00.dat}`:
the path of the `.dat` files as seen from the *main* `.tex` (`\input` resolves paths relative to the main file). The thesis
side is one line, tested here with this `main.tex`:

```latex
\documentclass{article}
\usepackage{pgfplots}
\pgfplotsset{compat=1.5}
\usepackage{siunitx}
\begin{document}
\input{fig/convergence_by_batch.tex}
\end{document}
```

`pdflatex main.tex` writes `main.pdf` (1 page). `--inline` embeds the numbers in the `.tex` instead (one file, no prefix).

## From Python, and from the dashboard

```python
from bopac import export_tex

names = [...]                                         # the four run names
fig = export_tex.build_figure(names, "results_synthetic/compare", "convergence_by_batch")
files = export_tex.export_figure(fig, "conv", palette="colorblind", data_prefix="fig/")
export_tex.write_files(files, "thesis/fig")           # {file name: text}
```

The board's compare page has **Export to LaTeX...** next to *ignore outliers*: the same options as a form, a zip with the `.tex` and
the `.dat` files. Bars, heat maps, contours and parallel coordinates are refused with a message rather than drawn wrongly
([what converts](../export-tex.md#what-converts)).

## Clean up

```
$ rm -r figures_demo thesis
```

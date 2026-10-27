# LaTeX figures (pgfplots)

`bopac-export-tex` turns a board figure into native LaTeX (TikZ/pgfplots) instead of a
screenshot: fonts match the thesis, the plot stays vector, and the title, axis labels, legend
names, size, colours and line styles are options. The figure is not redrawn — the Plotly
figure `bopac.analysis` builds for the board is converted trace by trace, so what you see on the
board is what is exported.

## Preamble

In the thesis preamble (pgfplots is built on TikZ):

```latex
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}              % your installed version, or `newest`
\usepgfplotslibrary{groupplots}        % only for multi-row figures (model_uncertainty)
```

The generated code only needs pgfplots 1.5; it works under `article` and with the `standalone`
class (`--standalone` writes a complete document of that kind). Both forms were compiled with
`pdflatex` of TeX Live 2011 (pgfplots 1.5.1) in [the example](examples/latex-figure.md).

## Command line

```bash
uv run bopac-export-tex \
    "http://localhost:6006/compare?runs=ota_logei_s1,ota_logei_s2,ota_ts_s1,ota_ts_s2" \
    --fig convergence_by_batch --out thesis/fig/ --data-prefix fig/ \
    --title 'Convergence of $f_\mathrm{GBW}$' --ylabel 'GBW (Hz)' \
    --label 'ota_logei=LogEI' --label 'ota_ts=Thompson' \
    --width '0.85\linewidth' --height 6cm --palette colorblind --ylog \
    --caption 'Best feasible GBW, median and min--max over seeds.' --fig-label fig:conv
```

`runs` is the comma-separated list of the compare page (or the whole compare URL);
`--results results_synthetic` picks the results directory as for `bopac-board`. It writes
`convergence_by_batch.tex` and one `convergence_by_batch-NN.dat` per trace into `--out`. Then:

```latex
\begin{figure}[t]
  \centering
  \input{fig/convergence_by_batch.tex}   % path of the .tex from the main document
  \caption{...}
\end{figure}
```

With `--caption` / `--fig-label` the file already contains the `figure` environment; without
them it is a bare `tikzpicture` to put in your own.

**Data paths.** `\input` resolves paths relative to the *main* `.tex`, not to the file that is
input. `--data-prefix fig/` writes `table {fig/convergence_by_batch-00.dat}`; use the folder the
`.dat` files end up in, seen from the main document. `--inline` embeds the numbers in the `.tex`
instead (one file, no prefix, bigger file).

| Option | Effect |
|---|---|
| `--fig NAME` | any `bopac.analysis` figure function: `convergence`, `convergence_by_batch`, `feasibility`, `metric_over_trials_compare` (+ `--metric M`), `model_uncertainty` (one run), `model_uncertainty_compare`, `objective_over_time`; `--list` prints them |
| `--out DIR`, `--name STEM` | output directory (default `figures`) and file stem (default from `--fig` / `--metric`) |
| `--kw KEY=VALUE` | extra argument of that function (a Python literal) |
| `--title T` / `--no-title` | replace / drop the title |
| `--xlabel`, `--ylabel` | axis labels (every panel's y label in a multi-row figure) |
| `--panel-title N=T`, `--panel-ylabel N=T` | per-panel text, panels numbered from the top |
| `--label KEY=TEXT` | legend entry text; KEY is a batch name, a run name or the full legend text. A batch name keeps its ` (n = k)` suffix |
| `--legend` | `none`, `below`, or a pgfplots `legend pos` (`north east`, `outer north east`, ...) |
| `--width`, `--height` | `12cm`, `0.9\linewidth`; the height is per panel in multi-row figures |
| `--palette` | `dashboard` (the board's colours), `colorblind` (Okabe-Ito), `grayscale` (also cycles dash styles), or `#hex,#hex,...` |
| `--dashes cycle` | one dash style per colour; `--line-width`, `--marker-size` (pt), `--font-size small` |
| `--xlog/--no-xlog`, `--ylog/--no-ylog` | force or remove log axes |
| `--no-bands`, `--no-survey`, `--no-grid` | drop the min-max band / the survey line / the grid |
| `--clip-outliers` | the board's *ignore outliers* switch |
| `--axis-opt KEY=VALUE` | any pgfplots axis option, e.g. `--axis-opt 'scaled ticks=false'` |
| `--standalone`, `--compat` | complete `standalone` document, compiles with `pdflatex` (`--compat` is its pgfplots `compat`, default `newest`) |
| `--figure-env`, `--caption`, `--fig-label`, `--placement` | wrap the plot in a `figure` environment (automatic caption and label with `--figure-env`; giving `--caption` or `--fig-label` does it too); placement defaults to `htbp` |
| `--no-auto`, `--no-units`, `--yscale F` | switch the derived fields off / leave siunitx units and data rescaling out / multiply the y data by `F` |
| `--board-url URL` | base of the `Source:` link in the header (default `$BOPAC_BOARD_URL`, else by results directory) |

Text you pass (`--title`, `--label`, labels, `--caption`) is LaTeX and used verbatim, so
`$f_\mathrm{GBW}$` and `\si{\hertz}` work (mind your shell's quoting; single quotes in bash/tcsh).
Text that comes from the figure (run names, `conv_acq`, `±`) is escaped automatically.

## Automatic fields

Nothing has to be typed: every field is derived from the figure and each can be overridden
(`--no-auto` switches the derivation off, `--no-title` drops just the title).

- **Axis labels**: `best feasible settleTime`, `iq_ua`, `gbw`, `power_cl`, `log_*` become
  readable text with siunitx units, e.g. `Settling time (\si{\nano\second})`. The SI prefix is
  chosen from the data, and the exported y data are multiplied accordingly (nanoseconds, not
  `1e-9`); the header says `y scale: ... [auto]`. The table is `export_auto.METRIC_LABELS`
  (name, unit, scale of the logged value, whether it takes a prefix); names ending in `_db`,
  `_ua`, `_ns`, `_mhz`, ... are recognised too, and unknown names stay as escaped raw text.
  `--no-units` leaves units out. Needs `\usepackage{siunitx}`, which the header's preamble
  line lists whenever it is used.
- **Legend entries**: run / batch ids lose campaign prefixes (`dcmp5-miller-`,
  `syn-miller_analytic-`, timestamps) and arm
  names are mapped (`plain` Plain BO, `random` Random dropout, `paper`/`mi` MI dropout, `turbo`
  TuRBO, `random_search` Random search; kernels `rbf` default kernel, `oldprior` old prior), so
  `dcmp10-ldo-oldprior-paper` reads `MI dropout (old prior)`. A batch keeps its `(n = k)`
  suffix. `ARM_NAMES` / `KERNEL_NAMES` are the tables; `--label KEY=text` overrides one entry.
- **Title**: `circuit: best feasible settling time`, `circuit: gain over trials`, ...
- **Caption and label**: `--figure-env` wraps the picture in a `figure` with a generated caption
  (runs / batches, seeds per batch, what the band is, survey length) and a label such as
  `fig:miller-convergence-by-batch`; giving `--caption` or `--fig-label` does the same.
- Width, height, log axes, bands and survey line follow the figure.

The header records the final values and marks the automatic ones with `[auto]`
(`auto labels:` lists the automatic legend entries). In the dashboard popup all fields are
filled when it opens, when you change the figure, and on **reset to auto**; edited values
win, blank fields are filled again on download, an empty caption and label give a bare
picture. In Python: `export_auto.merge_options(fig, ctx, user_values)` returns the
`TexOptions` for `export_figure`.

## Header comment

Every exported `.tex` (fragment, figure environment, `--standalone`, the dashboard zip) starts
with a comment block that says where it came from and how to redo it:

```latex
% Source: http://127.0.0.1:6006/compare?runs=ota_logei_s1,ota_ts_s1
% figure: convergence_by_batch
% runs: ota_logei_s1, ota_ts_s1
% command: bopac-export-tex http://127.0.0.1:6006/compare?runs=... --fig convergence_by_batch ...
% title: Convergence of $f_\mathrm{GBW}$
% labels: ota_logei = LogEI
% palette: colorblind
% ... width, height, log axes, bands, survey marker, clip outliers, data prefix, standalone,
% created, bopac version, git commit
```

`Source` is the compare URL you passed to the CLI, verbatim, or the page you exported from in
the dashboard (including its `runs=` list). With bare run names it is rebuilt as
`http://127.0.0.1:PORT/compare?runs=a,b`: port 6006 for a results directory named `results`,
6007 for `results_synthetic`; `--board-url` or `$BOPAC_BOARD_URL` set the base. For any other
directory the header says the port is unknown instead of guessing. In Python pass
`source_url=export_tex.compare_url(names, results)[0]` and `provenance={...}` (extra lines).
Newlines in values are written as `\n`, so no value can end the comment.

## From the dashboard

The compare page has **Export to LaTeX…** next to the *ignore outliers* switch. Pick the figure
(or one *metric over trials*), edit title, axis labels, size, palette and legend names
(`KEY=text` per line), and download a zip with the `.tex` and its `.dat` files. The *data path in
the thesis* field is the `--data-prefix`. Figures that cannot be converted show the reason in
the dialog. Single-run pages do not have the button yet; use the CLI for `model_uncertainty`.

## From Python

```python
from bopac import analysis, export_tex
fig = export_tex.build_figure(names, "results", "convergence_by_batch")   # as the board builds it
files = export_tex.export_figure(fig, "conv", title="Convergence", labels={"ota_ts": "Thompson"},
                                 palette="colorblind", data_prefix="fig/")   # {name: text}
export_tex.write_files(files, "thesis/fig")
```

`export_tex.figure_to_pgfplots(fig, **options)` returns one self-contained string (data inline).
Any Plotly figure works, e.g. one you changed yourself first. The options are the `TexOptions`
fields.

## What converts

Supported: line and marker traces (step lines, `fill="toself"` bands, dashes, marker opacity),
linear and log axes with ranges, vertical/horizontal reference lines and rectangles (the survey
marker, 0.95 coverage line, forbidden bands), subplot grids with their titles
(`groupplots`; stacked panels sharing an x axis get one x range).

Refused with an explanatory message (no wrong plot is written): bars, boxes, violins, histograms,
heatmaps/contours, parallel coordinates, polar and 3D traces (`sensitivity_compare`,
`objective_distribution_compare`, `acqf_*`, `parallel_coordinates`, ...); per-point marker
colours, text labels, error bars, `fill` other than `toself`, categorical/date axes, secondary
axes, annotations with arrows. Legend titles and hover text are dropped. Tick labels use
pgfplots' own number format rather than the board's SI prefixes (`--axis-opt` can change it).

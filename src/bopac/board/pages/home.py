"""Home page: runs under `results/` -- running cards on top, a finished
DataTable below, both searchable, auto-refreshing while anything is live.
"""

from __future__ import annotations

from datetime import datetime

import dash
import dash_bootstrap_components as dbc
import pandas as pd
from dash import ALL, MATCH, Input, Output, State, callback, ctx, dash_table, dcc, html

from bopac.board import data
from bopac.board.components import (
    confirm_ids,
    confirm_modal,
    dark_table_styles,
    format_index_value,
    run_card,
)

_DEL = "home-del"  # confirm_modal prefix
_DELN = "home-deln"  # confirm_modal prefix for the multi-run (selected / whole batch) delete

# `stale` (a crashed / SIGKILLed run) rides in the Running section, badged --
# that is where you look for an in-progress run, and "it died" is the useful
# signal. Everything else is Finished.
RUNNING_STATES = {"running", "stale"}

_LIVE_MS = 5_000     # poll cadence while something is running
_IDLE_MS = 30_000    # slow heartbeat otherwise -- still catches a newly started run

#: columns shown in the Finished table, in order (subset of `_RUN_INDEX_COLS`).
#: No `batch_id` column -- unlike the Running section's cards, the Finished
#: table is itself split one-per-batch (see `build_finished_section`), so
#: which batch a row belongs to is already conveyed by which table it's in.
FINISHED_COLS = [
    "name", "problem", "objective", "goal", "state",
    "trials_done", "feasible", "best_value", "gen_strategy", "wall_s", "finished_at",
]
_SEARCH_FIELDS = ("name", "problem", "objective")

#: Pattern-matching id shared by the solo (`group=""`) catch-all table and
#: every per-batch table -- lets the row-click / selection-sync / compare /
#: delete callbacks below address "every currently-rendered Finished table"
#: uniformly with one `Input(_finished_table_id(ALL), ...)` instead of a
#: fixed id plus a separate pattern-matched case for batches.
def _finished_table_id(group):
    return {"kind": "finished-table", "group": group}


#: Pattern-matching id for each batch's own collapsible `html.Details` --
#: same reasoning as `_finished_table_id`: `open` (native browser expand/
#: collapse) needs to survive a periodic rebuild the same way selection
#: does, via `_sync_open_batches` mirroring it into `home-open-batches`,
#: or a user mid-batch gets it silently collapsed out from under them every
#: `_refresh` (it defaults to closed every time otherwise -- see
#: `build_finished_section`).
def _finished_details_id(group):
    return {"kind": "finished-batch-details", "group": group}


#: Pattern-matching id for each batch's "select all" checkbox -- ticks every
#: row of that batch's own table (`_batch_select_all`), so a whole `--repeat`
#: batch goes into "Compare selected" in one click, alongside anything else
#: already ticked.
def _batch_select_all_id(group):
    return {"kind": "finished-batch-all", "group": group}


def _results_dir():
    from bopac.board import app as _app

    return _app.results_dir()


# ----------------------------------------------------------- pure helpers

def annotate_state(index_df: pd.DataFrame, results_dir) -> pd.DataFrame:
    """Return a copy of `index_df` with each `running` row's `state`
    re-checked against `data.run_state` (pid / journal-age -> `stale`)."""
    df = index_df.copy()
    if df.empty:
        return df
    def _state(row):
        if row["state"] != "running":
            return row["state"]
        try:
            return data.run_state(row["name"], results_dir)
        except (OSError, ValueError):
            return row["state"]

    df["state"] = df.apply(_state, axis=1)
    return df


def filter_index(index_df: pd.DataFrame, search: str | None) -> pd.DataFrame:
    """Rows whose name / problem / objective contains `search` (case-insensitive)."""
    if not search or index_df.empty:
        return index_df
    s = search.strip().lower()
    if not s:
        return index_df
    hay = pd.Series("", index=index_df.index)
    for f in _SEARCH_FIELDS:
        if f in index_df.columns:
            hay = hay.str.cat(index_df[f].fillna("").astype(str).str.lower(), sep=" ")
    return index_df[hay.str.contains(s, regex=False)]


def split_index(index_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`(running_df, finished_df)` by `state`."""
    if index_df.empty:
        return index_df, index_df
    running = index_df[index_df["state"].isin(RUNNING_STATES)]
    finished = index_df[~index_df["state"].isin(RUNNING_STATES)]
    return running, finished


def finished_table_records(finished_df: pd.DataFrame) -> list[dict]:
    """Formatted `list[dict]` rows for the Finished DataTable."""
    out = []
    for _, row in finished_df.iterrows():
        out.append({c: format_index_value(c, row.get(c)) for c in FINISHED_COLS})
    return out


def has_live_runs(index_df: pd.DataFrame) -> bool:
    return not index_df.empty and bool(index_df["state"].isin(RUNNING_STATES).any())


def group_by_batch(df: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """`(batches, solo)` -- `batches` maps each non-empty `batch_id` (see
    `journal.open_run`; set by `cli.py`'s `--repeat N`) to its rows, in first-
    seen order; `solo` is every row with no `batch_id` (a standalone run, or
    one from before this field existed) unchanged. Pure/reusable by both the
    Running cards and (were it ever needed) the Finished table."""
    if df.empty or "batch_id" not in df.columns:
        return {}, df
    has_batch = df["batch_id"].notna() & (df["batch_id"].astype(str) != "")
    # Not `dict(...)`: pandas' DataFrameGroupBy raises `TypeError: 'str'
    # object is not callable` when passed straight to dict() on the
    # installed pandas version here, despite being a normal iterable of
    # (key, group) pairs otherwise -- confirmed directly before "simplifying"
    # this per ruff's C416 suggestion. The comprehension works.
    batches = {
        str(bid): group for bid, group in df[has_batch].groupby("batch_id", sort=False)
    }
    return batches, df[~has_batch]


def _batch_summary(group: pd.DataFrame) -> str:
    counts = group["state"].value_counts()
    return f"{len(group)} run(s) -- " + ", ".join(f"{n} {s}" for s, n in counts.items())


def _finished_batch_summary(bid: str, group: pd.DataFrame) -> str:
    """Same shape as `_batch_summary`, plus the batch's own overall best
    value -- `max`/`min` per this batch's `goal` (every row in one batch
    shares the same problem/objective, since a batch is one `--repeat N`
    launch of one config), so the header answers "did any of these N seeds
    find something good" without opening it."""
    bits = _batch_summary(group)
    vals = group["best_value"].dropna() if "best_value" in group.columns else pd.Series(dtype=float)
    if vals.empty:
        return f"Batch {bid} — {bits}"
    goal = group["goal"].iloc[0] if "goal" in group.columns and not group.empty else ""
    best = vals.max() if goal == "max" else vals.min()
    return f"Batch {bid} — {bits} — best {format_index_value('best_value', best)}"


def _batch_view_href(group: pd.DataFrame) -> str:
    """One-click "view this whole batch" link -- `/compare?runs=<every
    finished run in the batch>` (2+ runs), or straight to the lone run's own
    page for a 1-run batch (`/compare` needs 2+ to mean anything). Every
    row in `group` is already finished (`build_finished_section` only calls
    this per batch there), so no state filtering needed."""
    names = list(group["name"])
    if len(names) >= 2:
        return "/compare?runs=" + ",".join(names)
    if names:
        return f"/run/{names[0]}"
    return ""


# ----------------------------------------------------------- section builders

def build_running_section(running_df: pd.DataFrame):
    if running_df.empty:
        return None
    batches, solo = group_by_batch(running_df)
    children = [html.H4("Running", className="mt-2")]
    # each `--repeat` launch nested under one collapsible header (open by
    # default -- this is exactly where watching N campaigns together matters
    # most), a standalone run rendered flat, same as before this feature.
    for bid, group in batches.items():
        children.append(
            html.Details(
                [
                    html.Summary(f"Batch {bid} — {_batch_summary(group)}", className="fw-bold"),
                    html.Div(
                        [run_card(r) for _, r in group.iterrows()],
                        className="ms-3 mt-2 border-start ps-3",
                    ),
                ],
                open=True,
                className="mb-3",
            )
        )
    children.extend(run_card(r) for _, r in solo.iterrows())
    return html.Div(children)


#: per-state colour for the `state` cell (dark ground) -- matches the badges.
_STATE_CELL_COLOR = {
    "finished": "#2fc276", "interrupted": "#8a91a3", "stale": "#f5b641",
    "running": "#1c9aad", "unknown": "#8a91a3",
}


def build_finished_table(
    finished_df: pd.DataFrame, selected_names: frozenset[str] = frozenset(), *, group: str = "",
):
    """`selected_names` (run names, not row indices -- see `_selected_names`)
    re-selects those rows in the freshly-built table. Every periodic refresh
    (`_refresh`) rebuilds this table from scratch (a new component instance,
    not a patch of the old one), so `selected_rows` would otherwise always
    come back to `[]` -- the ticked checkboxes a user was about to hit
    "Compare selected" with, cleared out from under them every 5-30s.

    `group` is this table's slot in the pattern-matching id every Finished
    table shares (see `_finished_table_id`) -- `""` for the solo catch-all,
    a `batch_id` for one batch's own table (see `build_finished_section`)."""
    styles = dark_table_styles()
    styles["style_data_conditional"] = [
        *styles["style_data_conditional"],
        *[
            {"if": {"filter_query": f'{{state}} = "{s}"', "column_id": "state"}, "color": c}
            for s, c in _STATE_CELL_COLOR.items()
        ],
    ]
    records = finished_table_records(finished_df)
    selected_rows = [i for i, r in enumerate(records) if r.get("name") in selected_names]
    return dash_table.DataTable(
        id=_finished_table_id(group),
        columns=[{"name": c, "id": c} for c in FINISHED_COLS],
        data=records,
        sort_action="native",
        filter_action="native",
        row_selectable="multi",
        selected_rows=selected_rows,
        page_size=25,
        **styles,
    )


def build_finished_section(
    finished_df: pd.DataFrame,
    selected_names: frozenset[str] = frozenset(),
    open_batches: frozenset[str] = frozenset(),
):
    """`open_batches` (batch ids, mirrored from `_sync_open_batches` the same
    way `selected_names` mirrors table selection) re-expands those batches
    in the freshly-built section -- every batch defaults `open=False`
    otherwise (see below), which would otherwise silently re-collapse one a
    user just opened on every periodic `_refresh`."""
    batches, solo = group_by_batch(finished_df)
    children = [html.H4("Finished", className="mt-3")]
    # Collapsed by default -- unlike Running (open=True, where there are
    # usually few *active* batches and you want to see them immediately),
    # Finished history accumulates across every campaign ever run; the
    # common case is "glance at the latest", not "re-expand last week's
    # batches on every load". A batch the user has actually opened
    # (`open_batches`) stays open across refreshes regardless.
    for bid, group_df in batches.items():
        children.append(
            html.Details(
                [
                    html.Summary(_finished_batch_summary(bid, group_df), className="fw-bold"),
                    # A sibling of <summary>, not nested inside it: a link
                    # *inside* <summary> still fires the native expand/
                    # collapse toggle on click (it bubbles up), so "view the
                    # whole batch in one click" needs it outside -- which
                    # also means it works without expanding the batch first.
                    html.A(
                        "view batch", href=_batch_view_href(group_df),
                        className="small ms-3",
                    ),
                    dbc.Button(
                        "delete batch", id={"kind": "home-delete-batch", "batch": bid},
                        size="sm", color="danger", outline=True, class_name="ms-3 py-0",
                    ),
                    dbc.Checkbox(
                        id=_batch_select_all_id(bid),
                        label="select all for compare",
                        value=batch_fully_selected(group_df, selected_names),
                        class_name="small ms-3 d-inline-block",
                    ),
                    html.Div(
                        build_finished_table(group_df, selected_names, group=bid),
                        className="ms-3 mt-2",
                    ),
                ],
                id=_finished_details_id(bid),
                open=bid in open_batches,
                className="mb-3",
            )
        )
    # The solo catch-all always renders, even when empty and batches exist
    # -- keeps at least one Finished table's id present whenever the page
    # has any finished runs at all, so a first-ever batch doesn't leave the
    # section with only collapsed batches and nothing to click through.
    if not solo.empty or not batches:
        children.append(build_finished_table(solo, selected_names, group=""))
    return html.Div(children)


def batch_fully_selected(group_df: pd.DataFrame, selected_names: frozenset[str]) -> bool:
    """Whether every run of a batch is ticked -- the batch's "select all"
    checkbox state after a rebuild."""
    names = set(group_df["name"]) if "name" in group_df.columns else set()
    return bool(names) and names <= selected_names


def batch_select_all(trigger: str, checked, selected_rows, table_data) -> tuple[list, bool]:
    """`(selected_rows, checked)` for one batch's table + checkbox:
    the checkbox (`trigger == "checkbox"`) ticks every row or none; a row
    tick keeps the checkbox honest (checked iff every row is ticked)."""
    n = len(table_data or [])
    if trigger == "checkbox":
        return (list(range(n)) if checked else []), bool(checked)
    rows = list(selected_rows or [])
    return rows, bool(n) and len(set(rows)) == n


def empty_state():
    return dbc.Alert(
        [
            html.P("No runs under results/.", className="mb-1 fw-bold"),
            html.Span("Start one: "),
            html.Code("bopac-run --config configs/<name>.yaml"),
        ],
        color="light",
    )


#: the last `render_sections` result and its key -- most 5 s ticks see the same index
#: (a live run appends a trial every few seconds to minutes), and rebuilding ~140 batch
#: tables row by row was ~0.4 s of every tick
_SECTIONS_CACHE: dict[tuple, tuple] = {}


def render_sections(
    index_df: pd.DataFrame,
    search: str | None,
    selected_names: frozenset[str] = frozenset(),
    open_batches: frozenset[str] = frozenset(),
):
    """Both home sections for the current index + search box (the previous call's
    components again when nothing they show has changed)."""
    if index_df.empty:
        return empty_state(), None
    key = (index_df.to_json(double_precision=15), search, frozenset(selected_names),
           frozenset(open_batches))
    hit = _SECTIONS_CACHE.get(key)
    if hit is not None:
        return hit
    filtered = filter_index(index_df, search)
    running_df, finished_df = split_index(filtered)
    out = (
        build_running_section(running_df),
        build_finished_section(finished_df, selected_names, open_batches),
    )
    _SECTIONS_CACHE.clear()
    _SECTIONS_CACHE[key] = out
    return out


# ------------------------------------------------------------------- layout

def layout(**_kwargs):
    return html.Div(
        [
            dcc.Location(id="home-nav", refresh=True),
            html.Div(
                [
                    html.H2("bopac", className="mb-0"),
                    html.Code(str(_results_dir().resolve()), className="text-muted"),
                ],
                className="mb-2",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Input(id="home-search", placeholder="search runs", size="sm"),
                        width="auto",
                    ),
                    dbc.Col(
                        html.Span(id="home-updated", className="text-muted small"), width="auto"
                    ),
                    dbc.Col(
                        dbc.Button("Compare selected", id="home-compare-btn", size="sm",
                                   color="primary", outline=True, href="", disabled=True),
                        width="auto",
                    ),
                    dbc.Col(
                        dbc.Button("Delete selected", id="home-delsel-btn", size="sm",
                                   color="danger", outline=True, disabled=True),
                        width="auto",
                    ),
                    dbc.Col(dcc.Link("Trash", href="/trash", className="small"), width="auto"),
                ],
                class_name="g-2 align-items-center mb-3",
            ),
            dcc.Interval(id="home-tick", interval=5000),
            # Selected run *names* (not any Finished table's own
            # `selected_rows` indices) -- exists from the very first render,
            # unlike the Finished tables themselves (`_finished_table_id`),
            # which only exist once `_refresh` has populated `home-finished`
            # at least once. `_refresh`'s State can't target one of them
            # directly: `home-tick`'s first tick fires before any of them
            # exist, and Dash's client-side validator rejects a State on a
            # not-yet-existing id at dispatch time -- silently, before the
            # request is even sent.
            dcc.Store(id="home-selected-runs", data=[]),
            # Which batches the user has expanded -- same reasoning as
            # `home-selected-runs` above, and the same fix for the same
            # class of bug: without this, every batch defaults `open=False`
            # on every rebuild (see `build_finished_section`), so an
            # in-progress batch collapses itself shut from under the user
            # every `_refresh` tick.
            dcc.Store(id="home-open-batches", data=[]),
            confirm_modal(_DEL),
            confirm_modal(_DELN),
            html.Div(id="home-running"),
            html.Div(id="home-finished"),
        ]
    )


def _rebuild(
    search,
    selected_names: frozenset[str] = frozenset(),
    open_batches: frozenset[str] = frozenset(),
):
    index_df = annotate_state(data.get_index(_results_dir()), _results_dir())
    return (*render_sections(index_df, search, selected_names, open_batches), index_df)


def open_batches_from_all(open_flags, detail_ids) -> frozenset[str]:
    """Union of every batch id whose `html.Details` is currently `open` --
    the `ALL` pattern-match Input/State pair Dash hands `_sync_open_batches`
    are parallel lists, same length and order, one entry per matching
    `_finished_details_id` component."""
    out: set[str] = set()
    for is_open, id_ in zip(open_flags or [], detail_ids or [], strict=False):
        if is_open and isinstance(id_, dict):
            group = id_.get("group")
            if isinstance(group, str):
                out.add(group)
    return frozenset(out)


def selected_names_from_all(selected_rows_list, table_data_list) -> frozenset[str]:
    """Union of `selected_names_from_table` across every currently-rendered
    Finished table (the solo catch-all plus one per batch) -- the `ALL`
    pattern-match Input/State pair Dash hands a callback are parallel lists,
    same length and order, one entry per matching `_finished_table_id`
    component. Ticking a row in any one of them (batch or solo) must count
    toward the same combined selection/compare set."""
    out: set[str] = set()
    for rows, table_data in zip(selected_rows_list or [], table_data_list or [], strict=False):
        out |= selected_names_from_table(rows, table_data)
    return frozenset(out)


def selected_names_from_table(selected_rows, table_data) -> frozenset[str]:
    """Row *names*, not the raw `selected_rows` indices `_refresh` gets from
    the table's own `State` -- indices are meaningless across a rebuild
    (native sort/filter can reorder or drop rows), so the previous
    selection is captured as names here and re-resolved by
    `build_finished_table` against the freshly built table."""
    if not selected_rows or not isinstance(table_data, list):
        return frozenset()
    return frozenset(
        table_data[i]["name"] for i in selected_rows
        if 0 <= i < len(table_data) and isinstance(table_data[i], dict)
    )


def apply_delete(target: str | None, results_dir) -> bool:
    """Soft-delete `target`. Returns whether a delete happened. Never raises --
    a busy / vanished run is a silent no-op."""
    if not target:
        return False
    try:
        data.trash_run(target, results_dir)
    except (data.RunBusyError, OSError, ValueError):
        return False
    return True


def apply_delete_many(names, results_dir) -> tuple[list[str], list[str]]:
    """Soft-delete each of `names`; `(deleted, skipped)` -- a busy / vanished
    run lands in `skipped` and never stops the rest."""
    deleted, skipped = [], []
    for n in names:
        (deleted if apply_delete(n, results_dir) else skipped).append(n)
    return deleted, skipped


def batch_run_names(index_df: pd.DataFrame, batch_id: str) -> list[str]:
    """Names of every finished run (not running / stale) in one `--repeat`
    batch."""
    _, finished = split_index(index_df)
    batches, _ = group_by_batch(finished)
    group = batches.get(str(batch_id))
    return [] if group is None else [str(n) for n in group["name"]]


@callback(
    Output("home-running", "children"),
    Output("home-finished", "children"),
    Output("home-updated", "children"),
    Output("home-tick", "interval"),
    Input("home-tick", "n_intervals"),
    Input("home-search", "value"),
    State("home-selected-runs", "data"),
    State("home-open-batches", "data"),
)
def _refresh(_n, search, selected_names, open_batches):
    # Carry the user's checked rows (and expanded batches) across the
    # rebuild this tick triggers -- see `build_finished_table`'s docstring;
    # a fresh DataTable/Details instance would otherwise silently reset
    # `selected_rows`/`open` every poll. Reads the Stores, not a Finished
    # table/Details directly -- see their comments in `layout()`.
    running, finished, index_df = _rebuild(
        search, frozenset(selected_names or []), frozenset(open_batches or []),
    )
    stamp = f"updated {datetime.now().strftime('%H:%M:%S')}"  # noqa: DTZ005 -- local wall clock
    return running, finished, stamp, _LIVE_MS if has_live_runs(index_df) else _IDLE_MS


@callback(
    Output("home-selected-runs", "data"),
    Input(_finished_table_id(ALL), "selected_rows"),
    State(_finished_table_id(ALL), "data"),
    prevent_initial_call=True,
)
def _sync_selected_runs(selected_rows_list, table_data_list):
    """Mirrors every Finished table's own (ticked-checkbox) selection --
    solo catch-all and every batch's own table alike -- into the always-
    present `home-selected-runs` Store, as run *names*, the only thing
    `_refresh`/`_home_delete_modal` read to restore selection after a
    rebuild. `prevent_initial_call=True`: this fires only on a real user
    click, by which point at least one `_finished_table_id` genuinely
    exists -- unlike `home-tick`'s interval, which starts ticking
    immediately on page load, before any Finished table has been built."""
    return list(selected_names_from_all(selected_rows_list, table_data_list))


@callback(
    Output(_finished_table_id(MATCH), "selected_rows"),
    Output(_batch_select_all_id(MATCH), "value"),
    Input(_batch_select_all_id(MATCH), "value"),
    Input(_finished_table_id(MATCH), "selected_rows"),
    State(_finished_table_id(MATCH), "data"),
    prevent_initial_call=True,
)
def _batch_select_all(checked, selected_rows, table_data):
    """One batch's "select all" checkbox <-> its table's ticked rows. The
    new `selected_rows` then flows through `_sync_selected_runs` /
    `_compare_link` like a hand-ticked row would."""
    trig = ctx.triggered_id
    trigger = "checkbox" if isinstance(trig, dict) and trig.get("kind") == (
        "finished-batch-all") else "rows"
    rows, now = batch_select_all(trigger, checked, selected_rows, table_data)
    return (rows if trigger == "checkbox" else dash.no_update,
            now if trigger == "rows" else dash.no_update)


@callback(
    Output("home-open-batches", "data"),
    Input(_finished_details_id(ALL), "open"),
    State(_finished_details_id(ALL), "id"),
    prevent_initial_call=True,
)
def _sync_open_batches(open_flags, detail_ids):
    """Mirrors which batches are currently expanded into the always-present
    `home-open-batches` Store -- same reasoning and same `prevent_initial_call`
    safety as `_sync_selected_runs`. Fires on a native click of any batch's
    `<summary>` (Dash treats `html.Details`' `open` as a synced prop)."""
    return list(open_batches_from_all(open_flags, detail_ids))


@callback(
    Output("home-nav", "href"),
    Input(_finished_table_id(ALL), "active_cell"),
    Input(_finished_table_id(ALL), "data"),
    prevent_initial_call=True,
)
def _row_click(active_cells, table_data_list):
    for active_cell, table_data in zip(active_cells or [], table_data_list or [], strict=False):
        if active_cell and table_data:
            row = table_data[active_cell["row"]]
            return f"/run/{row['name']}"
    return dash.no_update


def compare_href(selected_names: frozenset[str]) -> tuple[str, bool]:
    """`(href, disabled)` for the Compare button -- enabled once 2+ finished
    rows are ticked, in any combination across the solo table and/or any
    batch's own table, linking to `/compare?runs=<names>` (sorted -- the
    combined selection has no other stable order once it can span more
    than one table)."""
    if len(selected_names) < 2:
        return "", True
    return "/compare?runs=" + ",".join(sorted(selected_names)), False


@callback(
    Output("home-compare-btn", "href"),
    Output("home-compare-btn", "disabled"),
    Input(_finished_table_id(ALL), "selected_rows"),
    State(_finished_table_id(ALL), "data"),
    prevent_initial_call=True,
)
def _compare_link(selected_rows_list, table_data_list):
    return compare_href(selected_names_from_all(selected_rows_list, table_data_list))


@callback(
    Output(confirm_ids(_DEL)["modal"], "is_open"),
    Output(confirm_ids(_DEL)["store"], "data"),
    Output(confirm_ids(_DEL)["name"], "children"),
    Output(confirm_ids(_DEL)["msg"], "children"),
    Output("home-running", "children", allow_duplicate=True),
    Output("home-finished", "children", allow_duplicate=True),
    Input({"kind": "home-delete", "name": ALL}, "n_clicks"),
    Input(confirm_ids(_DEL)["cancel"], "n_clicks"),
    Input(confirm_ids(_DEL)["confirm"], "n_clicks"),
    State(confirm_ids(_DEL)["store"], "data"),
    State("home-search", "value"),
    State("home-selected-runs", "data"),
    State("home-open-batches", "data"),
    prevent_initial_call=True,
)
def _home_delete_modal(dels, _cancel, _confirm, target, search, selected_names, open_batches):
    """One card's Delete opens the modal (seeding the target); Cancel closes it;
    Delete soft-deletes + refreshes the lists, or -- for a still-running run --
    keeps the modal open with an inline error."""
    trig = ctx.triggered_id
    keep = dash.no_update

    if isinstance(trig, dict) and trig.get("kind") == "home-delete":
        if not any(dels or []):  # pattern-match fires once on render with all None
            raise dash.exceptions.PreventUpdate
        return True, trig["name"], trig["name"], "", keep, keep
    if trig == confirm_ids(_DEL)["cancel"]:
        return False, keep, keep, "", keep, keep

    # confirm
    try:
        running = data.run_state(target, _results_dir()) == "running"
    except (OSError, ValueError):
        running = False  # dir vanished between opening the modal and confirming
    if running:
        return True, keep, keep, "run is still running -- stop it first", keep, keep
    if not apply_delete(target, _results_dir()):
        return True, keep, keep, "delete failed (already gone?)", keep, keep
    # the deleted run drops out on its own; anything *else* still ticked
    # should survive this rebuild too -- see `build_finished_table`'s
    # docstring on why a fresh table instance needs this at all.
    keep_selected = frozenset(selected_names or []) - {target}
    running, finished, _ = _rebuild(search, keep_selected, frozenset(open_batches or []))
    return False, keep, keep, "", running, finished


@callback(
    Output("home-delsel-btn", "disabled"),
    Output("home-delsel-btn", "children"),
    Input("home-selected-runs", "data"),
)
def _delete_selected_button(selected_names):
    n = len(selected_names or [])
    return n == 0, f"Delete selected ({n})" if n else "Delete selected"


@callback(
    Output(confirm_ids(_DELN)["modal"], "is_open"),
    Output(confirm_ids(_DELN)["store"], "data"),
    Output(confirm_ids(_DELN)["name"], "children"),
    Output(confirm_ids(_DELN)["msg"], "children"),
    Output("home-running", "children", allow_duplicate=True),
    Output("home-finished", "children", allow_duplicate=True),
    Input("home-delsel-btn", "n_clicks"),
    Input({"kind": "home-delete-batch", "batch": ALL}, "n_clicks"),
    Input(confirm_ids(_DELN)["cancel"], "n_clicks"),
    Input(confirm_ids(_DELN)["confirm"], "n_clicks"),
    State(confirm_ids(_DELN)["store"], "data"),
    State("home-selected-runs", "data"),
    State("home-search", "value"),
    State("home-open-batches", "data"),
    prevent_initial_call=True,
)
def _home_delete_many_modal(
    _sel_clicks, batch_clicks, _cancel, _confirm, targets, selected_names, search, open_batches,
):
    """"Delete selected" / a batch's "delete batch" opens the modal seeded with
    the run names; Cancel closes it; Delete soft-deletes every one that isn't
    running and reports what was skipped."""
    trig = ctx.triggered_id
    keep = dash.no_update

    if trig == "home-delsel-btn":
        names = sorted(selected_names or [])
        if not names:
            raise dash.exceptions.PreventUpdate
        return True, names, f"{len(names)} selected runs", "", keep, keep
    if isinstance(trig, dict) and trig.get("kind") == "home-delete-batch":
        if not any(batch_clicks or []):  # pattern-match fires once on render with all None
            raise dash.exceptions.PreventUpdate
        index_df = annotate_state(data.get_index(_results_dir()), _results_dir())
        names = batch_run_names(index_df, trig["batch"])
        if not names:
            raise dash.exceptions.PreventUpdate
        return True, names, f"batch {trig['batch']} ({len(names)} runs)", "", keep, keep
    if trig == confirm_ids(_DELN)["cancel"]:
        return False, keep, keep, "", keep, keep

    deleted, skipped = apply_delete_many(targets or [], _results_dir())
    keep_selected = frozenset(selected_names or []) - set(deleted)
    running, finished, _ = _rebuild(search, keep_selected, frozenset(open_batches or []))
    if skipped:
        msg = f"deleted {len(deleted)}; skipped {len(skipped)} (running / already gone)"
        return True, skipped, keep, msg, running, finished
    return False, keep, keep, "", running, finished


dash.register_page(__name__, path="/", name="Runs", layout=layout)

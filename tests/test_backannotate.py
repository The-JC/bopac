"""bopac.backannotate: reading a Maestro session, planning and applying a design (a scripted fake
client stands in for Virtuoso), and the run page's dialog on top."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from bopac import backannotate as ba


class FakeVirtuoso:
    """Answers the handful of SKILL calls `backannotate` makes; `sessions` is
    `{id: (lib, cell, [tests], {var: value})}`."""

    def __init__(self, sessions: dict) -> None:
        self.sessions = sessions
        self.writes: list[tuple[str, str, str]] = []

    def execute_skill(self, expr: str) -> SimpleNamespace:
        def out(text: str) -> SimpleNamespace:
            return SimpleNamespace(output=text, errors=[])

        if expr == "maeGetSessions()":
            return out("(" + " ".join(f'"{s}"' for s in self.sessions) + ")")
        found = re.search(r'"(fnx\w+)"', expr) or re.search(r'\?session "(\w+)"', expr)
        sid = found[1] if found else ""
        lib, cell, tests, variables = self.sessions.get(sid, ("", "", [], {}))
        if expr.startswith("axlGetSessionLibName"):
            return out(f'"{lib}"')
        if expr.startswith("axlGetSessionCellName"):
            return out(f'"{cell}"')
        if expr.startswith("maeGetSetup"):
            return out("(" + " ".join(f'"{t}"' for t in tests) + ")")
        m = re.match(r'maeGetVar\("(\w+)"', expr)
        if m:
            return out(f'"{variables[m[1]]}"' if m[1] in variables else "nil")
        m = re.match(r'maeSetVar\("(\w+)" "([^"]*)"', expr)
        if m:
            variables[m[1]] = m[2]
            self.writes.append((sid, m[1], m[2]))
            return out("t")
        raise AssertionError(expr)


def _client(**extra) -> FakeVirtuoso:
    return FakeVirtuoso({
        "fnxSession1": ("wk", "tb_other", ["t0"], {"wf": "9"}),
        "fnxSession2": ("wk", "tb_vco", ["april"], {"wf": "1.02411", "nf": "20", "l": "0.1"}),
        **extra,
    })


def test_format_value_and_variable_names() -> None:
    assert ba.format_value(20.0) == "20" and ba.format_value(1.0241099999999999) == "1.02411"
    assert ba.format_value(0.14392512345678) == "0.1439251235"      # ten digits, not six
    got = ba.maestro_variables({"wf": 1.5, "nf": 20, "stb_stop": 1e9, "cl": 2e-12, "bad name": 1,
                                "x": float("nan"), "s": "text"})
    assert got == {"wf": "1.5", "nf": "20"}                          # testbench knobs dropped


def test_expected_source_comes_from_the_spec_config(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "a.yaml").write_text(
        "problem: spec\nspec:\n  name: vco\n  maestro: {source: wk/tb_vco, test: april}\n")
    (tmp_path / "configs" / "b.yaml").write_text("problem: booth\n")
    assert ba.expected_source(tmp_path, "vco") == ("wk", "tb_vco", "april")
    assert ba.expected_source(tmp_path, "other") is None


def test_plan_picks_the_runs_own_testbench_and_shows_current_values() -> None:
    pl = ba.plan({"wf": "1.5", "nf": "20", "gone": "3"}, expected=("wk", "tb_vco", "april"),
                 client=_client())
    assert pl.session is not None and pl.session.id == "fnxSession2" and not pl.blocked
    assert [(r.name, r.current, r.state) for r in pl.rows] == [
        ("wf", "1.02411", "changed"), ("nf", "20", "same"), ("gone", None, "missing")]
    assert pl.can_apply and pl.warnings == [] and pl.n_changes == 1
    same = ba.plan({"nf": "20"}, expected=("wk", "tb_vco", "april"), client=_client())
    assert same.n_changes == 0 and not same.can_apply          # nothing differs: nothing to apply


def test_plan_refuses_a_session_that_is_not_the_runs_testbench() -> None:
    only_other = FakeVirtuoso({"fnxSession1": ("wk", "tb_other", ["t0"], {"wf": "9"})})
    pl = ba.plan({"wf": "1"}, expected=("wk", "tb_vco", "april"), client=only_other)
    assert pl.session is None and "wk/tb_vco" in pl.blocked and not pl.can_apply
    # the user may pick one explicitly, with a warning
    pick = ba.plan({"wf": "1"}, expected=("wk", "tb_vco", "april"), session="fnxSession1",
                   client=only_other)
    assert pick.can_apply and "tb_other" in pick.warnings[0]
    # a test name the session lacks is flagged too
    wrong = ba.plan({"wf": "1"}, expected=("wk", "tb_vco", "nope"), client=_client())
    assert any("'nope'" in w for w in wrong.warnings)
    assert ba.plan({"wf": "1"}, client=FakeVirtuoso({})).blocked.startswith("No Maestro session")


def test_plan_without_a_known_source_needs_one_open_session_or_a_pick() -> None:
    assert ba.plan({"wf": "1"}, client=_client()).session is None          # two sessions: ambiguous
    one = FakeVirtuoso({"s": ("wk", "tb", [], {"wf": "1"})})
    solo = ba.plan({"wf": "2"}, client=one)
    assert solo.session is not None and "unknown" in solo.warnings[0]
    nothing = ba.plan({"zzz": "2"}, client=one)                            # no variable exists
    assert nothing.blocked and not nothing.can_apply


def test_apply_sets_only_existing_variables_and_reads_them_back() -> None:
    client = _client()
    results = ba.apply({"wf": "1.5", "nf": "24", "gone": "3", "bad": "1; rm"}, "fnxSession2",
                       client=client)
    assert client.writes == [("fnxSession2", "wf", "1.5"), ("fnxSession2", "nf", "24")]
    by = {r.name: r for r in results}
    assert by["wf"].ok and by["wf"].got == "1.5" and not by["wf"].skipped
    again = ba.apply({"wf": "1.5", "nf": "24"}, "fnxSession2", client=client)
    assert all(r.unchanged and r.ok for r in again)            # same values: nothing written
    assert len(client.writes) == 2
    assert by["gone"].skipped and by["bad"].skipped          # never created, never injected
    assert client.sessions["fnxSession2"][3]["l"] == "0.1"   # untouched variables stay
    assert client.sessions["fnxSession1"][3] == {"wf": "9"}  # other sessions untouched
    with pytest.raises(ba.BackAnnotateError, match="no longer open"):
        ba.apply({"wf": "1"}, "fnxSessionX", client=client)


def test_a_failed_readback_is_reported_not_hidden() -> None:
    client = _client()
    orig = client.execute_skill

    def stubborn(expr: str):
        if expr.startswith("maeSetVar"):
            client.writes.append(("", "", ""))             # accepted but not stored
            return SimpleNamespace(output="t", errors=[])
        return orig(expr)

    client.execute_skill = stubborn                        # type: ignore[method-assign]
    (r,) = ba.apply({"wf": "7"}, "fnxSession2", client=client)
    assert not r.ok and r.got == "1.02411"


def test_hand_written_problems_rename_their_variables() -> None:
    from bopac.problems import PROBLEMS

    names = PROBLEMS["miller"].maestro_var_names
    key, renamed = next(iter(names.items()))
    assert ba.maestro_variables({key: 1.0}, "miller") == {renamed: "1"}


def test_the_dialog_reads_first_and_writes_only_on_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import bopac.board.app as board_app
    from _dash_driver import DashDriver
    from bopac.board import backannotate as dialog

    monkeypatch.setenv("BOPAC_ROOT", str(tmp_path))
    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.delenv("BOPAC_ALLOW_LAUNCH", raising=False)
    client = _client()
    monkeypatch.setattr(ba, "connect", lambda port=None: client)
    monkeypatch.setattr(ba, "expected_source", lambda root, problem: ("wk", "tb_vco", "april"))
    monkeypatch.setattr(dialog, "design_variables",
                        lambda name, trial: ({"wf": "1.5", "nf": "20", "gone": "3"}, "vco"))
    drv = DashDriver(board_app.app)

    # opening the dialog selects the run's incumbent (or the picked trial) and writes nothing
    opened = drv.call(drv.find(dialog.MODAL), {"ba-open.n_clicks": 1, "selected-trial.data": 12,
                                               "run-name.data": "r1"}, trigger="ba-open.n_clicks")
    assert opened["ba-modal.is_open"] is True
    assert opened["ba-ctx.data"] == {"run": "r1", "trial": 12}

    ctx = {"ba-ctx.data": {"run": "r1", "trial": 12}, "ba-port.value": 65358,
           "ba-session.value": None, "ba-bump.data": 0}
    shown = drv.call(drv.find(dialog.TABLE), ctx, trigger="ba-ctx.data")
    table = repr(shown["ba-table.children"])
    assert "wf" in table and "will change" in table and "not in Maestro" in table
    assert shown["ba-session.value"] == "fnxSession2"              # the run's own testbench
    assert shown["ba-apply.disabled"] is False and "Set 1 variable in" in shown["ba-apply.children"]
    assert "trial 12" in shown["ba-what.children"] and "wk/tb_vco" in shown["ba-what.children"]
    assert client.writes == []                                      # reading changed nothing

    done = drv.call(drv.find(dialog.BUMP, input_id=dialog.APPLY),
                    {**ctx, "ba-apply.n_clicks": 1, "ba-session.value": "fnxSession2"},
                    trigger="ba-apply.n_clicks")
    assert client.writes == [("fnxSession2", "wf", "1.5")]        # nf already had its value
    text = repr(done["ba-msg.children"])
    assert "read them back" in text and "gone" in text and done["ba-bump.data"] == 1


def test_the_dialog_does_nothing_off_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import bopac.board.app as board_app
    from _dash_driver import DashDriver
    from bopac.board import backannotate as dialog

    monkeypatch.setenv("BOPAC_ROOT", str(tmp_path))
    monkeypatch.setenv("HOST", "0.0.0.0")
    monkeypatch.delenv("BOPAC_ALLOW_LAUNCH", raising=False)
    assert "disabled=True" in repr(dialog.button())          # the header button is greyed out
    drv = DashDriver(board_app.app)
    with pytest.raises(AssertionError):                       # PreventUpdate -> 204, no write
        drv.call(drv.find(dialog.BUMP, input_id=dialog.APPLY),
                 {"ba-ctx.data": {"run": "r", "trial": None}, "ba-apply.n_clicks": 1,
                  "ba-session.value": "fnxSession2", "ba-port.value": 1, "ba-bump.data": 0},
                 trigger="ba-apply.n_clicks")

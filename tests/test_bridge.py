from types import SimpleNamespace

from bopac import bridge


class FakeClient:
    def __init__(self, answers: dict[str, str] | Exception):
        self.answers = answers

    def execute_skill(self, expr: str):
        if isinstance(self.answers, Exception):
            raise self.answers
        return SimpleNamespace(output=self.answers.get(expr, "nil"), errors=None)


def test_all_steps_pass():
    steps = bridge.check(client=FakeClient({"1+1": "2", "fboundp('maeGetSessions)": "t"}))
    assert bridge.ok(steps) and bridge.summary(steps) == "virtuoso-bridge OK"


def test_virtuoso_not_answering_stops_with_a_fix():
    steps = bridge.check(client=FakeClient(ConnectionError("refused")))
    assert not bridge.ok(steps) and steps[-1].name == "Virtuoso answers"
    assert "refused" in bridge.summary(steps) and "bridge" in steps[-1].fix


def test_maestro_missing():
    steps = bridge.check(client=FakeClient({"1+1": "2"}))
    assert steps[-1].name == "Maestro available" and not steps[-1].ok


def test_env_port(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("X=1\nVB_REMOTE_PORT=4242\n")
    monkeypatch.setattr(bridge, "ENV_FILE", f)
    assert bridge.env_port() == 4242
    monkeypatch.setattr(bridge, "ENV_FILE", tmp_path / "missing")
    assert bridge.env_port() is None


def test_spectre_command_with_a_launcher_prefix(tmp_path, monkeypatch):
    """$VB_SPECTRE_BIN may be "launcher spectre": the launcher is what must exist, and -V runs
    with the whole command."""
    fake = tmp_path / "launcher"
    fake.write_text("#!/bin/sh\necho \"spectre  version 1.2.3 ($*)\"\n")
    fake.chmod(0o755)
    monkeypatch.setattr(bridge, "_spectre_argv", lambda: [str(fake), "spectre"])
    st = bridge._check_spectre()
    assert st.ok and "version 1.2.3" in st.detail and "spectre -V" in st.detail


def test_spectre_missing(monkeypatch):
    monkeypatch.setattr(bridge, "_spectre_argv", lambda: ["/nonexistent/spectre"])
    st = bridge._check_spectre()
    assert not st.ok and "VB_SPECTRE_BIN" in st.fix


def test_ocean_missing_and_cached_tools(monkeypatch):
    monkeypatch.setenv("BOPAC_OCEAN", "/nonexistent/ocean")
    st = bridge._check_ocean()
    assert not st.ok and "BOPAC_OCEAN" in st.fix
    calls = []
    monkeypatch.setattr(bridge, "_check_spectre", lambda: calls.append(1) or bridge.Step("S", True))
    monkeypatch.setattr(bridge, "_check_ocean", lambda: bridge.Step("O", True))
    monkeypatch.setattr(bridge, "_TOOLS_CACHE", {})
    bridge.check_tools()
    bridge.check_tools()
    assert len(calls) == 1
    bridge.check_tools(cached=False)
    assert len(calls) == 2

"""`bopac._cppext` -- pre-building BoTorch's fused qLogEHVI kernel."""

import sys
import sysconfig
from pathlib import Path

import pytest

from bopac import _cppext


def test_present_when_module_already_importable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "logei_fused_ext", object())
    monkeypatch.delenv("BOPAC_NO_CPPEXT", raising=False)
    assert _cppext.ensure_fused_kernel() == "present"


def test_opt_out_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BOPAC_NO_CPPEXT", "1")
    assert _cppext.ensure_fused_kernel() == "skipped:BOPAC_NO_CPPEXT"


def test_compiles_cxx20_false_for_a_bogus_compiler() -> None:
    assert _cppext._compiles_cxx20("/definitely/not/a/compiler") is False


def test_find_python_headers_prefers_the_venv_include(monkeypatch: pytest.MonkeyPatch) -> None:
    inc = sysconfig.get_path("include")
    if inc and (Path(inc) / "Python.h").is_file():
        assert _cppext._find_python_headers() == inc
    else:
        # this env has no venv headers -> either a uv/pyenv fallback or None
        got = _cppext._find_python_headers()
        assert got is None or (Path(got) / "Python.h").is_file()


def test_skips_cleanly_when_no_compiler_and_no_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BOPAC_NO_CPPEXT", raising=False)
    # `None` in sys.modules makes `import logei_fused_ext` raise ImportError even
    # if a previous test built the .so into the on-disk cache / site-packages.
    monkeypatch.setitem(sys.modules, "logei_fused_ext", None)
    monkeypatch.setattr(_cppext, "_find_cxx", lambda: None)
    monkeypatch.setattr(_cppext, "_find_python_headers", lambda: None)
    monkeypatch.setattr(sysconfig, "get_path", lambda _p: "/no/such/include")

    status = _cppext.ensure_fused_kernel()
    assert status.startswith("skipped:")   # never raises, never builds

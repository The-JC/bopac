"""Where the published documentation lives, and the page / section a run setting is explained in."""

from __future__ import annotations

import os

#: the published documentation (GitHub Pages, built by .github/workflows/docs.yml); a fork
#: or an intranet mirror overrides it with BOPAC_DOCS_URL
DOCS_URL = os.environ.get("BOPAC_DOCS_URL", "https://the-jc.github.io/bopac/")

def setting_anchor(key: str) -> str:
    """The `configs/#anchor` of a run setting: every key has a heading of its own in
    docs/configs.md, with the explicit id `key` with `.` and `_` written as `-`
    (`bo.dropout.validity` -> `bo-dropout-validity`)."""
    if key == "seed_nominal":  # not a config key: explained with the spec problem
        return "problems/#seeding-the-maestro-nominal"
    return f"configs/#{key.replace('.', '-').replace('_', '-')}"


def docs_url(page: str = "") -> str:
    return DOCS_URL.rstrip("/") + "/" + page.lstrip("/")


def setting_doc_url(key: str) -> str:
    return docs_url(setting_anchor(key))

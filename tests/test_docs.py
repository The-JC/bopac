"""Guards for the docs this feature maintains. `docs/problems.md` was once overwritten with the
board docs' text by a careless edit script, and the paragraphs meant for it were lost without
any error -- so assert the file is still the catalog and still documents the spec problem."""

from __future__ import annotations

import re
from pathlib import Path

DOCS = Path(__file__).parent.parent / "docs"


def test_problems_md_is_still_the_catalog_and_documents_the_spec_problem():
    text = (DOCS / "problems.md").read_text()
    assert text.startswith("# Problem catalog")
    assert "# The results board" not in text  # not another doc's content
    section = text[text.index("## `spec`"):]
    for topic in ("Failure handling", "Operating points", "Operators on constraints",
                  "Finger split", "gm/ID", "bopac-new", "dcOpInfo", "spec.notes"):
        assert topic in section, f"docs/problems.md `spec` section lost: {topic}"


def test_board_md_documents_the_new_and_launch_pages():
    text = (DOCS / "board.md").read_text()
    assert text.startswith("# The results board")
    for topic in ("**New**", "**Launch**", "Add operating points", "Combine into total width",
                  "loopback"):
        assert topic in text, f"docs/board.md lost: {topic}"


def test_the_board_header_shows_the_logo_and_the_asset_copy_matches_the_docs_original():
    from bopac.board import app as board_app

    asset = Path(board_app.__file__).parent / "assets" / "boac_logo.svg"
    assert asset.read_bytes() == (DOCS / "images" / "boac_logo.svg").read_bytes()  # no drift
    shell = str(board_app._shell())
    assert "boac_logo.svg" in shell and "brand-logo" in shell
    assert "campaign board" not in shell.replace("bopac campaign board", "")  # old text slogan gone
    client = board_app.app.server.test_client()
    r = client.get("/assets/boac_logo.svg")
    assert r.status_code == 200 and b"<svg" in r.data


def test_the_board_header_links_to_the_published_docs():
    from bopac.board import app as board_app

    shell = str(board_app._shell())
    assert "nav-docs" in shell and board_app.DOCS_URL in shell
    assert board_app.DOCS_URL.startswith("https://")


def test_every_public_doc_page_is_in_the_mkdocs_nav():
    """A page left out of `nav` would silently miss the published site (mkdocs.yml also turns
    `nav.omitted_files` into a strict-build failure; this names the page in the test report).
    Subfolders count (`examples/`), the internal `agents/` notes do not."""
    config = (DOCS.parent / "mkdocs.yml").read_text()
    for page in sorted(DOCS.rglob("*.md")):
        rel = page.relative_to(DOCS).as_posix()
        if rel.startswith("agents/"):
            continue
        assert f": {rel}" in config, f"{rel} is not in mkdocs.yml nav"


def _slug(heading: str) -> str:
    """MkDocs' default heading id (enough for the headings linked below)."""
    import re

    text = re.sub(r"[^\w\s-]", "", heading.replace("`", "")).strip().lower()
    return re.sub(r"[\s-]+", "-", text)


def test_every_run_setting_links_to_a_real_docs_section():
    """Each key of the New tab has a heading of its own (`#### `bo.acqf` {#bo-acqf}`), so the
    help link lands on it and a new setting cannot ship undocumented."""
    import re

    from bopac import draft as dr
    from bopac.board.docs_link import docs_url, setting_anchor, setting_doc_url

    def heading_ids(md: str) -> set[str]:
        ids = set()
        for line in (DOCS / md).read_text().splitlines():
            if not line.startswith("#"):
                continue
            explicit = re.search(r"\{#([\w-]+)\}\s*$", line)
            ids.add(explicit[1] if explicit else _slug(re.sub(r"^#+\s*", "", line)))
        return ids

    for x in dr.SETTINGS:
        page, _, frag = setting_anchor(x.key).partition("#")
        assert page in ("configs/", "problems/"), x.key
        assert frag in heading_ids(page.rstrip("/") + ".md"), f"{x.key} -> {setting_anchor(x.key)}"
        assert setting_doc_url(x.key) == docs_url(setting_anchor(x.key))
        if x.key != "seed_nominal":
            assert frag == x.key.replace(".", "-").replace("_", "-")


def test_the_new_tab_shows_a_docs_link_per_setting():
    from bopac import draft as dr
    from bopac.board.pages import new

    html = str(new._settings_accordion(DOCS.parent))
    assert html.count("setting-docs") == len(dr.SETTINGS)
    assert "configs/#bo-acqf" in html and "configs/#bo-dropout-validity" in html


def test_the_board_registers_every_callback_before_the_first_request() -> None:
    """Dash fills its callback table lazily; `warm` (called at startup) must have done it, or a
    tab polling right after a restart can hit `KeyError: Callback function not found`."""
    from bopac.board import app as board_app

    board_app.warm(board_app.get_app())
    keys = list(board_app.get_app().callback_map)
    assert any("launch-log-body" in k for k in keys) and any("new-ctx" in k for k in keys)


def test_the_published_site_has_a_home_page_and_knows_its_base_url() -> None:
    """The site root (what the board's Docs link opens) needs an `index.html`: the nav's first
    page must be `index.md`, or MkDocs publishes it at `/overview/` and the root is a 404.
    `site_url` makes the 404 page's asset paths work under the project-pages prefix."""
    config = (DOCS.parent / "mkdocs.yml").read_text()
    assert (DOCS / "index.md").is_file() and not (DOCS / "overview.md").exists()
    nav = config.split("\nnav:\n", 1)[1]
    assert nav.lstrip().startswith("- Overview: index.md")
    assert re.search(r"^site_url: https://\S+\.github\.io/bopac/$", config, re.MULTILINE)

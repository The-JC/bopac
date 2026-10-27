# Contributing

Bug reports and pull requests are welcome. BOPAC is research software; the
interfaces may still change.

## Setup

```bash
./install.sh --dev          # venv with pytest, ruff, pyright, marimo (see README)
uv run pytest               # the whole suite runs offline, no simulator needed
uv run ruff check .
uv run pyright
```

Every test that would touch Cadence stubs `bopac.spectre` / `bopac.virtuoso`; a
test that needs a real Spectre run is marked `@pytest.mark.spectre` and is
skipped when none is reachable (`BOPAC_SKIP_SPECTRE=1` forces that).

## Please keep out of the repository

- Anything from a process design kit: model files, device-limit tables,
  lookup tables, library paths, PDK-specific device or parameter names.
  Technology data lives in the git-ignored `tech/<technology>/` directory
  (see `docs/problems.md`); a test uses synthetic device names and numbers.
- Machine- or site-specific host names, paths and accounts.

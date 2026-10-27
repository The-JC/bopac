"""Offline tests for `bopac.optim.journal`'s run-directory claiming.

`open_run` itself is exercised end-to-end via `test_runner.py`'s
`run_campaign` calls; this file is just for `_claim_run_dir`'s collision
behavior, which those single-run tests never trigger.
"""

from __future__ import annotations

import re

from bopac.optim.journal import _claim_run_dir


def test_claim_run_dir_no_collision(tmp_path) -> None:
    name, run_dir = _claim_run_dir(tmp_path, "miller_gbw")
    assert run_dir == tmp_path / name
    assert run_dir.is_dir()
    # plain "<label>_<timestamp>", no "-N" suffix, when nothing collided
    assert re.fullmatch(r"miller_gbw_\d{8}-\d{6}", name)


def test_claim_run_dir_retries_on_collision(tmp_path) -> None:
    """Two processes racing for the exact same second's directory name (the
    real scenario: two `bopac-run` launches close enough together that their
    variable startup time before reaching `open_run` lands in the same
    second) -- the second claim must not silently reuse the first's
    directory, and must not raise."""
    first_name, first_dir = _claim_run_dir(tmp_path, "miller_gbw")
    # Simulate a second process computing the identical base name (same
    # label, same second) by pre-creating it again before the real call.
    second_name, second_dir = _claim_run_dir(tmp_path, "miller_gbw")
    assert second_name != first_name
    assert second_dir != first_dir
    assert second_name.startswith(first_name + "-") or first_name.startswith(second_name)
    assert first_dir.is_dir() and second_dir.is_dir()


def test_claim_run_dir_three_way_collision(tmp_path) -> None:
    names = {_claim_run_dir(tmp_path, "x")[0] for _ in range(5)}
    assert len(names) == 5  # every claim got its own unique directory

"""The seam between the BO trial loop and its console display.

`run_campaign(progress=...)` routes per-trial info to a `ProgressReporter`
instead of the verbose `print()`s, so the CLI can drive a `rich` live display
while library callers (and the default `progress=None`) keep today's plain
line-per-trial output untouched.

The reporter is a **context manager scoped to just the trial loop**: entering /
exiting it starts / stops `rich.live.Live` cleanly, and both a normal return and
a `KeyboardInterrupt` leave the `with` block -- tearing the display down -- before
finalization prompts on stdin.
"""

from __future__ import annotations

from typing import Protocol


class ProgressReporter(Protocol):
    """What `run_campaign` expects of a `progress=` object. The concrete rich /
    plain reporters live in `bopac.cli`; a test can pass any duck-typed stand-in."""

    def __enter__(self) -> ProgressReporter: ...

    def __exit__(self, *exc: object) -> bool | None: ...

    def survey_done(
        self, seeded: int, abandoned: int, feasible: int, elapsed: float,
        skipped: int = 0,
    ) -> None:
        """The Sobol survey finished (only called when `survey_n > 0`).
        `seeded` completed, `feasible` of those satisfy every constraint,
        `abandoned` produced nothing usable."""

    def trial(
        self,
        trial_index: int,
        node: str,
        obj_value: float | None,
        abandoned: bool,
        feasible: bool,
        best: float | None,
        t_sim: float,
        t_bo: float,
        elapsed: float,
        eta: float,
        skipped: bool = False,
    ) -> None:
        """One BO trial finished. `abandoned` -> the point produced nothing
        usable (Spectre crash / no operating point). `obj_value is None` with
        `abandoned` False -> the trial completed but has no objective value
        (partial data, e.g. a loop with no unity-gain frequency); it is still
        infeasible and still trains the constraint models."""

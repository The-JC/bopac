"""A stand-in for `scripts/synthetic_study.py` under a code directory: the queue only reads its two
registries (`ALL_PROBLEMS`, the keys of `ARMS`) to check a `PROBLEM:ARM:SEED:TRIALS` request."""

from __future__ import annotations

from pathlib import Path

PROBLEMS = ("hartmann6_d12", "ackley4_d25", "miller_analytic")
ARMS = ("plain", "random", "turbo", "random_d5")


def write_study_script(root: Path) -> Path:
    path = root / "scripts" / "synthetic_study.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "from __future__ import annotations\n"
        "import dataclasses\n\n"
        f"ALL_PROBLEMS = {PROBLEMS!r}\n"
        f"ARMS = {{a: {{}} for a in {ARMS!r}}}\n\n\n"
        "@dataclasses.dataclass\nclass Job:\n    problem: str\n")
    return path

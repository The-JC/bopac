"""Random-number discipline for a campaign: one lock around torch's global generator, and
seeds derived from the campaign seed.

torch's default CPU generator is process-global. ``torch.random.fork_rng()`` +
``torch.manual_seed()`` make a section deterministic only while no other thread uses that
generator: `fork_rng` restores, on exit, the state it saw on entry, so two such sections running
at once on two threads overwrite each other's state. The acquisition-function recorder fits and
predicts GPs on its own thread while the campaign thread asks for candidates, so every section
that seeds, draws from or restores the global generator -- and every use of a fitted model that
another thread may be refitting -- runs under `TORCH_RNG_LOCK`. It is re-entrant: the runner
holds it around a whole ``client.get_next_trials`` and the dropout node takes it again inside.

`derive_seed` turns the campaign seed into independent seeds for the other random streams (one
per BO round's ask, one per acqf snapshot), so they never replay the Sobol survey's scramble or
each other.

No torch import at module level: `bopac.optim.viz` uses the lock and the board imports it.
"""

from __future__ import annotations

import threading
import zlib
from collections.abc import Iterator
from contextlib import contextmanager

#: Held around every section that touches torch's process-global RNG (see the module docstring).
TORCH_RNG_LOCK = threading.RLock()

_U64 = 2**64


def derive_seed(seed: int, *keys: int | str) -> int:
    """A 32-bit seed for one purpose, from the campaign ``seed`` and ``keys`` (a purpose name and,
    e.g., a trial count). numpy's `SeedSequence` mixes them, so different keys give independent
    streams; string keys are hashed with CRC-32 (stable across processes, unlike `hash`). Fits
    every global seeder: `torch.manual_seed`, `numpy.random.seed`, `random.seed`."""
    import numpy as np

    words = [int(seed) % _U64]
    words += [zlib.crc32(k.encode()) if isinstance(k, str) else int(k) % _U64 for k in keys]
    return int(np.random.SeedSequence(words).generate_state(1, dtype=np.uint32)[0])


@contextmanager
def global_rng(seed: int | None) -> Iterator[None]:
    """Hold `TORCH_RNG_LOCK` for the block. With a ``seed``, the block also starts from torch,
    numpy and `random` global states seeded with it, and all three are restored afterwards
    (Ax's `with_rng_seed`). ``None`` leaves the generators alone: an unseeded campaign stays
    random."""
    with TORCH_RNG_LOCK:
        if seed is None:
            yield
            return
        from ax.utils.common.random import with_rng_seed

        with with_rng_seed(seed):
            yield


@contextmanager
def isolated_torch_rng() -> Iterator[None]:
    """Hold `TORCH_RNG_LOCK` and fork torch's CPU generator for the block: whatever the block
    draws (a model `predict` should draw nothing) never reaches the global stream, and no other
    thread's seeded section can run in between."""
    import torch

    with TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]):
        yield

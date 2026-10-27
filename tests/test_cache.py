import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from bopac.problems import cache as cache_mod
from bopac.problems.booth import Booth
from bopac.problems.cache import CachedProblem


class CountingBooth(Booth):
    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, parameters: dict[str, float]) -> dict[str, float] | None:
        self.calls += 1
        return super().evaluate(parameters)


def test_cached_problem_hits_on_repeat(tmp_path: Path) -> None:
    inner = CountingBooth()
    cached = CachedProblem(inner, cache_dir=tmp_path)

    point = {"x1": 1.234567891, "x2": -2.3}
    first = cached.evaluate(point)
    assert cached.last_hit is False  # first call computed it
    second = cached.evaluate(point)
    assert cached.last_hit is True  # second call served from cache

    assert first == second
    assert inner.calls == 1  # second evaluate() was served from cache


def test_cached_problem_reports_batch_hits(tmp_path: Path) -> None:
    cached = CachedProblem(CountingBooth(), cache_dir=tmp_path)
    a, b = {"x1": 1.0, "x2": 2.0}, {"x1": 3.0, "x2": 4.0}
    cached.evaluate(a)

    cached.evaluate_batch([a, b, a])
    assert cached.last_batch_hits == [True, False, True]
    assert cached.last_hit is None  # a batch clears the single-point flag


def test_cached_problem_evaluate_batch_runs_only_misses(tmp_path: Path) -> None:
    class CountingBatchBooth(Booth):
        def __init__(self) -> None:
            self.batch_inputs: list[list[dict]] = []

        def evaluate_batch(self, parameters_list):
            self.batch_inputs.append([dict(p) for p in parameters_list])
            return [super(CountingBatchBooth, self).evaluate(p) for p in parameters_list]

    inner = CountingBatchBooth()
    cached = CachedProblem(inner, cache_dir=tmp_path)

    a, b, c = {"x1": 1.0, "x2": 2.0}, {"x1": 3.0, "x2": 4.0}, {"x1": 5.0, "x2": 6.0}
    cached.evaluate(b)  # prime the cache with one point

    out = cached.evaluate_batch([a, b, c])

    assert out == [Booth().evaluate(a), Booth().evaluate(b), Booth().evaluate(c)]
    # b was cached, so only a and c reached the inner batch evaluator
    assert inner.batch_inputs == [[a, c]]
    # a second identical batch is fully served from cache
    out2 = cached.evaluate_batch([a, b, c])
    assert out2 == out
    assert inner.batch_inputs == [[a, c]]


def test_corrupt_cache_is_set_aside_not_fatal(tmp_path: Path) -> None:
    """A run killed mid-`_save()` leaves a truncated JSON file. Loading it
    must not abort the campaign -- move it aside and start fresh."""
    (tmp_path / "booth.json").write_text('{"a": {"booth": 1.0}, "b": {"boot')  # truncated

    inner = CountingBooth()
    cached = CachedProblem(inner, cache_dir=tmp_path)

    assert cached._cache == {}
    assert (tmp_path / "booth.json.corrupt").is_file()
    assert not (tmp_path / "booth.json").exists()

    cached.evaluate({"x1": 1.0, "x2": 2.0})  # still usable
    assert inner.calls == 1
    assert (tmp_path / "booth.json").is_file()  # a fresh, valid cache


def test_save_is_atomic_and_leaves_no_tmp(tmp_path: Path) -> None:
    cached = CachedProblem(CountingBooth(), cache_dir=tmp_path)
    cached.evaluate({"x1": 1.0, "x2": 2.0})

    import json as _json

    _json.loads((tmp_path / "booth.json").read_text())  # valid JSON
    assert not list(tmp_path.glob("*.tmp"))             # no scratch files left


def test_cached_problem_persists_across_instances(tmp_path: Path) -> None:
    point = {"x1": 4.0, "x2": 5.0}

    first_process = CachedProblem(CountingBooth(), cache_dir=tmp_path)
    first_process.evaluate(point)

    inner = CountingBooth()
    second_process = CachedProblem(inner, cache_dir=tmp_path)
    result = second_process.evaluate(point)

    assert inner.calls == 0  # served entirely from the on-disk cache written by the first instance
    assert result == Booth().evaluate(point)


def test_cache_file_is_wrapped_with_its_schema_version(tmp_path: Path) -> None:
    """`_save()` stamps `_cache_version` (from `Problem.cache_version`)
    alongside the entries -- not a bare `{key: metrics}` dict -- so a later
    load can tell whether the file still matches what `evaluate()` returns
    now."""
    import json as _json

    cached = CachedProblem(CountingBooth(), cache_dir=tmp_path)
    cached.evaluate({"x1": 1.0, "x2": 2.0})

    on_disk = _json.loads((tmp_path / "booth.json").read_text())
    assert on_disk["_cache_version"] == 1  # Booth never overrides Problem.cache_version
    assert next(iter(on_disk["entries"].values())) == cached._cache[next(iter(cached._cache))]


def test_cached_problem_discards_an_unversioned_legacy_cache_file(tmp_path: Path) -> None:
    """A cache file written before `cache_version` existed is a bare
    `{key: metrics}` dict with no `_cache_version` key at all -- this must
    read as "version None", which never matches a real `Problem.cache_version`
    (>= 1), so it's discarded wholesale rather than trusted as-is. This is
    the exact bug that motivated versioning at all: an old entry silently
    missing a metric `evaluate()` now always returns, read back as if it
    were still valid."""
    import json as _json

    legacy = {'{"x1": 1.0, "x2": 2.0}': {"booth": 999.0}}  # deliberately wrong value
    (tmp_path / "booth.json").write_text(_json.dumps(legacy))

    inner = CountingBooth()
    cached = CachedProblem(inner, cache_dir=tmp_path)
    assert cached._cache == {}  # the legacy entry was not trusted

    result = cached.evaluate({"x1": 1.0, "x2": 2.0})
    assert inner.calls == 1  # recomputed, not served the legacy (wrong) value
    assert result != {"booth": 999.0}


def test_cached_problem_ignores_entries_from_a_different_cache_version(tmp_path: Path) -> None:
    """A cache written by a `cache_version=1` problem must not be served to
    a `cache_version=2` one (or vice versa) -- exactly the scenario that
    broke a real campaign: `Miller`'s `settleTime` addition bumped its
    version, so old parameters-only-keyed entries from before that (still
    on disk) no longer silently satisfy a fresh run's expectation that
    every returned dict has the same shape."""

    class BoothV1(CountingBooth):
        cache_version = 1

    class BoothV2(CountingBooth):
        cache_version = 2

    point = {"x1": 1.0, "x2": 2.0}
    v1 = CachedProblem(BoothV1(), cache_dir=tmp_path)
    v1.evaluate(point)
    assert v1.last_hit is False

    inner_v2 = BoothV2()
    v2 = CachedProblem(inner_v2, cache_dir=tmp_path)
    v2.evaluate(point)
    assert inner_v2.calls == 1  # not served v1's cache entry
    assert v2.last_hit is False


def test_cache_hits_are_reported_to_an_inner_problem_that_watches_results(tmp_path) -> None:
    class Watching(CountingBooth):
        seen: list = []

        def observe_cached(self, outputs):
            self.seen.append(dict(outputs))

    inner = Watching()
    cached = CachedProblem(inner, cache_dir=tmp_path)
    point = {"x1": 1.0, "x2": 2.0}
    first = cached.evaluate(point)
    assert inner.seen == []                           # a miss goes through the inner problem
    again = cached.evaluate(point)                    # hit, single
    batch = cached.evaluate_batch([point, {"x1": 3.0, "x2": 4.0}])   # one hit, one miss
    assert again == first and batch[0] == first
    assert inner.seen == [first, first]               # both hits were reported, the miss was not


# -- campaigns of the same problem side by side -------------------------------------------------

_SRC = Path(__file__).resolve().parents[1] / "src"

#: one campaign: loads the cache, waits until its partner has loaded it too (so both start from
#: the same -- empty -- file), then simulates `points` points in batches of two
_CAMPAIGN = """
import sys, time
from pathlib import Path
sys.path.insert(0, {src!r})
from bopac.problems.booth import Booth
from bopac.problems.cache import CachedProblem
d, me, other = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
c = CachedProblem(Booth(), cache_dir=d)
(d / ("ready." + me)).write_text("")
while not (d / ("ready." + other)).exists():
    time.sleep(0.02)
y = 1.0 if me == "a" else 2.0
for i in range(0, {points}, 2):
    c.evaluate_batch([{{"x1": float(i), "x2": y}}, {{"x1": float(i + 1), "x2": y}}])
"""


def _entries(path: Path) -> dict:
    return json.loads(path.read_text())["entries"]


def test_two_campaigns_of_one_problem_keep_each_others_entries(tmp_path: Path) -> None:
    """Each campaign holds its own dict; the last writer used to win and the other's entries were
    gone from the file (two campaigns, 6 + 6 distinct points, 6 left)."""
    code = _CAMPAIGN.format(src=str(_SRC), points=6)
    procs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path), me, other])
             for me, other in (("a", "b"), ("b", "a"))]
    assert [p.wait(timeout=300) for p in procs] == [0, 0]
    on_disk = _entries(tmp_path / "booth.json")
    assert len(on_disk) == 12
    keyer = CachedProblem(Booth(), cache_dir=tmp_path)
    for y in (1.0, 2.0):
        for x in range(6):
            point = {"x1": float(x), "x2": y}
            assert on_disk[keyer._key(point)] == Booth().evaluate(point)
    assert not list(tmp_path.glob("*.tmp"))


def test_many_writers_lose_nothing(tmp_path: Path) -> None:
    """Four processes that all start from the same empty file, each saving 40 times, with points
    that overlap between them."""
    code = (
        "import sys, time\nfrom pathlib import Path\n"
        f"sys.path.insert(0, {str(_SRC)!r})\n"
        "from bopac.problems.booth import Booth\nfrom bopac.problems.cache import CachedProblem\n"
        "d, k = Path(sys.argv[1]), int(sys.argv[2])\n"
        "c = CachedProblem(Booth(), cache_dir=d)\n"
        "(d / f'ready.{k}').write_text('')\n"
        "while len(list(d.glob('ready.*'))) < 4:\n"
        "    time.sleep(0.02)\n"
        "for i in range(40):\n"
        "    c.evaluate({'x1': float(i + 10 * k), 'x2': 0.5})\n"
    )
    procs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path), str(k)])
             for k in range(4)]
    assert [p.wait(timeout=300) for p in procs] == [0] * 4
    assert len(_entries(tmp_path / "booth.json")) == 70      # x1 in 0..69
    assert not list(tmp_path.glob("*.tmp"))


def test_a_save_adds_what_another_campaign_wrote_meanwhile(tmp_path: Path) -> None:
    a_in, b_in = CountingBooth(), CountingBooth()
    a, b = CachedProblem(a_in, cache_dir=tmp_path), CachedProblem(b_in, cache_dir=tmp_path)
    p1, p2, p3 = ({"x1": float(i), "x2": 0.0} for i in range(3))
    a.evaluate(p1)
    b.evaluate(p2)             # b never saw p1; its save must not drop it
    assert len(_entries(tmp_path / "booth.json")) == 2
    a.evaluate(p3)
    assert len(_entries(tmp_path / "booth.json")) == 3
    b.evaluate(p1)             # b learnt p1 from the merge: a hit, nothing simulated
    assert b.last_hit is True and b_in.calls == 1
    b.evaluate({"x1": 7.0, "x2": 0.0})      # its next save also picks up p3
    assert len(b._cache) == 4 and b._cache == _entries(tmp_path / "booth.json")


def test_the_file_is_reread_only_when_somebody_else_changed_it(tmp_path: Path) -> None:
    a = CachedProblem(CountingBooth(), cache_dir=tmp_path)
    b = CachedProblem(CountingBooth(), cache_dir=tmp_path)
    reads: list[int] = []
    original = a._load

    def counting_load(**kwargs):
        reads.append(1)
        return original(**kwargs)

    a._load = counting_load       # type: ignore[method-assign]
    for i in range(3):
        a.evaluate({"x1": float(i), "x2": 0.0})
    assert reads == []            # only its own writes since the last look: no re-read
    b.evaluate({"x1": 9.0, "x2": 0.0})
    a.evaluate({"x1": 3.0, "x2": 0.0})
    assert reads == [1]           # b wrote: one re-read, merged
    a.evaluate({"x1": 4.0, "x2": 0.0})
    assert reads == [1]
    assert len(_entries(tmp_path / "booth.json")) == 6


def test_the_cache_file_format_is_unchanged(tmp_path: Path) -> None:
    """Same stamps, same entries, same `json.dumps(indent=2, sort_keys=True)` text as before the
    merge: cached results (and old files) are read and written exactly as they were."""
    cached = CachedProblem(CountingBooth(), cache_dir=tmp_path)
    cached.evaluate_batch([{"x1": float(i), "x2": 1.0} for i in range(5)])
    text = (tmp_path / "booth.json").read_text()
    expected = {"_cache_version": 1, "_key_format": 2, "entries": cached._cache}
    assert text == json.dumps(expected, indent=2, sort_keys=True)
    again = CachedProblem(CountingBooth(), cache_dir=tmp_path)       # an untouched file round-trips
    again._save()
    assert (tmp_path / "booth.json").read_text() == text


def test_a_save_waits_for_the_lock(tmp_path: Path) -> None:
    cached = CachedProblem(CountingBooth(), cache_dir=tmp_path)
    cached.evaluate({"x1": 1.0, "x2": 2.0})
    holder = (tmp_path / "booth.json.lock").open("a")
    fcntl.flock(holder, fcntl.LOCK_EX)                    # another campaign is saving
    done = threading.Event()

    def save() -> None:
        cached.evaluate({"x1": 3.0, "x2": 4.0})
        done.set()

    t = threading.Thread(target=save)
    t.start()
    assert not done.wait(0.5)                             # held back by the lock
    assert len(_entries(tmp_path / "booth.json")) == 1
    holder.close()                                        # released
    assert done.wait(30)
    t.join()
    assert len(_entries(tmp_path / "booth.json")) == 2


def test_a_lock_that_stays_taken_costs_the_protection_not_the_save(
        tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cache_mod, "_LOCK_TIMEOUT_S", 0.2)
    cached = CachedProblem(CountingBooth(), cache_dir=tmp_path)
    holder = (tmp_path / "booth.json.lock").open("a")
    fcntl.flock(holder, fcntl.LOCK_EX)
    try:
        cached.evaluate({"x1": 1.0, "x2": 2.0})
    finally:
        holder.close()
    assert len(_entries(tmp_path / "booth.json")) == 1
    assert "stayed locked" in capsys.readouterr().out


def test_a_failed_write_leaves_no_scratch_file_behind(tmp_path: Path, monkeypatch) -> None:
    """A full disk / quota used to strand a partial, cache-sized scratch file per failed save."""
    cached = CachedProblem(CountingBooth(), cache_dir=tmp_path)

    def partial_write(self, data, *args, **kwargs):
        with self.open("w") as f:
            f.write(data[:20])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_text", partial_write)
    with pytest.raises(OSError, match="No space left"):
        cached.evaluate({"x1": 1.0, "x2": 2.0})
    monkeypatch.undo()
    assert not list(tmp_path.glob("*.tmp"))


def test_scratch_files_of_killed_saves_are_cleaned_up_at_start(tmp_path: Path) -> None:
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()

    def make(name: str, age: float = 0.0) -> Path:
        f = tmp_path / name
        f.write_text("x" * 100)
        os.utime(f, (time.time() - age, time.time() - age))
        return f

    two_hours = 2 * 3600
    gone = [
        make(f"booth.json.{cache_mod._HOST}.{dead.pid}.tmp"),     # this host, writer dead
        make("booth.json.987654.tmp", two_hours),                 # the old name, 2 h old
        make("booth.json.otherhost.4242.tmp", two_hours),         # another host's, 2 h old
    ]
    kept = [
        make(f"booth.json.{cache_mod._HOST}.{os.getpid()}.tmp"),  # this host, writer alive
        make("booth.json.987655.tmp"),                            # the old name, fresh: in flight?
        make("booth.json.otherhost.4243.tmp"),                    # another host's, fresh
        make(f"miller.json.{cache_mod._HOST}.{dead.pid}.tmp"),    # another problem's
        make("booth.json.keep"), make("notes.txt"),
    ]
    CachedProblem(CountingBooth(), cache_dir=tmp_path)
    assert [f.exists() for f in gone] == [False] * 3
    assert [f.exists() for f in kept] == [True] * len(kept)


def test_the_scratch_name_carries_the_host(tmp_path: Path) -> None:
    cached = CachedProblem(CountingBooth(), cache_dir=tmp_path)
    assert cached._tmp_path().name == f"booth.json.{cache_mod._HOST}.{os.getpid()}.tmp"

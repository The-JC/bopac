import pytest

from bopac.util import interp_crossing, value_at


def test_interp_crossing_log_x() -> None:
    # |H| crosses 1.0 between (1e6, 2.0) and (1e7, 0.5): in log10(f),
    # frac = (1-2)/(0.5-2) = 2/3  ->  f = 10**(6 + 2/3)
    f = interp_crossing([1e6, 1e7], [2.0, 0.5], 1.0)
    assert f == pytest.approx(10 ** (6 + 2 / 3))


def test_interp_crossing_linear() -> None:
    assert interp_crossing([0.0, 10.0], [0.0, 20.0], 5.0, log_x=False) == pytest.approx(2.5)


def test_interp_crossing_exact_hit_and_no_cross() -> None:
    assert interp_crossing([1.0, 2.0, 3.0], [5.0, 4.0, 3.0], 4.0) == 2.0  # exact sample
    assert interp_crossing([1.0, 2.0], [5.0, 4.0], 1.0) is None  # never reaches 1.0
    assert interp_crossing([], [], 1.0) is None


def test_interp_crossing_exact_hit_on_last_sample() -> None:
    # target reached exactly at the top of the sweep -- only ever seen as
    # `y1` of the last pair, where the sign-product test is 0 (not < 0), so
    # it needs its own check rather than falling out of the loop as "None".
    assert interp_crossing([1.0, 2.0, 3.0], [5.0, 4.0, 3.0], 3.0) == 3.0


def test_value_at_exact_sample_no_interpolation_error() -> None:
    assert value_at([1.0, 2.0, 3.0], [10.0, 20.0, 30.0], 2.0) == 20.0


def test_value_at_interpolates_log_x() -> None:
    # log10(f): 6 and 7 bracket 6.5 exactly at frac=0.5 -> midpoint in y too
    assert value_at([1e6, 1e7], [2.0, 4.0], 10**6.5) == pytest.approx(3.0)


def test_value_at_interpolates_linear() -> None:
    assert value_at([0.0, 10.0], [0.0, 20.0], 2.5, log_x=False) == pytest.approx(5.0)


def test_value_at_endpoints() -> None:
    assert value_at([1.0, 2.0, 3.0], [5.0, 4.0, 3.0], 1.0) == 5.0
    assert value_at([1.0, 2.0, 3.0], [5.0, 4.0, 3.0], 3.0) == 3.0


def test_value_at_outside_range_or_empty_is_none() -> None:
    assert value_at([1.0, 2.0], [5.0, 4.0], 0.5) is None
    assert value_at([1.0, 2.0], [5.0, 4.0], 2.5) is None
    assert value_at([], [], 1.0) is None

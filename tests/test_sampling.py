from ax.api.configs import RangeParameterConfig

from bopac.optim.sampling import sobol_points

PARAMS = [
    RangeParameterConfig(name="a", bounds=(0.0, 1.0), parameter_type="float"),
    RangeParameterConfig(name="b", bounds=(-5.0, 5.0), parameter_type="float"),
    RangeParameterConfig(name="c", bounds=(100.0, 200.0), parameter_type="float"),
]


def test_sobol_points_shape_and_bounds() -> None:
    points = sobol_points(PARAMS, 16, seed=0)
    assert len(points) == 16
    for pt in points:
        assert set(pt) == {"a", "b", "c"}
        for param in PARAMS:
            lo, hi = param.bounds
            assert lo <= pt[param.name] <= hi


def test_sobol_points_deterministic_with_seed() -> None:
    assert sobol_points(PARAMS, 8, seed=42) == sobol_points(PARAMS, 8, seed=42)
    assert sobol_points(PARAMS, 8, seed=1) != sobol_points(PARAMS, 8, seed=2)


def test_sobol_points_space_filling() -> None:
    """Sobol should spread points across each axis -- every quartile of the
    'a' range gets at least one of 20 samples (a uniform draw often won't)."""
    a_vals = [pt["a"] for pt in sobol_points(PARAMS, 20, seed=0)]
    quartile_counts = [sum(lo <= v < lo + 0.25 for v in a_vals) for lo in (0.0, 0.25, 0.5, 0.75)]
    assert all(count > 0 for count in quartile_counts)


def test_sobol_points_zero() -> None:
    assert sobol_points(PARAMS, 0) == []


def test_sobol_points_log_scaling_spreads_across_decades() -> None:
    """A `scaling="log"` param spanning several decades should get draws
    spread across those decades, not bunched in the top one (a linear-space
    Sobol draw mapped onto a wide log box lands >90% of points above the
    box's midpoint by value, i.e. its top decade here)."""
    log_param = [
        RangeParameterConfig(name="w", bounds=(0.1, 1000.0),
                             parameter_type="float", scaling="log"),
    ]
    vals = [pt["w"] for pt in sobol_points(log_param, 32, seed=0)]
    per_decade = [sum(10.0**d <= v < 10.0 ** (d + 1) for v in vals) for d in range(-1, 3)]
    assert all(count > 0 for count in per_decade), per_decade
    assert all(0.1 <= v <= 1000.0 for v in vals)

import pytest

from bopac.sizing import split_fingers


def test_split_fingers_preserves_total_width() -> None:
    finger_of = {"w_dp": "n_dp", "w_tail": "n_tail"}
    out = split_fingers(
        {"w_dp": 3.2, "w_tail": 0.4, "l_dp": 0.1, "vbias": 0.4}, finger_of
    )
    # n = round(W_total / 1.0 um), floored at 1; w_* becomes per-finger
    assert out["n_dp"] == 3 and out["w_dp"] == pytest.approx(3.2 / 3)
    assert out["n_tail"] == 1 and out["w_tail"] == pytest.approx(0.4)  # round(0.4)->0->1
    assert out["w_dp"] * out["n_dp"] == pytest.approx(3.2)
    # names not in finger_of pass through untouched
    assert out["l_dp"] == 0.1 and out["vbias"] == 0.4


def test_split_fingers_custom_finger_um() -> None:
    out = split_fingers({"w": 10.0}, {"w": "n"}, finger_um=2.5)
    assert out["n"] == 4 and out["w"] == pytest.approx(2.5)


def test_split_fingers_missing_width_is_a_noop() -> None:
    out = split_fingers({"l_dp": 0.1}, {"w_dp": "n_dp"})
    assert out == {"l_dp": 0.1}  # no n_dp added when w_dp absent


def test_split_fingers_renames_to_a_differently_named_target() -> None:
    """`finger_of[w_name] = (wf_name, n_name)` -- the per-finger width lands
    on `wf_name`, not back on the BO parameter `w_name`, which is dropped
    (the Virtuoso-cellview case, `docs/agents/convention.md`)."""
    out = split_fingers({"w_pbias": 3.2, "l_pbias": 0.1}, {"w_pbias": ("wf_pbias", "nf_pbias")})
    assert "w_pbias" not in out
    assert out["nf_pbias"] == 3 and out["wf_pbias"] == pytest.approx(3.2 / 3)
    assert out["wf_pbias"] * out["nf_pbias"] == pytest.approx(3.2)
    assert out["l_pbias"] == 0.1

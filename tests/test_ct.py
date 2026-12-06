import pytest

from ml.ct import gate


@pytest.mark.parametrize(
    ("candidate", "champion", "expected"),
    [
        (0.66, None, True),    # baseline above the floor
        (0.64, None, False),   # baseline below the floor
        (0.70, 0.68, True),    # clear improvement
        (0.69, 0.68, True),    # exactly +0.01 passes
        (0.685, 0.68, False),  # improvement too small
        (0.649, 0.60, False),  # improved but below the floor
    ],
)
def test_promotion_gate(candidate, champion, expected):
    passed, reason = gate(candidate, champion)
    assert passed is expected
    assert reason
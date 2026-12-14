"""Tiny tests for src/stats_utils.py, checked against values worked out by hand.

Run on its own from the project root:  python src/test_stats_utils.py
"""

import math

import stats_utils


def test_smd() -> None:
    # Means 2.5 vs 1.5; both sample variances are 5/3, so the pooled SD is sqrt(5/3).
    assert math.isclose(stats_utils.smd([1, 2, 3, 4], [0, 1, 2, 3]), 1 / math.sqrt(5 / 3))

    # Binary flags: means 0.50 vs 0.25; variances 1/3 and 1/4, so the pooled SD is sqrt(7/24).
    assert math.isclose(stats_utils.smd([1, 1, 0, 0], [1, 0, 0, 0]), 0.25 / math.sqrt(7 / 24))

    # Swapping the groups flips the sign; identical groups give exactly 0.
    assert math.isclose(stats_utils.smd([0, 1, 2, 3], [1, 2, 3, 4]), -1 / math.sqrt(5 / 3))
    assert stats_utils.smd([5, 7, 9], [5, 7, 9]) == 0.0

    # Two constant groups: equal means are balanced; different means are undefined and must raise.
    assert stats_utils.smd([1, 1, 1], [1, 1, 1]) == 0.0
    try:
        stats_utils.smd([1, 1, 1], [0, 0, 0])
    except ValueError:
        pass
    else:
        raise AssertionError("smd() should raise when both groups are constant with different means")


if __name__ == "__main__":
    test_smd()
    print("test_smd passed")

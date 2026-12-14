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


def test_two_proportion_ztest() -> None:
    # 60/100 vs 50/100. Pooled rate 0.55, so the pooled SE is sqrt(0.55 * 0.45 * 0.02).
    r = stats_utils.two_proportion_ztest(60, 100, 50, 100)
    z = 0.1 / math.sqrt(0.55 * 0.45 * 0.02)
    assert math.isclose(r["diff"], 0.1)
    assert math.isclose(r["z"], z)
    assert math.isclose(r["p_value"], math.erfc(z / math.sqrt(2)))  # two-sided normal tail
    # The CI uses the unpooled SE: sqrt(0.6 * 0.4 / 100 + 0.5 * 0.5 / 100) = 0.07.
    assert math.isclose(r["ci_low"], 0.1 - 1.959963984540054 * 0.07)
    assert math.isclose(r["ci_high"], 0.1 + 1.959963984540054 * 0.07)
    # Equal rates give z = 0 and p = 1.
    assert stats_utils.two_proportion_ztest(5, 50, 5, 50)["p_value"] == 1.0


def test_welch_ttest() -> None:
    # Means 2.5 vs 6. Squared standard errors: (5/3)/4 = 5/12 and 10/5 = 2.
    r = stats_utils.welch_ttest([1, 2, 3, 4], [2, 4, 6, 8, 10])
    se2 = 5 / 12 + 2
    dof = se2 ** 2 / ((5 / 12) ** 2 / 3 + 2 ** 2 / 4)
    assert math.isclose(r["diff"], -3.5)
    assert math.isclose(r["t"], -3.5 / math.sqrt(se2))
    assert math.isclose(r["df"], dof)
    assert 0.05 < r["p_value"] < 0.10  # t of about -2.25 on about 5.5 df
    assert r["ci_low"] < -3.5 < r["ci_high"] and math.isclose(r["ci_low"] + r["ci_high"], -7.0)


def test_bootstrap() -> None:
    groups = {"a": [[1.0, 0.0]] * 10 + [[3.0, 1.0]] * 10, "b": [5.0] * 30}
    first = stats_utils.bootstrap_means(groups, n_resamples=200, seed=42, chunk_size=64)
    second = stats_utils.bootstrap_means(groups, n_resamples=200, seed=42, chunk_size=64)
    # Same seed, same draws; one row per resample and one column per metric.
    assert all((first[k] == second[k]).all() for k in groups)
    assert first["a"].shape == (200, 2) and first["b"].shape == (200, 1)
    # A constant group always resamples to its constant; means stay inside the data's range.
    assert (first["b"] == 5.0).all()
    assert first["a"][:, 0].min() >= 1.0 and first["a"][:, 0].max() <= 3.0
    # Percentile CI is the 2.5th and 97.5th percentile of the samples.
    low, high = stats_utils.percentile_ci(range(1, 102))
    assert math.isclose(low, 3.5) and math.isclose(high, 98.5)


def test_holm() -> None:
    # Sorted 0.01, 0.03, 0.04 become 0.03, 0.06, 0.04; the running max makes the last 0.06.
    adjusted = stats_utils.holm([0.01, 0.04, 0.03])
    assert all(math.isclose(a, b) for a, b in zip(adjusted, [0.03, 0.06, 0.06]))
    # Adjusted values are capped at 1.
    assert list(stats_utils.holm([0.5, 0.6])) == [1.0, 1.0]


def test_cuped_adjust() -> None:
    # y = 2x + 1 exactly, so theta = 2 and CUPED removes all the variance: every value becomes mean(y) = 6.
    y_cuped, theta = stats_utils.cuped_adjust([3, 5, 7, 9], [1, 2, 3, 4])
    assert math.isclose(theta, 2.0), theta
    assert all(math.isclose(v, 6.0) for v in y_cuped), y_cuped
    # y is uncorrelated with x (cov = 0 by hand), so theta = 0 and y is unchanged.
    y_cuped, theta = stats_utils.cuped_adjust([1, -1, -1, 1], [1, 2, 3, 4])
    assert math.isclose(theta, 0.0, abs_tol=1e-12), theta
    assert all(math.isclose(a, b) for a, b in zip(y_cuped, [1, -1, -1, 1])), y_cuped
    # The adjustment keeps the mean of y.
    y_cuped, _ = stats_utils.cuped_adjust([0, 0, 1, 5], [3, 1, 4, 1])
    assert math.isclose(sum(y_cuped) / 4, 1.5), y_cuped
    # It fails loudly on input it can't handle.
    for bad_y, bad_x in [([1, 2, 3], [1, 2]), ([1, 2, 3], [5, 5, 5]), ([1, float("nan"), 3], [1, 2, 3])]:
        try:
            stats_utils.cuped_adjust(bad_y, bad_x)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for y={bad_y}, x={bad_x}")


def test_mde_two_proportions() -> None:
    # p = 0.5, 100 per arm, alpha 0.05, power 0.80: z = 1.959964 + 0.841621 = 2.801585,
    # sqrt(0.25 * (1/100 + 1/100)) = 0.0707107, so MDE = 2.801585 * 0.0707107 = 0.198101.
    assert math.isclose(stats_utils.mde_two_proportions(0.5, 100, 100), 0.198101, abs_tol=1e-6)
    # Four times the customers halves the MDE.
    assert math.isclose(stats_utils.mde_two_proportions(0.5, 400, 400), 0.198101 / 2, abs_tol=1e-6)
    for bad in [(0.0, 100, 100), (0.5, 0, 100)]:
        try:
            stats_utils.mde_two_proportions(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")


def test_required_n_per_arm() -> None:
    # 50% -> 60% (a 20% relative lift): 2.801585^2 = 7.848879; variance 0.25 + 0.24 = 0.49;
    # 7.848879 * 0.49 / 0.1^2 = 384.595, rounded up to 385 per arm.
    assert stats_utils.required_n_per_arm(0.5, 0.20) == 385
    for bad in [(0.5, 0.0), (0.6, 1.0)]:
        try:
            stats_utils.required_n_per_arm(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")


ALL_TESTS = [test_smd, test_two_proportion_ztest, test_welch_ttest, test_bootstrap, test_holm, test_cuped_adjust,
             test_mde_two_proportions, test_required_n_per_arm]


def run_all() -> None:
    for test in ALL_TESTS:
        test()
        print(f"{test.__name__} passed")


if __name__ == "__main__":
    run_all()

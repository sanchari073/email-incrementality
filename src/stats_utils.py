"""Statistical helpers for the email incrementality analysis.

I keep every test in one small module so each method is easy to read and
defend on a whiteboard. Functions are added stage by stage:

- standardized mean difference (covariate balance)    (Stage 3)
- two-proportion z-test, Welch t-test, bootstrap CI   (Stage 4)
- Holm-Bonferroni correction                          (Stage 4)
- CUPED adjustment                                    (Stage 5)
- minimum detectable effect / required sample size    (Stage 6)

Each function gets a docstring and a tiny test in src/test_stats_utils.py.
"""

import numpy as np
from scipy import stats

RANDOM_SEED = 42


def smd(treated, control) -> float:
    """Standardized mean difference: (mean_t - mean_c) / sqrt((var_t + var_c) / 2).

    I use the sample variance (ddof=1) of each group and average the two variances
    rather than weighting by group size, so the scale doesn't depend on how many
    customers each arm has. The result is in pooled-SD units, which makes binary
    flags and dollar amounts comparable on one balance chart. A positive value means
    the treated group's mean is higher.
    """
    t = np.asarray(treated, dtype=float)
    c = np.asarray(control, dtype=float)
    if len(t) < 2 or len(c) < 2:
        raise ValueError("Each group needs at least 2 values to estimate a variance")
    diff = t.mean() - c.mean()
    pooled_sd = np.sqrt((t.var(ddof=1) + c.var(ddof=1)) / 2)
    if pooled_sd == 0:
        # Both groups are constant: identical means are perfectly balanced, different ones can't be scaled.
        if diff == 0:
            return 0.0
        raise ValueError("Both groups have zero variance but different means; SMD is undefined")
    return float(diff / pooled_sd)


def two_proportion_ztest(x_t: int, n_t: int, x_c: int, n_c: int, alpha: float = 0.05) -> dict:
    """Two-sided two-proportion z-test of treatment vs control, with a CI for the difference.

    The p-value uses the pooled standard error, because under the null hypothesis both
    arms share one rate. The CI uses the unpooled standard error, because outside the
    null each arm keeps its own rate. Returns the rates, the difference (treatment minus
    control), z, the p-value and the (1 - alpha) CI.
    """
    p_t, p_c = x_t / n_t, x_c / n_c
    diff = p_t - p_c
    p_pool = (x_t + x_c) / (n_t + n_c)
    se_pooled = np.sqrt(p_pool * (1 - p_pool) * (1 / n_t + 1 / n_c))
    z = diff / se_pooled
    p_value = 2 * stats.norm.sf(abs(z))
    se_unpooled = np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return {"rate_t": p_t, "rate_c": p_c, "diff": diff, "z": float(z), "p_value": float(p_value),
            "ci_low": diff - z_crit * se_unpooled, "ci_high": diff + z_crit * se_unpooled}


def welch_ttest(treated, control, alpha: float = 0.05) -> dict:
    """Two-sided Welch t-test of mean(treated) - mean(control), with a CI for the difference.

    Welch doesn't assume equal variances, which matters for spend: it's mostly zeros
    with a long right tail. Degrees of freedom come from the Welch-Satterthwaite formula.
    """
    t_arr = np.asarray(treated, dtype=float)
    c_arr = np.asarray(control, dtype=float)
    v_t = t_arr.var(ddof=1) / len(t_arr)
    v_c = c_arr.var(ddof=1) / len(c_arr)
    diff = t_arr.mean() - c_arr.mean()
    se = np.sqrt(v_t + v_c)
    dof = (v_t + v_c) ** 2 / (v_t ** 2 / (len(t_arr) - 1) + v_c ** 2 / (len(c_arr) - 1))
    t_stat = diff / se
    p_value = 2 * stats.t.sf(abs(t_stat), dof)
    t_crit = stats.t.ppf(1 - alpha / 2, dof)
    return {"mean_t": t_arr.mean(), "mean_c": c_arr.mean(), "diff": diff, "t": float(t_stat),
            "df": float(dof), "p_value": float(p_value),
            "ci_low": diff - t_crit * se, "ci_high": diff + t_crit * se}


def bootstrap_means(groups: dict, n_resamples: int = 5_000, seed: int = RANDOM_SEED,
                    chunk_size: int = 100) -> dict:
    """Bootstrap the column means of each group, resampling rows within each group.

    groups maps a group name (an arm) to an array of shape (n,) or (n, k): one row per
    customer, one column per metric. Each resample draws n rows with replacement from that
    group only, so group sizes stay fixed. All metrics share the same resampled customers,
    which keeps relative and absolute lifts consistent. One random generator, seeded once,
    draws the groups in the order given, so the output is reproducible.

    Returns a dict of arrays of shape (n_resamples, k): the mean of each metric in each resample.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for name, values in groups.items():
        arr = np.asarray(values, dtype=float)
        arr = arr.reshape(len(arr), -1)
        n = len(arr)
        means = np.empty((n_resamples, arr.shape[1]))
        # I draw in chunks so 5,000 x n indices never sit in memory at once.
        for start in range(0, n_resamples, chunk_size):
            stop = min(start + chunk_size, n_resamples)
            idx = rng.integers(0, n, size=(stop - start, n))
            for j in range(arr.shape[1]):
                means[start:stop, j] = arr[idx, j].mean(axis=1)
        out[name] = means
    return out


def percentile_ci(samples, level: float = 0.95) -> tuple:
    """Percentile bootstrap CI: the middle `level` share of the bootstrap distribution."""
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(np.asarray(samples, dtype=float), [tail, 100 - tail])
    return float(low), float(high)


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values, returned in the input order.

    Sort the p-values, multiply the i-th smallest (0-based) by (m - i), carry the running
    maximum forward so adjusted values never decrease, and cap at 1. A hypothesis is
    rejected at level alpha when its adjusted p-value is below alpha.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    stepped = (m - np.arange(m)) * p[order]
    adjusted_sorted = np.minimum(np.maximum.accumulate(stepped), 1.0)
    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted
    return adjusted


def cuped_adjust(y, x) -> tuple:
    """CUPED: subtract the part of an outcome that a pre-period covariate predicts.

    theta = cov(y, x) / var(x) and y_cuped = y - theta * (x - mean(x)).

    I pass every customer from all arms at once, so theta and mean(x) are pooled across
    arms and every arm gets the same adjustment rule. Because x is measured before
    treatment and arms are randomized, the adjustment has the same expected value in
    every arm: it doesn't move the expected lift, it only removes noise that x explains.
    Centering x at its mean keeps the overall mean of y unchanged.

    Returns (y_cuped, theta).
    """
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    if y_arr.ndim != 1 or x_arr.ndim != 1 or len(y_arr) != len(x_arr):
        raise ValueError(f"y and x must be 1-D and the same length, got shapes {y_arr.shape} and {x_arr.shape}")
    if len(y_arr) < 2 or not (np.isfinite(y_arr).all() and np.isfinite(x_arr).all()):
        raise ValueError("y and x need at least 2 values and no NaN or infinite values")
    var_x = x_arr.var(ddof=1)
    if var_x == 0:
        raise ValueError("x is constant, so theta = cov(y, x) / var(x) is undefined")
    theta = float(np.cov(y_arr, x_arr, ddof=1)[0, 1] / var_x)
    return y_arr - theta * (x_arr - x_arr.mean()), theta


def _z_alpha_plus_z_power(alpha: float, power: float) -> float:
    if not (0 < alpha < 1 and 0 < power < 1):
        raise ValueError(f"alpha and power must be between 0 and 1, got alpha={alpha}, power={power}")
    return float(stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power))


def mde_two_proportions(p_control: float, n_control: int, n_treated: int,
                        alpha: float = 0.05, power: float = 0.80) -> float:
    """Minimum detectable effect (absolute) for a two-sided two-proportion test.

    MDE = (z_{1 - alpha/2} + z_{power}) * sqrt(p * (1 - p) * (1/n_control + 1/n_treated)),
    with p the control (baseline) rate. It's the smallest true lift that a test with these
    arm sizes would flag as significant with probability `power`. I use the baseline
    variance for both arms because the treatment rate is what's unknown; a real lift adds a
    little variance, so this is slightly optimistic. Like most textbook versions, the
    formula ignores the tiny chance of a significant result in the wrong direction.

    Returns the absolute MDE as a fraction (multiply by 100 for percentage points).
    """
    if not 0 < p_control < 1:
        raise ValueError(f"p_control must be between 0 and 1, got {p_control}")
    if n_control <= 0 or n_treated <= 0:
        raise ValueError(f"Arm sizes must be positive, got {n_control} and {n_treated}")
    z = _z_alpha_plus_z_power(alpha, power)
    return z * float(np.sqrt(p_control * (1 - p_control) * (1 / n_control + 1 / n_treated)))


def required_n_per_arm(p_control: float, relative_lift: float,
                       alpha: float = 0.05, power: float = 0.80) -> int:
    """Customers needed in each of two equal arms to detect a given relative lift in a rate.

    n = (z_{1 - alpha/2} + z_{power})^2 * (p_c * (1 - p_c) + p_t * (1 - p_t)) / (p_t - p_c)^2,
    with p_t = p_c * (1 + relative_lift). Here the target treatment rate is known, so each
    arm gets the variance at its own rate. Rounded up, since a fraction of a customer
    doesn't exist. Two-sided test; the wrong-direction tail is ignored, as in the MDE.
    """
    if not 0 < p_control < 1:
        raise ValueError(f"p_control must be between 0 and 1, got {p_control}")
    p_treated = p_control * (1 + relative_lift)
    if relative_lift == 0 or not 0 < p_treated < 1:
        raise ValueError(f"relative_lift must be non-zero and keep the treatment rate in (0, 1), got {relative_lift}")
    z = _z_alpha_plus_z_power(alpha, power)
    variance = p_control * (1 - p_control) + p_treated * (1 - p_treated)
    return int(np.ceil(z ** 2 * variance / (p_treated - p_control) ** 2))

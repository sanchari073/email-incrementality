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

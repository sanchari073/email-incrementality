"""Statistical helpers for the email incrementality analysis.

I keep every test in one small module so each method is easy to read and
defend on a whiteboard. Functions are added stage by stage:

- two-proportion z-test, Welch t-test, bootstrap CI   (Stage 4)
- Holm-Bonferroni correction                          (Stage 4)
- CUPED adjustment                                    (Stage 5)
- minimum detectable effect / required sample size    (Stage 6)

Each function gets a docstring and a tiny self-test.
"""

RANDOM_SEED = 42

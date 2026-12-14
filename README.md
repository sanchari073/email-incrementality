# Email Campaign Incrementality Analysis

Randomized A/B/n test analysis on Kevin Hillstrom's MineThatData email dataset (64,000 customers; Mens email vs. Womens email vs. no-email holdout), in Python.

> **Status:** Stage 0 (setup) complete. Results below are `[RUNTIME]` placeholders until the notebook produces them; every number will be pulled from `results/results.json`.

## Business questions

1. **Did the emails work?** Incremental lift of each campaign vs. no email on visit, conversion and spend.
2. **Which campaign is better?** Mens vs. Womens email, head-to-head.
3. **Was the test trustworthy?** Sample ratio check, covariate balance.
4. **Was it powered?** Minimum detectable effect and required sample sizes.
5. **Who responds?** Heterogeneous effects by customer segment.
6. **Who should we email next time?** Uplift-based targeting policy vs. emailing everyone or no one.

## Key results

| Metric | Value |
|---|---|
| Conversion lift, Mens vs. control | [RUNTIME] |
| Conversion lift, Womens vs. control | [RUNTIME] |
| CUPED variance reduction | [RUNTIME] |
| Minimum detectable effect (conversion) | [RUNTIME] |
| Incremental spend per 1K customers, targeted vs. email-all | [RUNTIME] |

## Repository layout

```
data/raw/hillstrom.csv                 raw data, cached locally (Stage 1)
notebooks/email_incrementality.ipynb   the full analysis
src/stats_utils.py                     z-test, Welch, bootstrap, CUPED, Holm, MDE
src/plots.py                           chart helpers (saves to charts/ at dpi=150)
results/results.json                   every headline number, written by the notebook
charts/                                PNG charts
SUMMARY.md                             one-page stakeholder memo
```

## How to run

Requires Python 3.11+.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/email_incrementality.ipynb
```

## Limitations

[RUNTIME]: filled in at Stage 9.

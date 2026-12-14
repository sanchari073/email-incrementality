# Email Campaign Incrementality Analysis

Analysis of a randomized email test in Python, using Kevin Hillstrom's MineThatData dataset: 64,000 customers split at random into a Mens email, a Womens email and a no-email holdout, with visits, purchases and spend tracked for two weeks. The notebook goes from data checks and a pre-registered analysis plan to trust checks, lift estimates with confidence intervals and multiple-testing correction, CUPED, a power analysis, subgroup effects and an uplift targeting model.

For the one-page version for a marketing lead, see [SUMMARY.md](SUMMARY.md).

## Business questions

1. **Did the emails work?** Yes. Both emails raised conversion, visits and spend per customer compared with no email, and all six of those lifts are significant after Holm correction.
2. **Which campaign is better?** The Mens email had the larger lift on all three metrics, for example +0.37 pp more conversion than the Womens email (p = 0.0002). This head-to-head comparison was exploratory, with no multiple-testing correction.
3. **Was the test trustworthy?** Group sizes matched an equal split (p = 0.90) and pre-treatment variables were balanced (max |SMD| 0.016), so there's no sign the randomization failed.
4. **Was it powered?** It could reliably detect a conversion lift of about 0.20 pp (36% relative) at 80% power, and both observed lifts were larger. Detecting much smaller lifts would need a far larger test.
5. **Who responds?** Only whether a customer was new changed the conversion lift after Holm correction (p = 0.038). Segment results are hypotheses for the next test, not conclusions.
6. **Who should we email next time?** The uplift model didn't beat random targeting (Qini coefficient -0.040), so no targeted policy beat emailing everyone.

## Key results

All numbers come from `results/results.json`, written by the notebook. Rate lifts are in percentage points (pp), spend lifts in dollars per customer, and relative lifts are in brackets.

| Result | Value | Stage |
|---|---|---|
| Conversion rate with no email (baseline) | 0.57% | Stage 4 |
| Conversion lift, Mens vs no email | +0.68 pp (+119%), 95% CI +0.50 to +0.86 pp, Holm p < 0.001 | Stage 4 |
| Conversion lift, Womens vs no email | +0.31 pp (+54%), 95% CI +0.15 to +0.47 pp, Holm p < 0.001 | Stage 4 |
| Visit lift, Mens / Womens vs no email | +7.66 pp (+72%) / +4.52 pp (+43%) | Stage 4 |
| Spend per customer lift, Mens vs no email | +$0.77 (+118%), bootstrap 95% CI +$0.50 to +$1.06 | Stage 4 |
| Spend per customer lift, Womens vs no email | +$0.42 (+65%), bootstrap 95% CI +$0.17 to +$0.69 | Stage 4 |
| Conversion, Mens vs Womens (exploratory) | +0.37 pp (+42%), p = 0.0002, no correction | Stage 4 |
| Sample ratio check / covariate balance | p = 0.90 / max \|SMD\| 0.016 | Stage 3 |
| CUPED variance reduction, Mens vs no email | 0.04% for spend, 0.09% for conversion | Stage 5 |
| Minimum detectable conversion lift at 80% power | 0.20 pp (36%) at alpha 0.05; 0.23 pp (39%) at alpha 0.025 | Stage 6 |
| Customers per arm to detect a 10% / 5% relative conversion lift | 286,118 / 1,117,393 | Stage 6 |
| Strongest segment difference (exploratory) | Womens email: +0.53 pp for new customers vs +0.09 pp for existing ones; newbie joint interaction test Holm p = 0.038 | Stage 7 |
| Uplift model Qini coefficient (exploratory) | -0.040, below random | Stage 8 |
| Best number of deciles to email (exploratory) | 10 of 10, i.e. email everybody | Stage 8 |
| Incremental per 1,000 test customers, email everybody | +4.69 conversions, +$502.00 spend | Stage 8 |

## Charts

**Absolute lift with 95% CIs, by metric (Stage 4).** Both emails beat no email on conversion, visits and spend.

![Absolute lift by metric](charts/absolute_lift_by_metric.png)

**Covariate balance (Stage 3).** Every pre-treatment variable is well inside the 0.1 SMD band for both email arms.

![Covariate balance love plot](charts/love_plot_covariate_balance.png)

**Conversion lift by segment (Stage 7, exploratory).** Hollow markers are cells with too few control buyers to read.

![Forest plot of conversion lift by segment](charts/forest_plot_conversion_lift_by_segment.png)

**Uplift deciles and Qini curve (Stage 8, exploratory).** The model's ranking doesn't beat random targeting.

![Uplift deciles and Qini curve](charts/uplift_deciles_and_qini.png)

## Method by stage

- **Stage 0, setup:** environment, project layout, one random seed (42) for everything.
- **Stage 1, load and validate:** the data is loaded with scikit-uplift and cached as a CSV. Checks fail loudly on a wrong shape, unexpected categories or impossible values. One known typo in `zip_code` is fixed by a guarded cleaning step, and duplicate rows are reported and kept because there's no customer ID.
- **Stage 2, pre-registered plan:** written before any outcome was compared across arms. Conversion is the primary metric; Mens vs no email and Womens vs no email are the confirmatory comparisons; Holm correction across those two, separately for each metric; Mens vs Womens is exploratory.
- **Stage 3, trust checks:** a chi-square sample ratio test against an equal split, and standardized mean differences for every pre-treatment variable, with a stop rule if either check failed.
- **Stage 4, main results:** two-proportion z-tests for conversion and visits, Welch's t-test for spend (mostly zeros with a long tail), and bootstrap confidence intervals for spend and for every relative lift. My own implementations are cross-checked against statsmodels.
- **Stage 5, CUPED (sensitivity check):** past-year spend (`history`) as the covariate. **CUPED didn't help here.** It can only remove about the squared correlation between the covariate and the outcome, and past-year spend barely predicts two-week behavior (correlation 0.02 with spend and 0.03 with conversion). So it removed less than 0.1% of the variance and narrowed the CIs by 0.04% or less.
- **Stage 6, power (descriptive):** minimum detectable effect and required sample sizes with the normal approximation, cross-checked against statsmodels.
- **Stage 7, segments (exploratory):** lift by level of seven customer variables, plus logistic (conversion) and OLS (spend) interaction tests with Holm correction. **Segment results are hypotheses for the next test, not conclusions.**
- **Stage 8, uplift targeting (exploratory):** a T-learner (two logistic regressions) on Mens email vs no email, trained on 70% of the Mens and no-email customers and evaluated on the other 30%. **The uplift model didn't beat random targeting**, so the policy rule picked emailing everybody. Email cost and margin aren't in the data; the profit figures in the notebook rest on clearly labeled assumptions.
- **Stage 9, write-up:** this README and SUMMARY.md. `src/check_report_numbers.py` checks every number quoted in both files against `results/results.json`.

## How to run

Requires Python 3.12 or newer. The raw CSV is included in `data/raw/`, so no download is needed; if it's missing, the notebook downloads it with scikit-uplift.

```bash
python3.12 -m venv .venv   # any Python 3.12 or newer
source .venv/bin/activate
pip install -r requirements.txt

# Run the whole analysis from a fresh kernel (writes results/results.json and charts/)
jupyter nbconvert --to notebook --execute --inplace notebooks/email_incrementality.ipynb

# Tests for the statistics helpers and the data checks
python src/test_stats_utils.py
python src/test_data_quality.py

# Check every number quoted in README.md and SUMMARY.md against results/results.json
python src/check_report_numbers.py
```

## Limitations

- Outcomes cover only the two weeks after the send, so later purchases aren't counted.
- The data is from 2008, so the results may not carry over to today's customers or inboxes.
- Spend is likely capped at $499 in this data, so spend per customer and the spend lifts may be understated.
- There's no email cost, margin, unsubscribe or complaint data. Profit figures rest on assumptions, and a real program would track unsubscribes and complaints as guardrails.
- Duplicate rows were kept: 6,562 rows (10.3%) are exact copies of another row, but with no customer ID they may be different customers.
- The Mens vs Womens comparison, the segment results and the uplift model are exploratory. The targeting cut was also chosen on the same test set that measured it, which makes it look better than it would on new data.

## Data source

Kevin Hillstrom, [MineThatData E-Mail Analytics And Data Mining Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) (2008). Loaded with `fetch_hillstrom` from [scikit-uplift](https://github.com/maks-sh/scikit-uplift), which checks the file's hash, and cached as `data/raw/hillstrom.csv`.

## Repository layout

```
data/raw/hillstrom.csv                 raw data, cached locally (Stage 1)
notebooks/email_incrementality.ipynb   the full analysis, Stages 0 to 9
src/data_quality.py                    data checks and the guarded cleaning step
src/stats_utils.py                     z-test, Welch, bootstrap, Holm, SMD, CUPED, MDE, required n
src/plots.py                           chart helper (saves to charts/ at dpi=150)
src/test_data_quality.py               planted-bad-row and cleaning-guard tests
src/test_stats_utils.py                hand-computed tests for stats_utils
src/check_report_numbers.py            checks the numbers in README.md and SUMMARY.md
results/results.json                   every headline number, written by the notebook
charts/                                PNG charts
SUMMARY.md                             one-page summary for a marketing lead
```

# Email Test Results: Summary for the Marketing Lead

## The question

A retailer split 64,000 recent customers at random into three equal groups: one got an email featuring Mens merchandise, one got an email featuring Womens merchandise, and one got no email. Site visits, purchases and spend were tracked for the two weeks after the send. Did the emails cause extra buying, which email did more, and should the next send go only to the customers the email was predicted to change most?

## The answer

Both emails increased conversion, site visits and spend per customer compared with sending no email, and the Mens email increased all three by more than the Womens email did (that head-to-head comparison was exploratory). A model built to email only the customers the email was predicted to change most did not beat emailing everyone.

## The evidence

- **Conversion (the primary metric):** with no email, 0.57% of customers bought. The Mens email raised conversion by +0.68 pp (+119%), 95% CI +0.50 to +0.86 pp, and the Womens email by +0.31 pp (+54%), 95% CI +0.15 to +0.47 pp. Both lifts are significant after Holm correction (Holm p < 0.001 for each).
- **Spend and visits:** with no email, spend per customer was $0.65. The Mens email added +$0.77 (+118%), bootstrap 95% CI +$0.50 to +$1.06, and the Womens email added +$0.42 (+65%), bootstrap 95% CI +$0.17 to +$0.69. The visit rate rose from 10.62% by +7.66 pp (+72%) with the Mens email and by +4.52 pp (+43%) with the Womens email.
- **Trust and targeting:** group sizes matched an equal three-way split (sample ratio check p = 0.90) and every pre-treatment customer variable was balanced across groups (largest |SMD| 0.016), so there's no sign the randomization failed. An uplift model trained on 70% of the Mens and no-email customers ranked the other 30% worse than random (Qini coefficient -0.040), and no "email only the top deciles" policy beat emailing everyone.

## What to do next

1. **Don't narrow the list yet.** No targeted policy beat emailing everyone in this test. If only one version can go out, the Mens email had the larger lift, but that comparison was exploratory.
2. **Test the new-customer pattern.** Among new customers the Womens email lifted conversion by +0.53 pp, against +0.09 pp among existing customers, and whether a customer was new was the only one of seven customer variables that changed the conversion lift after Holm correction (p = 0.038). That's a hypothesis, not a finding: run a follow-up test sized for it before changing who gets which email.
3. **Design the next test for targeting and guardrails.** Use a larger holdout so there are enough control buyers to train and check a targeting model, pick any targeting cut on a separate validation split, and track unsubscribes and complaints. For scale, detecting a 10% relative lift in conversion would take about 286,000 customers per arm.

## Caveats

- Outcomes cover only the two weeks after the send, so later purchases aren't counted.
- The data is from 2008, so the results may not carry over to today's customers or inboxes.
- Spend is likely capped at $499 in this data, so the spend lifts may be understated.
- There's no email cost, margin, unsubscribe or complaint data, so any profit figure rests on assumptions.
- Duplicate rows were kept: 6,562 rows (10.3%) are exact copies of another row, but with no customer ID they may be different customers.
- The Mens vs Womens comparison, the segment results and the targeting model are exploratory.

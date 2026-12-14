"""Check that every number quoted in README.md and SUMMARY.md matches results/results.json.

Each entry in CHECKS gives the exact text as it appears in the write-up, the JSON key(s) it comes
from, and how the value is rounded for display. The script fails if:

- the JSON value, rounded the same way, doesn't produce the text shown;
- an entry's text appears in neither file (a stale entry); or
- a file contains a number that no entry accounts for, other than the method and design constants
  in ALLOWED (seed, CI level, power, alpha, and so on), which aren't results.

Run from the project root:  python src/check_report_numbers.py
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = json.loads((ROOT / "results" / "results.json").read_text())
FILES = [ROOT / "SUMMARY.md", ROOT / "README.md"]


# Display formats, matching how the write-up rounds each kind of number.
def pp(v):
    return f"{v * 100:+.2f} pp"


def money(v, signed=True):
    sign = ("-" if v < 0 else "+") if signed else ("-" if v < 0 else "")
    return f"{sign}${abs(v):.2f}"


def rel(v):
    return f"({v * 100:+.0f}%)"


def holm_text(p):
    return "Holm p < 0.001" if p < 0.001 else f"Holm p = {p:.3f}"


def width_change_pct(before, after):
    return (after / before - 1) * 100


MENS, WOMENS = "mens_vs_control", "womens_vs_control"
CUPED_PAIRS = [(o, c) for c in (MENS, WOMENS) for o in ("spend", "conversion")]

# (text as shown, JSON keys, format). n_per_arm is a dict; the others are numbers.
CHECKS = [
    ("64,000", ["n_per_arm"], lambda n: f"{sum(n.values()):,}"),
    # Stage 3
    ("p = 0.90", ["srm_p_value"], lambda p: f"p = {p:.2f}"),
    ("0.016", ["max_abs_smd"], lambda v: f"{v:.3f}"),
    # Stage 4: conversion
    ("0.57%", ["conversion_rate_control"], lambda v: f"{v * 100:.2f}%"),
    ("+0.68 pp (+119%)", [f"lift_conversion_{MENS}_abs", f"lift_conversion_{MENS}_rel"], lambda a, r: f"{pp(a)} {rel(r)}"),
    ("+0.50 to +0.86 pp", [f"lift_conversion_{MENS}_abs_ci_low", f"lift_conversion_{MENS}_abs_ci_high"],
     lambda lo, hi: f"{lo * 100:+.2f} to {hi * 100:+.2f} pp"),
    ("+0.50 to +0.86 pp, Holm p < 0.001",
     [f"lift_conversion_{MENS}_abs_ci_low", f"lift_conversion_{MENS}_abs_ci_high", f"lift_conversion_{MENS}_p_holm"],
     lambda lo, hi, p: f"{lo * 100:+.2f} to {hi * 100:+.2f} pp, {holm_text(p)}"),
    ("+0.31 pp (+54%)", [f"lift_conversion_{WOMENS}_abs", f"lift_conversion_{WOMENS}_rel"], lambda a, r: f"{pp(a)} {rel(r)}"),
    ("+0.15 to +0.47 pp", [f"lift_conversion_{WOMENS}_abs_ci_low", f"lift_conversion_{WOMENS}_abs_ci_high"],
     lambda lo, hi: f"{lo * 100:+.2f} to {hi * 100:+.2f} pp"),
    ("+0.15 to +0.47 pp, Holm p < 0.001",
     [f"lift_conversion_{WOMENS}_abs_ci_low", f"lift_conversion_{WOMENS}_abs_ci_high", f"lift_conversion_{WOMENS}_p_holm"],
     lambda lo, hi, p: f"{lo * 100:+.2f} to {hi * 100:+.2f} pp, {holm_text(p)}"),
    ("Holm p < 0.001 for each", [f"lift_conversion_{MENS}_p_holm", f"lift_conversion_{WOMENS}_p_holm"],
     lambda a, b: "Holm p < 0.001 for each" if max(a, b) < 0.001 else f"Holm p = {a:.3f} and {b:.3f}"),
    # Stage 4: visits
    ("10.62%", ["visit_rate_control"], lambda v: f"{v * 100:.2f}%"),
    ("+7.66 pp (+72%)", [f"lift_visit_{MENS}_abs", f"lift_visit_{MENS}_rel"], lambda a, r: f"{pp(a)} {rel(r)}"),
    ("+4.52 pp (+43%)", [f"lift_visit_{WOMENS}_abs", f"lift_visit_{WOMENS}_rel"], lambda a, r: f"{pp(a)} {rel(r)}"),
    # Stage 4: spend
    ("$0.65", ["spend_per_customer_control"], lambda v: money(v, signed=False)),
    ("+$0.77 (+118%)", [f"lift_spend_{MENS}_abs", f"lift_spend_{MENS}_rel"], lambda a, r: f"{money(a)} {rel(r)}"),
    ("+$0.50 to +$1.06", [f"lift_spend_{MENS}_abs_ci_low", f"lift_spend_{MENS}_abs_ci_high"],
     lambda lo, hi: f"{money(lo)} to {money(hi)}"),
    ("+$0.42 (+65%)", [f"lift_spend_{WOMENS}_abs", f"lift_spend_{WOMENS}_rel"], lambda a, r: f"{money(a)} {rel(r)}"),
    ("+$0.17 to +$0.69", [f"lift_spend_{WOMENS}_abs_ci_low", f"lift_spend_{WOMENS}_abs_ci_high"],
     lambda lo, hi: f"{money(lo)} to {money(hi)}"),
    # Stage 4: exploratory Mens vs Womens
    ("+0.37 pp", ["lift_conversion_mens_vs_womens_abs"], pp),
    ("+0.37 pp (+42%)", ["lift_conversion_mens_vs_womens_abs", "lift_conversion_mens_vs_womens_rel"],
     lambda a, r: f"{pp(a)} {rel(r)}"),
    ("p = 0.0002", ["lift_conversion_mens_vs_womens_p"], lambda p: f"p = {p:.4f}"),
    # Stage 5
    ("0.04% for spend, 0.09% for conversion",
     [f"cuped_spend_{MENS}_variance_reduction_pct", f"cuped_conversion_{MENS}_variance_reduction_pct"],
     lambda s, c: f"{s:.2f}% for spend, {c:.2f}% for conversion"),
    ("correlation 0.02 with spend and 0.03 with conversion", ["cuped_corr_history_spend", "cuped_corr_history_conversion"],
     lambda s, c: f"correlation {s:.2f} with spend and {c:.2f} with conversion"),
    ("less than 0.1% of the variance", [f"cuped_{o}_{c}_variance_reduction_pct" for o, c in CUPED_PAIRS],
     lambda *v: "less than 0.1% of the variance" if max(v) < 0.1 else f"up to {max(v):.2f}% of the variance"),
    ("by 0.04% or less",
     [f"cuped_{o}_{c}_ci_width_{w}" for o, c in CUPED_PAIRS for w in ("before", "after")],
     lambda *w: (f"by {max(-width_change_pct(b, a) for b, a in zip(w[::2], w[1::2])):.2f}% or less"
                 if all(a < b for b, a in zip(w[::2], w[1::2])) else "some CIs widened")),
    # Stage 6
    ("0.20 pp (36% relative)", [f"mde_conv_abs_{MENS}", f"mde_conv_rel_{MENS}"],
     lambda a, r: f"{a * 100:.2f} pp ({r * 100:.0f}% relative)"),
    ("0.20 pp (36%)", [f"mde_conv_abs_{MENS}", f"mde_conv_rel_{MENS}"], lambda a, r: f"{a * 100:.2f} pp ({r * 100:.0f}%)"),
    ("0.23 pp (39%)", [f"mde_conv_abs_alpha_0p025_{MENS}", f"mde_conv_rel_alpha_0p025_{MENS}"],
     lambda a, r: f"{a * 100:.2f} pp ({r * 100:.0f}%)"),
    ("286,118 / 1,117,393", ["required_n_per_arm_conv_rel_lift_10pct", "required_n_per_arm_conv_rel_lift_05pct"],
     lambda a, b: f"{a:,} / {b:,}"),
    ("about 286,000", ["required_n_per_arm_conv_rel_lift_10pct"], lambda n: f"about {round(n, -3):,}"),
    # Stage 7 (exploratory)
    ("+0.53 pp", ["top_segment_lift_exploratory"], pp),
    ("+0.09 pp", ["top_segment_reference_lift_exploratory"], pp),
    ("p = 0.038", ["subgroup_newbie_conversion_joint_p_holm"], lambda p: f"p = {p:.3f}"),
    # Stage 8 (exploratory)
    ("-0.040", ["qini_coefficient"], lambda q: f"{q:.3f}"),
    ("10 of 10", ["best_k_deciles"], lambda k: f"{k} of 10"),
    ("+4.69 conversions, +$502.00 spend", ["incr_conv_per_1k_all", "incr_spend_per_1k_all"],
     lambda c, s: f"{c:+.2f} conversions, {money(s)} spend"),
    # Stage 1 limitations
    ("$499", ["dq_spend_max"], lambda v: f"${v:.0f}"),
    ("6,562", ["dq_duplicate_extra_copies"], lambda n: f"{n:,}"),
    ("(10.3%)", ["dq_duplicate_extra_copies_pct"], lambda v: f"({v:.1f}%)"),
]

# Method and design constants, not results: they may appear without a JSON entry.
ALLOWED = [
    r"\bStages? \d+(?: to \d+)?",  # stage numbers
    r"(?m)^\s*\d+\.\s",  # numbered-list markers
    r"\b2008\b",  # year of the data
    r"95% CI",  # CI level
    r"80% power",  # power for the MDE
    r"alpha 0\.0(?:5|25)\b",  # significance levels
    r"a 10% relative lift|10% / 5% relative",  # target lifts fed into the required-n calculation
    r"seed \(42\)",  # random seed
    r"0\.1 SMD band",  # balance threshold from the plan
    r"70% of the Mens and no-email customers|the other 30%",  # train/test split
    r"per 1,000 test customers",  # unit of the policy table
    r"Python 3\.12",  # minimum Python version
]

NUMBER = re.compile(r"[-+]?\$?\d[\d,]*(?:\.\d+)?%?")


def strip_non_prose(text):
    # Code blocks, inline code and link targets hold commands and paths, not quoted results.
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"\]\([^)]*\)", "] ", text)
    return text


def main():
    problems, rows, used = [], [], set()
    texts = {path.name: strip_non_prose(path.read_text()) for path in FILES}

    for shown, keys, fmt in CHECKS:
        missing = [k for k in keys if k not in RESULTS]
        if missing:
            problems.append(f"{shown!r}: keys not in results.json: {missing}")
            continue
        expected = fmt(*[RESULTS[k] for k in keys])
        where = [name for name, text in texts.items() if shown in text]
        ok = expected == shown and bool(where)
        if expected != shown:
            problems.append(f"{shown!r} doesn't match results.json, which gives {expected!r} ({', '.join(keys)})")
        if not where:
            problems.append(f"{shown!r} isn't in README.md or SUMMARY.md (stale entry)")
        rows.append((shown, ", ".join(where) or "-", "OK" if ok else "FAIL"))
        used.add(shown)

    # Every number left after removing checked texts and allowed constants is unaccounted for.
    for name, text in texts.items():
        rest = text
        for shown in sorted(used, key=len, reverse=True):
            rest = rest.replace(shown, " ")
        for pattern in ALLOWED:
            rest = re.sub(pattern, " ", rest)
        for line in rest.splitlines():
            for token in NUMBER.findall(line):
                problems.append(f"{name}: unchecked number {token!r} in: {line.strip()[:100]}")

    width = max(len(r[0]) for r in rows)
    for shown, where, status in rows:
        print(f"{status:4}  {shown:<{width}}  {where}")
    print(f"\n{sum(r[2] == 'OK' for r in rows)} of {len(rows)} quoted numbers match results.json "
          f"(checked in {', '.join(texts)}).")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(f"- {p}")
        sys.exit(1)
    print("No unchecked numbers left in either file.")


if __name__ == "__main__":
    main()

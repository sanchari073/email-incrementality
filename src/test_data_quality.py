"""Tests for the data quality gate and the raw -> clean guard.

Planted bad rows: each case corrupts a *copy* of the clean data in one specific way
and checks that the gate raises and flags exactly the check(s) that should catch it.

Cleaning guard: each case builds a clean table with one change that clean() doesn't
list, and checks that cleaning_log() raises.

Neither test modifies the frame passed in; both assert that at the end.

Run on its own from the project root:  python src/test_data_quality.py
"""

from pathlib import Path

import pandas as pd

import data_quality


def _set_row(df, values):
    df.loc[df.index[0], list(values)] = list(values.values())
    return df


# (case name, checks that must fail, function that corrupts a copy)
PLANTED_CASES = [
    ("purchase without a visit", ["conversion == 1 implies visit == 1"],
     lambda d: _set_row(d, {"visit": 0, "conversion": 1, "spend": 10.0})),
    ("negative spend", ["spend >= 0"],
     lambda d: _set_row(d, {"visit": 0, "conversion": 0, "spend": -1.0})),
    ("unexpected channel", ["channel only has expected levels"],
     lambda d: _set_row(d, {"channel": "Fax"})),
    ("non-binary flag", ["mens is 0/1"],
     lambda d: _set_row(d, {"mens": 2})),
    ("missing value in history", ["no nulls", "history falls inside its history_segment"],
     lambda d: _set_row(d, {"history": float("nan")})),
    ("one row dropped", ["row count == 64,000"],
     lambda d: d.drop(index=d.index[-1])),
]


def run_planted_row_test(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Run every planted case on a copy of clean_df; raise AssertionError if the gate misses one."""
    snapshot = clean_df.copy()

    # The clean data has to pass first, otherwise a failure below proves nothing.
    data_quality.assert_passes(data_quality.run_checks(clean_df))

    results = []
    for name, expected, corrupt in PLANTED_CASES:
        table = data_quality.run_checks(corrupt(clean_df.copy()))
        flagged = table.loc[table["status"] == "FAIL", "check"].tolist()
        try:
            data_quality.assert_passes(table)
            raised = False
        except data_quality.DataQualityError:
            raised = True
        ok = raised and sorted(flagged) == sorted(expected)
        results.append({"planted problem": name, "gate raised": raised,
                        "checks flagged": "; ".join(flagged), "as expected": ok})
        if not ok:
            raise AssertionError(f"Gate missed '{name}': expected {expected}, flagged {flagged}")

    assert clean_df.equals(snapshot), "The test modified the caller's data"
    return pd.DataFrame(results)


def _clean_plus(raw, col, old, new):
    """The real clean() output, plus one extra change it doesn't list."""
    cleaned = data_quality.clean(raw)
    cleaned[col] = cleaned[col].replace({old: new})
    return cleaned


def _raw_with(raw, col, old, new):
    """A cleaning that applies its own change to the raw data instead of the listed fix."""
    cleaned = raw.copy()
    cleaned[col] = cleaned[col].replace({old: new})
    return cleaned


# (case name, column, raw value, value it is changed to, how the bad clean table is built)
GUARD_CASES = [
    ("unlisted column", "channel", "Web", "Online", _clean_plus),
    ("listed column, unlisted value", "zip_code", "Urban", "Rural", _clean_plus),
    ("listed raw value, wrong clean value", "zip_code", "Surburban", "Suburbia", _raw_with),
]


def run_cleaning_guard_test(raw: pd.DataFrame) -> pd.DataFrame:
    """Simulate clean() making one change it doesn't list; cleaning_log must raise every time."""
    snapshot = raw.copy()

    # The real clean() has to pass first, otherwise a raise below proves nothing.
    data_quality.cleaning_log(raw)

    results = []
    for name, col, old, new, build in GUARD_CASES:
        tampered = build(raw, col, old, new)
        try:
            data_quality.cleaning_log(raw, cleaned=tampered)
            raised, message = False, ""
        except data_quality.DataQualityError as err:
            raised, message = True, str(err)
        results.append({"bad change": f"{col}: {old!r} -> {new!r}", "case": name,
                        "guard raised": raised, "message": message})
        if not raised:
            raise AssertionError(f"Guard missed {col}: {old!r} -> {new!r}")

    assert raw.equals(snapshot), "The test modified the caller's data"
    return pd.DataFrame(results)


if __name__ == "__main__":
    raw_csv = Path(__file__).resolve().parents[1] / "data" / "raw" / "hillstrom.csv"
    raw = pd.read_csv(raw_csv)
    df = data_quality.clean(raw)

    print("Planted bad rows:")
    print(run_planted_row_test(df).to_string(index=False))
    print("All planted bad rows were caught.\n")

    print("Cleaning guard:")
    guard = run_cleaning_guard_test(raw)
    for row in guard.itertuples(index=False):
        print(f"- {row[0]} ({row[1]}): raised={row[2]}\n    {row[3]}")
    print("Every unlisted change was caught.")

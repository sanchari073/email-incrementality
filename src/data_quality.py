"""Data quality gate for the Hillstrom email test.

I keep every check in one function so the notebook and the planted-bad-row test
(src/test_data_quality.py) run exactly the same code.
"""

import numpy as np
import pandas as pd

EXPECTED_ROWS = 64_000
EXPECTED_COLUMNS = [
    "recency", "history_segment", "history", "mens", "womens", "zip_code",
    "newbie", "channel", "segment", "visit", "conversion", "spend",
]
ARMS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
BINARY_COLS = ["visit", "conversion", "mens", "womens", "newbie"]

# history_segment is a bucketed version of history, so I can check each row lands in its own bucket.
HISTORY_BUCKETS = {
    "1) $0 - $100": (0, 100),
    "2) $100 - $200": (100, 200),
    "3) $200 - $350": (200, 350),
    "4) $350 - $500": (350, 500),
    "5) $500 - $750": (500, 750),
    "6) $750 - $1,000": (750, 1000),
    "7) $1,000 +": (1000, np.inf),
}
EXPECTED_LEVELS = {
    "segment": set(ARMS),
    "zip_code": {"Urban", "Suburban", "Rural"},
    "channel": {"Phone", "Web", "Multichannel"},
    "history_segment": set(HISTORY_BUCKETS),
}


# Every change clean() makes to the raw data. clean() applies only what is listed here,
# so the raw -> clean table built from this list is complete by construction.
VALUE_FIXES = [
    {"column": "zip_code", "raw_value": "Surburban", "clean_value": "Suburban"},
]


class DataQualityError(ValueError):
    """Raised when a critical data quality check fails."""


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a working copy with the VALUE_FIXES applied. The raw frame is not modified."""
    df = raw.copy()
    for fix in VALUE_FIXES:
        df[fix["column"]] = df[fix["column"]].replace({fix["raw_value"]: fix["clean_value"]})
    return df


def cleaning_log(raw: pd.DataFrame, cleaned: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return one row per change clean() makes: column, raw value, clean value, rows affected.

    It also compares every cell of raw and cleaned, and raises unless every changed cell
    matches a listed (column, raw value, clean value) fix. Rows, columns and dtypes must not
    change at all. `cleaned` defaults to clean(raw); the tests pass a tampered copy instead.
    """
    if cleaned is None:
        cleaned = clean(raw)
    if list(cleaned.columns) != list(raw.columns) or not cleaned.index.equals(raw.index):
        raise DataQualityError("clean() changed the table's rows or columns")
    if not cleaned.dtypes.equals(raw.dtypes):
        raise DataQualityError("clean() changed a column's dtype")

    changed = (raw != cleaned) & ~(raw.isna() & cleaned.isna())
    explained = pd.DataFrame(False, index=raw.index, columns=raw.columns)
    rows = []
    for fix in VALUE_FIXES:
        col = fix["column"]
        # A cell counts only if both its before and after values match this exact fix.
        matches = changed[col] & (raw[col] == fix["raw_value"]) & (cleaned[col] == fix["clean_value"])
        explained[col] |= matches
        rows.append({"column": col, "raw value": fix["raw_value"],
                     "clean value": fix["clean_value"], "rows affected": int(matches.sum())})

    unexplained = changed & ~explained
    if unexplained.to_numpy().any():
        examples = []
        for col in unexplained.columns[unexplained.any()]:
            pairs = pd.DataFrame({"raw": raw.loc[unexplained[col], col],
                                  "clean": cleaned.loc[unexplained[col], col]}).drop_duplicates().head(3)
            examples += [f"{col}: {r!r} -> {c!r}" for r, c in pairs.itertuples(index=False)]
        raise DataQualityError(f"clean() changed {int(unexplained.to_numpy().sum()):,} cell(s) "
                               f"that match no listed fix, e.g. {examples}")
    return pd.DataFrame(rows)


def run_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Run every check and return the data quality table. Reads df only; never modifies it.

    Columns: check, rows_checked, rows_failed, status (PASS / FAIL / REPORTED), note.
    """
    n = len(df)
    checks = []

    def add(name, rows_failed, critical=True, note=""):
        status = "PASS" if rows_failed == 0 else ("FAIL" if critical else "REPORTED")
        checks.append({"check": name, "rows_checked": n, "rows_failed": int(rows_failed),
                       "status": status, "note": note})

    # Structure: the design says 64,000 customers and 12 columns.
    add(f"row count == {EXPECTED_ROWS:,}", abs(n - EXPECTED_ROWS), note=f"found {n:,}")
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    extra = set(df.columns) - set(EXPECTED_COLUMNS)
    add("12 expected columns", n if (missing or extra) else 0,
        note=f"missing={sorted(missing)} extra={sorted(extra)}" if (missing or extra) else "")
    if missing:
        # The row-level checks below need every column, so I stop here instead of crashing later.
        return pd.DataFrame(checks)

    # Duplicates: there is no customer ID, so identical rows can be different customers.
    # I report them instead of failing (the notebook diagnoses them).
    add("duplicate rows (all columns)", df.duplicated().sum(), critical=False,
        note="extra copies; kept: no customer ID to tell repeats from look-alikes")

    add("no nulls", df.isna().any(axis=1).sum())

    # Categories: anything outside the expected set means the file isn't what I think it is.
    for col, levels in EXPECTED_LEVELS.items():
        unexpected = ~df[col].isin(levels)
        absent = levels - set(df[col].dropna().unique())
        add(f"{col} only has expected levels", unexpected.sum() + (n if absent else 0),
            note=f"absent levels: {sorted(absent)}" if absent else "")

    for col in BINARY_COLS:
        add(f"{col} is 0/1", (~df[col].isin([0, 1])).sum())

    # Outcome logic: you can't spend without buying, and you can't buy without visiting.
    add("spend >= 0", (df["spend"] < 0).sum())
    add("spend > 0 only when conversion == 1", ((df["spend"] > 0) & (df["conversion"] == 0)).sum())
    add("conversion == 1 implies spend > 0", ((df["conversion"] == 1) & (df["spend"] <= 0)).sum())
    add("conversion == 1 implies visit == 1", ((df["conversion"] == 1) & (df["visit"] == 0)).sum())

    # Pre-treatment covariates: everyone bought in the last 12 months, so recency should sit in 1-12.
    add("recency in 1..12 months", (~df["recency"].between(1, 12)).sum(),
        note=f"min={df['recency'].min()}, max={df['recency'].max()}")
    add("history > 0", (df["history"] <= 0).sum(),
        note=f"min={df['history'].min():,.2f}, max={df['history'].max():,.2f}")
    lo = df["history_segment"].map(lambda s: HISTORY_BUCKETS.get(s, (np.nan, np.nan))[0])
    hi = df["history_segment"].map(lambda s: HISTORY_BUCKETS.get(s, (np.nan, np.nan))[1])
    add("history falls inside its history_segment", (~((df["history"] >= lo) & (df["history"] < hi))).sum())

    return pd.DataFrame(checks)


def assert_passes(dq: pd.DataFrame) -> None:
    """Fail loudly: raise if any critical check failed."""
    failed = dq[dq["status"] == "FAIL"]
    if not failed.empty:
        raise DataQualityError(f"Data quality gate failed on {len(failed)} check(s): {failed['check'].tolist()}")

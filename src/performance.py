"""Step 2 - Task 1: sales performance by year, business unit, region, and sales manager.

All periods are Q1 (January to March) of 2024, 2025, and 2026, so every year is
like-for-like. Year-on-year (YoY) change is shown as value and percentage.
"""

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger("distag.performance")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
YEARS = [2024, 2025, 2026]


def yoy_table(df: pd.DataFrame, dim: str | None) -> pd.DataFrame:
    """Sales per year for each value of `dim`, with YoY change in value and %."""
    keys = [dim, "year"] if dim else ["year"]
    t = (
        df.groupby(keys)["amount"].sum().unstack("year")
        if dim
        else df.groupby("year")["amount"]
        .sum()
        .to_frame()
        .T.rename(index={"amount": "Total"})
    )
    t = t.reindex(columns=YEARS).fillna(0.0)
    for a, b in [(2024, 2025), (2025, 2026)]:
        t[f"chg_{b}"] = t[b] - t[a]
        t[f"pct_{b}"] = (t[b] - t[a]) / t[a].where(t[a] != 0) * 100
    t["share_2026"] = t[2026] / t[2026].sum() * 100
    return t.sort_values(2026, ascending=False)


def monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Total sales by year (rows) and month (columns)."""
    return df.groupby(["year", "month"])["amount"].sum().unstack("month")


def main() -> None:
    """Build the Task 1 tables and save them to out/task1_tables.xlsx."""
    df = pd.read_pickle(OUT / "clean.pkl")
    tables = {
        "overall": yoy_table(df, None),
        "business_unit": yoy_table(df, "bu"),
        "region": yoy_table(df, "region"),
        "sales_manager": yoy_table(df, "manager"),
        "product_tier1": yoy_table(df, "tier1"),
    }
    with pd.ExcelWriter(OUT / "task1_tables.xlsx") as xw:
        for name, t in tables.items():
            t.round(2).to_excel(xw, sheet_name=name)
        monthly(df).round(2).to_excel(xw, sheet_name="monthly")
    log.info("Saved Task 1 tables to out/task1_tables.xlsx")
    for name, t in tables.items():
        log.info("%s:\n%s", name, t.round(1).to_string())
    log.info("monthly:\n%s", monthly(df).round(0).to_string())


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    main()

"""Step 1 - Load, clean, and validate the Distag sales data.
"""

import json
import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger("distag.prepare")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CLEAN = ROOT / "out" / "clean.pkl"

COLS = [
    "date",
    "tier1",
    "tier2",
    "tier3",
    "customer",
    "manager",
    "region",
    "amount",
    "bu",
]
HOUSE_ACCOUNTS = {"Office", "Inter"}


def find_workbook() -> Path:
    """Return the single assessment workbook in data/, whatever it is called.

    Raises:
        FileNotFoundError: if data/ holds no .xlsx file or more than one.
    """
    files = [f for f in DATA_DIR.glob("*.xlsx") if not f.name.startswith("~$")]
    if len(files) != 1:
        raise FileNotFoundError(
            f"Put exactly one assessment .xlsx file in {DATA_DIR} (found {len(files)}: "
            f"{[f.name for f in files]})"
        )
    return files[0]


def load() -> pd.DataFrame:
    """Read the "Master Data" sheet and give the columns short, consistent names."""
    with pd.ExcelFile(find_workbook()) as xl:
        sheet = [s for s in xl.sheet_names if s.strip().lower() == "master data"][0]
        df = pd.read_excel(xl, sheet_name=sheet)
    df.columns = COLS
    log.info("Loaded %s rows from %s", f"{len(df):,}", sheet)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Tidy text fields and add the columns the analysis needs.

    Merges "Tullow(DEF)" into Tullow, adds year and month, flags credit lines and
    marks house/internal accounts. No rows are removed (see module docstring).
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    for c in ["tier1", "tier2", "tier3", "customer", "manager", "region", "bu"]:
        df[c] = df[c].astype(str).str.strip()
    df["bu"] = df["bu"].replace({"Tullow(DEF)": "Tullow"})
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["is_credit"] = df["amount"] < 0
    df["manager_type"] = df["manager"].map(
        lambda m: "House/Internal" if m in HOUSE_ACCOUNTS else "Sales manager"
    )
    return df


def quality_report(df: pd.DataFrame) -> dict:
    """Summarise data-quality checks: rows, dates, gaps, credits, duplicates, trading days."""
    return {
        "rows": len(df),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "missing_values": int(df.isna().sum().sum()),
        "credit_lines": int(df["is_credit"].sum()),
        "credit_value": round(float(df.loc[df["is_credit"], "amount"].sum()), 2),
        "zero_lines": int((df["amount"] == 0).sum()),
        "exact_duplicate_rows": int(df.duplicated(subset=COLS).sum()),
        "customers": int(df["customer"].nunique()),
        "trading_days": {
            f"{y}-{m:02d}": int(n)
            for (y, m), n in df.groupby(["year", "month"])["date"].nunique().items()
        },
    }


def main() -> None:
    """Load and clean the workbook, check the period covered, and save out/clean.pkl."""
    (ROOT / "out").mkdir(exist_ok=True)
    data = clean(load())
    assert (
        data["year"].isin([2024, 2025, 2026]).all()
        and data["month"].isin([1, 2, 3]).all()
    ), "data must cover January-March of 2024-2026 only"
    data.to_pickle(CLEAN)
    log.info("Saved cleaned data to %s", CLEAN.relative_to(ROOT))
    log.info("Data quality checks:\n%s", json.dumps(quality_report(data), indent=1))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    main()

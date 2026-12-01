"""Step 5 - Build the interactive management dashboard (one self-contained HTML file).

The page embeds an aggregated cube (year x month x business unit x region x manager x
product tier 1) so every Task 1 view can be filtered in the browser without the raw
197k rows. Forecast (Task 2) and insight (Task 3) results are embedded from the
earlier steps, plus the inputs for a what-if forecast tab. Chart.js is inlined so the file works offline.
"""

import json
import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger("distag.dashboard")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
CHARTJS = ROOT / "vendor" / "package" / "dist" / "chart.umd.js"


def cube(df: pd.DataFrame) -> tuple[list, list]:
    """Aggregate sales by year, month, BU, region, manager, and tier 1 for in-browser filtering.

    Returns:
        (rows as lists, column names) - compact enough to embed in the HTML.
    """
    g = (
        df.groupby(["year", "month", "bu", "region", "manager", "tier1"])
        .agg(amount=("amount", "sum"), lines=("amount", "size"))
        .reset_index()
    )
    g["amount"] = g["amount"].round(2)
    return g.values.tolist(), list(g.columns)


def insights(df: pd.DataFrame) -> dict:
    """Task 3 figures: customer growth bridge, concentration, order line value, credit rate."""
    y = df.groupby(["customer", "year"])["amount"].sum().unstack(fill_value=0.0)
    bridge = {}
    for yr in (2025, 2026):
        p = yr - 1
        new = y[(y[p] <= 0) & (y[yr] > 0)]
        lost = y[(y[p] > 0) & (y[yr] <= 0)]
        kept = y[(y[p] > 0) & (y[yr] > 0)]
        bridge[str(yr)] = {
            "start": float(y[p].sum()),
            "lost": float(-lost[p].sum()),
            "retained_change": float(kept[yr].sum() - kept[p].sum()),
            "new": float(new[yr].sum()),
            "end": float(y[yr].sum()),
            "n_new": int(len(new)),
            "n_lost": int(len(lost)),
            "n_kept": int(len(kept)),
        }
    conc = {}
    for yr in (2024, 2025, 2026):
        s = y[yr][y[yr] > 0].sort_values(ascending=False)
        conc[str(yr)] = {
            "top10": float(s.head(10).sum() / s.sum() * 100),
            "top20": float(s.head(20).sum() / s.sum() * 100),
            "active": int(len(s)),
        }
    aov = df[df["amount"] > 0].groupby(["bu", "year"])["amount"].mean().round(2)
    credits = (
        df.assign(c=df["amount"].clip(upper=0), s=df["amount"].clip(lower=0))
        .groupby(["bu", "year"])[["c", "s"]]
        .sum()
    )
    credit_rate = (-credits["c"] / credits["s"] * 100).round(2)
    return {
        "bridge": bridge,
        "concentration": conc,
        "aov": {f"{b}|{yr}": v for (b, yr), v in aov.items()},
        "credit_rate": {f"{b}|{yr}": v for (b, yr), v in credit_rate.items()},
    }


def whatif(df: pd.DataFrame, fc: dict) -> list[dict]:
    """Inputs for the what-if tab, so all five methods can be recomputed in the browser.

    Seasonal naive = March 2025 (fixed); last month = February 2026; growth-adjusted =
    March 2025 x (Jan-Feb 2026 / Jan-Feb 2025). The seasonal ratio and the ML forecast are
    proportional to the series' Jan-Feb 2026 sales (the ML model predicts March relative to
    that level), so forecast = k x (Jan + Feb) reproduces the Python numbers exactly.
    """
    jf = (
        df[(df["year"] == 2026) & (df["month"] < 3)]
        .groupby(["bu", "tier1", "month"])["amount"]
        .sum()
        .unstack(fill_value=0.0)
    )
    jf_prev = (
        df[(df["year"] == 2025) & (df["month"] < 3)]
        .groupby(["bu", "tier1"])["amount"]
        .sum()
    )
    out = []
    for r in fc["2026"]["forecasts"]:
        jan, feb = float(jf.loc[(r["bu"], r["tier1"]), 1]), float(
            jf.loc[(r["bu"], r["tier1"]), 2]
        )
        tot = jan + feb
        out.append(
            {
                "bu": r["bu"],
                "tier1": r["tier1"],
                "jan": round(jan, 2),
                "feb": round(feb, 2),
                "actual": r["Actual"],
                "b1": r["B1 Seasonal naive"],
                "jf_prev": float(jf_prev.get((r["bu"], r["tier1"]), 0.0)),
                "k_s2": r["S2 Seasonal ratio"] / tot if tot else 0.0,
                "k_ml": r["ML Gradient boosting"] / tot if tot else 0.0,
            }
        )
    return sorted(out, key=lambda x: (x["bu"], x["tier1"]))


def main() -> None:
    """Embed the data and Chart.js in the template and write out/Distag_Sales_Dashboard.html."""
    df = pd.read_pickle(OUT / "clean.pkl")
    rows, cols = cube(df)
    fc = json.loads((OUT / "task2_results.json").read_text())
    payload = {
        "cols": cols,
        "rows": rows,
        "forecast": fc,
        "insights": insights(df),
        "whatif": whatif(df, fc),
    }
    html = (ROOT / "src" / "dashboard_template.html").read_text()
    html = html.replace("/*__CHARTJS__*/", CHARTJS.read_text())
    html = html.replace("/*__DATA__*/null", json.dumps(payload, separators=(",", ":")))
    (OUT / "Distag_Sales_Dashboard.html").write_text(html)
    log.info(
        "Dashboard written to out/Distag_Sales_Dashboard.html (%d KB, %d cube rows)",
        round(len(html) / 1024),
        len(rows),
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    main()

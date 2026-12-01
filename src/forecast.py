"""Step 3 - Task 2: forecast March sales by Business Unit x Product Tier 1.

Target: total sales in March 2026 for each of the 18 BU x Tier 1 combinations.
Rule: models only see data up to 28 Feb 2026. Actual March 2026 is used only to score.
A second, identical back-test on March 2025 (training data up to 28 Feb 2025) checks
whether the ranking of methods is stable rather than a one-off.

Methods
  B1 - Seasonal naive          : March of the previous year.
  B2 - Last-month naive        : February of the same year.
  S1 - Growth-adjusted seasonal: last March x (Jan-Feb this year / Jan-Feb last year).
  S2 - Seasonal ratio: (Jan+Feb this year) x average historical March/(Jan+Feb) ratio,
                                adjusted for trading days.
  ML - Gradient boosting       : daily model of each series' sales relative to its own level,
                                with calendar features; summed over each site's March
                                working days.

Metrics: MAE (EUR), WAPE (%), and bias (total forecast vs actual, %).
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

log = logging.getLogger("distag.forecast")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
SEED = 42

# Public holidays that close each site, known in advance (no use of actual sales).
IRISH_BUS = {"Tullow", "Dungannon"}
GOOD_FRIDAY = {2024: "2024-03-29", 2025: "2025-04-18", 2026: "2026-04-03"}


def st_patricks(year: int) -> pd.Timestamp:
    """St Patrick's Day holiday for the year, moved to Monday if it falls at a weekend."""
    d = pd.Timestamp(f"{year}-03-17")
    return (
        d + pd.Timedelta(days=(7 - d.day_of_week)) if d.day_of_week >= 5 else d
    )  # observed Monday


def working_days(year: int, month: int, bu: str) -> pd.DatetimeIndex:
    """Weekdays in the month that the business unit is open.

    Excludes Good Friday for all sites and St Patrick's Day for the Irish sites
    (Tullow, Dungannon). Only known holidays are used, never actual sales.
    """
    days = pd.bdate_range(f"{year}-{month:02d}-01", periods=31, freq="B")
    days = days[days.month == month]
    closed = {pd.Timestamp(GOOD_FRIDAY[year])}
    if bu in IRISH_BUS:
        closed.add(st_patricks(year))
    return days[~days.isin(closed)]


def monthly_series(df: pd.DataFrame) -> pd.Series:
    """Total sales per business unit, product tier 1, year and month."""
    return df.groupby(["bu", "tier1", "year", "month"])["amount"].sum()


def wape(y, f) -> float:
    """Weighted absolute percentage error: total absolute error / total actual sales x 100."""
    return float(np.abs(y - f).sum() / np.abs(y).sum() * 100)


# ---------------------------------------------------------------- baselines/statistical
def statistical_forecasts(m: pd.Series, year: int) -> pd.DataFrame:
    """March forecasts for each series from the four non-ML methods (B1, B2, S1, S2).

    Args:
        m: monthly sales from monthly_series(), containing data before March of `year` only.
        year: the year whose March is forecast.
    """
    keys = m.index.droplevel(["year", "month"]).unique()
    rows = []
    for bu, t in keys:
        s = m.loc[(bu, t)]
        g = lambda y, mo: float(s.get((y, mo), 0.0))
        wd = lambda y, mo: len(working_days(y, mo, bu))
        jf_now, jf_prev = g(year, 1) + g(year, 2), g(year - 1, 1) + g(year - 1, 2)
        b1 = g(year - 1, 3)
        b2 = g(year, 2)
        s1 = b1 * (jf_now / jf_prev if jf_prev > 0 else 1.0)
        # March share of Q1-to-date, per working day, averaged over available history
        ratios = []
        for y in range(2024, year):
            jf = g(y, 1) + g(y, 2)
            if jf > 0:
                ratios.append((g(y, 3) / wd(y, 3)) / (jf / (wd(y, 1) + wd(y, 2))))
        r = np.mean(ratios) if ratios else 1.0
        s2 = jf_now / (wd(year, 1) + wd(year, 2)) * r * wd(year, 3)
        rows.append(
            {
                "bu": bu,
                "tier1": t,
                "B1 Seasonal naive": b1,
                "B2 Last month": b2,
                "S1 Growth-adjusted seasonal": s1,
                "S2 Seasonal ratio": s2,
            }
        )
    return pd.DataFrame(rows).set_index(["bu", "tier1"])


# ---------------------------------------------------------------- machine learning
def daily_frame(df: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Daily sales per series, with explicit zeros on working days with no sales.

    Only working days BEFORE the cutoff are added: adding the forecast month here would
    feed fake zero-sales days into training (a bug caught during development).
    """
    d = df.groupby(["bu", "tier1", "date"])["amount"].sum().reset_index()
    frames = []
    for (bu, t), g in d.groupby(["bu", "tier1"]):
        cal = pd.DatetimeIndex(
            sorted(
                {
                    x
                    for y in (2024, 2025, 2026)
                    for mo in (1, 2, 3)
                    for x in working_days(y, mo, bu)
                    if x < pd.Timestamp(cutoff)
                }
            )
        )
        g = g.set_index("date").reindex(cal.union(g["date"])).fillna({"amount": 0.0})
        g["bu"], g["tier1"] = bu, t
        frames.append(g.rename_axis("date").reset_index())
    d = pd.concat(frames, ignore_index=True)
    d["year"], d["month"] = d["date"].dt.year, d["date"].dt.month
    return d


def features(d: pd.DataFrame) -> pd.DataFrame:
    """Model inputs: calendar position (month, weekday, day, days to month end), BU and tier."""
    X = pd.DataFrame(
        {
            "month": d["month"],
            "dow": d["date"].dt.day_of_week,
            "dom": d["date"].dt.day,
            "days_to_month_end": d["date"].dt.days_in_month - d["date"].dt.day,
            "bu": d["bu"].astype("category").cat.codes,
            "tier1": d["tier1"].astype("category").cat.codes,
        }
    )
    return X


def ml_forecast(df: pd.DataFrame, year: int) -> pd.Series:
    """Model daily sales relative to the series' Jan-Feb daily level in the same year.

    Normalising by each series' own level lets one model learn shared calendar and
    month-end patterns across all 18 series, and avoids tree models' inability to
    extrapolate growth: the level comes from this year's Jan-Feb data.
    """
    cutoff = f"{year}-03-01"
    d = daily_frame(df[df["date"] < cutoff].copy(), cutoff)
    assert d["date"].max() < pd.Timestamp(
        cutoff
    ), "training data must end before the forecast month"
    lvl = (
        d[d["month"].isin([1, 2])]
        .groupby(["bu", "tier1", "year"])["amount"]
        .mean()
        .rename("level")
    )
    d = d.join(lvl, on=["bu", "tier1", "year"])
    d = d[d["level"] > 0]
    d["y"] = d["amount"] / d["level"]
    X = features(d)
    # Poisson loss targets the MEAN daily value (what a monthly total needs); an absolute-error
    # loss would target the median day, which is far below the mean for skewed order values.
    model = HistGradientBoostingRegressor(
        loss="poisson",
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        categorical_features=[4, 5],
        random_state=SEED,
    )
    model.fit(X, d["y"].clip(lower=0, upper=d["y"].quantile(0.995)))

    rows = []
    for (bu, t), level in lvl.xs(year, level="year").items():
        days = working_days(year, 3, bu)
        f = pd.DataFrame({"date": days, "bu": bu, "tier1": t})
        f["year"], f["month"] = year, 3
        # category codes must match training: rebuild with same category sets
        Xf = features(
            pd.concat(
                [
                    d[["date", "bu", "tier1", "month"]],
                    f[["date", "bu", "tier1", "month"]],
                ],
                ignore_index=True,
            )
        ).iloc[len(d) :]
        rows.append(
            {
                "bu": bu,
                "tier1": t,
                "ML Gradient boosting": float(model.predict(Xf).sum() * level),
            }
        )
    return pd.DataFrame(rows).set_index(["bu", "tier1"])["ML Gradient boosting"]


# ---------------------------------------------------------------- evaluation
def evaluate(df: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast March of `year` with every method and score against actual sales.

    Returns:
        (forecasts vs actual per series, scores per method: MAE, WAPE, bias %).
    """
    hist = df[df["date"] < f"{year}-03-01"]
    m = monthly_series(hist)
    fc = statistical_forecasts(m, year)
    fc["ML Gradient boosting"] = ml_forecast(df, year)
    actual = monthly_series(df).xs((year, 3), level=["year", "month"]).rename("Actual")
    res = fc.join(actual, how="outer").fillna(0.0)
    scores = {}
    for c in fc.columns:
        e = res[c] - res["Actual"]
        scores[c] = {
            "MAE": float(e.abs().mean()),
            "WAPE": wape(res["Actual"], res[c]),
            "Bias_%": float(e.sum() / res["Actual"].sum() * 100),
        }
    return res, pd.DataFrame(scores).T


def main() -> None:
    """Run the March 2026 test and March 2025 back-test; save forecasts and scores to out/."""
    df = pd.read_pickle(OUT / "clean.pkl")
    out = {}
    with pd.ExcelWriter(OUT / "task2_forecasts.xlsx") as xw:
        for year in (2026, 2025):
            res, sc = evaluate(df, year)
            res.round(2).to_excel(xw, sheet_name=f"forecasts_Mar{year}")
            sc.round(2).to_excel(xw, sheet_name=f"scores_Mar{year}")
            log.info("March %s scores:\n%s", year, sc.round(1).to_string())
            out[str(year)] = {
                "scores": sc.round(3).to_dict(orient="index"),
                "forecasts": res.round(2).reset_index().to_dict(orient="records"),
            }
    (OUT / "task2_results.json").write_text(json.dumps(out, indent=1))
    res26, _ = evaluate(df, 2026)
    log.info("March 2026 forecasts vs actual:\n%s", res26.round(0).to_string())


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    main()

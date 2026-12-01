# Distag QCS Sales Analysis & Forecast

Reproducible Python pipeline for the KTP candidate assessment.

## Run
First put the assessment workbook (`.xlsx`, any name) in the `data/` folder. Outputs are written to `out/`.

**With uv (recommended, installs the exact versions in `uv.lock`):**
```bash
uv sync
uv run python src/run_all.py        # Tasks 1-3 + dashboard -> out/
```

**With pip:**
```bash
pip install -r requirements.txt
python src/run_all.py               # Tasks 1-3 + dashboard -> out/
```

Each step can also be run on its own, e.g. `uv run python src/forecast.py` (run `prepare.py` first).

## Steps
| Script | What it does | Output |
|---|---|---|
| `src/prepare.py` | Load, clean, quality-check (credits, repeated lines, house accounts, trading days) | `out/clean.pkl` |
| `src/performance.py` | Task 1: sales by year, business unit, region, manager, tier with YoY value and % | `out/task1_tables.xlsx` |
| `src/forecast.py` | Task 2: March forecasts by BU x Tier 1 (2 baselines, 2 statistical, 1 ML), MAE/WAPE/bias, March 2025 back-test | `out/task2_forecasts.xlsx`, `out/task2_results.json` |
| `src/dashboard.py` | Interactive HTML dashboard (Tasks 1-3) with a what-if forecast tab (choose a method, change Jan/Feb sales, see March recalculate), Chart.js inlined so it works offline | `out/Distag_Sales_Dashboard.html` |

Forecasting rule: models only see data before 1 March of the forecast year; an assertion enforces this.
The what-if tab reproduces the Python forecasts exactly: each method's March forecast is recomputed from the edited January and February figures using what it learned from history.

The data is not included: the assessment workbook is confidential to Distag and is excluded by `.gitignore`.
`vendor/package/dist/chart.umd.js` is Chart.js 4.4.1 (MIT licence, see `vendor/package/LICENSE.md`), from `npm pack chart.js@4.4.1`.

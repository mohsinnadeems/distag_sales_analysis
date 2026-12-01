"""Run the full pipeline end to end: python src/run_all.py

1. prepare.py - load, clean and quality-check the data -> out/clean.pkl
2. performance.py - Task 1 tables by year, BU, region, manager, tier -> out/task1_tables.xlsx
3. forecast.py - Task 2 forecasts, March 2026 test + 2025 back-test -> out/task2_*.xlsx/json
4. dashboard.py - interactive HTML dashboard (Tasks 1-3) -> out/Distag_Sales_Dashboard.html
"""

import logging
import runpy
from pathlib import Path

log = logging.getLogger("distag.pipeline")
STEPS = ["prepare", "performance", "forecast", "dashboard"]


def main() -> None:
    """Run each pipeline step in order, as if it were run on its own."""
    src = Path(__file__).resolve().parent
    for i, step in enumerate(STEPS, start=1):
        log.info("Step %d/%d: %s", i, len(STEPS), step)
        runpy.run_path(str(src / f"{step}.py"), run_name="__main__")
    log.info("Pipeline finished: outputs are in out/")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    main()

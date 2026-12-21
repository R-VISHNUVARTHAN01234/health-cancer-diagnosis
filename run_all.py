"""Run the whole project: data -> EDA -> models -> figures -> report.

    python run_all.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from data import load_data  # noqa: E402
from eda import run_eda  # noqa: E402
from modeling import run_modeling  # noqa: E402


def main() -> None:
    t0 = time.time()
    df = load_data()
    print(f"Loaded {df.shape[0]} rows x {df.shape[1] - 1} features")

    print("Exploratory analysis ...")
    eda = run_eda(df)

    print("Modelling ...")
    modeling = run_modeling(df)

    results = {"eda": eda, "modeling": modeling}
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "results.json", "w") as fh:
        json.dump(results, fh, indent=2, default=float)

    from report import build_reports  # noqa: E402
    build_reports(results)
    print(f"Done in {time.time() - t0:.0f}s. See reports/report.md and figures/.")


if __name__ == "__main__":
    main()

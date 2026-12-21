"""Load the Breast Cancer Wisconsin (Diagnostic) dataset.

Source: UCI Machine Learning Repository, "Breast Cancer Wisconsin (Diagnostic)"
(Wolberg, Street & Mangasarian, 1995). Each row is one patient sample; the 30 numeric
features describe the cell nuclei in a digitised image of a fine-needle aspirate (FNA)
of a breast mass. The copy bundled with scikit-learn is used so the project runs
offline and the data cannot drift.
"""
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "wdbc.csv"

TARGET = "malignant"  # 1 = malignant (the class we want to catch), 0 = benign


def load_data(save: bool = True) -> pd.DataFrame:
    raw = load_breast_cancer(as_frame=True)
    df = raw.frame.copy()
    # scikit-learn codes malignant as 0 and benign as 1. Flip it so the clinically
    # important "positive" class (malignant) is 1 and metrics such as recall mean
    # "share of malignant cases found".
    df[TARGET] = (df.pop("target") == 0).astype(int)
    df.columns = [c.replace(" ", "_") for c in df.columns]
    if save:
        DATA_PATH.parent.mkdir(exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
    return df


def feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c != TARGET]


def pretty(name: str) -> str:
    return name.replace("_", " ")

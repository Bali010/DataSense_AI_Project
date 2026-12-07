"""Create the sample datasets used for testing and demonstrations.

Run from the project root:   python scripts/create_test_data.py

All datasets come from scikit-learn (bundled, no download needed) except
sample_messy.csv, a synthetic Titanic-style file that deliberately contains
data-quality problems so every cleaning rule can be demonstrated.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def make_regression() -> pd.DataFrame:
    # 442 patients, 10 standardised baseline features, target = disease
    # progression one year later. Educational dataset, not a clinical tool.
    return load_diabetes(as_frame=True).frame


def make_binary() -> pd.DataFrame:
    # 569 tumours, 30 numeric features, target malignant/benign.
    d = load_breast_cancer(as_frame=True)
    df = d.frame.copy()
    df["target"] = df["target"].map(dict(enumerate(d.target_names)))
    return df.rename(columns={"target": "diagnosis"})


def make_multiclass() -> pd.DataFrame:
    # 178 wines, 13 chemical features, 3 cultivars.
    d = load_wine(as_frame=True)
    df = d.frame.copy()
    df["target"] = df["target"].map(lambda i: f"cultivar_{i}")
    return df.rename(columns={"target": "cultivar"})


def make_messy(n: int = 600, seed: int = 7) -> pd.DataFrame:
    """Synthetic passenger data with known problems:
    ID column, high-cardinality names/tickets, missing ages and ports,
    a skewed fare, a constant column, a date column and duplicate rows."""
    rng = np.random.default_rng(seed)
    pclass = rng.choice([1, 2, 3], size=n, p=[0.25, 0.25, 0.5])
    sex = rng.choice(["male", "female"], size=n, p=[0.62, 0.38])
    age = rng.normal(30, 13, n).clip(1, 80).round(0)
    fare = np.round(rng.lognormal(mean=np.select([pclass == 1, pclass == 2], [4.2, 3.0], 2.3), sigma=0.6), 2)
    embarked = rng.choice(["S", "C", "Q"], size=n, p=[0.7, 0.2, 0.1]).astype(object)
    logit = 1.2 - 1.1 * (pclass - 1) + 2.4 * (sex == "female") - 0.03 * (age - 30)
    survived = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({
        "PassengerId": np.arange(1, n + 1),
        "Name": [f"Passenger {i} {rng.choice(['Smith', 'Brown', 'Khan', 'Ali', 'Jones'])}" for i in range(n)],
        "Pclass": pclass, "Sex": sex, "Age": age, "Fare": fare, "Embarked": embarked,
        "Ticket": [f"T{rng.integers(10000, 99999)}" for _ in range(n)],
        "Ship": "Titanic",
        "BookingDate": pd.date_range("1912-01-01", periods=n, freq="6h").strftime("%Y-%m-%d"),
        "Survived": survived,
    })
    df.loc[rng.choice(n, size=int(0.2 * n), replace=False), "Age"] = np.nan
    df.loc[rng.choice(n, size=8, replace=False), "Embarked"] = np.nan
    return pd.concat([df, df.sample(12, random_state=seed)], ignore_index=True)


SAMPLES = {
    "sample_regression.csv": make_regression,
    "sample_classification.csv": make_binary,
    "sample_multiclass.csv": make_multiclass,
    "sample_messy.csv": make_messy,
}

if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    for name, fn in SAMPLES.items():
        df = fn()
        df.to_csv(DATA_DIR / name, index=False)
        print(f"Created data/{name:28s} shape={df.shape}")

from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "power_plant.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
MODEL_VERSION = 1   # bump when training changes, so old saved models are rebuilt

FEATURES = ["temperature", "exhaust_vacuum", "pressure", "humidity"]
TARGET = "power_output"


def load_data(path=DATA_PATH):
    """9,568 hourly readings from a combined-cycle power plant at full load (2006-2011).
    Exact duplicate rows are dropped so a reading cannot be in both training and test sets."""
    return pd.read_csv(path).drop_duplicates().reset_index(drop=True)


def build_model(**params):
    """Gradient boosting: many small trees, each correcting the errors of the ones before.
    Early stopping halts adding trees when a held-out slice stops improving, which limits overfitting."""
    defaults = dict(n_estimators=2000, learning_rate=0.05, subsample=0.8, n_iter_no_change=30,
                    validation_fraction=0.15, tol=1e-4, random_state=42)
    return GradientBoostingRegressor(**{**defaults, **params})


def predict_output(model, temperature, exhaust_vacuum, pressure, humidity):
    row = pd.DataFrame([{"temperature": temperature, "exhaust_vacuum": exhaust_vacuum,
                         "pressure": pressure, "humidity": humidity}])[FEATURES]
    return float(model.predict(row)[0])

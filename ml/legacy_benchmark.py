"""Score the previous XGBoost model forward in time, for comparison.

    pip install pandas scikit-learn xgboost && python -m ml.legacy_benchmark

One-off: the output is committed, so normal training does not need these packages.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "legacy"))
from utils.features import create_features, get_feature_columns  # noqa: E402

from ml.data import load_matches  # noqa: E402

WARMUP = 80


def load():
    df = pd.concat([pd.read_csv(p) for p in sorted((ROOT / "data").glob("*.csv"))], ignore_index=True)
    df = df.dropna(subset=["FTHG", "FTAG", "FTR"])
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df, _ = create_features(df)
    ids = {(m.date, m.home, m.away): m.id for m in load_matches()}
    df["id"] = [ids[(r.Date.date(), r.HomeTeam, r.AwayTeam)] for r in df.itertuples()]
    return df


def predict(df, day):
    """Train on everything before `day`, then predict that day's matches."""
    X, y = df[get_feature_columns()], df["FTR"].map({"H": 0, "D": 1, "A": 2})
    past, today = df["Date"] < day, df["Date"] == day
    # Same settings as legacy/model/predictor.py
    base = XGBClassifier(objective="multi:softprob", n_estimators=350, learning_rate=0.04, max_depth=4,
                         subsample=0.9, colsample_bytree=0.9, reg_lambda=1.2, min_child_weight=2,
                         random_state=42, n_jobs=1)
    model = CalibratedClassifierCV(base, cv=5, method="sigmoid").fit(X[past], y[past])
    return {i: [round(float(v), 4) for v in p] for i, p in zip(df["id"][today], model.predict_proba(X[today]))}


def main() -> None:
    df = load()
    days = sorted(df["Date"].iloc[WARMUP:].unique())
    out = {}
    with ProcessPoolExecutor(8) as pool:
        for part in pool.map(predict, [df] * len(days), days):
            out.update(part)
    (ROOT / "ml" / "legacy_benchmark.json").write_text(json.dumps(out, separators=(",", ":")))
    print(len(out), "matches scored")


if __name__ == "__main__":
    main()

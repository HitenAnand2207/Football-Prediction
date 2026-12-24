"""Score the previous XGBoost model forward in time, for comparison.

    pip install pandas scikit-learn xgboost && python -m ml.legacy_benchmark

One-off: the output is committed, so normal training does not need these packages.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "legacy"))
from utils.features import create_features, get_feature_columns  # noqa: E402

from ml.data import load_matches  # noqa: E402

WARMUP = 80


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "matches.csv")
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df, _ = create_features(df)
    X, y = df[get_feature_columns()], df["FTR"].map({"H": 0, "D": 1, "A": 2})
    ids = {(m.date, m.home, m.away): m.id for m in load_matches()}
    days = sorted(df["Date"].iloc[WARMUP:].unique())

    def predict(day):
        past, today = df["Date"] < day, df["Date"] == day
        # Same settings as legacy/model/predictor.py
        base = XGBClassifier(objective="multi:softprob", n_estimators=350, learning_rate=0.04, max_depth=4,
                             subsample=0.9, colsample_bytree=0.9, reg_lambda=1.2, min_child_weight=2,
                             random_state=42, n_jobs=1)
        model = CalibratedClassifierCV(base, cv=5, method="sigmoid").fit(X[past], y[past])
        rows = df[today]
        return {ids[(r.Date.date(), r.HomeTeam, r.AwayTeam)]: [round(float(v), 4) for v in p]
                for r, p in zip(rows.itertuples(), model.predict_proba(X[today]))}

    out = {}
    with ThreadPoolExecutor(4) as pool:
        for part in pool.map(predict, days):
            out.update(part)
    (ROOT / "ml" / "legacy_benchmark.json").write_text(json.dumps(out, separators=(",", ":")))
    print(len(out), "matches scored")


if __name__ == "__main__":
    main()

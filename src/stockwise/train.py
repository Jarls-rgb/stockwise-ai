from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from stockwise.config import ARTIFACTS_DIR
from stockwise.data import load_panel
from stockwise.features import build_features
from stockwise.metrics_and_sim import forecast_metrics, simulate_inventory

FEATURE_COLS = [
    "price",
    "is_event",
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_28",
    "sales_roll_mean_7",
    "sales_roll_mean_14",
    "sales_roll_mean_28",
    "dow",
    "is_weekend",
]


def _make_booster():
    try:
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=150, learning_rate=0.05, random_state=42, verbose=-1), "lightgbm"
    except Exception:
        return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, random_state=42), "hist_gbm"


def train_and_evaluate(out_dir: Path = ARTIFACTS_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = build_features(load_panel()).sort_values("date").reset_index(drop=True)

    unique_dates = np.sort(df["date"].unique())
    split_idx = max(1, int(len(unique_dates) * 0.8))
    cutoff = unique_dates[split_idx - 1]

    train_df = df[df["date"] <= cutoff]
    val_df = df[df["date"] > cutoff]
    if val_df.empty:
        val_df = train_df.tail(max(1, len(train_df) // 5))

    X_train, y_train = train_df[FEATURE_COLS], train_df["sales"].to_numpy()
    X_val, y_val = val_df[FEATURE_COLS], val_df["sales"].to_numpy()

    baseline_pred = val_df["sales_lag_1"].to_numpy()
    model, model_name = _make_booster()
    model.fit(X_train, y_train)
    val_pred = np.clip(model.predict(X_val), 0.0, None)

    baseline_metrics = forecast_metrics(y_val, baseline_pred)
    model_metrics = forecast_metrics(y_val, val_pred)
    sim = simulate_inventory(y_val, val_pred)

    joblib.dump({"model": model, "model_name": model_name, "features": FEATURE_COLS}, out_dir / "model.joblib")
    report = {
        "model_name": model_name,
        "rows_total": int(len(df)),
        "val_rows": int(len(val_df)),
        "baseline_metrics": baseline_metrics,
        "model_metrics": model_metrics,
        "simulated_inventory_note": "Simulated assumptions; not real on-hand M5 inventory.",
        "simulated_inventory": sim,
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(train_and_evaluate(), indent=2))

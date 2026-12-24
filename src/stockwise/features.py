from __future__ import annotations

import pandas as pd


def build_features(df: pd.DataFrame, lags=(1, 7, 14, 28), windows=(7, 14, 28)) -> pd.DataFrame:
    out = df.sort_values(["store_id", "item_id", "date"]).copy()
    grp = out.groupby(["store_id", "item_id"], observed=True)["sales"]

    for lag in lags:
        out[f"sales_lag_{lag}"] = grp.shift(lag)

    shifted = grp.shift(1)
    for win in windows:
        out[f"sales_roll_mean_{win}"] = shifted.groupby(
            [out["store_id"], out["item_id"]], observed=True
        ).transform(lambda s: s.rolling(win, min_periods=1).mean())

    out["dow"] = out["date"].dt.day_of_week
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    return out.dropna().reset_index(drop=True)

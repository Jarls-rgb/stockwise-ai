from __future__ import annotations

import numpy as np
import pandas as pd

from stockwise.config import RAW_DATA_DIR
from stockwise.utils import validate_required_columns

PANEL_REQUIRED_COLS = ["item_id", "store_id", "date", "sales", "price", "is_event"]


def make_synthetic_panel(n_items: int = 3, n_days: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = []
    for i in range(n_items):
        base = rng.uniform(8.0, 25.0)
        weekly = 3.0 * np.sin(2 * np.pi * np.arange(n_days) / 7.0 + i)
        events = (rng.random(n_days) < 0.08).astype(int)
        price = np.round(rng.uniform(4.5, 9.5) - 0.5 * events, 2)
        demand = np.clip(rng.poisson(np.maximum(1.0, base + weekly + 5.0 * events)), 0, None)
        for d, s, p, ev in zip(dates, demand, price, events):
            rows.append({
                "item_id": f"ITEM_{i+1}",
                "store_id": "CA_1",
                "date": d,
                "sales": float(s),
                "price": float(p),
                "is_event": int(ev),
            })
    return pd.DataFrame(rows)


def _load_m5_subset(store_id: str = "CA_1", max_items: int = 25, tail_days: int = 365) -> pd.DataFrame:
    sales_path = RAW_DATA_DIR / "sales_train_validation.csv"
    cal_path = RAW_DATA_DIR / "calendar.csv"
    prices_path = RAW_DATA_DIR / "sell_prices.csv"

    sales_wide = pd.read_csv(sales_path)
    sales_wide = sales_wide[sales_wide["store_id"] == store_id].head(max_items)
    d_cols = [c for c in sales_wide.columns if c.startswith("d_")][-tail_days:]

    long_df = sales_wide.melt(
        id_vars=["item_id", "store_id"],
        value_vars=d_cols,
        var_name="d",
        value_name="sales",
    )

    cal = pd.read_csv(cal_path, usecols=["d", "date", "wm_yr_wk", "event_name_1"])
    cal["is_event"] = cal["event_name_1"].notna().astype(int)
    panel = long_df.merge(cal[["d", "date", "wm_yr_wk", "is_event"]], on="d", how="left")

    if prices_path.exists():
        prices = pd.read_csv(prices_path)
        prices = prices[prices["store_id"] == store_id]
        panel = panel.merge(prices[["item_id", "wm_yr_wk", "sell_price"]], on=["item_id", "wm_yr_wk"], how="left")
        panel["price"] = panel["sell_price"].ffill().fillna(0.0)
    else:
        panel["price"] = 0.0

    panel["date"] = pd.to_datetime(panel["date"])
    panel["sales"] = panel["sales"].astype(float)
    panel = panel[PANEL_REQUIRED_COLS].sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)
    validate_required_columns(panel, PANEL_REQUIRED_COLS)
    return panel


def load_panel(filename: str = "sales_panel.parquet") -> pd.DataFrame:
    path = RAW_DATA_DIR / filename
    if path.exists():
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        validate_required_columns(df, PANEL_REQUIRED_COLS)
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)

    if (RAW_DATA_DIR / "sales_train_validation.csv").exists() and (RAW_DATA_DIR / "calendar.csv").exists():
        return _load_m5_subset()

    return make_synthetic_panel()

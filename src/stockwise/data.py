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


def load_panel(filename: str = "sales_panel.parquet") -> pd.DataFrame:
    path = RAW_DATA_DIR / filename
    if not path.exists():
        return make_synthetic_panel()
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    validate_required_columns(df, PANEL_REQUIRED_COLS)
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)

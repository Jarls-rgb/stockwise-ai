from __future__ import annotations

import numpy as np


def forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(np.abs(err)) / denom) if denom > 0 else float("nan")
    bias = float(np.mean(err))
    return {"mae": mae, "rmse": rmse, "wape": wape, "bias": bias}


def simulate_inventory(
    demand: np.ndarray,
    forecast: np.ndarray,
    lead_time_days: int = 3,
    service_z: float = 1.28,
    holding_cost_per_unit: float = 0.25,
    lost_sales_cost_per_unit: float = 2.5,
) -> dict[str, float]:
    """Simulated replenishment check (assumptions must be labeled as synthetic)."""
    demand = np.asarray(demand, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    sigma = float(np.std(demand - forecast)) if len(demand) > 1 else 0.0
    safety_stock = service_z * sigma * np.sqrt(max(lead_time_days, 1))
    order_up_to = np.maximum(0.0, forecast * max(lead_time_days, 1) + safety_stock)

    on_hand = float(order_up_to[0]) if len(order_up_to) else 0.0
    stockouts = 0
    total_lost = 0.0
    total_holding = 0.0

    for d, target in zip(demand, order_up_to):
        sold = min(on_hand, d)
        lost = max(0.0, d - on_hand)
        if lost > 0:
            stockouts += 1
        total_lost += lost
        on_hand = max(0.0, on_hand - sold)
        total_holding += on_hand * holding_cost_per_unit
        order_qty = max(0.0, target - on_hand)
        on_hand += order_qty

    total_demand = float(np.sum(demand))
    return {
        "simulated_stockout_rate": float(stockouts / max(len(demand), 1)),
        "simulated_service_level": float(1.0 - total_lost / total_demand) if total_demand > 0 else 1.0,
        "simulated_holding_cost": float(total_holding),
        "simulated_lost_sales_cost": float(total_lost * lost_sales_cost_per_unit),
        "simulated_total_cost": float(total_holding + total_lost * lost_sales_cost_per_unit),
    }

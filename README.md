# StockWise AI

![CI](https://github.com/Jarls-rgb/stockwise-ai/actions/workflows/ci.yml/badge.svg)

An end-to-end machine learning platform for retail demand forecasting and inventory optimization, designed to help retail inventory managers reduce stockouts and overstocking.

## Current Status & Data Note
- Historical sales are used as a proxy for demand.
- The current pipeline (`src/stockwise/train.py`) uses a built-in synthetic retail panel fallback when M5 dataset files are not present in `data/raw/`.
- Inventory metrics (`stockout_rate`, `service_level`, `holding_cost`, `lost_sales_cost`, `total_cost`) use **simulated assumptions**, not observed on-hand inventory.

## Benchmark Snapshot (Synthetic Panel)
| Model | MAE | RMSE | WAPE | Bias |
| :--- | :--- | :--- | :--- | :--- |
| Baseline (`sales_lag_1`) | 5.44 | 6.77 | 0.30 | -0.08 |
| `HistGradientBoostingRegressor` | 3.81 | 4.57 | 0.21 | -0.33 |

## Quickstart
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt
pip install -e . pytest

# Train & evaluate
python -m stockwise.train

# Run tests
pytest -q
```

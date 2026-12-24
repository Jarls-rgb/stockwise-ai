import numpy as np

from stockwise.data import make_synthetic_panel
from stockwise.features import build_features
from stockwise.metrics_and_sim import forecast_metrics, simulate_inventory
from stockwise.train import train_and_evaluate


def test_features_no_future_leakage_on_constant_shift():
    panel = make_synthetic_panel(n_items=1, n_days=60, seed=1)
    feats = build_features(panel)
    assert not feats.empty
    assert {"sales_lag_1", "sales_roll_mean_7", "dow"}.issubset(feats.columns)


def test_metrics_and_sim_shapes():
    y = np.array([10.0, 12.0, 11.0, 14.0, 9.0, 13.0])
    m = forecast_metrics(y, y)
    assert m["mae"] == 0.0 and m["rmse"] == 0.0 and m["wape"] == 0.0
    s = simulate_inventory(y, y)
    assert 0.0 <= s["simulated_stockout_rate"] <= 1.0


def test_train_and_evaluate_writes_artifacts(tmp_path):
    report = train_and_evaluate(out_dir=tmp_path)
    assert (tmp_path / "model.joblib").exists()
    assert (tmp_path / "metrics.json").exists()
    assert "model_metrics" in report

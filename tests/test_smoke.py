import numpy as np
import pandas as pd
import pytest

from stockwise.config import ARTIFACTS_DIR, DATA_DIR, PROJECT_ROOT, RAW_DATA_DIR, PROCESSED_DATA_DIR
from stockwise.utils import validate_required_columns


def test_paths_exist_under_root():
    assert PROJECT_ROOT.exists()
    for p in (DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, ARTIFACTS_DIR):
        assert p.parent == PROJECT_ROOT or p.parent == DATA_DIR


def test_validate_required_columns_pass_and_fail():
    df = pd.DataFrame({"date": ["2024-01-01"], "sales": [10]})
    assert validate_required_columns(df, ["date", "sales"]) is True
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_required_columns(df, ["date", "store_id"])


def test_numpy_rolling_window_shape():
    series = np.array([10.0, 12.0, 0.0, 15.0, 20.0])
    rolling_mean = np.convolve(series, np.ones(3) / 3, mode="valid")
    assert rolling_mean.shape == (3,)
    assert np.allclose(rolling_mean, [22.0 / 3, 9.0, 35.0 / 3])

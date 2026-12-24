import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_loader import compute_fair_probability
from features import FEATURE_COLS, build_features, get_X_y


def _toy_frames(n=80):
    idx = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
    close = 100 + np.linspace(0, 5, len(idx))
    spot = pd.DataFrame({"close": close}, index=idx)
    spot["ret_1h"] = spot["close"].pct_change(1)
    spot["ret_24h"] = spot["close"].pct_change(24)
    spot["ret_72h"] = spot["close"].pct_change(72)
    spot["ret_168h"] = spot["close"].pct_change(168)
    spot["vol_24h"] = spot["ret_1h"].rolling(24).std()
    spot["vol_168h"] = spot["ret_1h"].rolling(168).std()
    spot["rsi"] = 50.0

    opens = idx[200:200 + n]
    markets = pd.DataFrame({
        "ticker": [f"KXBTCD-TEST-T{100 + i}" for i in range(n)],
        "result": ["yes" if i % 2 == 0 else "no" for i in range(n)],
        "open_time": opens,
        "close_time": opens + pd.Timedelta(hours=25),
        "volume": 200,
        "strike": 100.0,
        "entry_prob": 0.45,
        "exit_prob": 0.55,
        "resolved_yes": [1 if i % 2 == 0 else 0 for i in range(n)],
    })
    return markets, spot


def test_feature_width_is_23_and_unique():
    markets, spot = _toy_frames()
    df, cols = build_features(markets, spot)
    assert cols == FEATURE_COLS
    assert len(cols) == 23
    assert len(set(cols)) == 23
    assert list(df.columns).count("gap") == 1
    X, y, _ = get_X_y(df, cols)
    assert X.shape[1] == 23
    assert len(y) == len(X)


def test_fair_probability_bounds():
    p = compute_fair_probability(100, 100, 0.01, 25)
    assert 0.0 < p < 1.0
    assert compute_fair_probability(0, 100, 0.01, 25) == 0.5

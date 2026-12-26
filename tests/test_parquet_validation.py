import os
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from data_loader import _strike_from_ticker, _yes_prob_from_price, load_parquet_dataset
from make_synthetic_parquet import write_archive
from validation import expected_calibration_error, verdict_for, walk_forward_slices


def test_strike_parsed_from_ticker():
    assert _strike_from_ticker("KXBTCD-26NOV0117-T95000.0") == 95000.0
    assert _strike_from_ticker("KXEURUSDH-26NOV0117-T1.08") == 1.08


def test_price_normalization_cents_and_dollars():
    cents = _yes_prob_from_price(pd.Series([45, 50, 55]))
    dollars = _yes_prob_from_price(pd.Series([0.45, 0.50, 0.55]))
    assert abs(cents.iloc[1] - 0.50) < 1e-9
    assert abs(dollars.iloc[1] - 0.50) < 1e-9


def test_synthetic_mac_schema_loads():
    with tempfile.TemporaryDirectory() as root:
        write_archive(root, n_days=12, strikes_per_day=3)
        df = load_parquet_dataset("KXBTCD", root)
        assert not df.empty
        assert df["strike"].notna().all()
        assert df["entry_prob"].between(0.10, 0.90).all()


def test_walk_forward_and_verdict_helpers():
    slices = walk_forward_slices(120)
    assert len(slices) == 5
    ece, curve = expected_calibration_error([0, 1, 1, 0], [0.1, 0.8, 0.7, 0.2])
    assert 0.0 <= ece <= 1.0
    assert len(curve) == 10
    assert verdict_for(300, 25, 10.0, 0.62, 0.18, 0.25) == "VALIDATED"
    assert verdict_for(80, 8, 5.0, 0.55, 0.22, 0.24) == "PROMISING / THIN SAMPLE"
    assert verdict_for(300, 25, -4.0, 0.48, 0.30, 0.25) == "NOT VALIDATED / DO NOT TRADE"

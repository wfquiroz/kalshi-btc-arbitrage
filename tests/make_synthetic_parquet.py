"""Write a Mac-schema synthetic Kalshi Parquet archive for local tests."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

SERIES = {
    "KXBTCD": {"kind": "crypto", "spot": 95000.0, "step": 250.0, "hours": 25},
    "KXETHD": {"kind": "crypto", "spot": 3200.0, "step": 25.0, "hours": 25},
    "KXDOGED": {"kind": "crypto", "spot": 0.22, "step": 0.005, "hours": 25},
    "KXXRPD": {"kind": "crypto", "spot": 1.40, "step": 0.02, "hours": 25},
    "KXINXU": {"kind": "index", "spot": 6800.0, "step": 25.0, "hours": 24},
    "KXNASDAQ100U": {"kind": "index", "spot": 24000.0, "step": 50.0, "hours": 24},
    "KXEURUSDH": {"kind": "fx", "spot": 1.08, "step": 0.002, "hours": 24},
    "KXUSDJPYH": {"kind": "fx", "spot": 150.0, "step": 0.2, "hours": 24},
}


def write_archive(root: str, n_days: int = 40, strikes_per_day: int = 4) -> str:
    markets_dir = os.path.join(root, "markets")
    trades_dir = os.path.join(root, "trades")
    os.makedirs(markets_dir, exist_ok=True)
    os.makedirs(trades_dir, exist_ok=True)
    rng = np.random.default_rng(7)
    start = datetime(2026, 11, 1, 21, 0, tzinfo=timezone.utc)

    market_rows = []
    trade_rows = []
    trade_id = 0
    for series, cfg in SERIES.items():
        for day in range(n_days):
            open_time = start + timedelta(days=day)
            close_time = open_time + timedelta(hours=cfg["hours"])
            event = f"{series}-{open_time.strftime('%y%b%d').upper()}17"
            spot = cfg["spot"] * (1.0 + 0.002 * np.sin(day / 3.0))
            for k in range(strikes_per_day):
                strike = round(spot + (k - 1.5) * cfg["step"], 6)
                ticker = f"{event}-T{strike}"
                resolved_yes = spot > strike
                # Mix near-the-money prices so the 38-62 band is populated.
                mid = 0.50 + 0.04 * (k - 1.5)
                mid = float(np.clip(mid + rng.normal(0, 0.01), 0.40, 0.60))
                market_rows.append({
                    "ticker": ticker,
                    "event_ticker": event,
                    "market_type": "binary",
                    "title": f"{series} above {strike}",
                    "yes_sub_title": f"{strike} or above",
                    "no_sub_title": f"below {strike}",
                    "status": "finalized",
                    "yes_bid": max(mid - 0.01, 0.01),
                    "yes_ask": min(mid + 0.01, 0.99),
                    "no_bid": max(1 - mid - 0.01, 0.01),
                    "no_ask": min(1 - mid + 0.01, 0.99),
                    "last_price": mid,
                    "volume": 250 + day,
                    "volume_24h": 80,
                    "open_interest": 40,
                    "result": "yes" if resolved_yes else "no",
                    "created_time": open_time.isoformat(),
                    "open_time": open_time.isoformat(),
                    "close_time": close_time.isoformat(),
                    "_fetched_at": close_time.isoformat(),
                })
                # First file uses cents, later file uses dollars, to test normalization.
                prices = [mid - 0.01, mid, mid + 0.01, mid + 0.02, 0.90 if resolved_yes else 0.10]
                for j, px in enumerate(prices):
                    trade_id += 1
                    yes_price = px * 100.0 if day < n_days // 2 else px
                    trade_rows.append({
                        "trade_id": f"t{trade_id}",
                        "ticker": ticker,
                        "count": 5,
                        "yes_price": yes_price,
                        "no_price": 100.0 - yes_price if yes_price > 1 else 1.0 - yes_price,
                        "taker_side": "yes",
                        "created_time": (open_time + timedelta(minutes=5 * j)).isoformat(),
                        "_fetched_at": close_time.isoformat(),
                    })

    markets = pd.DataFrame(market_rows)
    trades = pd.DataFrame(trade_rows)
    # Split across two files each so the scanner has to combine schemas/files.
    mid_m = len(markets) // 2
    mid_t = len(trades) // 2
    markets.iloc[:mid_m].to_parquet(os.path.join(markets_dir, "markets_a.parquet"), index=False)
    markets.iloc[mid_m:].to_parquet(os.path.join(markets_dir, "markets_b.parquet"), index=False)
    trades.iloc[:mid_t].to_parquet(os.path.join(trades_dir, "trades_a.parquet"), index=False)
    trades.iloc[mid_t:].to_parquet(os.path.join(trades_dir, "trades_b.parquet"), index=False)
    return root


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/kalshi-synth"
    print(write_archive(out))

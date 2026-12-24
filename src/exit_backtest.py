"""Replay hold-to-settlement trades against model-driven early exits."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from data_loader import CACHE_DIR, compute_fair_probability, load_hourly_prices
from exits import kalshi_taker_fee, score_exit
from backtest import summarize_trades

ROOT = os.path.dirname(os.path.dirname(__file__))
OUTPUT_DIR = os.path.join(ROOT, "output")


def _num(val):
    if val in (None, ""):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _book(candle, side_key, field):
    book = candle.get(side_key) or {}
    for key in (field, f"{field}_dollars"):
        val = _num(book.get(key))
        if val is not None:
            return val
    return None


def load_candle_path(ticker: str) -> list[dict]:
    path = os.path.join(CACHE_DIR, "candles", f"{ticker}.json")
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        payload = json.load(fh)
    rows = []
    for candle in payload.get("candlesticks") or []:
        ts = candle.get("end_period_ts")
        yes_bid = _book(candle, "yes_bid", "close")
        yes_ask = _book(candle, "yes_ask", "close")
        if ts is None or yes_bid is None or yes_ask is None:
            continue
        rows.append({
            "ts": datetime.fromtimestamp(int(ts), tz=timezone.utc),
            "yes_bid": yes_bid,
            "yes_ask": yes_ask,
            "yes_mid": (yes_bid + yes_ask) / 2.0,
        })
    return rows


def infer_buy_yes(trade: pd.Series) -> bool:
    entry = float(trade["entry_price"])
    resolved = float(trade["resolved_yes"])
    pnl = float(trade["pnl"])
    contracts = 100.0
    yes_pnl = (resolved - entry) * contracts
    no_pnl = ((1.0 - resolved) - entry) * contracts
    return abs(pnl - yes_pnl) <= abs(pnl - no_pnl)


def _spot_features(spot: pd.DataFrame, ts) -> dict:
    idx = spot.index.searchsorted(ts, side="right") - 1
    idx = min(max(idx, 0), len(spot) - 1)
    row = spot.iloc[idx]
    window = spot.iloc[: idx + 1]["close"]
    ret_1h = window.pct_change(1)
    def last(series, n, default=0.0):
        if len(series) <= n:
            return default
        val = series.pct_change(n).iloc[-1]
        return default if pd.isna(val) else float(val)
    vol = ret_1h.rolling(168).std().iloc[-1] if len(ret_1h) >= 24 else 0.01
    vol_1d = ret_1h.rolling(24).std().iloc[-1] if len(ret_1h) >= 24 else vol
    rsi = 50.0
    if "rsi" in spot.columns and pd.notna(row.get("rsi", np.nan)):
        rsi = float(row["rsi"])
    return {
        "spot": float(row["close"]),
        "ret_1d": last(window, 24),
        "ret_3d": last(window, 72),
        "ret_7d": last(window, 168),
        "vol_1d": 0.01 if pd.isna(vol_1d) else float(vol_1d),
        "vol_7d": 0.01 if pd.isna(vol) else float(vol),
        "rsi": rsi,
        "ts": ts,
    }


def _model_prob(artifacts, feats, spot, strike, yes_mid, hours_left) -> tuple[float, float, float]:
    fair = compute_fair_probability(spot, strike, feats["vol_7d"], max(hours_left, 1.0))
    gap = fair - yes_mid
    momentum = feats["ret_1d"] * 0.5 + feats["ret_3d"] * 0.3 + feats["ret_7d"] * 0.2
    dist_pct = (spot - strike) / strike
    now = pd.Timestamp(feats.get("ts")) if feats.get("ts") is not None else pd.Timestamp.now(tz="UTC")
    vals = {
        "gap": gap, "gap_abs": abs(gap), "gap_pct": gap / (fair + 1e-6), "gap_vs_avg": 1.0,
        "ret_1d": feats["ret_1d"], "ret_3d": feats["ret_3d"], "ret_7d": feats["ret_7d"],
        "vol_1d": feats["vol_1d"], "vol_7d": feats["vol_7d"], "rsi": feats["rsi"],
        "dist_pct": dist_pct, "abs_dist_pct": abs(dist_pct),
        "btc_above_strike": int(spot > strike), "near_money": int(abs(dist_pct) < 0.02),
        "momentum_score": momentum, "high_vol": int(feats["vol_7d"] > 0.04),
        "overbought": int(feats["rsi"] > 70), "oversold": int(feats["rsi"] < 30),
        "strong_trend": int(abs(momentum) > 0.03),
        "hour_of_day": int(now.hour), "day_of_week": int(getattr(now, "day_of_week", now.dayofweek)), "month": int(now.month),
        "rolling_win_rate": 0.5,
    }
    cols = artifacts["feature_cols"]
    x = np.array([vals[c] for c in cols], dtype=float).reshape(1, -1)
    rf = float(artifacts["rf_model"].predict_proba(x)[0, 1])
    xgb = float(artifacts["xgb_model"].predict_proba(x)[0, 1])
    return (rf + xgb) / 2.0, fair, gap


def _policy_exit(scored: dict, policy: str) -> bool:
    reasons = set(scored["reasons"])
    if policy == "ev":
        return "ev_fair_value" in reasons
    if policy == "flip":
        return "model_flip" in reasons
    if policy == "profit_lock":
        return bool(reasons & {"profit_lock", "risk_off"})
    if policy == "combined":
        return scored["should_exit"]
    return False


def replay_trade(trade, artifacts, spot, policy: str, contracts: float = 100.0) -> dict:
    buy_yes = infer_buy_yes(trade)
    path = load_candle_path(str(trade["ticker"]))
    open_time = pd.to_datetime(trade["open_time"], utc=True)
    close_time = pd.to_datetime(trade["close_time"], utc=True)
    hold_hours = max((close_time - open_time).total_seconds() / 3600.0, 0.0)
    base = {
        "ticker": trade["ticker"],
        "buy_yes": int(buy_yes),
        "entry_price": float(trade["entry_price"]),
        "hold_pnl": float(trade["pnl"]),
        "path_bars": len(path),
        "has_intraday_path": len(path) >= 3,
    }
    if policy == "hold" or len(path) < 3:
        payout_pnl = float(trade["pnl"])
        # Apply settlement hold; entry fee already in entry_price. No exit trade fee.
        return {
            **base,
            "exit_type": "resolution" if policy == "hold" or len(path) < 3 else policy,
            "exit_reason": "hold_to_settlement" if policy == "hold" else "no_intraday_path",
            "exit_price": float(trade.get("exit_price", np.nan)),
            "pnl": payout_pnl,
            "pnl_pct": payout_pnl / contracts * 100.0,
            "profitable": int(payout_pnl > 0),
            "hold_hours": hold_hours,
            "policy": policy,
        }

    entry_price = float(trade["entry_price"])
    chosen = None
    for bar in path[1:]:
        hours_left = max((close_time - bar["ts"]).total_seconds() / 3600.0, 0.0)
        feats = _spot_features(spot, bar["ts"])
        p_model, fair, gap = _model_prob(
            artifacts, feats, feats["spot"], float(trade["strike"]), bar["yes_mid"], hours_left
        )
        scored = score_exit(
            buy_yes=buy_yes,
            entry_price=entry_price,
            yes_bid=bar["yes_bid"],
            yes_ask=bar["yes_ask"],
            p_model=p_model,
            fair_prob=fair,
            gap=gap,
            hours_left=hours_left,
            contracts=contracts,
        )
        if _policy_exit(scored, policy):
            chosen = (bar, scored)
            break

    if chosen is None:
        pnl = float(trade["pnl"])
        return {
            **base,
            "exit_type": "resolution",
            "exit_reason": "held_to_settlement",
            "exit_price": float(trade.get("exit_price", np.nan)),
            "pnl": pnl,
            "pnl_pct": pnl / contracts * 100.0,
            "profitable": int(pnl > 0),
            "hold_hours": hold_hours,
            "policy": policy,
        }

    bar, scored = chosen
    pnl = (scored["net_bid"] - entry_price) * contracts
    hold_hours = max((bar["ts"] - open_time).total_seconds() / 3600.0, 0.0)
    return {
        **base,
        "exit_type": "early",
        "exit_reason": policy,
        "exit_price": scored["net_bid"],
        "pnl": pnl,
        "pnl_pct": pnl / contracts * 100.0,
        "profitable": int(pnl > 0),
        "hold_hours": hold_hours,
        "policy": policy,
        "p_win": scored["p_win"],
        "net_bid": scored["net_bid"],
        "spread": scored["spread"],
        "fee_per_contract": scored["fee_per_contract"],
    }


def _stats_with_hold(df: pd.DataFrame) -> dict:
    stats = summarize_trades(df, 100.0)
    stats["avg_hold_hours"] = float(df["hold_hours"].mean()) if df is not None and not df.empty else np.nan
    stats["early_exits"] = int((df["exit_type"] == "early").sum()) if df is not None and not df.empty else 0
    stats["paths_available"] = int(df["has_intraday_path"].sum()) if df is not None and not df.empty else 0
    return stats


def compare_exits_for_asset(series: str, yahoo: str) -> dict:
    asset_dir = os.path.join(OUTPUT_DIR, "assets", series)
    trades_path = os.path.join(asset_dir, "trades_log.csv")
    art_path = os.path.join(asset_dir, "model_artifacts.joblib")
    if not os.path.exists(trades_path) or not os.path.exists(art_path):
        return {"series": series, "status": "missing_hold_outputs"}

    trades = pd.read_csv(trades_path)
    artifacts = joblib.load(art_path)
    start = str(pd.to_datetime(trades["open_time"]).min().date())
    end = str(pd.to_datetime(trades["close_time"]).max().date())
    spot = load_hourly_prices(yahoo, start=start, end=end)

    policies = ["hold", "ev", "flip", "profit_lock", "combined"]
    comparison = []
    path_flags = []
    for policy in policies:
        rows = [replay_trade(trade, artifacts, spot, policy) for _, trade in trades.iterrows()]
        pdf = pd.DataFrame(rows)
        pdf.to_csv(os.path.join(asset_dir, f"exit_{policy}.csv"), index=False)
        stats = _stats_with_hold(pdf)
        stats.update({"series": series, "policy": policy})
        comparison.append(stats)
        if policy == "hold":
            path_flags = pdf["has_intraday_path"].tolist()

    cmp = pd.DataFrame(comparison)
    cmp.to_csv(os.path.join(asset_dir, "exit_comparison.csv"), index=False)
    n_paths = int(sum(path_flags)) if path_flags else 0
    note = (
        "intraday candlestick paths available"
        if n_paths == len(trades)
        else f"intraday paths for {n_paths}/{len(trades)} trades; others are entry/settlement snapshots only"
    )
    summary = {
        "series": series,
        "status": "ok",
        "n_trades": int(len(trades)),
        "paths_available": n_paths,
        "note": note,
        "policies": comparison,
    }
    with open(os.path.join(asset_dir, "exit_comparison.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(f"{series} exit comparison: {note}")
    print(cmp[["policy", "trades", "win_rate", "total_pnl", "sharpe", "max_dd", "avg_hold_hours", "early_exits"]].to_string(index=False))
    return summary


def compare_all(series_yahoo: dict) -> pd.DataFrame:
    rows = []
    for series, yahoo in series_yahoo.items():
        try:
            summary = compare_exits_for_asset(series, yahoo)
        except Exception as exc:
            summary = {"series": series, "status": "failed", "note": str(exc), "policies": []}
        for pol in summary.get("policies") or []:
            rows.append({
                "series": series,
                "policy": pol["policy"],
                "trades": pol["trades"],
                "win_rate": pol["win_rate"],
                "total_pnl": pol["total_pnl"],
                "sharpe": pol["sharpe"],
                "max_dd": pol["max_dd"],
                "avg_hold_hours": pol.get("avg_hold_hours"),
                "early_exits": pol.get("early_exits"),
                "paths_available": summary.get("paths_available"),
                "note": summary.get("note"),
                "status": summary.get("status"),
            })
        if not summary.get("policies"):
            rows.append({"series": series, "status": summary.get("status"), "note": summary.get("note")})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUTPUT_DIR, "exit_comparison.csv"), index=False)
    return table


if __name__ == "__main__":
    from assets import ASSETS
    done = {}
    for series, asset in ASSETS.items():
        trades = os.path.join(OUTPUT_DIR, "assets", series, "trades_log.csv")
        if os.path.exists(trades):
            done[series] = asset["yahoo"]
    compare_all(done)

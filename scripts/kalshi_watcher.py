#!/usr/bin/env python3
"""Read-only Kalshi BTC/ETH signal watcher.

Scans public Kalshi market data, scores contracts with the repo's saved
XGBoost artifacts, and optionally POSTs passing signals to a signed webhook.
This script never authenticates to Kalshi and never places orders.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

LOG = logging.getLogger("kalshi_watcher")

KALSHI_MARKETS_URL = "https://api.elections.kalshi.com/trade-api/v2/markets"
COINBASE_TICKER_URL = "https://api.exchange.coinbase.com/products/{product}/ticker"
COINBASE_CANDLES_URL = "https://api.exchange.coinbase.com/products/{product}/candles"
DEFAULT_WEBHOOK_URL = (
    "https://api2.cursor.sh/automations/webhook/fcaec3ed-4e36-56f9-83d2-62959731b4c3"
)
DEFAULT_STATE_FILE = ".watcher_state.json"
DEFAULT_ARTIFACTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "output",
    "model_artifacts.joblib",
)

SERIES = (
    {"series": "KXBTCD", "product": "BTC-USD", "yf": "BTC-USD"},
    {"series": "KXETHD", "product": "ETH-USD", "yf": "ETH-USD"},
)

COT = ZoneInfo("America/Bogota")
HTTP_TIMEOUT = 20
USER_AGENT = "kalshi-btc-arbitrage-watcher/1.0 (read-only)"

ENTRY_BAND = (0.38, 0.62)
XGB_THRESHOLD = 0.55
MAX_ENTRY_WORSE_THAN_FAIR = 0.06
MAX_SPREAD = 0.05
MIN_VOLUME = 500.0
HOURLY_MIN_HOURS = 15.0 / 60.0
DAILY_MIN_HOURS = 2.0
DAILY_MAX_HOURS = 26.0
HOURLY_MAX_DURATION = 3.0
COOLDOWN_SECONDS = 20 * 60
REQUEST_PAUSE = 0.15


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def to_cot_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(COT).isoformat(timespec="seconds")


def parse_ts(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value).replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def as_float(value: Any, default: float | None = None) -> float | None:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def http_get(url: str, params: dict | None = None) -> Any:
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            resp = requests.get(
                url,
                params=params,
                timeout=HTTP_TIMEOUT,
                headers={"Accept": "application/json", "User-Agent": USER_AGENT},
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"{resp.status_code} for {url}", response=resp)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001 — retry then surface
            last_err = exc
            time.sleep(0.6 * (2**attempt))
    raise RuntimeError(f"GET {url} failed: {last_err}") from last_err


def load_artifacts(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"model artifacts not found: {path}")
    artifacts = joblib.load(path)
    model = artifacts["xgb_model"]
    n_expected = int(getattr(model, "n_features_in_", 0) or 0)
    feature_cols = list(artifacts.get("feature_cols") or [])
    LOG.info(
        "Loaded artifacts: feature_cols=%d xgb_n_features_in_=%d",
        len(feature_cols),
        n_expected,
    )
    artifacts["_n_expected"] = n_expected
    artifacts["_feature_cols"] = feature_cols
    return artifacts


def compute_fair_probability(spot: float, strike: float, vol_hourly: float, hours: float) -> float:
    if vol_hourly <= 0 or spot <= 0 or strike <= 0 or hours <= 0:
        return 0.5
    d = math.log(spot / strike) / (vol_hourly * math.sqrt(hours))
    return float(norm.cdf(d))


def rsi_last(closes: pd.Series, window: int = 336) -> float:
    delta = closes.diff()
    gain = delta.clip(lower=0).rolling(window, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).rolling(window, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    value = 100 - 100 / (1 + rs)
    last = value.iloc[-1]
    return float(last) if pd.notna(last) else 50.0


def features_from_closes(closes: pd.Series) -> dict[str, float]:
    closes = closes.dropna().astype(float)
    if len(closes) < 30:
        raise RuntimeError("not enough hourly closes to compute features")
    ret_1h = closes.pct_change(1)
    vol_7d = float(ret_1h.rolling(168, min_periods=24).std().iloc[-1])
    vol_1d = float(ret_1h.rolling(24, min_periods=8).std().iloc[-1])
    if not math.isfinite(vol_7d) or vol_7d <= 0:
        vol_7d = 0.035 / math.sqrt(24)
    if not math.isfinite(vol_1d) or vol_1d <= 0:
        vol_1d = vol_7d
    return {
        "ret_1d": float(closes.pct_change(24).iloc[-1]) if len(closes) > 24 else 0.0,
        "ret_3d": float(closes.pct_change(72).iloc[-1]) if len(closes) > 72 else 0.0,
        "ret_7d": float(closes.pct_change(168).iloc[-1]) if len(closes) > 168 else 0.0,
        "vol_1d": vol_1d,
        "vol_7d": vol_7d,
        "rsi": rsi_last(closes),
    }


def fetch_coinbase_spot(product: str) -> float:
    data = http_get(COINBASE_TICKER_URL.format(product=product))
    price = as_float(data.get("price"))
    if not price or price <= 0:
        raise RuntimeError(f"Coinbase ticker missing price for {product}")
    return price


def fetch_coinbase_hourly(product: str, hours: int = 400) -> pd.Series:
    end = utc_now().replace(microsecond=0)
    frames: list[pd.Series] = []
    remaining = hours
    cursor_end = end
    while remaining > 0:
        window = min(remaining, 299)
        cursor_start = cursor_end - timedelta(hours=window)
        raw = http_get(
            COINBASE_CANDLES_URL.format(product=product),
            params={
                "granularity": 3600,
                "start": cursor_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end": cursor_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        )
        if not raw:
            break
        # Coinbase candle: [time, low, high, open, close, volume]
        idx = pd.to_datetime([row[0] for row in raw], unit="s", utc=True)
        closes = pd.Series([float(row[4]) for row in raw], index=idx)
        frames.append(closes)
        remaining -= window
        cursor_end = cursor_start
        time.sleep(REQUEST_PAUSE)
    if not frames:
        raise RuntimeError(f"Coinbase returned no candles for {product}")
    series = pd.concat(frames).sort_index()
    series = series[~series.index.duplicated(keep="last")]
    return series


def fetch_yfinance_hourly(ticker: str) -> tuple[float, pd.Series]:
    import yfinance as yf

    hist = yf.download(ticker, period="30d", interval="1h", progress=False, auto_adjust=True)
    if hist is None or hist.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker}")
    hist.columns = [c[0].lower() if isinstance(c, tuple) else str(c).lower() for c in hist.columns]
    closes = hist["close"].astype(float)
    closes.index = pd.to_datetime(closes.index, utc=True)
    spot = float(closes.iloc[-1])
    return spot, closes


def fetch_spot_and_features(product: str, yf_ticker: str) -> tuple[float, dict[str, float], str]:
    try:
        spot = fetch_coinbase_spot(product)
        closes = fetch_coinbase_hourly(product)
        feats = features_from_closes(closes)
        return spot, feats, "coinbase"
    except Exception as exc:  # noqa: BLE001
        LOG.warning("Coinbase fetch failed for %s (%s); trying yfinance", product, exc)
    spot, closes = fetch_yfinance_hourly(yf_ticker)
    feats = features_from_closes(closes)
    return spot, feats, "yfinance"


def fetch_open_markets(series: str) -> list[dict]:
    markets: list[dict] = []
    cursor = None
    while True:
        params = {"series_ticker": series, "status": "open", "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        payload = http_get(KALSHI_MARKETS_URL, params=params)
        batch = payload.get("markets") or []
        markets.extend(batch)
        cursor = payload.get("cursor") or ""
        if not cursor or not batch:
            break
        time.sleep(REQUEST_PAUSE)
    # Deduplicate by ticker in case pagination overlaps.
    by_ticker = {m.get("ticker"): m for m in markets if m.get("ticker")}
    return list(by_ticker.values())


def classify_horizon(market: dict, now: datetime) -> tuple[str | None, float | None, datetime | None]:
    close_time = parse_ts(market.get("close_time"))
    open_time = parse_ts(market.get("open_time"))
    if close_time is None:
        return None, None, None
    hours_left = (close_time - now).total_seconds() / 3600.0
    if hours_left <= 0:
        return None, hours_left, close_time
    duration = None
    if open_time is not None:
        duration = (close_time - open_time).total_seconds() / 3600.0
    if duration is not None and duration <= HOURLY_MAX_DURATION:
        if hours_left >= HOURLY_MIN_HOURS:
            return "hourly", hours_left, close_time
        return None, hours_left, close_time
    # Daily (~25h) contracts, plus the last ~25h of a longer 5pm event.
    if DAILY_MIN_HOURS <= hours_left <= DAILY_MAX_HOURS:
        return "daily", hours_left, close_time
    return None, hours_left, close_time


def yes_mid(yes_bid: float | None, yes_ask: float | None, last: float | None) -> float | None:
    if yes_bid is not None and yes_ask is not None and yes_ask > 0:
        if yes_bid > 0:
            return (yes_bid + yes_ask) / 2.0
        return yes_ask
    if last is not None and last > 0:
        return last
    return yes_ask if yes_ask and yes_ask > 0 else yes_bid


def build_feature_matrix(
    *,
    spot: float,
    strike: float,
    feats: dict[str, float],
    fair_prob: float,
    entry_prob: float,
    now: datetime,
    feature_cols: list[str],
    n_expected: int,
) -> np.ndarray:
    gap = fair_prob - entry_prob
    dist_pct = (spot - strike) / strike
    momentum = (
        feats.get("ret_1d", 0.0) * 0.5
        + feats.get("ret_3d", 0.0) * 0.3
        + feats.get("ret_7d", 0.0) * 0.2
    )
    vol_7d = feats.get("vol_7d", 0.035 / math.sqrt(24))
    rsi_val = feats.get("rsi", 50.0)
    values = {
        "gap": gap,
        "gap_abs": abs(gap),
        "gap_pct": gap / (fair_prob + 1e-6),
        "gap_vs_avg": 1.0,
        "ret_1d": feats.get("ret_1d", 0.0),
        "ret_3d": feats.get("ret_3d", 0.0),
        "ret_7d": feats.get("ret_7d", 0.0),
        "vol_1d": feats.get("vol_1d", vol_7d),
        "vol_7d": vol_7d,
        "rsi": rsi_val,
        "dist_pct": dist_pct,
        "abs_dist_pct": abs(dist_pct),
        "btc_above_strike": int(spot > strike),
        "near_money": int(abs(dist_pct) < 0.02),
        "momentum_score": momentum,
        "high_vol": int(vol_7d > 0.04),
        "overbought": int(rsi_val > 70),
        "oversold": int(rsi_val < 30),
        "strong_trend": int(abs(momentum) > 0.03),
        "hour_of_day": now.hour,
        "day_of_week": now.weekday(),
        "month": now.month,
        "rolling_win_rate": 0.5,
    }
    row = [float(values[col]) for col in feature_cols]
    # Saved models on main were trained on a frame that selected `gap` twice,
    # so n_features_in_ is 24 while feature_cols lists 23 names.
    if n_expected == len(feature_cols) + 1 and feature_cols[:1] == ["gap"]:
        row = [float(values["gap"])] + row
    if n_expected and len(row) != n_expected:
        raise RuntimeError(
            f"feature length {len(row)} does not match model expectation {n_expected}"
        )
    return np.asarray(row, dtype=float).reshape(1, -1), momentum, int(spot > strike)


def momentum_side(above_strike: int, momentum: float) -> str | None:
    if above_strike == 1 and momentum > 0:
        return "yes"
    if above_strike == 0 and momentum < 0:
        return "no"
    return None


def load_state(path: str) -> dict:
    if not os.path.exists(path):
        return {"sent": {}}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return {"sent": {}}
        data.setdefault("sent", {})
        return data
    except Exception as exc:  # noqa: BLE001
        LOG.warning("Could not read state file %s (%s); starting empty", path, exc)
        return {"sent": {}}


def save_state(path: str, state: dict) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def cooldown_key(event_ticker: str, side: str) -> str:
    return f"{event_ticker}|{side}"


def in_cooldown(state: dict, key: str, now_ts: float) -> bool:
    last = state.get("sent", {}).get(key)
    if last is None:
        return False
    try:
        return (now_ts - float(last)) < COOLDOWN_SECONDS
    except (TypeError, ValueError):
        return False


def prune_state(state: dict, now_ts: float) -> None:
    sent = state.setdefault("sent", {})
    stale = [k for k, ts in sent.items() if now_ts - float(ts) > 6 * 3600]
    for key in stale:
        sent.pop(key, None)


def sign_body(secret: str, body: str, ts: int) -> str:
    digest = hmac.new(
        secret.encode("utf-8"),
        f"{ts}.{body}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"t={ts},v1={digest}"


def post_webhook(url: str, secret: str, payload: dict) -> None:
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    ts = int(time.time())
    headers = {
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
        "X-Kalshi-Watcher-Signature": sign_body(secret, body, ts),
    }
    resp = requests.post(url, data=body.encode("utf-8"), headers=headers, timeout=HTTP_TIMEOUT)
    if resp.status_code >= 300:
        raise RuntimeError(f"webhook POST failed: HTTP {resp.status_code} {resp.text[:200]}")
    LOG.info("Webhook POST ok HTTP %s", resp.status_code)


def score_market(
    market: dict,
    *,
    series: str,
    spot: float,
    feats: dict[str, float],
    artifacts: dict,
    now: datetime,
) -> dict | None:
    horizon, hours_left, close_time = classify_horizon(market, now)
    if horizon is None or hours_left is None or close_time is None:
        return None

    strike = as_float(market.get("floor_strike"))
    if strike is None:
        ticker = str(market.get("ticker") or "")
        if "-T" in ticker:
            strike = as_float(ticker.rsplit("-T", 1)[-1])
    if strike is None or strike <= 0:
        return None

    yes_bid = as_float(market.get("yes_bid_dollars"), as_float(market.get("yes_bid")))
    yes_ask = as_float(market.get("yes_ask_dollars"), as_float(market.get("yes_ask")))
    no_ask = as_float(market.get("no_ask_dollars"), as_float(market.get("no_ask")))
    last = as_float(market.get("last_price_dollars"), as_float(market.get("last_price")))
    volume = as_float(market.get("volume_fp"), as_float(market.get("volume"), 0.0)) or 0.0

    # Older payloads quoted cents as integers.
    def maybe_cents(px: float | None) -> float | None:
        if px is None:
            return None
        return px / 100.0 if px > 1.0 else px

    yes_bid = maybe_cents(yes_bid)
    yes_ask = maybe_cents(yes_ask)
    no_ask = maybe_cents(no_ask)
    last = maybe_cents(last)

    if yes_ask is None or yes_bid is None:
        return None
    if no_ask is None:
        no_ask = max(0.0, 1.0 - yes_bid)

    spread = yes_ask - yes_bid
    entry_prob = yes_mid(yes_bid, yes_ask, last)
    if entry_prob is None:
        return None

    vol_hourly = feats.get("vol_7d", 0.035 / math.sqrt(24))
    bs_fair_yes = compute_fair_probability(spot, strike, vol_hourly, hours_left)
    X, momentum, above = build_feature_matrix(
        spot=spot,
        strike=strike,
        feats=feats,
        fair_prob=bs_fair_yes,
        entry_prob=entry_prob,
        now=now,
        feature_cols=artifacts["_feature_cols"],
        n_expected=artifacts["_n_expected"],
    )
    xgb = float(artifacts["xgb_model"].predict_proba(X)[0, 1])
    side = momentum_side(above, momentum)

    scored = {
        "series": series,
        "event_ticker": market.get("event_ticker"),
        "horizon": horizon,
        "ticker": market.get("ticker"),
        "strike": strike,
        "side": side,
        "yes_bid": yes_bid,
        "yes_ask": yes_ask,
        "no_ask": no_ask,
        "spread": spread,
        "volume": volume,
        "hours_to_expiry": hours_left,
        "close_time": close_time,
        "close_time_cot": to_cot_iso(close_time),
        "spot": spot,
        "bs_fair_yes": bs_fair_yes,
        "xgb": xgb,
        "momentum": momentum,
        "entry_prob": entry_prob,
        "pass": False,
        "reject": None,
    }

    if side is None:
        scored["reject"] = "momentum"
        return scored
    if xgb <= XGB_THRESHOLD:
        scored["reject"] = "xgb"
        scored["side"] = side
        return scored

    if side == "yes":
        entry = yes_ask
        bs_fair = bs_fair_yes
        signal = "BUY YES"
    else:
        entry = no_ask
        bs_fair = 1.0 - bs_fair_yes
        signal = "BUY NO"

    scored.update(
        {
            "side": side,
            "signal": signal,
            "entry": entry,
            "bs_fair": bs_fair,
            "edge": bs_fair - entry,
        }
    )

    if not (ENTRY_BAND[0] <= entry <= ENTRY_BAND[1]):
        scored["reject"] = "entry_band"
        return scored
    if spread > MAX_SPREAD + 1e-12:
        scored["reject"] = "spread"
        return scored
    if volume < MIN_VOLUME:
        scored["reject"] = "volume"
        return scored
    # Loosened live gate: allow paying up to 6¢ more than BS fair for the traded side.
    if entry > bs_fair + MAX_ENTRY_WORSE_THAN_FAIR + 1e-12:
        scored["reject"] = "fair_gate"
        return scored

    scored["pass"] = True
    return scored


def pick_best(candidates: list[dict]) -> list[dict]:
    best: dict[tuple[str, str], dict] = {}
    for row in candidates:
        key = (str(row["event_ticker"]), str(row["side"]))
        current = best.get(key)
        if current is None:
            best[key] = row
            continue
        challenger = (row.get("edge", -1e9), row.get("xgb", 0.0), -row.get("spread", 1.0))
        incumbent = (current.get("edge", -1e9), current.get("xgb", 0.0), -current.get("spread", 1.0))
        if challenger > incumbent:
            best[key] = row
    return list(best.values())


def payload_from_signal(row: dict, scanned_at: datetime) -> dict:
    return {
        "source": "github_actions_watcher",
        "series": row["series"],
        "event_ticker": row["event_ticker"],
        "horizon": row["horizon"],
        "ticker": row["ticker"],
        "strike": row["strike"],
        "side": row["side"],
        "signal": row["signal"],
        "yes_bid": row["yes_bid"],
        "yes_ask": row["yes_ask"],
        "no_ask": row["no_ask"],
        "entry": row["entry"],
        "bs_fair": row["bs_fair"],
        "bs_fair_yes": row["bs_fair_yes"],
        "edge": row["edge"],
        "spread": row["spread"],
        "xgb": row["xgb"],
        "volume": row["volume"],
        "hours_to_expiry": row["hours_to_expiry"],
        "close_time_cot": row["close_time_cot"],
        "spot": row["spot"],
        "scanned_at_cot": to_cot_iso(scanned_at),
    }


def scan_series(spec: dict, artifacts: dict, now: datetime) -> dict:
    series = spec["series"]
    LOG.info("Scanning %s", series)
    markets = fetch_open_markets(series)
    spot, feats, source = fetch_spot_and_features(spec["product"], spec["yf"])
    LOG.info(
        "%s spot=%.4f source=%s markets=%d ret_1d=%.4f vol_7d=%.5f rsi=%.1f",
        series,
        spot,
        source,
        len(markets),
        feats.get("ret_1d", 0.0),
        feats.get("vol_7d", 0.0),
        feats.get("rsi", 0.0),
    )

    scored_rows: list[dict] = []
    horizon_counts = {"hourly": 0, "daily": 0}
    reject_counts: dict[str, int] = {}
    for market in markets:
        row = score_market(
            market,
            series=series,
            spot=spot,
            feats=feats,
            artifacts=artifacts,
            now=now,
        )
        if row is None:
            continue
        horizon_counts[row["horizon"]] = horizon_counts.get(row["horizon"], 0) + 1
        scored_rows.append(row)
        if row.get("pass"):
            reject_counts["pass"] = reject_counts.get("pass", 0) + 1
        else:
            reason = row.get("reject") or "other"
            reject_counts[reason] = reject_counts.get(reason, 0) + 1

    passing = [r for r in scored_rows if r.get("pass")]
    selected = pick_best(passing)
    LOG.info(
        "%s scored=%d hourly=%d daily=%d passing=%d selected=%d rejects=%s",
        series,
        len(scored_rows),
        horizon_counts.get("hourly", 0),
        horizon_counts.get("daily", 0),
        len(passing),
        len(selected),
        reject_counts,
    )
    return {
        "series": series,
        "spot": spot,
        "source": source,
        "markets": len(markets),
        "scored": len(scored_rows),
        "hourly": horizon_counts.get("hourly", 0),
        "daily": horizon_counts.get("daily", 0),
        "passing": passing,
        "selected": selected,
        "rejects": reject_counts,
        "feats": feats,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only Kalshi signal watcher")
    parser.add_argument("--dry-run", action="store_true", help="Scan and print; do not POST")
    parser.add_argument(
        "--send-test",
        action="store_true",
        help='POST {"test": true, "source": "github_actions_watcher"}',
    )
    parser.add_argument("--state-file", default=DEFAULT_STATE_FILE)
    parser.add_argument("--artifacts", default=DEFAULT_ARTIFACTS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    logging.Formatter.converter = time.gmtime
    args = parse_args(argv)

    secret = os.environ.get("WEBHOOK_SIGNING_SECRET", "").strip()
    webhook_url = os.environ.get("WEBHOOK_URL", "").strip() or DEFAULT_WEBHOOK_URL
    dry_run = bool(args.dry_run)
    if not secret:
        LOG.warning("WEBHOOK_SIGNING_SECRET is unset; running in dry-run mode")
        dry_run = True

    if args.send_test:
        payload = {"test": True, "source": "github_actions_watcher"}
        if dry_run:
            LOG.info("Dry-run: would POST test payload to webhook")
            print(json.dumps({"mode": "dry-run", "test": True, "posted": False}))
            return 0
        post_webhook(webhook_url, secret, payload)
        print(json.dumps({"mode": "send-test", "posted": True}))
        return 0

    artifacts = load_artifacts(args.artifacts)
    now = utc_now()
    state = load_state(args.state_file)
    prune_state(state, time.time())

    summaries = []
    selected_all: list[dict] = []
    for spec in SERIES:
        summary = scan_series(spec, artifacts, now)
        summaries.append(summary)
        selected_all.extend(summary["selected"])

    to_send: list[dict] = []
    skipped_cooldown = 0
    now_ts = time.time()
    for row in selected_all:
        key = cooldown_key(str(row["event_ticker"]), str(row["side"]))
        if in_cooldown(state, key, now_ts):
            skipped_cooldown += 1
            LOG.info("Cooldown skip %s", key)
            continue
        to_send.append(row)

    posted = 0
    for row in to_send:
        payload = payload_from_signal(row, now)
        LOG.info(
            "Signal %s %s entry=%.3f fair=%.3f edge=%+.3f xgb=%.3f vol=%.0f hours=%.2f",
            payload["signal"],
            payload["ticker"],
            payload["entry"],
            payload["bs_fair"],
            payload["edge"],
            payload["xgb"],
            payload["volume"],
            payload["hours_to_expiry"],
        )
        if dry_run:
            continue
        post_webhook(webhook_url, secret, payload)
        state.setdefault("sent", {})[cooldown_key(row["event_ticker"], row["side"])] = now_ts
        posted += 1

    if not dry_run:
        save_state(args.state_file, state)

    report = {
        "mode": "dry-run" if dry_run else "live",
        "scanned_at_cot": to_cot_iso(now),
        "series": [
            {
                "series": s["series"],
                "spot": s["spot"],
                "price_source": s["source"],
                "markets": s["markets"],
                "scored": s["scored"],
                "hourly": s["hourly"],
                "daily": s["daily"],
                "passing": len(s["passing"]),
                "selected": [
                    {
                        "ticker": r["ticker"],
                        "side": r["side"],
                        "signal": r["signal"],
                        "entry": r["entry"],
                        "bs_fair": r["bs_fair"],
                        "edge": r["edge"],
                        "xgb": r["xgb"],
                        "horizon": r["horizon"],
                    }
                    for r in s["selected"]
                ],
                "rejects": s["rejects"],
            }
            for s in summaries
        ],
        "selected_total": len(selected_all),
        "cooldown_skipped": skipped_cooldown,
        "posted": posted,
        "would_send": len(to_send) if dry_run else posted,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if dry_run:
        LOG.info("Dry-run complete; no webhook POST performed")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        LOG.exception("Watcher failed: %s", exc)
        sys.exit(1)

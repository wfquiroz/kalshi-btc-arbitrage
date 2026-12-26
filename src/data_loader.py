import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from assets import get_asset

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
DEFAULT_PARQUET = os.path.expanduser("~/Desktop/prediction-market-analysis/data/kalshi")
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "cache")
USER_AGENT = "kalshi-btc-arbitrage/1.1"


def parquet_root(path: str | None = None) -> str | None:
    root = path or os.environ.get("KALSHI_DATA_DIR") or DEFAULT_PARQUET
    if not root:
        return None
    root = os.path.expanduser(root)
    markets = os.path.join(root, "markets")
    trades = os.path.join(root, "trades")
    if os.path.isdir(markets) and os.path.isdir(trades):
        return root
    return None


def _parquet_files(folder: str) -> list[str]:
    if not os.path.isdir(folder):
        return []
    return sorted(
        os.path.join(folder, name)
        for name in os.listdir(folder)
        if name.endswith(".parquet")
    )


def _schema_columns(path: str) -> list[str]:
    import pyarrow.parquet as pq
    return list(pq.ParquetFile(path).schema.names)


def _pick_column(columns: list[str], candidates: list[str]) -> str | None:
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def _sql_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _yes_prob_from_price(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    # Kalshi dumps store either cents (1-99) or dollar probabilities (0-1).
    if vals.dropna().gt(1.0).any():
        return vals / 100.0
    return vals


def _ensure_cache():
    os.makedirs(CACHE_DIR, exist_ok=True)


def kalshi_get(path: str, params: dict | None = None, retries: int = 7) -> dict:
    query = f"?{urllib.parse.urlencode(params)}" if params else ""
    url = path if path.startswith("http") else f"{KALSHI_BASE}{path}{query}"
    last_err = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url, headers={"Accept": "application/json", "User-Agent": USER_AGENT}
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(min(2 ** attempt, 20))
                continue
            body = exc.read().decode()[:300]
            raise RuntimeError(f"Kalshi HTTP {exc.code} for {url}: {body}") from exc
        except Exception as exc:
            last_err = exc
            time.sleep(min(2 ** attempt, 12))
    raise RuntimeError(f"Kalshi request failed for {url}: {last_err}")


def _paginate(path: str, params: dict, key: str, max_pages: int = 400):
    cursor = None
    for page in range(max_pages):
        q = dict(params)
        if cursor:
            q["cursor"] = cursor
        data = kalshi_get(path, q)
        chunk = data.get(key) or []
        yield page, chunk
        cursor = data.get("cursor")
        if not cursor or not chunk:
            break
        time.sleep(0.04)


def _parse_ts(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    return pd.to_datetime(value, utc=True)


def _duration_hours(open_time, close_time) -> float:
    ot, ct = _parse_ts(open_time), _parse_ts(close_time)
    if pd.isna(ot) or pd.isna(ct):
        return np.nan
    return (ct - ot).total_seconds() / 3600.0


def _is_above_below(ticker: str) -> bool:
    return "-T" in str(ticker) and "-B" not in str(ticker).split("-T")[0][-2:]


def _strike_from_market(market: dict) -> float:
    if market.get("floor_strike") not in (None, ""):
        try:
            return float(market["floor_strike"])
        except (TypeError, ValueError):
            pass
    ticker = str(market.get("ticker") or "")
    if "-T" in ticker:
        try:
            return float(ticker.rsplit("-T", 1)[1])
        except ValueError:
            return np.nan
    return np.nan


def _volume(market: dict) -> float:
    for key in ("volume_fp", "volume"):
        if market.get(key) not in (None, ""):
            try:
                return float(market[key])
            except (TypeError, ValueError):
                continue
    return 0.0


def _keep_duration(kind: str, hours: float, horizon: str) -> bool:
    if not np.isfinite(hours):
        return False
    if kind == "crypto":
        if horizon == "daily":
            return 24.0 <= hours <= 26.0
        if horizon == "hourly":
            return 0.75 <= hours <= 1.25
        return (24.0 <= hours <= 26.0) or (0.75 <= hours <= 1.25)
    if kind == "index":
        return 12.0 <= hours <= 72.0
    if kind == "fx":
        return 0.75 <= hours <= 30.0
    return True


# Felipe's Mac archive schema is the primary path. Dynamic fallbacks remain.
MAC_MARKET_COLUMNS = [
    "ticker", "event_ticker", "market_type", "title", "yes_sub_title", "no_sub_title",
    "status", "yes_bid", "yes_ask", "no_bid", "no_ask", "last_price", "volume",
    "volume_24h", "open_interest", "result", "created_time", "open_time", "close_time",
    "_fetched_at",
]
MAC_TRADE_COLUMNS = [
    "trade_id", "ticker", "count", "yes_price", "no_price", "taker_side",
    "created_time", "_fetched_at",
]


def _strike_from_ticker(ticker: str) -> float:
    text = str(ticker)
    if "-T" not in text:
        return np.nan
    try:
        return float(text.rsplit("-T", 1)[1])
    except ValueError:
        return np.nan


def _read_market_file(path: str, series: str) -> pd.DataFrame:
    import duckdb

    cols = _schema_columns(path)
    ticker_col = _pick_column(cols, ["ticker", "market_ticker", "ticker_name"])
    if not ticker_col:
        return pd.DataFrame()
    result_col = _pick_column(cols, ["result", "market_result", "settlement_result"])
    open_col = _pick_column(cols, ["open_time", "open_ts", "created_time"])
    close_col = _pick_column(cols, ["close_time", "close_ts", "expiration_time", "settlement_time"])
    volume_col = _pick_column(cols, ["volume", "volume_fp", "dollar_volume"])
    series_col = _pick_column(cols, ["series_ticker", "series"])
    event_col = _pick_column(cols, ["event_ticker", "event"])
    last_col = _pick_column(cols, ["last_price", "last_price_dollars"])
    bid_col = _pick_column(cols, ["yes_bid", "yes_bid_dollars"])
    ask_col = _pick_column(cols, ["yes_ask", "yes_ask_dollars"])

    select = [f"{_sql_ident(ticker_col)} AS ticker"]
    select.append(f"{_sql_ident(result_col)} AS result" if result_col else "NULL AS result")
    select.append(f"{_sql_ident(open_col)} AS open_time" if open_col else "NULL AS open_time")
    select.append(f"{_sql_ident(close_col)} AS close_time" if close_col else "NULL AS close_time")
    select.append(f"{_sql_ident(volume_col)} AS volume" if volume_col else "NULL AS volume")
    select.append(f"{_sql_ident(series_col)} AS series_ticker" if series_col else "NULL AS series_ticker")
    select.append(f"{_sql_ident(event_col)} AS event_ticker" if event_col else "NULL AS event_ticker")
    select.append(f"{_sql_ident(last_col)} AS last_price" if last_col else "NULL AS last_price")
    select.append(f"{_sql_ident(bid_col)} AS yes_bid" if bid_col else "NULL AS yes_bid")
    select.append(f"{_sql_ident(ask_col)} AS yes_ask" if ask_col else "NULL AS yes_ask")

    where = [f"CAST({_sql_ident(ticker_col)} AS VARCHAR) LIKE '{series}-%'"]
    con = duckdb.connect()
    df = con.execute(
        f"SELECT {', '.join(select)} FROM read_parquet('{path}') WHERE {' AND '.join(where)}"
    ).df()
    return df


def _read_trade_file(path: str, series: str, tickers: set[str]) -> pd.DataFrame:
    import duckdb

    cols = _schema_columns(path)
    ticker_col = _pick_column(cols, ["ticker", "market_ticker", "ticker_name"])
    if not ticker_col:
        return pd.DataFrame()
    price_col = _pick_column(cols, ["yes_price", "yes_price_dollars", "price"])
    time_col = _pick_column(cols, ["created_time", "ts", "timestamp", "trade_time", "time"])
    count_col = _pick_column(cols, ["count", "count_fp", "size", "quantity"])
    if not price_col or not time_col:
        return pd.DataFrame()

    select = [
        f"{_sql_ident(ticker_col)} AS ticker",
        f"{_sql_ident(price_col)} AS yes_price",
        f"{_sql_ident(time_col)} AS created_time",
    ]
    if count_col:
        select.append(f"{_sql_ident(count_col)} AS count")
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT {', '.join(select)}
        FROM read_parquet('{path}')
        WHERE CAST({_sql_ident(ticker_col)} AS VARCHAR) LIKE '{series}-%'
        """
    ).df()
    if df.empty:
        return df
    if tickers:
        df = df[df["ticker"].isin(tickers)]
    return df


def load_parquet_dataset(series: str, data_dir: str | None = None) -> pd.DataFrame:
    asset = get_asset(series)
    root = parquet_root(data_dir)
    if not root:
        raise FileNotFoundError("Kalshi Parquet dump not found")

    market_frames = []
    for path in _parquet_files(os.path.join(root, "markets")):
        chunk = _read_market_file(path, series)
        if not chunk.empty:
            market_frames.append(chunk)
    if not market_frames:
        return pd.DataFrame()

    markets = pd.concat(market_frames, ignore_index=True)
    markets["ticker"] = markets["ticker"].astype(str)
    markets = markets.drop_duplicates("ticker", keep="last")
    markets = markets[markets["ticker"].str.contains("-T", regex=False)]
    markets = markets[~markets["ticker"].str.contains("-B", regex=False)]
    markets["result"] = markets["result"].astype(str).str.lower()
    markets = markets[markets["result"].isin(["yes", "no"])]
    markets["volume"] = pd.to_numeric(markets["volume"], errors="coerce").fillna(0.0)
    markets = markets[markets["volume"] >= 100]
    # Mac archive has no floor_strike; parse -T<strike> from the ticker.
    markets["strike"] = markets["ticker"].map(_strike_from_ticker)
    if markets.empty:
        return markets

    markets["duration_h"] = [
        _duration_hours(o, c) for o, c in zip(markets["open_time"], markets["close_time"])
    ]
    if asset["kind"] == "crypto":
        daily_mask = markets["duration_h"].apply(lambda h: _keep_duration("crypto", h, "daily"))
        daily = markets[daily_mask].copy()
        if len(daily) < 80:
            hourly_mask = markets["duration_h"].apply(lambda h: _keep_duration("crypto", h, "hourly"))
            markets = markets[hourly_mask | daily_mask].copy()
            markets["horizon"] = np.where(markets["duration_h"] <= 1.25, "hourly", "daily")
        else:
            markets = daily
            markets["horizon"] = "daily"
    else:
        markets = markets[markets["duration_h"].apply(lambda h: _keep_duration(asset["kind"], h, "any"))].copy()
        markets["horizon"] = "daily" if asset["kind"] == "index" else "fx"

    tickers = set(markets["ticker"].dropna().tolist())
    if not tickers:
        return markets.iloc[0:0]

    trade_frames = []
    trade_files = _parquet_files(os.path.join(root, "trades"))
    print(f"Scanning {len(trade_files):,} trade files for {series} by ticker prefix")
    for path in trade_files:
        chunk = _read_trade_file(path, series, tickers)
        if not chunk.empty:
            trade_frames.append(chunk)
    if not trade_frames:
        print(f"No Parquet trades matched {series}")
        return markets.iloc[0:0]

    trades = pd.concat(trade_frames, ignore_index=True)
    del trade_frames
    trades["created_time"] = pd.to_datetime(trades["created_time"], utc=True)
    trades["yes_prob"] = _yes_prob_from_price(trades["yes_price"])
    trades = trades.dropna(subset=["yes_prob", "created_time"])
    trades = trades.sort_values(["ticker", "created_time"])
    trades["rn_first"] = trades.groupby("ticker").cumcount() + 1
    trades["rn_last"] = trades.groupby("ticker").cumcount(ascending=False) + 1
    entry = trades[trades["rn_first"] <= 3].groupby("ticker")["yes_prob"].mean().rename("entry_prob")
    exitp = trades[trades["rn_last"] <= 3].groupby("ticker")["yes_prob"].mean().rename("exit_prob")
    df = (markets.merge(entry.reset_index(), on="ticker", how="inner")
                 .merge(exitp.reset_index(), on="ticker", how="inner"))
    print(f"Parquet {series}: {len(df):,} markets with entry/exit trades")
    return _finalize_markets(df, source="parquet")


def _finalize_markets(df: pd.DataFrame, source: str) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["open_time"] = pd.to_datetime(out["open_time"], utc=True)
    out["close_time"] = pd.to_datetime(out["close_time"], utc=True)
    out["open_date"] = out["open_time"].dt.date
    out["resolved_yes"] = (out["result"] == "yes").astype(int)
    out = out[(out["entry_prob"] >= 0.10) & (out["entry_prob"] <= 0.90)]
    out = out[out["strike"].notna() & (out["strike"] > 0)]
    out["source"] = source
    out = out.sort_values("open_time").reset_index(drop=True)
    print(f"Final dataset: {len(out):,} markets  |  {out['open_date'].min()} to {out['open_date'].max()}  |  {source}")
    return out


def _row_from_market(m: dict) -> dict | None:
    ticker = m.get("ticker")
    if not ticker or "-T" not in ticker or "-B" in ticker:
        return None
    result = (m.get("result") or "").lower()
    if result not in ("yes", "no"):
        return None
    return {
        "ticker": ticker,
        "event_ticker": m.get("event_ticker"),
        "result": result,
        "open_time": m.get("open_time"),
        "close_time": m.get("close_time"),
        "volume": _volume(m),
        "strike": _strike_from_market(m),
        "duration_h": _duration_hours(m.get("open_time"), m.get("close_time")),
    }


def _market_rows_from_api(series: str) -> pd.DataFrame:
    asset = get_asset(series)
    _ensure_cache()
    cache_path = os.path.join(CACHE_DIR, f"{series}_markets.csv")
    if os.path.exists(cache_path) and (time.time() - os.path.getmtime(cache_path) < 6 * 3600):
        return pd.read_csv(cache_path)

    yahoo_floor = datetime.now(timezone.utc) - timedelta(days=728)
    daily_rows, hourly_rows, other_rows = [], [], []
    seen = set()

    def ingest(chunk):
        oldest = None
        for m in chunk:
            row = _row_from_market(m)
            if row is None or row["ticker"] in seen:
                continue
            seen.add(row["ticker"])
            ct = _parse_ts(row["close_time"])
            if pd.notna(ct):
                oldest = ct if oldest is None or ct < oldest else oldest
            hours = row["duration_h"]
            if asset["kind"] == "crypto":
                if _keep_duration("crypto", hours, "daily"):
                    daily_rows.append(row)
                elif _keep_duration("crypto", hours, "hourly") and row["volume"] >= 100:
                    hourly_rows.append(row)
            elif _keep_duration(asset["kind"], hours, "any"):
                other_rows.append(row)
        return oldest

    sources = [
        ("/markets", {"series_ticker": series, "status": "settled", "limit": 1000}),
        ("/historical/markets", {"series_ticker": series, "limit": 1000}),
    ]
    for path, params in sources:
        print(f"Paging {path} for {series}...")
        for page, chunk in _paginate(path, params, "markets", max_pages=250):
            oldest = ingest(chunk)
            if page % 10 == 0:
                print(f"  page {page}: kept daily={len(daily_rows)} hourly={len(hourly_rows)} other={len(other_rows)}")
            if oldest is not None and oldest.to_pydatetime() < yahoo_floor:
                print(f"  reached Yahoo hourly floor at {oldest}")
                break
            # Crypto daily sample is enough once we have a long liquid history.
            liquid_daily = sum(1 for r in daily_rows if r["volume"] >= 100)
            if asset["kind"] == "crypto" and liquid_daily >= 400 and page >= 5:
                print(f"  collected enough daily crypto markets ({liquid_daily} liquid)")
                break
            if asset["kind"] != "crypto" and len(other_rows) >= 800 and page >= 5:
                print(f"  collected enough {asset['kind']} markets ({len(other_rows)})")
                break

    if asset["kind"] == "crypto":
        liquid_daily = [r for r in daily_rows if r["volume"] >= 100]
        rows = liquid_daily if len(liquid_daily) >= 80 else (liquid_daily + hourly_rows)
    else:
        rows = [r for r in other_rows if r["volume"] >= 100]

    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(cache_path, index=False)
    print(f"Kept {len(df):,} candidate markets for {series}")
    return df


def _candle_entry_exit(ticker: str, open_time, close_time, historical: bool) -> tuple[float, float] | None:
    _ensure_cache()
    cache_path = os.path.join(CACHE_DIR, "candles", f"{ticker}.json")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if os.path.exists(cache_path):
        with open(cache_path) as fh:
            payload = json.load(fh)
    else:
        ot = int(_parse_ts(open_time).timestamp())
        ct = int(_parse_ts(close_time).timestamp())
        path = f"/historical/markets/{ticker}/candlesticks" if historical else f"/series/{ticker.split('-')[0]}/markets/{ticker}/candlesticks"
        try:
            payload = kalshi_get(path, {"start_ts": ot, "end_ts": max(ct, ot + 60), "period_interval": 60})
        except Exception:
            alt = f"/historical/markets/{ticker}/candlesticks" if not historical else f"/series/{ticker.split('-')[0]}/markets/{ticker}/candlesticks"
            try:
                payload = kalshi_get(alt, {"start_ts": ot, "end_ts": max(ct, ot + 60), "period_interval": 60})
            except Exception:
                payload = {"candlesticks": []}
        with open(cache_path, "w") as fh:
            json.dump(payload, fh)
        time.sleep(0.03)

    candles = payload.get("candlesticks") or []
    if not candles:
        return None

    def _num(val):
        if val in (None, ""):
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    def _px(candle, field):
        price = candle.get("price") or {}
        for key in (field, f"{field}_dollars"):
            val = _num(price.get(key))
            if val is not None:
                return val
        bid = candle.get("yes_bid") or {}
        ask = candle.get("yes_ask") or {}
        b = _num(bid.get(field) if bid.get(field) not in (None, "") else bid.get(f"{field}_dollars"))
        a = _num(ask.get(field) if ask.get(field) not in (None, "") else ask.get(f"{field}_dollars"))
        if b is not None and a is not None and (a > 0 or b > 0):
            return (b + a) / 2.0
        return b if b is not None else a

    entry = None
    for candle in candles:
        entry = _px(candle, "open")
        if entry is None:
            entry = _px(candle, "mean") or _px(candle, "close")
        if entry is not None:
            break
    exitp = None
    for candle in reversed(candles):
        exitp = _px(candle, "close")
        if exitp is None:
            exitp = _px(candle, "mean") or _px(candle, "open")
        if exitp is not None:
            break
    if entry is None or exitp is None:
        return None
    return float(entry), float(exitp)


def load_api_dataset(series: str, max_price_fetches: int = 2500) -> pd.DataFrame:
    asset = get_asset(series)
    markets = _market_rows_from_api(series)
    if markets.empty:
        print(f"No settled API markets for {series}")
        return markets

    if markets.empty:
        return markets
    markets = markets[markets["volume"] >= 100].copy()
    if markets.empty:
        print(f"No liquid settled API markets for {series}")
        return markets
    if asset["kind"] == "crypto":
        daily = markets[markets["duration_h"].apply(lambda h: _keep_duration("crypto", h, "daily"))]
        if len(daily) >= 80:
            markets = daily.copy()
            markets["horizon"] = "daily"
        else:
            markets = markets[markets["duration_h"].apply(lambda h: _keep_duration("crypto", h, "any"))].copy()
            markets["horizon"] = np.where(markets["duration_h"] <= 1.25, "hourly", "daily")
    else:
        markets = markets[markets["duration_h"].apply(lambda h: _keep_duration(asset["kind"], h, "any"))].copy()
        markets["horizon"] = "daily" if asset["kind"] == "index" else "fx"

    markets = markets.sort_values("open_time")
    if len(markets) > max_price_fetches:
        # Keep the most recent liquid contracts so the run finishes on this VM.
        markets = markets.iloc[-max_price_fetches:].copy()

    cutoff = datetime(2026, 11, 8, tzinfo=timezone.utc)
    entries, exits, keep_idx = [], [], []
    for idx, row in markets.iterrows():
        close_ts = _parse_ts(row["close_time"])
        historical = bool(pd.notna(close_ts) and close_ts.to_pydatetime() < cutoff)
        px = _candle_entry_exit(row["ticker"], row["open_time"], row["close_time"], historical)
        if px is None:
            continue
        entries.append(px[0])
        exits.append(px[1])
        keep_idx.append(idx)

    priced = markets.loc[keep_idx].copy()
    priced["entry_prob"] = entries
    priced["exit_prob"] = exits
    print(f"API priced {len(priced):,} / {len(markets):,} candidate markets for {series}")
    return _finalize_markets(priced, source="kalshi_api")


def load_dataset(
    series: str = "KXBTCD",
    data_dir: str | None = None,
    combine_api: bool = True,
) -> pd.DataFrame:
    frames = []
    root = parquet_root(data_dir)
    if root:
        print(f"Loading {series} from Parquet at {root}")
        try:
            pq = load_parquet_dataset(series, root)
            if pq is not None and not pq.empty:
                frames.append(pq)
            else:
                print(f"Parquet returned no rows for {series}")
        except Exception as exc:
            print(f"Parquet load failed for {series}: {exc}")
    else:
        print(f"No local Parquet dump for {series}")

    if combine_api:
        print(f"Loading recent Kalshi API markets for {series}")
        try:
            api = load_api_dataset(series)
            if api is not None and not api.empty:
                frames.append(api)
        except Exception as exc:
            print(f"Kalshi API load failed for {series}: {exc}")

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    # Keep the later source on ticker collisions so recent API rows win.
    df = df.drop_duplicates("ticker", keep="last")
    df = df.sort_values("open_time").reset_index(drop=True)
    sources = sorted({str(s) for s in df.get("source", pd.Series(dtype=str)).dropna().unique()})
    df["source"] = "+".join(sources) if sources else "unknown"
    print(f"Combined {series}: {len(df):,} markets from {df['source'].iloc[0]}")
    return df


def load_btc_dataset() -> pd.DataFrame:
    df = load_dataset("KXBTCD")
    print(f"Found {len(df):,} resolved BTC markets")
    return df


def load_hourly_prices(yahoo_ticker: str, start: str, end: str) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("pip install yfinance") from exc

    start_dt = pd.to_datetime(start).tz_localize(None) - timedelta(days=21)
    end_dt = pd.to_datetime(end).tz_localize(None) + timedelta(days=2)
    # Yahoo 1h history is limited to about 730 days.
    min_start = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=728)
    if start_dt < min_start:
        start_dt = min_start

    px = yf.download(
        yahoo_ticker,
        start=start_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        interval="1h",
        progress=False,
        auto_adjust=True,
    )
    if px is None or px.empty:
        px = yf.download(
            yahoo_ticker,
            start=start_dt.strftime("%Y-%m-%d"),
            end=end_dt.strftime("%Y-%m-%d"),
            interval="1d",
            progress=False,
            auto_adjust=True,
        )
        if px is None or px.empty:
            raise RuntimeError(f"Yahoo Finance returned no prices for {yahoo_ticker}")
        px = px.resample("1h").ffill()

    px.columns = [c[0].lower() if isinstance(c, tuple) else str(c).lower() for c in px.columns]
    px.index = pd.to_datetime(px.index, utc=True)
    px = px[~px.index.duplicated(keep="last")].sort_index()

    px["ret_1h"] = px["close"].pct_change(1)
    px["ret_24h"] = px["close"].pct_change(24)
    px["ret_72h"] = px["close"].pct_change(72)
    px["ret_168h"] = px["close"].pct_change(168)
    px["vol_24h"] = px["ret_1h"].rolling(24).std()
    px["vol_168h"] = px["ret_1h"].rolling(168).std()
    px["rsi"] = _rsi(px["close"], 14 * 24)

    print(f"{yahoo_ticker} hourly: {len(px):,} rows  |  {px.index[0].date()} to {px.index[-1].date()}")
    return px


def load_btc_hourly_prices(start: str = "2024-01-01", end: str = "2026-12-24") -> pd.DataFrame:
    return load_hourly_prices("BTC-USD", start, end)


def _rsi(series, window=336):
    d = series.diff()
    gain = d.clip(lower=0).rolling(window).mean()
    loss = (-d.clip(upper=0)).rolling(window).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def compute_fair_probability(btc_price, strike, vol_hourly, hours=25):
    """Black-Scholes binary probability that spot closes above strike."""
    from scipy.stats import norm
    if vol_hourly <= 0 or btc_price <= 0 or strike <= 0:
        return 0.5
    d = np.log(btc_price / strike) / (vol_hourly * np.sqrt(hours))
    return float(norm.cdf(d))


def fetch_open_markets(series: str, limit: int = 200) -> pd.DataFrame:
    data = kalshi_get("/markets", {"series_ticker": series, "status": "open", "limit": limit})
    rows = []
    for m in data.get("markets") or []:
        ticker = m.get("ticker") or ""
        if "-T" not in ticker or "-B" in ticker:
            continue
        yes_bid = m.get("yes_bid_dollars")
        yes_ask = m.get("yes_ask_dollars")
        last = m.get("last_price_dollars")
        mid = None
        try:
            if yes_bid not in (None, "") and yes_ask not in (None, ""):
                mid = (float(yes_bid) + float(yes_ask)) / 2.0
            elif last not in (None, ""):
                mid = float(last)
        except (TypeError, ValueError):
            mid = None
        rows.append({
            "ticker": ticker,
            "strike": _strike_from_market(m),
            "yes_mid": mid,
            "open_time": m.get("open_time"),
            "close_time": m.get("close_time"),
            "volume": _volume(m),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = load_btc_dataset()
    cols = [c for c in ["ticker", "strike", "entry_prob", "exit_prob", "resolved_yes", "open_date"] if c in df.columns]
    print(df[cols].head(10).to_string())

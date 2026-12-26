import pandas as pd
import numpy as np
from data_loader import compute_fair_probability

FEATURE_COLS = [
    "gap", "gap_abs", "gap_pct", "gap_vs_avg",
    "ret_1d", "ret_3d", "ret_7d",
    "vol_1d", "vol_7d", "rsi",
    "dist_pct", "abs_dist_pct",
    "btc_above_strike", "near_money",
    "momentum_score", "high_vol",
    "overbought", "oversold", "strong_trend",
    "hour_of_day", "day_of_week", "month",
    "rolling_win_rate",
]


def _asof_spot(spot: pd.DataFrame, ts) -> pd.Series:
    """Last spot bar at or before ts. Never uses a future bar."""
    idx = spot.index.searchsorted(ts, side="right") - 1
    if idx < 0:
        idx = 0
    if idx >= len(spot):
        idx = len(spot) - 1
    return spot.iloc[idx]


def build_features(markets: pd.DataFrame, spot: pd.DataFrame) -> tuple:
    df = markets.copy()

    spot_at_open = spot[["close", "ret_24h", "ret_72h", "ret_168h",
                         "vol_24h", "vol_168h", "rsi"]].copy()
    spot_at_open.columns = ["btc_price", "ret_1d", "ret_3d", "ret_7d",
                            "vol_1d", "vol_7d", "rsi"]

    df["open_time_utc"] = pd.to_datetime(df["open_time"], utc=True)
    df["close_time_utc"] = pd.to_datetime(df["close_time"], utc=True)
    joined = pd.DataFrame(
        [_asof_spot(spot_at_open, ts) for ts in df["open_time_utc"]],
        index=df.index,
    )
    df = pd.concat([df, joined], axis=1)
    # Index hourly history is session-only, so long windows can be NaN.
    for col, default in (
        ("ret_1d", 0.0), ("ret_3d", 0.0), ("ret_7d", 0.0),
        ("vol_1d", 0.01), ("vol_7d", 0.01), ("rsi", 50.0),
    ):
        df[col] = df[col].fillna(default)

    hours = (df["close_time_utc"] - df["open_time_utc"]).dt.total_seconds() / 3600.0
    df["horizon_hours"] = hours.clip(lower=1.0)

    df["fair_prob"] = df.apply(
        lambda r: compute_fair_probability(
            btc_price=r["btc_price"],
            strike=r["strike"],
            vol_hourly=r["vol_7d"] if pd.notna(r["vol_7d"]) else 0.035 / np.sqrt(24),
            hours=float(r["horizon_hours"]),
        ),
        axis=1,
    )

    df["gap"] = df["fair_prob"] - df["entry_prob"]
    df["gap_abs"] = df["gap"].abs()
    df["gap_pct"] = df["gap"] / (df["fair_prob"] + 1e-6)

    df["dist_to_strike"] = df["btc_price"] - df["strike"]
    df["dist_pct"] = df["dist_to_strike"] / df["strike"]
    df["abs_dist_pct"] = df["dist_pct"].abs()
    df["btc_above_strike"] = (df["btc_price"] > df["strike"]).astype(int)
    df["near_money"] = (df["abs_dist_pct"] < 0.02).astype(int)

    df["momentum_score"] = (
        df["ret_1d"].fillna(0) * 0.5 +
        df["ret_3d"].fillna(0) * 0.3 +
        df["ret_7d"].fillna(0) * 0.2
    )
    df["high_vol"] = (df["vol_7d"] > 0.04).astype(int)
    df["overbought"] = (df["rsi"] > 70).astype(int)
    df["oversold"] = (df["rsi"] < 30).astype(int)
    df["strong_trend"] = (df["momentum_score"].abs() > 0.03).astype(int)

    df["hour_of_day"] = df["open_time_utc"].dt.hour
    df["day_of_week"] = df["open_time_utc"].dt.dayofweek
    df["month"] = df["open_time_utc"].dt.month
    df["year"] = df["open_time_utc"].dt.year

    df = df.sort_values("open_time").reset_index(drop=True)

    df["rolling_win_rate"] = (
        df["resolved_yes"]
        .shift(1).rolling(50, min_periods=10).mean().fillna(0.5)
    )
    rolling_avg = df["gap_abs"].shift(1).rolling(50, min_periods=10).mean()
    expanding_avg = df["gap_abs"].shift(1).expanding(min_periods=1).mean()
    df["rolling_avg_gap"] = rolling_avg.fillna(expanding_avg).fillna(0.05)
    df["gap_vs_avg"] = df["gap_abs"] / (df["rolling_avg_gap"] + 1e-6)

    df["y_trade_profitable"] = (
        ((df["gap"] > 0) & (df["resolved_yes"] == 1)) |
        ((df["gap"] < 0) & (df["resolved_yes"] == 0))
    ).astype(int)

    df["y_convergence_pp"] = (df["exit_prob"] - df["entry_prob"]) * 100

    feature_cols = list(FEATURE_COLS)
    extra = [
        "y_trade_profitable", "y_convergence_pp",
        "entry_prob", "exit_prob", "fair_prob",
        "resolved_yes", "strike", "btc_price",
        "open_time", "close_time", "ticker", "horizon_hours",
    ]
    keep_cols = list(dict.fromkeys(feature_cols + extra))
    clean = df[keep_cols].dropna()
    if clean.columns.duplicated().any():
        clean = clean.loc[:, ~clean.columns.duplicated()]

    print(f"Feature matrix: {len(clean):,} rows x {len(feature_cols)} features")
    return clean, feature_cols


def get_X_y(df: pd.DataFrame, feature_cols: list, target: str = "y_trade_profitable") -> tuple:
    frame = df.loc[:, ~df.columns.duplicated()]
    keep = frame[feature_cols + [target]].dropna()
    X = keep[feature_cols].to_numpy()
    y = keep[target].to_numpy()
    if X.ndim != 2 or X.shape[1] != len(feature_cols):
        raise ValueError(
            f"Feature width mismatch: X has {X.shape[1] if X.ndim == 2 else X.shape} "
            f"columns, expected {len(feature_cols)}"
        )
    return X, y, feature_cols

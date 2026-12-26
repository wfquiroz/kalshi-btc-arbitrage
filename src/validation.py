"""Walk-forward OOS validation, calibration, bootstrap CIs, and trade verdicts."""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

from backtest import run_backtest, summarize_trades

MIN_OOS_TRADES = 20
MIN_SAMPLE = 200
N_BOOT = 1000
ECE_BINS = 10

VERDICT_CRITERIA = {
    "VALIDATED": (
        "OOS trades >= 20, fee-adjusted OOS P&L > 0, "
        "OOS AUC > 0.50 naive baseline, and OOS Brier < naive base-rate Brier."
    ),
    "PROMISING / THIN SAMPLE": (
        "Sample size < 200 or OOS trades < 20, but AUC > 0.50 or fee-adjusted P&L > 0."
    ),
    "NOT VALIDATED / DO NOT TRADE": (
        "Failed training, or enough sample that misses the VALIDATED bar."
    ),
}


def _xgb():
    return XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42, verbosity=0,
    )


def walk_forward_slices(n: int) -> list[tuple[int, int, int]]:
    """Return (train_end, test_start, test_end) expanding windows, time-ordered."""
    if n < 40:
        split = max(int(n * 0.7), 1)
        return [(split, split, n)] if split < n else []
    n_folds = 5 if n >= 100 else 3 if n >= 60 else 2
    min_train = max(30, n // (n_folds + 1))
    remaining = n - min_train
    fold_size = max(remaining // n_folds, 1)
    slices = []
    for i in range(n_folds):
        train_end = min_train + i * fold_size
        test_start = train_end
        test_end = n if i == n_folds - 1 else min(train_end + fold_size, n)
        if test_start < test_end and train_end >= 20:
            slices.append((train_end, test_start, test_end))
    return slices


def expected_calibration_error(y_true, y_prob, n_bins: int = ECE_BINS) -> tuple[float, pd.DataFrame]:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    n = max(len(y_true), 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if not mask.any():
            rows.append({"bin": i, "count": 0, "mean_pred": np.nan, "frac_pos": np.nan})
            continue
        mean_pred = float(y_prob[mask].mean())
        frac_pos = float(y_true[mask].mean())
        count = int(mask.sum())
        ece += abs(frac_pos - mean_pred) * (count / n)
        rows.append({"bin": i, "count": count, "mean_pred": mean_pred, "frac_pos": frac_pos})
    return float(ece), pd.DataFrame(rows)


def bootstrap_ci(values, n_boot: int = N_BOOT, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        sample = rng.choice(arr, size=arr.size, replace=True)
        stats.append(sample.mean())
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def plot_reliability(curve: pd.DataFrame, output_path: str, title: str):
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="#0F1117")
    ax.set_facecolor("#1A1D27")
    ax.plot([0, 1], [0, 1], ls="--", color="#E74C3C", label="Perfect calibration")
    valid = curve.dropna(subset=["mean_pred", "frac_pos"])
    if not valid.empty:
        ax.plot(valid["mean_pred"], valid["frac_pos"], marker="o", color="#00C48C", label="Walk-forward OOS")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability", color="#E8E8E8")
    ax.set_ylabel("Observed frequency", color="#E8E8E8")
    ax.set_title(title, color="#E8E8E8")
    ax.tick_params(colors="#E8E8E8")
    ax.legend(facecolor="#1A1D27", labelcolor="#E8E8E8")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, facecolor="#0F1117")
    plt.close(fig)


def verdict_for(sample_size: int, oos_trades: int, oos_pnl: float, auc: float, brier: float, naive_brier: float) -> str:
    thin = sample_size < MIN_SAMPLE or oos_trades < MIN_OOS_TRADES
    beats_auc = pd.notna(auc) and auc > 0.50
    beats_brier = pd.notna(brier) and pd.notna(naive_brier) and brier < naive_brier
    positive_pnl = pd.notna(oos_pnl) and oos_pnl > 0
    if (not thin) and oos_trades >= MIN_OOS_TRADES and positive_pnl and beats_auc and beats_brier:
        return "VALIDATED"
    if thin and (beats_auc or positive_pnl):
        return "PROMISING / THIN SAMPLE"
    return "NOT VALIDATED / DO NOT TRADE"


def run_walk_forward(df: pd.DataFrame, feature_cols: list[str], output_dir: str, series: str) -> dict:
    frame = df.sort_values("open_time").reset_index(drop=True)
    X = frame[feature_cols].to_numpy()
    y = frame["y_trade_profitable"].to_numpy()
    slices = walk_forward_slices(len(frame))
    oos_rows = []
    fold_rows = []
    trade_frames = []

    for fold, (train_end, test_start, test_end) in enumerate(slices, start=1):
        X_train, y_train = X[:train_end], y[:train_end]
        X_test, y_test = X[test_start:test_end], y[test_start:test_end]
        if len(np.unique(y_train)) < 2 or len(X_test) == 0:
            fold_rows.append({"fold": fold, "status": "skipped_single_class", "n_train": int(train_end), "n_test": int(len(X_test))})
            continue
        model = _xgb()
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        auc = float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) > 1 else np.nan
        brier = float(brier_score_loss(y_test, probs))
        base_rate = float(y_train.mean())
        naive_brier = float(brier_score_loss(y_test, np.full_like(probs, base_rate, dtype=float)))
        test_df = frame.iloc[test_start:test_end].copy()
        trades = run_backtest(
            df=test_df,
            model_probs=probs,
            feature_cols=feature_cols,
            threshold=0.55,
            position_size=100.0,
            transaction_cost=0.005,
        )
        stats = summarize_trades(trades, 100.0)
        if trades is not None and not trades.empty:
            trades = trades.copy()
            trades["fold"] = fold
            trade_frames.append(trades)
        fold_rows.append({
            "fold": fold,
            "status": "ok",
            "n_train": int(train_end),
            "n_test": int(len(X_test)),
            "auc": auc,
            "brier": brier,
            "naive_brier": naive_brier,
            "trades": stats["trades"],
            "win_rate": stats["win_rate"],
            "total_pnl": stats["total_pnl"],
        })
        for yt, yp in zip(y_test, probs):
            oos_rows.append({"y": int(yt), "p": float(yp), "fold": fold, "base_rate": base_rate})

    oos = pd.DataFrame(oos_rows)
    folds = pd.DataFrame(fold_rows)
    trades = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    folds.to_csv(os.path.join(output_dir, "walkforward.csv"), index=False)
    if not trades.empty:
        trades.to_csv(os.path.join(output_dir, "walkforward_trades.csv"), index=False)

    if oos.empty:
        result = {
            "series": series,
            "n_folds": 0,
            "oos_n": 0,
            "auc": np.nan,
            "brier": np.nan,
            "naive_brier": np.nan,
            "ece": np.nan,
            "oos_trades": 0,
            "oos_win_rate": np.nan,
            "oos_pnl": 0.0,
            "win_rate_ci": [np.nan, np.nan],
            "pnl_ci": [np.nan, np.nan],
            "thin_sample": True,
            "verdict": "NOT VALIDATED / DO NOT TRADE",
            "criteria": VERDICT_CRITERIA,
        }
    else:
        y_true = oos["y"].to_numpy()
        y_prob = oos["p"].to_numpy()
        auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else np.nan
        brier = float(brier_score_loss(y_true, y_prob))
        naive_brier = float(brier_score_loss(y_true, oos["base_rate"].to_numpy()))
        ece, curve = expected_calibration_error(y_true, y_prob)
        curve.to_csv(os.path.join(output_dir, "reliability.csv"), index=False)
        plot_reliability(curve, os.path.join(output_dir, "reliability.png"), f"{series} walk-forward reliability")
        oos_trades = int(len(trades))
        if oos_trades:
            win_mean, win_lo, win_hi = bootstrap_ci(trades["profitable"].to_numpy())
            pnl_mean, pnl_lo, pnl_hi = bootstrap_ci(trades["pnl"].to_numpy())
            oos_pnl = float(trades["pnl"].sum())
        else:
            win_mean = win_lo = win_hi = np.nan
            pnl_mean = pnl_lo = pnl_hi = np.nan
            oos_pnl = 0.0
        verdict = verdict_for(len(frame), oos_trades, oos_pnl, auc, brier, naive_brier)
        result = {
            "series": series,
            "n_folds": int(len(slices)),
            "oos_n": int(len(oos)),
            "auc": auc,
            "brier": brier,
            "naive_brier": naive_brier,
            "ece": ece,
            "oos_trades": oos_trades,
            "oos_win_rate": win_mean,
            "oos_pnl": oos_pnl,
            "win_rate_ci": [win_lo, win_hi],
            "pnl_ci": [pnl_lo, pnl_hi],
            "thin_sample": bool(len(frame) < MIN_SAMPLE or oos_trades < MIN_OOS_TRADES),
            "verdict": verdict,
            "criteria": VERDICT_CRITERIA,
        }

    with open(os.path.join(output_dir, "validation.json"), "w") as fh:
        json.dump(result, fh, indent=2, default=str)
    print(f"{series} validation: {result['verdict']}  AUC={result['auc']}  Brier={result['brier']}  OOS trades={result['oos_trades']}")
    return result

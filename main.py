import argparse
import json
import os
import shutil
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from assets import ASSET_ORDER, DEFAULT_ASSET, get_asset
from backtest import plot_backtest, run_backtest, summarize_trades
import exit_backtest
from exit_backtest import compare_exits_for_asset
from data_loader import load_dataset, load_hourly_prices, parquet_root
from validation import run_walk_forward
from features import build_features, get_X_y
from models import (
    plot_model_results,
    train_gap_regression,
    train_logistic,
    train_random_forest,
    train_test_split_temporal,
    train_xgboost,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "output")


def _asset_dir(series: str) -> str:
    path = os.path.join(OUTPUT_DIR, "assets", series)
    os.makedirs(path, exist_ok=True)
    return path


def run_asset(series: str, data_dir: str | None = None, combine_api: bool = True) -> dict:
    asset = get_asset(series)
    out_dir = _asset_dir(series)
    notes = []
    print(f"\n======== {series}  {asset['name']} ========")

    markets = load_dataset(series, data_dir=data_dir, combine_api=combine_api)
    if markets is None or markets.empty:
        notes.append("No settled markets after filters")
        metrics = {
            "series": series, "name": asset["name"], "yahoo": asset["yahoo"],
            "sample_size": 0, "status": "failed", "notes": notes,
            "verdict": "NOT VALIDATED / DO NOT TRADE",
        }
        with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
            json.dump(metrics, fh, indent=2)
        return metrics

    source = str(markets["source"].iloc[0]) if "source" in markets.columns else "unknown"
    horizon = markets["horizon"].mode().iloc[0] if "horizon" in markets.columns else "unknown"
    notes.append(f"source={source}")
    notes.append(f"horizon={horizon}")
    if source != "parquet":
        notes.append("Local Parquet dump not used; public Kalshi API fallback")

    start = str(markets["open_date"].min())
    end = str(markets["open_date"].max())
    try:
        spot = load_hourly_prices(asset["yahoo"], start=start, end=end)
    except Exception as exc:
        notes.append(f"Yahoo pull failed: {exc}")
        metrics = {
            "series": series, "name": asset["name"], "yahoo": asset["yahoo"],
            "sample_size": int(len(markets)), "status": "failed", "notes": notes,
        }
        with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
            json.dump(metrics, fh, indent=2)
        return metrics

    df, feature_cols = build_features(markets, spot)
    if len(df) < 40:
        notes.append(f"Thin feature sample: {len(df)} rows")
    if len(df) < 20:
        notes.append("Too few rows to train a temporal split")
        metrics = {
            "series": series, "name": asset["name"], "yahoo": asset["yahoo"],
            "sample_size": int(len(df)), "status": "thin", "notes": notes,
            "source": source, "horizon": horizon,
            "verdict": "NOT VALIDATED / DO NOT TRADE",
            "thin_sample": True,
        }
        with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
            json.dump(metrics, fh, indent=2)
        return metrics

    X, y_clf, _ = get_X_y(df, feature_cols, "y_trade_profitable")
    _, y_reg, _ = get_X_y(df, feature_cols, "y_convergence_pp")
    X_train, X_test, y_train_clf, y_test_clf = train_test_split_temporal(X, y_clf)
    _, _, y_train_reg, y_test_reg = train_test_split_temporal(X, y_reg)

    if len(set(y_train_clf)) < 2 or len(set(y_test_clf)) < 2:
        notes.append("Train or test split has a single class")

    lr_model, lr_scaler, auc_lr, probs_lr = train_logistic(
        X_train, y_train_clf, X_test, y_test_clf, feature_cols)
    rf_model, auc_rf, probs_rf, imp_rf = train_random_forest(
        X_train, y_train_clf, X_test, y_test_clf, feature_cols)
    xgb_model, auc_xgb, probs_xgb, imp_xgb = train_xgboost(
        X_train, y_train_clf, X_test, y_test_clf, feature_cols)
    train_gap_regression(X_train, y_train_reg, X_test, y_test_reg, feature_cols)

    if getattr(rf_model, "n_features_in_", None) != len(feature_cols):
        raise RuntimeError(
            f"{series} model expects {rf_model.n_features_in_} features, "
            f"feature_cols has {len(feature_cols)}"
        )

    plot_model_results(
        y_test_clf, probs_lr, probs_rf, probs_xgb,
        auc_lr, auc_rf, auc_xgb, imp_xgb, feature_cols,
        output_dir=out_dir,
        title=f"{asset['name']} Kalshi — Model Results",
    )

    trades = run_backtest(
        df=df,
        model_probs=probs_xgb,
        feature_cols=feature_cols,
        threshold=0.55,
        position_size=100.0,
        transaction_cost=0.005,
    )
    stats = summarize_trades(trades, 100.0)
    if trades is not None and not trades.empty:
        plot_backtest(
            trades,
            output_dir=out_dir,
            title=f"{asset['name']} Kalshi Strategy — Backtest Results",
        )
        trades.to_csv(os.path.join(out_dir, "trades_log.csv"), index=False)
    else:
        notes.append("Backtest produced no trades")

    artifacts = {
        "series": series,
        "asset": asset,
        "rf_model": rf_model,
        "xgb_model": xgb_model,
        "lr_model": lr_model,
        "lr_scaler": lr_scaler,
        "feature_cols": feature_cols,
        "auc_rf": auc_rf,
        "auc_xgb": auc_xgb,
        "auc_lr": auc_lr,
        "imp_rf": imp_rf,
        "imp_xgb": imp_xgb,
        "n_features": len(feature_cols),
        "sample_size": int(len(df)),
        "source": source,
        "horizon": horizon,
    }
    joblib.dump(artifacts, os.path.join(out_dir, "model_artifacts.joblib"))

    validation = run_walk_forward(df, feature_cols, out_dir, series)
    notes.append(f"verdict={validation['verdict']}")

    metrics = {
        "series": series,
        "name": asset["name"],
        "yahoo": asset["yahoo"],
        "sample_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "auc_lr": float(auc_lr),
        "auc_rf": float(auc_rf),
        "auc_xgb": float(auc_xgb),
        "auc": float(auc_xgb),
        "trades": stats["trades"],
        "win_rate": stats["win_rate"],
        "total_pnl": stats["total_pnl"],
        "sharpe": stats["sharpe"],
        "max_dd": stats["max_dd"],
        "source": source,
        "horizon": horizon,
        "n_features": len(feature_cols),
        "status": "ok" if stats["trades"] else "no_trades",
        "notes": notes,
        "thin_sample": bool(len(df) < 200 or stats["trades"] < 20 or validation.get("thin_sample")),
        "wf_folds": validation.get("n_folds"),
        "wf_auc": validation.get("auc"),
        "brier": validation.get("brier"),
        "naive_brier": validation.get("naive_brier"),
        "ece": validation.get("ece"),
        "oos_trades": validation.get("oos_trades"),
        "oos_win_rate": validation.get("oos_win_rate"),
        "oos_pnl": validation.get("oos_pnl"),
        "win_rate_ci_low": (validation.get("win_rate_ci") or [None, None])[0],
        "win_rate_ci_high": (validation.get("win_rate_ci") or [None, None])[1],
        "pnl_ci_low": (validation.get("pnl_ci") or [None, None])[0],
        "pnl_ci_high": (validation.get("pnl_ci") or [None, None])[1],
        "verdict": validation.get("verdict"),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)

    try:
        exit_summary = compare_exits_for_asset(series, asset["yahoo"])
        metrics["exit_note"] = exit_summary.get("note")
        metrics["exit_paths"] = exit_summary.get("paths_available")
        with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
            json.dump(metrics, fh, indent=2)
    except Exception as exc:
        notes.append(f"Exit comparison failed: {exc}")
        metrics["notes"] = notes
        with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
            json.dump(metrics, fh, indent=2)

    if series == DEFAULT_ASSET:
        for fname in ("model_artifacts.joblib", "trades_log.csv",
                      "backtest_results.png", "model_results.png"):
            src = os.path.join(out_dir, fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(OUTPUT_DIR, fname))

    print(f"Saved {series} outputs to {out_dir}")
    return metrics


def write_comparison(rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    cols = ["series", "name", "sample_size", "auc", "auc_rf", "auc_xgb",
            "trades", "win_rate", "total_pnl", "sharpe", "max_dd",
            "wf_auc", "brier", "ece", "oos_trades", "oos_pnl",
            "win_rate_ci_low", "win_rate_ci_high", "pnl_ci_low", "pnl_ci_high",
            "verdict", "source", "horizon", "status", "thin_sample"]
    for col in cols:
        if col not in table.columns:
            table[col] = pd.NA
    table = table[cols]
    table.to_csv(os.path.join(OUTPUT_DIR, "comparison.csv"), index=False)
    with open(os.path.join(OUTPUT_DIR, "comparison.json"), "w") as fh:
        json.dump(rows, fh, indent=2, default=str)
    print("\nCross-asset comparison")
    print(table.to_string(index=False))
    return table


def main():
    parser = argparse.ArgumentParser(description="Train per-asset Kalshi models")
    parser.add_argument("--asset", action="append", dest="assets",
                        help="Series ticker; repeatable. Default: all assets")
    parser.add_argument("--data-dir", default=None, help="Optional Kalshi Parquet root")
    parser.add_argument("--parquet-dir", default=None, help="Kalshi Parquet root with markets/ and trades/")
    parser.add_argument("--parquet-only", action="store_true",
                        help="Use Parquet only; do not combine with the live Kalshi API")
    parser.add_argument("--output-dir", default=None, help="Optional output directory")
    args = parser.parse_args()

    global OUTPUT_DIR
    if args.output_dir:
        OUTPUT_DIR = os.path.abspath(args.output_dir)
    exit_backtest.OUTPUT_DIR = OUTPUT_DIR
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    series_list = args.assets or ASSET_ORDER
    data_dir = args.parquet_dir or args.data_dir
    combine_api = not args.parquet_only
    if parquet_root(data_dir):
        print(f"Parquet dump found at {parquet_root(data_dir)}")
        if combine_api:
            print("Combining Parquet history with recent Kalshi API markets")
        else:
            print("Parquet-only mode: skipping live Kalshi API")
    else:
        print("Parquet dump not found; using Kalshi public API + Yahoo Finance")

    rows = []
    for series in series_list:
        try:
            rows.append(run_asset(series, data_dir=data_dir, combine_api=combine_api))
        except Exception as exc:
            print(f"{series} failed: {exc}")
            rows.append({
                "series": series,
                "name": get_asset(series)["name"],
                "sample_size": 0,
                "status": "failed",
                "notes": [str(exc)],
            })
    write_comparison(rows)
    print(f"Done. Output saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()

"""
app.py  —  Kalshi multi-asset Alpha  |  Streamlit Dashboard
Run with:  streamlit run app.py
BTC remains the default baseline.
"""

import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from assets import ASSET_ORDER, ASSETS, DEFAULT_ASSET, get_asset
from data_loader import compute_fair_probability, fetch_open_markets
from exits import live_exit_signal

st.set_page_config(
    page_title="Kalshi Multi-Asset Alpha",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .stApp { background-color: #0F1117; color: #E8E8E8; }
  section[data-testid="stSidebar"] { background-color: #1A1D27; }
  div[data-testid="metric-container"] {
      background: #1A1D27; border: 1px solid #2A2D3A;
      border-radius: 8px; padding: 14px 18px;
  }
  div[data-testid="metric-container"] label { color: #888A99 !important; font-size: 12px; }
  div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
      font-size: 28px; font-weight: 700;
  }
  .stTabs [data-baseweb="tab-list"] { background: #1A1D27; border-radius: 8px; gap: 4px; padding: 4px; }
  .stTabs [data-baseweb="tab"] { color: #888A99; border-radius: 6px; padding: 8px 22px; }
  .stTabs [aria-selected="true"] { background: #00C48C !important; color: #0F1117 !important; font-weight: 700; }
  h1, h2, h3 { color: #E8E8E8 !important; }
  .top-bar { height:4px; background:linear-gradient(90deg,#00C48C,#4A90D9); border-radius:2px; margin-bottom:20px; }
  .info-card { background:#1A1D27; border-left:3px solid #00C48C; padding:12px 16px; border-radius:4px; margin:8px 0; }
</style>
""", unsafe_allow_html=True)

ROOT = os.path.dirname(__file__)
OUTPUT_DIR = os.path.join(ROOT, "output")


def asset_output_dir(series: str) -> str:
    per = os.path.join(OUTPUT_DIR, "assets", series)
    if os.path.isdir(per):
        return per
    if series == DEFAULT_ASSET:
        return OUTPUT_DIR
    return per


@st.cache_resource(show_spinner="Loading model…")
def load_artifacts(series: str):
    path = os.path.join(asset_output_dir(series), "model_artifacts.joblib")
    if not os.path.exists(path) and series == DEFAULT_ASSET:
        path = os.path.join(OUTPUT_DIR, "model_artifacts.joblib")
    if not os.path.exists(path):
        return None
    arts = joblib.load(path)
    cols = arts.get("feature_cols") or []
    model = arts.get("rf_model")
    expected = getattr(model, "n_features_in_", None)
    if expected is not None and expected != len(cols):
        arts["_schema_error"] = (
            f"Saved model expects {expected} features but feature_cols lists {len(cols)}"
        )
    return arts


def _compute_features_from_series(closes: pd.Series):
    def _rsi(s, w=336):
        d = s.diff()
        g = d.clip(lower=0).rolling(w, min_periods=14).mean()
        l = (-d.clip(upper=0)).rolling(w, min_periods=14).mean()
        rs = g / l.replace(0, np.nan)
        return float((100 - 100 / (1 + rs)).iloc[-1])

    ret_1h = closes.pct_change(1)
    return {
        "ret_1d": float(closes.pct_change(24).iloc[-1]) if len(closes) > 24 else 0.0,
        "ret_3d": float(closes.pct_change(72).iloc[-1]) if len(closes) > 72 else 0.0,
        "ret_7d": float(closes.pct_change(168).iloc[-1]) if len(closes) > 168 else 0.0,
        "vol_1d": float(ret_1h.rolling(24).std().iloc[-1]) if len(closes) > 24 else 0.002,
        "vol_7d": float(ret_1h.rolling(168).std().iloc[-1]) if len(closes) > 168 else 0.002,
        "rsi": _rsi(closes) if len(closes) > 20 else 50.0,
    }


@st.cache_data(ttl=300, show_spinner="Fetching spot price…")
def fetch_spot(yahoo: str, short: str):
    try:
        px = yf.download(yahoo, period="30d", interval="1h", progress=False, auto_adjust=True)
        px.columns = [c[0].lower() if isinstance(c, tuple) else str(c).lower() for c in px.columns]
        if not px.empty and len(px) > 50:
            return float(px["close"].iloc[-1]), _compute_features_from_series(px["close"])
    except Exception:
        pass

    if short == "BTC":
        try:
            r = requests.get(
                "https://api.coingecko.com/api/v3/simple/price",
                params={"ids": "bitcoin", "vs_currencies": "usd"}, timeout=10,
            )
            price = float(r.json()["bitcoin"]["usd"])
            r2 = requests.get(
                "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart",
                params={"vs_currency": "usd", "days": "30", "interval": "hourly"}, timeout=15,
            )
            data = r2.json()
            if "prices" in data and len(data["prices"]) > 50:
                closes = pd.Series(
                    [p[1] for p in data["prices"]],
                    index=pd.to_datetime([p[0] for p in data["prices"]], unit="ms", utc=True),
                )
                return price, _compute_features_from_series(closes)
            return price, {"ret_1d": 0, "ret_3d": 0, "ret_7d": 0, "vol_1d": 0.002, "vol_7d": 0.002, "rsi": 50.0}
        except Exception:
            pass
        try:
            r = requests.get("https://api.binance.com/api/v3/ticker/price",
                             params={"symbol": "BTCUSDT"}, timeout=8)
            return float(r.json()["price"]), {"ret_1d": 0, "ret_3d": 0, "ret_7d": 0,
                                              "vol_1d": 0.002, "vol_7d": 0.002, "rsi": 50.0}
        except Exception:
            pass
    return None, {}


@st.cache_data(ttl=120, show_spinner="Fetching Kalshi markets…")
def load_open_markets(series: str):
    try:
        return fetch_open_markets(series)
    except Exception:
        return pd.DataFrame()


def make_feature_vector(spot, strike, feats, artifacts, entry_prob, hours):
    fp = compute_fair_probability(
        btc_price=spot, strike=strike,
        vol_hourly=feats.get("vol_7d", 0.035 / np.sqrt(24)),
        hours=hours,
    )
    gap = fp - entry_prob
    dist_pct = (spot - strike) / strike
    r1, r3, r7 = feats.get("ret_1d", 0), feats.get("ret_3d", 0), feats.get("ret_7d", 0)
    momentum = r1 * 0.5 + r3 * 0.3 + r7 * 0.2
    vol_7d = feats.get("vol_7d", 0.035 / np.sqrt(24))
    rsi_val = feats.get("rsi", 50.0)
    now = datetime.now(timezone.utc)
    vals = {
        "gap": gap, "gap_abs": abs(gap), "gap_pct": gap / (fp + 1e-6), "gap_vs_avg": 1.0,
        "ret_1d": r1, "ret_3d": r3, "ret_7d": r7,
        "vol_1d": feats.get("vol_1d", vol_7d), "vol_7d": vol_7d, "rsi": rsi_val,
        "dist_pct": dist_pct, "abs_dist_pct": abs(dist_pct),
        "btc_above_strike": int(spot > strike), "near_money": int(abs(dist_pct) < 0.02),
        "momentum_score": momentum, "high_vol": int(vol_7d > 0.04),
        "overbought": int(rsi_val > 70), "oversold": int(rsi_val < 30),
        "strong_trend": int(abs(momentum) > 0.03),
        "hour_of_day": now.hour, "day_of_week": now.weekday(), "month": now.month,
        "rolling_win_rate": 0.5,
    }
    cols = artifacts["feature_cols"]
    row = np.array([vals[c] for c in cols], dtype=float).reshape(1, -1)
    expected = getattr(artifacts.get("rf_model"), "n_features_in_", row.shape[1])
    if row.shape[1] != expected:
        raise ValueError(f"Live vector has {row.shape[1]} features; model expects {expected}")
    return row, fp, momentum, int(spot > strike), entry_prob


def fmt_price(asset, value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    prefix = asset["price_prefix"]
    if asset["kind"] == "fx":
        return f"{prefix}{value:,.4f}"
    if asset["short"] in ("DOGE", "XRP"):
        return f"{prefix}{value:,.4f}"
    if asset["kind"] == "index":
        return f"{value:,.2f}"
    return f"{prefix}{value:,.2f}"


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("### Asset")
series = st.sidebar.selectbox(
    "Market",
    ASSET_ORDER,
    index=ASSET_ORDER.index(DEFAULT_ASSET),
    format_func=lambda s: f"{ASSETS[s]['short']}  ·  {s}",
)
asset = get_asset(series)
st.sidebar.caption("BTC is the default baseline. Each asset uses its own model.")

st.markdown('<div class="top-bar"></div>', unsafe_allow_html=True)
st.markdown(f"## Kalshi {asset['name']} Alpha")
st.markdown(
    f"<span style='color:#888A99;font-size:14px;'>{series}  ·  Yahoo {asset['yahoo']}  ·  separate model, not pooled</span>",
    unsafe_allow_html=True,
)
st.divider()

artifacts = load_artifacts(series)
spot, feats = fetch_spot(asset["yahoo"], asset["short"])
open_mkts = load_open_markets(series)
artifacts_ok = artifacts is not None and not artifacts.get("_schema_error")
if artifacts and artifacts.get("_schema_error"):
    st.error(artifacts["_schema_error"] + ". Retrain with `python main.py --asset " + series + "`.")

tab1, tab2, tab3, tab4 = st.tabs([
    "Live Signal", "Backtest Results", "Model Performance", "Cross-Asset Comparison",
])

with tab1:
    if spot is None:
        st.error(f"Could not fetch {asset['yahoo']} from Yahoo Finance.")
    else:
        st.markdown("### Current Market Conditions")
        c1, c2, c3, c4, c5 = st.columns(5)
        ret1 = feats.get("ret_1d", 0)
        ret7 = feats.get("ret_7d", 0)
        rsi = feats.get("rsi", 50)
        vol7 = feats.get("vol_7d", 0)
        c1.metric(f"{asset['short']} Price", fmt_price(asset, spot))
        c2.metric("1-Day Return", f"{ret1*100:+.2f}%")
        c3.metric("7-Day Return", f"{ret7*100:+.2f}%")
        c4.metric("RSI", f"{rsi:.1f}")
        c5.metric("Vol (7d hourly)", f"{vol7*100:.3f}%")
        st.divider()

        default_strike = float(spot)
        default_entry = 0.50
        hours = float(asset["hours_default"])
        if open_mkts is not None and not open_mkts.empty and open_mkts["strike"].notna().any():
            open_mkts = open_mkts.dropna(subset=["strike"]).copy()
            open_mkts["dist"] = (open_mkts["strike"] - spot).abs()
            nearest = open_mkts.sort_values("dist").iloc[0]
            default_strike = float(nearest["strike"])
            if pd.notna(nearest.get("yes_mid")):
                default_entry = float(nearest["yes_mid"])
            try:
                ot = pd.to_datetime(nearest["open_time"], utc=True)
                ct = pd.to_datetime(nearest["close_time"], utc=True)
                hours = max((ct - ot).total_seconds() / 3600.0, 1.0)
            except Exception:
                pass

        st.markdown("### Generate Trade Signal")
        col_in1, col_in2, col_in3, col_in4 = st.columns([2, 1, 1, 1])
        with col_in1:
            strike_input = st.number_input(
                "Strike",
                min_value=float(asset["strike_min"]),
                max_value=float(asset["strike_max"]),
                value=float(np.clip(default_strike, asset["strike_min"], asset["strike_max"])),
                step=float(asset["strike_step"]),
            )
        with col_in2:
            entry_input = st.number_input("Kalshi YES price", 0.01, 0.99, float(np.clip(default_entry, 0.01, 0.99)), 0.01)
        with col_in3:
            threshold = st.slider("Signal Threshold", 0.50, 0.75, 0.55, 0.01)
        with col_in4:
            position_size = st.number_input("Contracts", 10, 10000, 100, 10)

        if artifacts_ok:
            fv, fair_prob, momentum_score, above_flag, entry_est = make_feature_vector(
                spot, strike_input, feats, artifacts, entry_input, hours
            )
            rf_prob = float(artifacts["rf_model"].predict_proba(fv)[0, 1])
            xgb_prob = float(artifacts["xgb_model"].predict_proba(fv)[0, 1])
            avg_prob = (rf_prob + xgb_prob) / 2
        else:
            vol_7d = feats.get("vol_7d", 0.035 / np.sqrt(24))
            fair_prob = compute_fair_probability(spot, strike_input, vol_7d, hours)
            momentum_score = feats.get("ret_1d", 0) * 0.5 + feats.get("ret_3d", 0) * 0.3 + feats.get("ret_7d", 0) * 0.2
            above_flag = int(spot > strike_input)
            entry_est = entry_input
            rf_prob = xgb_prob = avg_prob = None

        above = above_flag == 1
        mom_pos = momentum_score > 0
        if above and mom_pos:
            direction, rationale = "BUY YES", "Spot is above strike and momentum is positive."
        elif (not above) and (not mom_pos):
            direction, rationale = "BUY NO", "Spot is below strike and momentum is negative."
        else:
            direction, rationale = "SKIP", "Spot position and momentum conflict."

        entry_near = 0.38 <= entry_est <= 0.62
        if artifacts_ok:
            final_signal = direction if (direction != "SKIP" and avg_prob >= threshold and entry_near) else "SKIP"
        else:
            final_signal = direction if entry_near else "SKIP"

        color = {"BUY YES": "#00C48C", "BUY NO": "#E74C3C", "SKIP": "#888A99"}[final_signal]
        bg = {"BUY YES": "#0d3b2e", "BUY NO": "#3b1414", "SKIP": "#2a2d3a"}[final_signal]
        border = {"BUY YES": "#00C48C", "BUY NO": "#E74C3C", "SKIP": "#555555"}[final_signal]
        sig_col, detail_col = st.columns([1, 2])
        with sig_col:
            conf = f"Confidence: <b style='color:{color}'>{avg_prob:.1%}</b>" if artifacts_ok else "Rule-based signal"
            st.markdown(
                f"""<div style="background:{bg};border:2px solid {border};border-radius:12px;padding:24px 32px;text-align:center;">
                <div style="font-size:13px;color:#888A99;">MODEL SIGNAL</div>
                <div style="font-size:42px;font-weight:900;color:{color};">{final_signal}</div>
                <div style="font-size:13px;color:#888A99;margin-top:8px;">{conf}</div></div>""",
                unsafe_allow_html=True,
            )
        with detail_col:
            st.markdown("**Signal Breakdown**")
            if artifacts_ok:
                d1, d2 = st.columns(2)
                d1.metric("Random Forest", f"{rf_prob:.1%}")
                d2.metric("XGBoost", f"{xgb_prob:.1%}")
            st.markdown(
                f"""<div class="info-card"><b>Direction:</b> {rationale}<br>
                <b>Fair value:</b> {fair_prob:.1%} &nbsp;|&nbsp; <b>Kalshi YES:</b> {entry_est:.1%}
                &nbsp;|&nbsp; <b>Gap:</b> {(fair_prob - entry_est)*100:+.1f}pp</div>""",
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown("### Model-driven exit signal")
        st.caption("Scores an open position with `live_exit_signal`. This dashboard does not place orders.")
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            exit_side = st.selectbox("Open side", ["YES", "NO"])
        with e2:
            exit_entry = st.number_input("Entry price", 0.01, 0.99, float(np.clip(entry_input, 0.01, 0.99)), 0.01)
        with e3:
            exit_bid = st.number_input("YES bid", 0.00, 0.99, float(np.clip(entry_input - 0.01, 0.00, 0.99)), 0.01)
        with e4:
            exit_ask = st.number_input("YES ask", 0.01, 1.00, float(np.clip(entry_input + 0.01, 0.01, 1.00)), 0.01)
        if artifacts_ok and avg_prob is not None:
            exit_score = live_exit_signal(
                position={"buy_yes": exit_side == "YES", "entry_price": exit_entry, "contracts": position_size},
                market={"yes_bid": exit_bid, "yes_ask": exit_ask, "hours_left": hours},
                model_state={"p_model": avg_prob, "fair_prob": fair_prob, "gap": fair_prob - entry_input},
            )
            x1, x2, x3, x4 = st.columns(4)
            x1.metric("Exit action", exit_score["action"])
            x2.metric("p_win", f"{exit_score['p_win']:.1%}")
            x3.metric("Net bid", f"{exit_score['net_bid']:.3f}")
            x4.metric("Hold EV", f"{exit_score['hold_ev']:+.3f}")
            st.markdown(
                f"<div class='info-card'><b>Reason:</b> {exit_score['reason']} "
                f"({', '.join(exit_score['reasons']) or 'hold'})<br>"
                f"<b>Spread:</b> {exit_score['spread']:.3f} &nbsp;|&nbsp; "
                f"<b>Fee/contract:</b> {exit_score['fee_per_contract']:.3f}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("Model-driven exit needs a trained artifact for this asset.")

        st.divider()
        st.markdown("### Open Contract Scanner")
        if open_mkts is None or open_mkts.empty:
            st.info("No open Kalshi markets returned for this series.")
        else:
            rows = []
            scan = open_mkts.dropna(subset=["strike"]).copy()
            scan["dist"] = (scan["strike"] - spot).abs()
            for _, m in scan.sort_values("dist").head(15).iterrows():
                entry = float(m["yes_mid"]) if pd.notna(m.get("yes_mid")) else fair_prob
                try:
                    ot = pd.to_datetime(m["open_time"], utc=True)
                    ct = pd.to_datetime(m["close_time"], utc=True)
                    h = max((ct - ot).total_seconds() / 3600.0, 1.0)
                except Exception:
                    h = hours
                fp2 = compute_fair_probability(spot, float(m["strike"]), feats.get("vol_7d", 0.01), h)
                if artifacts_ok:
                    fv2, _, mom2, ab2, ep2 = make_feature_vector(
                        spot, float(m["strike"]), feats, artifacts, entry, h
                    )
                    ap = (float(artifacts["rf_model"].predict_proba(fv2)[0, 1]) +
                          float(artifacts["xgb_model"].predict_proba(fv2)[0, 1])) / 2
                else:
                    mom2 = momentum_score
                    ab2 = int(spot > float(m["strike"]))
                    ap = None
                    ep2 = entry
                if ab2 == 1 and mom2 > 0:
                    dir2 = "BUY YES"
                elif ab2 == 0 and mom2 < 0:
                    dir2 = "BUY NO"
                else:
                    dir2 = "SKIP"
                entry_ok = 0.38 <= ep2 <= 0.62
                sig2 = dir2 if (artifacts_ok and ap is not None and ap >= threshold and entry_ok and dir2 != "SKIP") or (
                    (not artifacts_ok) and entry_ok and dir2 != "SKIP"
                ) else "SKIP"
                rows.append({
                    "Ticker": m["ticker"],
                    "Strike": fmt_price(asset, float(m["strike"])),
                    "YES": f"{entry:.1%}",
                    "Fair": f"{fp2:.1%}",
                    "Gap pp": f"{(fp2 - entry)*100:+.1f}",
                    "Conf": f"{ap:.1%}" if ap is not None else "—",
                    "Signal": sig2,
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab2:
    st.markdown(f"### {asset['name']} out-of-sample backtest")
    trades_path = os.path.join(asset_output_dir(series), "trades_log.csv")
    if not os.path.exists(trades_path):
        st.warning(f"No trades_log.csv for {series}. Run `python main.py --asset {series}` first.")
    else:
        trades = pd.read_csv(trades_path)
        n_trades = len(trades)
        win_rate = trades["profitable"].mean()
        total_pnl = trades["pnl"].sum()
        avg_pnl = trades["pnl"].mean()
        weekly_ret = trades["pnl_pct"] / 100
        sharpe = (weekly_ret.mean() / weekly_ret.std()) * np.sqrt(52) if weekly_ret.std() > 0 else 0
        cum = trades["pnl"].cumsum()
        max_dd = (cum - cum.cummax()).min()
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Win Rate", f"{win_rate:.1%}")
        k2.metric("Total P&L", f"${total_pnl:,.2f}")
        k3.metric("Avg P&L/Trade", f"${avg_pnl:+.2f}")
        k4.metric("Sharpe Ratio", f"{sharpe:.2f}")
        k5.metric("Max Drawdown", f"${max_dd:,.2f}")
        chart_path = os.path.join(asset_output_dir(series), "backtest_results.png")
        if os.path.exists(chart_path):
            st.image(chart_path, use_container_width=True)
        st.dataframe(trades, use_container_width=True, hide_index=True)
        exit_cmp = os.path.join(asset_output_dir(series), "exit_comparison.csv")
        st.markdown("### Hold-to-settlement vs model-driven exit")
        if os.path.exists(exit_cmp):
            st.dataframe(pd.read_csv(exit_cmp), use_container_width=True, hide_index=True)
        else:
            st.info("Exit comparison not generated yet. Run `python -m exit_backtest` after training.")

with tab3:
    st.markdown(f"### {asset['name']} model performance")
    if artifacts_ok:
        c1, c2, c3 = st.columns(3)
        c1.metric("LR AUC", f"{artifacts['auc_lr']:.3f}")
        c2.metric("RF AUC", f"{artifacts['auc_rf']:.3f}")
        c3.metric("XGB AUC", f"{artifacts['auc_xgb']:.3f}")
        st.caption(f"Features: {artifacts.get('n_features', len(artifacts['feature_cols']))}  ·  sample {artifacts.get('sample_size', '—')}")
    model_chart = os.path.join(asset_output_dir(series), "model_results.png")
    if os.path.exists(model_chart):
        st.image(model_chart, use_container_width=True)
    else:
        st.info("Model chart not found. Run main.py for this asset.")
    if artifacts_ok and "imp_rf" in artifacts:
        imp = artifacts["imp_rf"].head(10).copy()
        st.dataframe(imp, use_container_width=True, hide_index=True)

    st.markdown("### Walk-forward validation")
    val_path = os.path.join(asset_output_dir(series), "validation.json")
    if os.path.exists(val_path):
        with open(val_path) as fh:
            val = json.load(fh)
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Verdict", val.get("verdict", "—"))
        v2.metric("Walk-forward AUC", f"{val['auc']:.3f}" if val.get("auc") is not None else "—")
        v3.metric("Brier", f"{val['brier']:.3f}" if val.get("brier") is not None else "—")
        v4.metric("ECE", f"{val['ece']:.3f}" if val.get("ece") is not None else "—")
        ci_w = val.get("win_rate_ci") or [None, None]
        ci_p = val.get("pnl_ci") or [None, None]
        st.caption(
            f"OOS trades {val.get('oos_trades', '—')}  ·  "
            f"win-rate 95% CI [{ci_w[0]}, {ci_w[1]}]  ·  "
            f"mean P&L 95% CI [{ci_p[0]}, {ci_p[1]}]"
        )
        rel = os.path.join(asset_output_dir(series), "reliability.png")
        if os.path.exists(rel):
            st.image(rel, use_container_width=True)
        wf = os.path.join(asset_output_dir(series), "walkforward.csv")
        if os.path.exists(wf):
            st.dataframe(pd.read_csv(wf), use_container_width=True, hide_index=True)
        criteria = val.get("criteria") or {}
        if criteria:
            st.markdown("**Verdict criteria**")
            for name, text in criteria.items():
                st.write(f"- **{name}**: {text}")
    else:
        st.info("No validation.json yet. Run `python main.py` to generate walk-forward metrics.")

with tab4:
    st.markdown("### Cross-asset comparison")
    cmp_path = os.path.join(OUTPUT_DIR, "comparison.csv")
    if not os.path.exists(cmp_path):
        st.warning("No comparison.csv yet. Run `python main.py` to train every asset.")
    else:
        cmp = pd.read_csv(cmp_path)
        show = cmp.copy()
        if "win_rate" in show.columns:
            show["win_rate"] = show["win_rate"].apply(lambda x: f"{x:.1%}" if pd.notna(x) else "—")
        if "auc" in show.columns:
            show["auc"] = show["auc"].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "—")
        if "wf_auc" in show.columns:
            show["wf_auc"] = show["wf_auc"].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "—")
        if "brier" in show.columns:
            show["brier"] = show["brier"].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "—")
        st.dataframe(show, use_container_width=True, hide_index=True)
        if "verdict" in cmp.columns:
            st.markdown("### Validation verdicts")
            st.dataframe(cmp[["series", "name", "sample_size", "verdict", "wf_auc", "brier", "oos_trades", "oos_pnl"]],
                         use_container_width=True, hide_index=True)
        exit_all = os.path.join(OUTPUT_DIR, "exit_comparison.csv")
        if os.path.exists(exit_all):
            st.markdown("### Exit policy comparison")
            st.dataframe(pd.read_csv(exit_all), use_container_width=True, hide_index=True)
        thin = cmp[cmp.get("thin_sample") == True] if "thin_sample" in cmp.columns else pd.DataFrame()
        if not thin.empty:
            st.markdown(
                "<div class='info-card'>Thin samples are flagged. FX and XRP results should be treated as inconclusive until more settled history is available.</div>",
                unsafe_allow_html=True,
            )
        metrics_notes = []
        for s in ASSET_ORDER:
            mp = os.path.join(OUTPUT_DIR, "assets", s, "metrics.json")
            if os.path.exists(mp):
                with open(mp) as fh:
                    metrics_notes.append(json.load(fh))
        if metrics_notes:
            with st.expander("Run notes"):
                for row in metrics_notes:
                    st.write(f"**{row.get('series')}**: {row.get('notes')}")

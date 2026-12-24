"""Model-driven exit scoring for Kalshi binary positions.

Hold-to-settlement remains the baseline. These helpers decide whether an
open position should be sold early using the trained model, Black-Scholes
fair value, the live bid, Kalshi fees, and the bid-ask spread.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


DEFAULT_FEE_RATE = 0.07
DEFAULT_FLIP_THRESHOLD = 0.50
DEFAULT_CONFIDENCE = 0.55


def kalshi_taker_fee(price: float, contracts: float = 1.0, fee_rate: float = DEFAULT_FEE_RATE) -> float:
    """Kalshi taker fee in dollars: ceil to the cent of fee_rate * C * P * (1-P)."""
    p = min(max(float(price), 0.0), 1.0)
    raw = fee_rate * float(contracts) * p * (1.0 - p)
    return math.ceil(raw * 100.0 - 1e-12) / 100.0


def side_bid_ask(buy_yes: bool, yes_bid: float, yes_ask: float) -> tuple[float, float]:
    """Return (bid, ask) for the held side."""
    yes_bid = float(yes_bid)
    yes_ask = float(yes_ask)
    if buy_yes:
        return yes_bid, yes_ask
    return 1.0 - yes_ask, 1.0 - yes_bid


def net_exit_proceeds(buy_yes: bool, yes_bid: float, yes_ask: float,
                      contracts: float = 1.0, fee_rate: float = DEFAULT_FEE_RATE) -> dict:
    bid, ask = side_bid_ask(buy_yes, yes_bid, yes_ask)
    fee = kalshi_taker_fee(bid, contracts=1.0, fee_rate=fee_rate)
    net = bid - fee
    spread = max(ask - bid, 0.0)
    return {
        "bid": bid,
        "ask": ask,
        "spread": spread,
        "fee_per_contract": fee,
        "net_bid": net,
        "contracts": float(contracts),
    }


def implied_win_probability(p_model: float, gap: float, fair_prob: float, buy_yes: bool) -> float:
    """Map classifier P(gap-direction trade wins) onto the held side, then blend with BS fair."""
    p_model = float(np.clip(p_model, 0.0, 1.0))
    fair_prob = float(np.clip(fair_prob, 0.0, 1.0))
    p_yes_model = p_model if gap >= 0 else 1.0 - p_model
    p_yes = 0.5 * p_yes_model + 0.5 * fair_prob
    return p_yes if buy_yes else 1.0 - p_yes


def score_exit(
    *,
    buy_yes: bool,
    entry_price: float,
    yes_bid: float,
    yes_ask: float,
    p_model: float,
    fair_prob: float,
    gap: float,
    hours_left: float | None = None,
    contracts: float = 1.0,
    fee_rate: float = DEFAULT_FEE_RATE,
    flip_threshold: float = DEFAULT_FLIP_THRESHOLD,
    confidence_threshold: float = DEFAULT_CONFIDENCE,
    profit_lock_edge: float = 0.03,
) -> dict[str, Any]:
    """Score whether an open position should be sold.

    Rules, in priority order:
      1. EV / fair-value: sell if net exit bid >= p_win, or hold EV <= 0.
      2. Model-flip: sell if p_win drops below flip_threshold, or p_model
         drops below confidence_threshold while the position is no longer favored.
      3. Profit-lock / risk-off: sell if the trade is already in profit and
         either fair value no longer supports the side or p_win has faded.
    """
    proceeds = net_exit_proceeds(buy_yes, yes_bid, yes_ask, contracts, fee_rate)
    p_win = implied_win_probability(p_model, gap, fair_prob, buy_yes)
    fair_side = float(fair_prob) if buy_yes else 1.0 - float(fair_prob)
    net_bid = proceeds["net_bid"]
    hold_ev = p_win - net_bid
    unrealized = net_bid - float(entry_price)

    reasons = []
    ev_exit = net_bid >= p_win or hold_ev <= 0
    if ev_exit:
        reasons.append("ev_fair_value")

    model_flip = p_win < flip_threshold or (
        float(p_model) < confidence_threshold and p_win < confidence_threshold
    )
    if model_flip:
        reasons.append("model_flip")

    profit_lock = unrealized >= profit_lock_edge and (
        fair_side < 0.50 or p_win < confidence_threshold
    )
    risk_off = unrealized < 0 and p_win < flip_threshold and fair_side < 0.50
    if profit_lock:
        reasons.append("profit_lock")
    if risk_off:
        reasons.append("risk_off")

    should_exit = bool(reasons)
    primary = reasons[0] if reasons else "hold"
    return {
        "action": "SELL" if should_exit else "HOLD",
        "should_exit": should_exit,
        "reason": primary,
        "reasons": reasons,
        "p_model": float(p_model),
        "p_win": float(p_win),
        "fair_prob": float(fair_prob),
        "fair_side": float(fair_side),
        "entry_price": float(entry_price),
        "yes_bid": float(yes_bid),
        "yes_ask": float(yes_ask),
        "bid": proceeds["bid"],
        "ask": proceeds["ask"],
        "spread": proceeds["spread"],
        "fee_per_contract": proceeds["fee_per_contract"],
        "net_bid": float(net_bid),
        "hold_ev": float(hold_ev),
        "unrealized": float(unrealized),
        "hours_left": None if hours_left is None else float(hours_left),
        "buy_yes": bool(buy_yes),
        "contracts": float(contracts),
    }


def live_exit_signal(position: dict, market: dict, model_state: dict) -> dict:
    """Watcher-facing wrapper. Does not place orders.

    position: buy_yes, entry_price, contracts
    market: yes_bid, yes_ask, hours_left
    model_state: p_model, fair_prob, gap
    """
    return score_exit(
        buy_yes=bool(position["buy_yes"]),
        entry_price=float(position["entry_price"]),
        yes_bid=float(market["yes_bid"]),
        yes_ask=float(market["yes_ask"]),
        p_model=float(model_state["p_model"]),
        fair_prob=float(model_state["fair_prob"]),
        gap=float(model_state.get("gap", model_state["fair_prob"] - market.get("yes_mid", 0.5))),
        hours_left=market.get("hours_left"),
        contracts=float(position.get("contracts", 1.0)),
        fee_rate=float(model_state.get("fee_rate", DEFAULT_FEE_RATE)),
        flip_threshold=float(model_state.get("flip_threshold", DEFAULT_FLIP_THRESHOLD)),
        confidence_threshold=float(model_state.get("confidence_threshold", DEFAULT_CONFIDENCE)),
    )

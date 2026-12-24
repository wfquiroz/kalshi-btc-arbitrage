import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from exits import kalshi_taker_fee, live_exit_signal, score_exit


def test_fee_is_positive_inside_the_book():
    fee = kalshi_taker_fee(0.50, contracts=1.0)
    assert fee > 0
    assert kalshi_taker_fee(0.0) == 0
    assert kalshi_taker_fee(1.0) == 0


def test_ev_exit_when_bid_exceeds_win_probability():
    scored = score_exit(
        buy_yes=True,
        entry_price=0.45,
        yes_bid=0.80,
        yes_ask=0.82,
        p_model=0.55,
        fair_prob=0.60,
        gap=0.10,
    )
    assert scored["should_exit"] is True
    assert "ev_fair_value" in scored["reasons"]
    assert scored["action"] == "SELL"


def test_hold_when_edge_remains():
    scored = score_exit(
        buy_yes=True,
        entry_price=0.42,
        yes_bid=0.44,
        yes_ask=0.46,
        p_model=0.70,
        fair_prob=0.72,
        gap=0.20,
    )
    assert scored["action"] == "HOLD"
    assert scored["hold_ev"] > 0


def test_live_wrapper_matches_score_exit():
    scored = live_exit_signal(
        position={"buy_yes": False, "entry_price": 0.48, "contracts": 100},
        market={"yes_bid": 0.40, "yes_ask": 0.42, "hours_left": 6},
        model_state={"p_model": 0.40, "fair_prob": 0.35, "gap": -0.08},
    )
    assert scored["buy_yes"] is False
    assert "net_bid" in scored

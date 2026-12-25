from __future__ import annotations

from typing import Any


def apply_policy(decision: dict[str, Any]) -> dict[str, Any]:
    """
    Apply the currently validated V3 research rule.

    Important:
    - This is paper-trading logic only.
    - OPEN_SHORT requires futures/margin in real markets.
    - Real execution must remain disabled until out-of-sample and
      paper-trading validation are completed.
    """
    final_signal = str(decision.get("final_signal", "WAIT"))
    regime = str(decision.get("market_regime", "UNKNOWN"))
    judge_allows_trade = bool(decision.get("trade_allowed", False))

    if not judge_allows_trade:
        return {
            "policy_action": "WAIT",
            "policy_allowed": False,
            "reason": "The judge did not approve a trade.",
        }

    if regime != "TRENDING_DOWN":
        return {
            "policy_action": "WAIT",
            "policy_allowed": False,
            "reason": "V3 trades only during a confirmed downtrend.",
        }

    if final_signal != "SELL":
        return {
            "policy_action": "WAIT",
            "policy_allowed": False,
            "reason": "V3 requires a SELL signal during TRENDING_DOWN.",
        }

    trade_plan = decision.get("trade_plan")

    if not isinstance(trade_plan, dict):
        return {
            "policy_action": "WAIT",
            "policy_allowed": False,
            "reason": "The judge did not provide a valid short trade plan.",
        }

    return {
        "policy_action": "OPEN_SHORT",
        "policy_allowed": True,
        "reason": "SELL signal confirmed during TRENDING_DOWN.",
        "trade_plan": trade_plan,
    }

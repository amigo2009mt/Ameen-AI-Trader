import json
from datetime import datetime, timezone
from pathlib import Path

from run_all_agents import run_all_agents


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_FOLDER = PROJECT_ROOT / "Reports"
DECISION_FILE = REPORTS_FOLDER / "latest_judge_decision.json"

DIRECTIONAL_AGENTS = {
    "trend",
    "rsi",
    "volume",
    "macd",
    "support_resistance",
    "breakout",
    "candlestick",
}

DEFAULT_WEIGHTS = {
    "trend": 1.0,
    "rsi": 1.0,
    "volume": 1.0,
    "macd": 1.0,
    "support_resistance": 1.0,
    "breakout": 1.0,
    "candlestick": 1.0,
}


def index_results(results):
    return {
        result.get("agent"): result
        for result in results
        if result.get("agent")
    }


def get_decision_threshold(regime):
    if regime == "TRENDING_UP":
        return 0.20

    if regime == "TRENDING_DOWN":
        return 0.20

    if regime == "RANGE":
        return 0.24

    if regime == "TRANSITION":
        return 0.28

    return 0.25


def calculate_directional_vote(results_by_agent, weights):
    weighted_score_sum = 0.0
    total_weight = 0.0

    buy_weight = 0.0
    sell_weight = 0.0
    wait_weight = 0.0

    contributions = []

    for agent_name in DIRECTIONAL_AGENTS:
        result = results_by_agent.get(agent_name)

        if not result:
            continue

        if result.get("status") == "ERROR":
            continue

        score = result.get("score")

        if not isinstance(score, (int, float)):
            continue

        weight = weights.get(
            agent_name,
            DEFAULT_WEIGHTS.get(agent_name, 1.0),
        )

        contribution = score * weight

        weighted_score_sum += contribution
        total_weight += weight

        signal = result.get("signal", "WAIT")

        if signal == "BUY":
            buy_weight += weight * abs(score)
        elif signal == "SELL":
            sell_weight += weight * abs(score)
        else:
            wait_weight += weight

        contributions.append(
            {
                "agent": agent_name,
                "signal": signal,
                "score": round(score, 4),
                "weight": round(weight, 3),
                "contribution": round(contribution, 4),
            }
        )

    if total_weight <= 0:
        final_score = 0.0
    else:
        final_score = weighted_score_sum / total_weight

    directional_strength = buy_weight + sell_weight

    if directional_strength > 0:
        agreement = (
            max(buy_weight, sell_weight)
            / directional_strength
        )
    else:
        agreement = 0.0

    return {
        "final_score": final_score,
        "agreement": agreement,
        "buy_weight": buy_weight,
        "sell_weight": sell_weight,
        "wait_weight": wait_weight,
        "contributions": contributions,
    }


def select_trade_plan(final_signal, risk_result):
    if final_signal == "BUY":
        return risk_result.get("long_plan")

    if final_signal == "SELL":
        return risk_result.get("short_plan")

    return None


def make_final_decision(results):
    results_by_agent = index_results(results)

    regime_result = results_by_agent.get(
        "market_regime",
        {},
    )

    risk_result = results_by_agent.get(
        "risk",
        {},
    )

    volatility_result = results_by_agent.get(
        "volatility",
        {},
    )

    regime = regime_result.get(
        "regime",
        "UNKNOWN",
    )

    weights = DEFAULT_WEIGHTS.copy()

    regime_weights = regime_result.get(
        "recommended_weights",
        {},
    )

    if isinstance(regime_weights, dict):
        weights.update(regime_weights)

    vote = calculate_directional_vote(
        results_by_agent,
        weights,
    )

    final_score = vote["final_score"]
    agreement = vote["agreement"]

    threshold = get_decision_threshold(regime)

    risk_allowed = risk_result.get(
        "trade_allowed",
        False,
    )

    volatility_allowed = volatility_result.get(
        "trade_allowed",
        False,
    )

    reasons = []

    if not risk_allowed:
        final_signal = "WAIT"
        reasons.append(
            "Risk agent blocked new trades"
        )

    elif not volatility_allowed:
        final_signal = "WAIT"
        reasons.append(
            "Volatility agent blocked new trades"
        )

    elif agreement < 0.58:
        final_signal = "WAIT"
        reasons.append(
            "Directional agents do not agree strongly enough"
        )

    elif final_score >= threshold:
        final_signal = "BUY"
        reasons.append(
            "Weighted bullish score passed the required threshold"
        )

    elif final_score <= -threshold:
        final_signal = "SELL"
        reasons.append(
            "Weighted bearish score passed the required threshold"
        )

    else:
        final_signal = "WAIT"
        reasons.append(
            "Weighted score is not strong enough for a trade"
        )

    if regime == "TRANSITION":
        reasons.append(
            "Market regime is transitional, so stronger agreement is required"
        )

    elif regime == "RANGE":
        reasons.append(
            "Market is ranging, so RSI and support/resistance receive more weight"
        )

    elif regime in {
        "TRENDING_UP",
        "TRENDING_DOWN",
    }:
        reasons.append(
            "Market is trending, so trend, MACD and breakout receive more weight"
        )

    confidence = min(
        100.0,
        abs(final_score) * 100 * agreement,
    )

    if final_signal == "WAIT":
        confidence = min(confidence, 49.0)

    trade_plan = select_trade_plan(
        final_signal,
        risk_result,
    )

    position_multiplier = volatility_result.get(
        "position_size_multiplier",
        1.0,
    )

    if trade_plan is not None:
        adjusted_plan = trade_plan.copy()

        original_value = adjusted_plan.get(
            "position_value_usd",
            0.0,
        )

        original_btc = adjusted_plan.get(
            "position_size_btc",
            0.0,
        )

        adjusted_plan["position_value_usd"] = round(
            original_value * position_multiplier,
            2,
        )

        adjusted_plan["position_size_btc"] = round(
            original_btc * position_multiplier,
            6,
        )

        trade_plan = adjusted_plan

    return {
        "agent": "judge",
        "final_signal": final_signal,
        "confidence": round(confidence, 2),
        "final_score": round(final_score, 4),
        "required_threshold": threshold,
        "directional_agreement_percent": round(
            agreement * 100,
            2,
        ),
        "market_regime": regime,
        "risk_level": risk_result.get(
            "risk_level",
            "UNKNOWN",
        ),
        "volatility_level": volatility_result.get(
            "risk_level",
            "UNKNOWN",
        ),
        "trade_allowed": (
            final_signal in {"BUY", "SELL"}
            and risk_allowed
            and volatility_allowed
        ),
        "trade_plan": trade_plan,
        "buy_weight": round(
            vote["buy_weight"],
            4,
        ),
        "sell_weight": round(
            vote["sell_weight"],
            4,
        ),
        "wait_weight": round(
            vote["wait_weight"],
            4,
        ),
        "contributions": vote["contributions"],
        "reasons": reasons,
    }


def save_decision(decision, agent_results):
    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "decision": decision,
        "agent_results": agent_results,
    }

    with DECISION_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )


def print_decision(decision):
    print("\nFINAL JUDGE DECISION")
    print("=" * 60)

    print(
        f"Signal: {decision['final_signal']}"
    )

    print(
        f"Confidence: {decision['confidence']:.2f}%"
    )

    print(
        f"Score: {decision['final_score']:.4f}"
    )

    print(
        "Agreement: "
        f"{decision['directional_agreement_percent']:.2f}%"
    )

    print(
        f"Market regime: {decision['market_regime']}"
    )

    print(
        f"Risk level: {decision['risk_level']}"
    )

    print(
        "Trade allowed: "
        f"{decision['trade_allowed']}"
    )

    print("\nReasons:")

    for reason in decision["reasons"]:
        print(f"- {reason}")

    if decision["trade_plan"] is not None:
        print("\nTRADE PLAN")
        print("-" * 60)

        print(
            json.dumps(
                decision["trade_plan"],
                indent=4,
            )
        )


def main():
    agent_results = run_all_agents()

    decision = make_final_decision(
        agent_results
    )

    print_decision(decision)

    save_decision(
        decision,
        agent_results,
    )

    print(
        f"\nDecision saved to: {DECISION_FILE}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Judge agent error: {error}")
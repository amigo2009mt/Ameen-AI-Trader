import json
from datetime import datetime, timezone
from pathlib import Path

from agents import breakout_agent
from agents import candlestick_agent
from agents import macd_agent
from agents import market_regime_agent
from agents import risk_agent
from agents import rsi_agent
from agents import support_resistance_agent
from agents import trend_agent
from agents import volatility_agent
from agents import volume_agent


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_FOLDER = PROJECT_ROOT / "Reports"
REPORT_FILE = REPORTS_FOLDER / "latest_agents_result.json"


def run_safely(agent_name, function):
    try:
        return function()
    except Exception as error:
        return {
            "agent": agent_name,
            "status": "ERROR",
            "error": str(error),
        }


def run_all_agents():
    results = []

    results.append(
        run_safely(
            "trend",
            lambda: trend_agent.analyze_trend(
                trend_agent.load_latest_row()
            ),
        )
    )

    results.append(
        run_safely(
            "rsi",
            lambda: rsi_agent.analyze_rsi(
                rsi_agent.load_latest_row()
            ),
        )
    )

    results.append(
        run_safely(
            "volume",
            lambda: volume_agent.analyze_volume(
                volume_agent.load_latest_row()
            ),
        )
    )

    results.append(
        run_safely(
            "macd",
            lambda: macd_agent.analyze_macd(
                macd_agent.load_closing_prices()
            ),
        )
    )

    results.append(
        run_safely(
            "support_resistance",
            lambda: support_resistance_agent
            .analyze_support_resistance(
                support_resistance_agent.load_candles()
            ),
        )
    )

    results.append(
        run_safely(
            "volatility",
            lambda: volatility_agent.analyze_volatility(
                volatility_agent.load_candles()
            ),
        )
    )

    results.append(
        run_safely(
            "breakout",
            lambda: breakout_agent.analyze_breakout(
                breakout_agent.load_candles()
            ),
        )
    )

    results.append(
        run_safely(
            "candlestick",
            lambda: candlestick_agent.analyze_candlestick(
                candlestick_agent.load_candles()
            ),
        )
    )

    results.append(
        run_safely(
            "market_regime",
            lambda: market_regime_agent
            .analyze_market_regime(
                market_regime_agent.load_candles()
            ),
        )
    )

    results.append(
        run_safely(
            "risk",
            lambda: risk_agent.analyze_risk(
                risk_agent.load_candles()
            ),
        )
    )

    return results


def print_summary(results):
    print("\nALL AGENTS SUMMARY")
    print("=" * 65)

    for result in results:
        agent = result.get("agent", "unknown")

        decision = (
            result.get("signal")
            or result.get("regime")
            or result.get("risk_level")
            or result.get("status")
            or "UNKNOWN"
        )

        confidence = result.get("confidence")

        if confidence is None:
            print(f"{agent:<25} {decision}")
        else:
            print(
                f"{agent:<25} "
                f"{decision:<12} "
                f"{confidence:.2f}%"
            )


def save_report(results):
    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "agents": results,
    }

    with REPORT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print(f"\nReport saved to: {REPORT_FILE}")


def main():
    results = run_all_agents()
    print_summary(results)
    save_report(results)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Run-all-agents error: {error}")
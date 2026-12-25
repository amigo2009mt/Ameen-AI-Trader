
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
AI_FOLDER = PROJECT_ROOT / "AI"

if str(AI_FOLDER) not in sys.path:
    sys.path.insert(0, str(AI_FOLDER))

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
from judge_agent import make_final_decision


CANDLES_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"
REPORTS_FOLDER = PROJECT_ROOT / "Reports"
SUMMARY_FILE = REPORTS_FOLDER / "multi_agent_backtest_v2_summary.json"
TRADES_FILE = REPORTS_FOLDER / "multi_agent_backtest_v2_trades.csv"

INITIAL_CAPITAL = 10_000.0
FEE_RATE = 0.001
SLIPPAGE_RATE = 0.0002

MIN_HISTORY = 250
MAX_HISTORY = 1_000
CHECK_EVERY_HOURS = 6
MAX_HOLD_HOURS = 24

MAX_POSITION_PERCENT = 20.0
DEFAULT_RISK_PERCENT = 0.50


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_candles():
    candles = []

    with CANDLES_FILE.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for row_number, raw_row in enumerate(reader, start=2):
            row = {
                str(key).strip().lower(): value
                for key, value in raw_row.items()
            }

            open_price = safe_float(row.get("open"))
            high = safe_float(row.get("high"))
            low = safe_float(row.get("low"))
            close = safe_float(row.get("close"))

            volume = safe_float(row.get("volume"))

            if volume is None:
                volume = safe_float(row.get("base_volume"))

            if volume is None:
                volume = safe_float(row.get("quote_volume"))

            if volume is None:
                volume = 0.0

            timestamp = (
                row.get("timestamp")
                or row.get("datetime")
                or row.get("date")
                or row.get("time")
                or str(row_number - 2)
            )

            if None in {
                open_price,
                high,
                low,
                close,
            }:
                continue

            if min(
                open_price,
                high,
                low,
                close,
            ) <= 0:
                continue

            candles.append(
                {
                    "timestamp": timestamp,
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                }
            )

    if len(candles) < MIN_HISTORY + MAX_HOLD_HOURS + 2:
        raise ValueError("Not enough candle data")

    # آخر شمعة قد تكون ما زالت مفتوحة.
    return candles[:-1]


def average(values):
    return sum(values) / len(values)


def calculate_rsi(closes, period=14):
    recent = closes[-(period + 1):]
    gains = []
    losses = []

    for index in range(1, len(recent)):
        change = recent[index] - recent[index - 1]
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))

    average_gain = average(gains)
    average_loss = average(losses)

    if average_loss == 0:
        return 100.0

    relative_strength = average_gain / average_loss

    return 100 - (100 / (1 + relative_strength))


def calculate_return(closes, hours):
    old_price = closes[-(hours + 1)]
    new_price = closes[-1]

    return ((new_price - old_price) / old_price) * 100


def build_feature_row(history):
    closes = [
        candle["close"]
        for candle in history
    ]

    volumes = [
        candle["volume"]
        for candle in history
    ]

    sma_20 = average(closes[-20:])
    sma_50 = average(closes[-50:])
    sma_200 = average(closes[-200:])

    previous_volumes = [
        volume
        for volume in volumes[-25:-1]
        if volume > 0
    ]

    current_volume = volumes[-1]

    volume_ratio = None

    if previous_volumes and current_volume > 0:
        volume_ratio = (
            current_volume
            / average(previous_volumes)
        )

    volume_change = None

    if volumes[-7] > 0 and current_volume > 0:
        volume_change = (
            (current_volume - volumes[-7])
            / volumes[-7]
        ) * 100

    return {
        "sma_20_50_ratio": sma_20 / sma_50,
        "price_to_sma_200_ratio": (
            closes[-1] / sma_200
        ),
        "return_6h_percent": calculate_return(
            closes,
            6,
        ),
        "return_24h_percent": calculate_return(
            closes,
            24,
        ),
        "rsi_14": calculate_rsi(closes),
        "volume_ratio_24h": volume_ratio,
        "volume_change_6h_percent": volume_change,
    }


def run_system(history):
    feature_row = build_feature_row(history)

    closes = [
        candle["close"]
        for candle in history
    ]

    results = [
        trend_agent.analyze_trend(feature_row),
        rsi_agent.analyze_rsi(feature_row),
        volume_agent.analyze_volume(feature_row),
        macd_agent.analyze_macd(closes),
        support_resistance_agent
        .analyze_support_resistance(history),
        volatility_agent.analyze_volatility(history),
        breakout_agent.analyze_breakout(history),
        candlestick_agent.analyze_candlestick(
            history,
            ignore_last_open=False,
        ),
        market_regime_agent.analyze_market_regime(
            history
        ),
        risk_agent.analyze_risk(history),
    ]

    decision = make_final_decision(results)

    by_name = {
        result["agent"]: result
        for result in results
    }

    return (
        decision,
        by_name["risk"],
        by_name["volatility"],
    )


def main():
    candles = load_candles()
    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    capital = INITIAL_CAPITAL
    trades = []
    decisions_checked = 0
    errors = 0

    index = MIN_HISTORY

    while index < len(candles) - MAX_HOLD_HOURS - 1:
        history_start = max(
            0,
            index - MAX_HISTORY + 1,
        )

        history = candles[
            history_start:index + 1
        ]

        try:
            decision, risk_result, volatility_result = (
                run_system(history)
            )

            decisions_checked += 1

            if not decision.get("trade_allowed"):
                index += CHECK_EVERY_HOURS
                continue

            signal = decision.get("final_signal")
            plan = decision.get("trade_plan")

            regime = decision.get(
                "market_regime",
                "UNKNOWN",
            )

            # Trade only in clear directional markets.
            if regime not in {
                "TRENDING_UP",
                "TRENDING_DOWN",
            }:
                index += CHECK_EVERY_HOURS
                continue

            # In an uptrend, allow BUY decisions only.
            if (
                regime == "TRENDING_UP"
                and signal != "BUY"
            ):
                index += CHECK_EVERY_HOURS
                continue

            # In a downtrend, allow SELL decisions only.
            if (
                regime == "TRENDING_DOWN"
                and signal != "SELL"
            ):
                index += CHECK_EVERY_HOURS
                continue

            if (
                signal not in {"BUY", "SELL"}
                or not isinstance(plan, dict)
            ):
                index += CHECK_EVERY_HOURS
                continue

            reference_entry = safe_float(
                plan.get("entry_price")
            )

            reference_stop = safe_float(
                plan.get("stop_loss")
            )

            reference_target = safe_float(
                plan.get("take_profit")
            )

            if None in {
                reference_entry,
                reference_stop,
                reference_target,
            }:
                index += CHECK_EVERY_HOURS
                continue

            stop_percent = (
                abs(reference_entry - reference_stop)
                / reference_entry
            )

            target_percent = (
                abs(reference_target - reference_entry)
                / reference_entry
            )

            entry_index = index + 1
            entry_candle = candles[entry_index]

            if signal == "BUY":
                side = "LONG"
                entry_price = (
                    entry_candle["open"]
                    * (1 + SLIPPAGE_RATE)
                )
                stop_price = (
                    entry_price
                    * (1 - stop_percent)
                )
                target_price = (
                    entry_price
                    * (1 + target_percent)
                )
            else:
                side = "SHORT"
                entry_price = (
                    entry_candle["open"]
                    * (1 - SLIPPAGE_RATE)
                )
                stop_price = (
                    entry_price
                    * (1 + stop_percent)
                )
                target_price = (
                    entry_price
                    * (1 - target_percent)
                )

            risk_percent = safe_float(
                risk_result.get(
                    "recommended_risk_per_trade_percent"
                )
            )

            if risk_percent is None:
                risk_percent = DEFAULT_RISK_PERCENT

            size_multiplier = safe_float(
                volatility_result.get(
                    "position_size_multiplier"
                )
            )

            if size_multiplier is None:
                size_multiplier = 1.0

            stop_distance = abs(
                entry_price - stop_price
            )

            risk_budget = (
                capital * risk_percent / 100
            )

            quantity_by_risk = (
                risk_budget / stop_distance
            )

            maximum_position_value = (
                capital
                * MAX_POSITION_PERCENT
                / 100
                * size_multiplier
            )

            quantity_by_limit = (
                maximum_position_value
                / entry_price
            )

            quantity = min(
                quantity_by_risk,
                quantity_by_limit,
            )

            future_candles = candles[
                entry_index:
                entry_index + MAX_HOLD_HOURS
            ]

            exit_price = None
            exit_reason = None
            exit_index = (
                entry_index
                + len(future_candles)
                - 1
            )

            for offset, candle in enumerate(
                future_candles
            ):
                if side == "LONG":
                    stop_hit = (
                        candle["low"] <= stop_price
                    )

                    target_hit = (
                        candle["high"] >= target_price
                    )

                    # إذا لُمس الوقف والهدف بنفس الشمعة،
                    # نفترض الأسوأ: الوقف أولًا.
                    if stop_hit:
                        exit_price = (
                            stop_price
                            * (1 - SLIPPAGE_RATE)
                        )
                        exit_reason = "STOP_LOSS"

                    elif target_hit:
                        exit_price = (
                            target_price
                            * (1 - SLIPPAGE_RATE)
                        )
                        exit_reason = "TAKE_PROFIT"

                else:
                    stop_hit = (
                        candle["high"] >= stop_price
                    )

                    target_hit = (
                        candle["low"] <= target_price
                    )

                    if stop_hit:
                        exit_price = (
                            stop_price
                            * (1 + SLIPPAGE_RATE)
                        )
                        exit_reason = "STOP_LOSS"

                    elif target_hit:
                        exit_price = (
                            target_price
                            * (1 + SLIPPAGE_RATE)
                        )
                        exit_reason = "TAKE_PROFIT"

                if exit_price is not None:
                    exit_index = entry_index + offset
                    break

            if exit_price is None:
                final_candle = future_candles[-1]

                if side == "LONG":
                    exit_price = (
                        final_candle["close"]
                        * (1 - SLIPPAGE_RATE)
                    )
                else:
                    exit_price = (
                        final_candle["close"]
                        * (1 + SLIPPAGE_RATE)
                    )

                exit_reason = "TIME_EXIT"

            if side == "LONG":
                gross_pnl = (
                    exit_price - entry_price
                ) * quantity
            else:
                gross_pnl = (
                    entry_price - exit_price
                ) * quantity

            entry_fee = (
                entry_price
                * quantity
                * FEE_RATE
            )

            exit_fee = (
                exit_price
                * quantity
                * FEE_RATE
            )

            fees = entry_fee + exit_fee
            net_pnl = gross_pnl - fees
            capital += net_pnl

            trades.append(
                {
                    "side": side,
                    "signal_time": candles[
                        index
                    ]["timestamp"],
                    "entry_time": entry_candle[
                        "timestamp"
                    ],
                    "exit_time": candles[
                        exit_index
                    ]["timestamp"],
                    "entry_price": round(
                        entry_price,
                        2,
                    ),
                    "exit_price": round(
                        exit_price,
                        2,
                    ),
                    "stop_price": round(
                        stop_price,
                        2,
                    ),
                    "target_price": round(
                        target_price,
                        2,
                    ),
                    "quantity": round(
                        quantity,
                        8,
                    ),
                    "fees": round(fees, 2),
                    "net_pnl": round(
                        net_pnl,
                        2,
                    ),
                    "exit_reason": exit_reason,
                    "confidence": decision.get(
                        "confidence",
                        0.0,
                    ),
                    "market_regime": (
                        decision.get(
                            "market_regime",
                            "UNKNOWN",
                        )
                    ),
                }
            )

            index = exit_index + CHECK_EVERY_HOURS

        except Exception as error:
            errors += 1

            if errors <= 5:
                print(
                    f"Skipped "
                    f"{candles[index]['timestamp']}: "
                    f"{error}"
                )

            index += CHECK_EVERY_HOURS

    winners = [
        trade
        for trade in trades
        if trade["net_pnl"] > 0
    ]

    losses = [
        trade
        for trade in trades
        if trade["net_pnl"] < 0
    ]

    total_profit = sum(
        trade["net_pnl"]
        for trade in winners
    )

    total_loss = abs(
        sum(
            trade["net_pnl"]
            for trade in losses
        )
    )

    if total_loss > 0:
        profit_factor = total_profit / total_loss
    elif total_profit > 0:
        profit_factor = "Infinity"
    else:
        profit_factor = None

    strategy_return = (
        (capital - INITIAL_CAPITAL)
        / INITIAL_CAPITAL
    ) * 100

    buy_hold_return = (
        (
            candles[-1]["close"]
            - candles[MIN_HISTORY]["close"]
        )
        / candles[MIN_HISTORY]["close"]
    ) * 100

    total_trades = len(trades)

    win_rate = (
        len(winners) / total_trades * 100
        if total_trades > 0
        else 0.0
    )

    summary = {
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "initial_capital": INITIAL_CAPITAL,
        "final_capital": round(capital, 2),
        "strategy_return_percent": round(
            strategy_return,
            4,
        ),
        "buy_hold_return_percent": round(
            buy_hold_return,
            4,
        ),
        "total_trades": total_trades,
        "winning_trades": len(winners),
        "losing_trades": len(losses),
        "win_rate_percent": round(
            win_rate,
            4,
        ),
        "profit_factor": (
            round(profit_factor, 4)
            if isinstance(
                profit_factor,
                float,
            )
            else profit_factor
        ),
        "total_fees": round(
            sum(
                trade["fees"]
                for trade in trades
            ),
            2,
        ),
        "decisions_checked": decisions_checked,
        "errors_skipped": errors,
        "check_every_hours": CHECK_EVERY_HOURS,
        "max_hold_hours": MAX_HOLD_HOURS,
        "fee_rate_per_side": FEE_RATE,
        "slippage_rate_per_side": SLIPPAGE_RATE,
    }

    with SUMMARY_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    columns = [
        "side",
        "signal_time",
        "entry_time",
        "exit_time",
        "entry_price",
        "exit_price",
        "stop_price",
        "target_price",
        "quantity",
        "fees",
        "net_pnl",
        "exit_reason",
        "confidence",
        "market_regime",
    ]

    with TRADES_FILE.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns,
        )

        writer.writeheader()
        writer.writerows(trades)

    print("\nMULTI-AGENT BACKTEST RESULTS")
    print("=" * 60)
    print(f"Final capital: ${capital:.2f}")
    print(
        f"Strategy return: "
        f"{strategy_return:.2f}%"
    )
    print(
        f"Buy and hold: "
        f"{buy_hold_return:.2f}%"
    )
    print(f"Trades: {total_trades}")
    print(f"Win rate: {win_rate:.2f}%")
    print(f"Profit factor: {profit_factor}")
    print(
        f"Total fees: "
        f"${summary['total_fees']:.2f}"
    )
    print(
        f"Decisions checked: "
        f"{decisions_checked}"
    )
    print(f"Errors skipped: {errors}")
    print(f"\nSummary: {SUMMARY_FILE}")
    print(f"Trades: {TRADES_FILE}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"Multi-agent backtest error: {error}"
        )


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
SUMMARY_FILE = REPORTS_FOLDER / "multi_agent_backtest_v3_summary.json"
TRADES_FILE = REPORTS_FOLDER / "multi_agent_backtest_v3_trades.csv"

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
        by_name,
    )


META_DATASET_FILE = (
    REPORTS_FOLDER
    / "v3_meta_training_dataset.csv"
)

META_SUMMARY_FILE = (
    REPORTS_FOLDER
    / "v3_meta_training_summary.json"
)

META_MIN_NET_EDGE_PERCENT = 0.10

AGENT_NAMES = [
    "trend",
    "rsi",
    "volume",
    "macd",
    "support_resistance",
    "volatility",
    "breakout",
    "candlestick",
    "market_regime",
    "risk",
]


def first_present(mapping, keys, default=""):
    for key in keys:
        value = mapping.get(key)

        if value is not None:
            return value

    return default


def percentage_change(new_value, old_value):
    if old_value == 0:
        return 0.0

    return (
        (new_value - old_value)
        / old_value
    ) * 100.0


def net_direction_return_percent(
    side,
    entry_open,
    future_close,
):
    if side == "BUY":
        entry_price = (
            entry_open
            * (1 + SLIPPAGE_RATE)
        )
        exit_price = (
            future_close
            * (1 - SLIPPAGE_RATE)
        )
        gross = exit_price - entry_price

    elif side == "SELL":
        entry_price = (
            entry_open
            * (1 - SLIPPAGE_RATE)
        )
        exit_price = (
            future_close
            * (1 + SLIPPAGE_RATE)
        )
        gross = entry_price - exit_price

    else:
        return None

    fees = (
        entry_price * FEE_RATE
        + exit_price * FEE_RATE
    )

    return (
        (gross - fees)
        / entry_price
    ) * 100.0


def simulate_judge_plan(
    candles,
    signal_index,
    decision,
):
    signal = decision.get("final_signal")
    plan = decision.get("trade_plan")

    if (
        signal not in {"BUY", "SELL"}
        or not isinstance(plan, dict)
    ):
        return {
            "plan_available": False,
            "plan_side": "",
            "plan_entry_price": "",
            "plan_stop_price": "",
            "plan_target_price": "",
            "plan_exit_time": "",
            "plan_exit_price": "",
            "plan_exit_reason": "",
            "plan_net_return_percent": "",
            "plan_profitable_label": "",
        }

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
        return {
            "plan_available": False,
            "plan_side": signal,
            "plan_entry_price": "",
            "plan_stop_price": "",
            "plan_target_price": "",
            "plan_exit_time": "",
            "plan_exit_price": "",
            "plan_exit_reason": "",
            "plan_net_return_percent": "",
            "plan_profitable_label": "",
        }

    if reference_entry <= 0:
        return {
            "plan_available": False,
            "plan_side": signal,
            "plan_entry_price": "",
            "plan_stop_price": "",
            "plan_target_price": "",
            "plan_exit_time": "",
            "plan_exit_price": "",
            "plan_exit_reason": "",
            "plan_net_return_percent": "",
            "plan_profitable_label": "",
        }

    stop_percent = (
        abs(reference_entry - reference_stop)
        / reference_entry
    )
    target_percent = (
        abs(reference_target - reference_entry)
        / reference_entry
    )

    entry_index = signal_index + 1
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

            # Conservative rule: if both are touched,
            # assume the stop was reached first.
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
        gross_return = (
            exit_price - entry_price
        )
    else:
        gross_return = (
            entry_price - exit_price
        )

    fees = (
        entry_price * FEE_RATE
        + exit_price * FEE_RATE
    )

    net_return_percent = (
        (gross_return - fees)
        / entry_price
    ) * 100.0

    return {
        "plan_available": True,
        "plan_side": side,
        "plan_entry_price": round(
            entry_price,
            4,
        ),
        "plan_stop_price": round(
            stop_price,
            4,
        ),
        "plan_target_price": round(
            target_price,
            4,
        ),
        "plan_exit_time": candles[
            exit_index
        ]["timestamp"],
        "plan_exit_price": round(
            exit_price,
            4,
        ),
        "plan_exit_reason": exit_reason,
        "plan_net_return_percent": round(
            net_return_percent,
            6,
        ),
        "plan_profitable_label": (
            1
            if net_return_percent > 0
            else 0
        ),
    }


def flatten_agent_results(by_name):
    output = {}

    for agent_name in AGENT_NAMES:
        result = by_name.get(
            agent_name,
            {},
        )

        output[
            f"{agent_name}_signal"
        ] = first_present(
            result,
            (
                "signal",
                "final_signal",
            ),
        )

        output[
            f"{agent_name}_score"
        ] = first_present(
            result,
            (
                "score",
                "risk_score",
            ),
        )

        output[
            f"{agent_name}_confidence"
        ] = first_present(
            result,
            ("confidence",),
        )

        output[
            f"{agent_name}_state"
        ] = first_present(
            result,
            (
                "risk_level",
                "regime",
                "strategy_preference",
                "signal",
            ),
        )

        output[
            f"{agent_name}_trade_allowed"
        ] = first_present(
            result,
            ("trade_allowed",),
        )

    return output


def build_meta_row(
    candles,
    index,
    decision,
    by_name,
):
    history_start = max(
        0,
        index - MAX_HISTORY + 1,
    )

    history = candles[
        history_start:index + 1
    ]

    feature_row = build_feature_row(
        history
    )

    current_candle = candles[index]
    entry_candle = candles[index + 1]

    future_6 = candles[index + 6]
    future_12 = candles[index + 12]
    future_24 = candles[index + 24]

    buy_net_24 = (
        net_direction_return_percent(
            "BUY",
            entry_candle["open"],
            future_24["close"],
        )
    )

    sell_net_24 = (
        net_direction_return_percent(
            "SELL",
            entry_candle["open"],
            future_24["close"],
        )
    )

    if (
        buy_net_24
        >= META_MIN_NET_EDGE_PERCENT
        and buy_net_24 > sell_net_24
    ):
        best_action = "BUY"
    elif (
        sell_net_24
        >= META_MIN_NET_EDGE_PERCENT
        and sell_net_24 > buy_net_24
    ):
        best_action = "SELL"
    else:
        best_action = "WAIT"

    judge_signal = decision.get(
        "final_signal",
        "WAIT",
    )

    if judge_signal == "BUY":
        judge_net_24 = buy_net_24
    elif judge_signal == "SELL":
        judge_net_24 = sell_net_24
    else:
        judge_net_24 = None

    plan_result = simulate_judge_plan(
        candles,
        index,
        decision,
    )

    row = {
        "decision_number": "",
        "signal_index": index,
        "signal_time": current_candle[
            "timestamp"
        ],
        "entry_time": entry_candle[
            "timestamp"
        ],
        "current_close": round(
            current_candle["close"],
            6,
        ),
        "next_open": round(
            entry_candle["open"],
            6,
        ),
        "judge_final_signal": judge_signal,
        "judge_trade_allowed": decision.get(
            "trade_allowed",
            False,
        ),
        "judge_confidence": decision.get(
            "confidence",
            0.0,
        ),
        "judge_score": decision.get(
            "score",
            0.0,
        ),
        "judge_agreement": decision.get(
            "agreement",
            0.0,
        ),
        "judge_market_regime": decision.get(
            "market_regime",
            "UNKNOWN",
        ),
        "judge_risk_level": decision.get(
            "risk_level",
            "UNKNOWN",
        ),
        "v3_short_candidate": (
            decision.get(
                "trade_allowed",
                False,
            )
            and judge_signal == "SELL"
            and decision.get(
                "market_regime"
            ) == "TRENDING_DOWN"
        ),
        "judge_reasons_json": json.dumps(
            decision.get("reasons", []),
            ensure_ascii=False,
            default=str,
        ),
        "future_close_6h": round(
            future_6["close"],
            6,
        ),
        "future_close_12h": round(
            future_12["close"],
            6,
        ),
        "future_close_24h": round(
            future_24["close"],
            6,
        ),
        "future_return_6h_percent": round(
            percentage_change(
                future_6["close"],
                current_candle["close"],
            ),
            6,
        ),
        "future_return_12h_percent": round(
            percentage_change(
                future_12["close"],
                current_candle["close"],
            ),
            6,
        ),
        "future_return_24h_percent": round(
            percentage_change(
                future_24["close"],
                current_candle["close"],
            ),
            6,
        ),
        "buy_net_return_24h_percent": round(
            buy_net_24,
            6,
        ),
        "sell_net_return_24h_percent": round(
            sell_net_24,
            6,
        ),
        "best_action_24h": best_action,
        "judge_net_return_24h_percent": (
            round(judge_net_24, 6)
            if judge_net_24 is not None
            else ""
        ),
        "judge_direction_profitable_24h": (
            (
                1
                if judge_net_24 > 0
                else 0
            )
            if judge_net_24 is not None
            else ""
        ),
        **feature_row,
        **flatten_agent_results(by_name),
        **plan_result,
        "all_agents_json": json.dumps(
            by_name,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        ),
        "judge_decision_json": json.dumps(
            decision,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        ),
    }

    return row


def main():
    candles = load_candles()

    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []
    errors = 0

    index = MIN_HISTORY
    decision_number = 0

    while (
        index
        < len(candles)
        - MAX_HOLD_HOURS
        - 1
    ):
        history_start = max(
            0,
            index - MAX_HISTORY + 1,
        )

        history = candles[
            history_start:index + 1
        ]

        try:
            (
                decision,
                _risk_result,
                _volatility_result,
                by_name,
            ) = run_system(history)

            decision_number += 1

            row = build_meta_row(
                candles,
                index,
                decision,
                by_name,
            )

            row["decision_number"] = (
                decision_number
            )

            rows.append(row)

            if decision_number % 500 == 0:
                print(
                    f"Recorded "
                    f"{decision_number} decisions..."
                )

        except Exception as error:
            errors += 1

            if errors <= 10:
                print(
                    f"Skipped "
                    f"{candles[index]['timestamp']}: "
                    f"{error}"
                )

        index += CHECK_EVERY_HOURS

    if not rows:
        raise RuntimeError(
            "No meta-training rows were created"
        )

    with META_DATASET_FILE.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)

    directional_rows = [
        row
        for row in rows
        if row[
            "judge_direction_profitable_24h"
        ] != ""
    ]

    plan_rows = [
        row
        for row in rows
        if row["plan_available"]
    ]

    summary = {
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_system": (
            "backtest_multi_agent_system_v3"
        ),
        "rows_created": len(rows),
        "errors_skipped": errors,
        "check_every_hours": (
            CHECK_EVERY_HOURS
        ),
        "future_label_horizon_hours": 24,
        "minimum_best_action_edge_percent": (
            META_MIN_NET_EDGE_PERCENT
        ),
        "directional_judge_rows": len(
            directional_rows
        ),
        "judge_direction_profitable_rows": sum(
            int(
                row[
                    "judge_direction_profitable_24h"
                ]
            )
            for row in directional_rows
        ),
        "judge_plan_rows": len(plan_rows),
        "judge_plan_profitable_rows": sum(
            int(
                row[
                    "plan_profitable_label"
                ]
            )
            for row in plan_rows
        ),
        "v3_short_candidates": sum(
            1
            for row in rows
            if row["v3_short_candidate"]
        ),
        "best_action_counts": {
            action: sum(
                1
                for row in rows
                if row[
                    "best_action_24h"
                ] == action
            )
            for action in (
                "BUY",
                "SELL",
                "WAIT",
            )
        },
        "dataset_file": str(
            META_DATASET_FILE
        ),
        "important_note": (
            "Future labels are used only as training "
            "targets. They are never included in the "
            "agent inputs at decision time."
        ),
    }

    with META_SUMMARY_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    print(
        "\nV3 META-TRAINING DATASET"
    )
    print("=" * 68)
    print(
        f"Rows created: "
        f"{summary['rows_created']}"
    )
    print(
        f"Directional judge rows: "
        f"{summary['directional_judge_rows']}"
    )
    print(
        f"Judge plan rows: "
        f"{summary['judge_plan_rows']}"
    )
    print(
        f"V3 short candidates: "
        f"{summary['v3_short_candidates']}"
    )
    print(
        f"Errors skipped: "
        f"{summary['errors_skipped']}"
    )
    print(
        f"\nDataset: "
        f"{META_DATASET_FILE}"
    )
    print(
        f"Summary: "
        f"{META_SUMMARY_FILE}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"Meta-dataset generator error: "
            f"{error}"
        )
        raise

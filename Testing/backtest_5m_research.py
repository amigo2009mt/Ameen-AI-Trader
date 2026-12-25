from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "Data" / "btc_5m_candles.csv"
REPORTS_FOLDER = PROJECT_ROOT / "Reports"

SUMMARY_FILE = REPORTS_FOLDER / "btc_5m_research_summary.json"
TRADES_FILE = REPORTS_FOLDER / "btc_5m_research_trades.csv"
DECISIONS_FILE = REPORTS_FOLDER / "btc_5m_research_decisions.csv"

INITIAL_CAPITAL = 10_000.0
POSITION_VALUE_PERCENT = 20.0
FEE_RATE_PER_SIDE = 0.001
SLIPPAGE_RATE = 0.0002

EMA_FAST = 20
EMA_MEDIUM = 50
EMA_SLOW = 200
RSI_PERIOD = 14
ATR_PERIOD = 14
VOLUME_PERIOD = 20
BREAKOUT_PERIOD = 24

MIN_SCORE = 0.55
STOP_ATR = 1.40
TARGET_ATR = 2.00
MAX_HOLD_BARS = 24
COOLDOWN_BARS = 3

HOLDOUT_RATIO = 0.30


@dataclass
class Candle:
    time: str
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class Trade:
    section: str
    side: str
    entry_time: str
    exit_time: str
    entry_price: float
    exit_price: float
    stop_loss: float
    take_profit: float
    quantity_btc: float
    gross_pnl: float
    fees: float
    net_pnl: float
    exit_reason: str
    bars_held: int
    entry_score: float


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def load_candles() -> list[Candle]:
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"5m candle file not found: {DATA_FILE}"
        )

    candles: list[Candle] = []

    with DATA_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            candle = Candle(
                time=str(row.get("open_time_utc", "")),
                open=safe_float(row.get("open")),
                high=safe_float(row.get("high")),
                low=safe_float(row.get("low")),
                close=safe_float(row.get("close")),
                volume=safe_float(row.get("volume")),
            )

            if (
                candle.open > 0
                and candle.high > 0
                and candle.low > 0
                and candle.close > 0
                and candle.high >= max(
                    candle.open,
                    candle.close,
                )
                and candle.low <= min(
                    candle.open,
                    candle.close,
                )
            ):
                candles.append(candle)

    if len(candles) < 5000:
        raise ValueError(
            "Not enough 5m candles for research"
        )

    return candles


def ema(values: list[float], period: int) -> list[float]:
    alpha = 2 / (period + 1)
    result = [values[0]]

    for value in values[1:]:
        result.append(
            alpha * value
            + (1 - alpha) * result[-1]
        )

    return result


def rsi(values: list[float], period: int) -> list[float | None]:
    output: list[float | None] = [None] * len(values)

    if len(values) <= period:
        return output

    gains: list[float] = []
    losses: list[float] = []

    for index in range(1, period + 1):
        change = values[index] - values[index - 1]
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))

    average_gain = sum(gains) / period
    average_loss = sum(losses) / period

    def calculate_value() -> float:
        if average_loss == 0:
            return 100.0

        rs = average_gain / average_loss
        return 100 - (100 / (1 + rs))

    output[period] = calculate_value()

    for index in range(period + 1, len(values)):
        change = values[index] - values[index - 1]
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        average_gain = (
            average_gain * (period - 1) + gain
        ) / period

        average_loss = (
            average_loss * (period - 1) + loss
        ) / period

        output[index] = calculate_value()

    return output


def atr(candles: list[Candle], period: int) -> list[float | None]:
    output: list[float | None] = [None] * len(candles)
    true_ranges = [0.0]

    for index in range(1, len(candles)):
        current = candles[index]
        previous_close = candles[index - 1].close

        true_ranges.append(
            max(
                current.high - current.low,
                abs(current.high - previous_close),
                abs(current.low - previous_close),
            )
        )

    if len(candles) <= period:
        return output

    current_atr = sum(
        true_ranges[1:period + 1]
    ) / period

    output[period] = current_atr

    for index in range(period + 1, len(candles)):
        current_atr = (
            current_atr * (period - 1)
            + true_ranges[index]
        ) / period

        output[index] = current_atr

    return output


def rolling_mean(
    values: list[float],
    period: int,
) -> list[float | None]:
    output: list[float | None] = [None] * len(values)
    running = 0.0

    for index, value in enumerate(values):
        running += value

        if index >= period:
            running -= values[index - period]

        if index >= period - 1:
            output[index] = running / period

    return output


def rolling_high(
    values: list[float],
    period: int,
) -> list[float | None]:
    output: list[float | None] = [None] * len(values)

    for index in range(period, len(values)):
        output[index] = max(
            values[index - period:index]
        )

    return output


def rolling_low(
    values: list[float],
    period: int,
) -> list[float | None]:
    output: list[float | None] = [None] * len(values)

    for index in range(period, len(values)):
        output[index] = min(
            values[index - period:index]
        )

    return output


def build_indicators(candles: list[Candle]) -> dict[str, list[Any]]:
    closes = [candle.close for candle in candles]
    highs = [candle.high for candle in candles]
    lows = [candle.low for candle in candles]
    volumes = [candle.volume for candle in candles]

    ema20 = ema(closes, EMA_FAST)
    ema50 = ema(closes, EMA_MEDIUM)
    ema200 = ema(closes, EMA_SLOW)

    ema12 = ema(closes, 12)
    ema26 = ema(closes, 26)
    macd_line = [
        fast - slow
        for fast, slow in zip(ema12, ema26)
    ]
    macd_signal = ema(macd_line, 9)
    macd_histogram = [
        line - signal
        for line, signal in zip(
            macd_line,
            macd_signal,
        )
    ]

    return {
        "ema20": ema20,
        "ema50": ema50,
        "ema200": ema200,
        "rsi": rsi(closes, RSI_PERIOD),
        "atr": atr(candles, ATR_PERIOD),
        "volume_mean": rolling_mean(
            volumes,
            VOLUME_PERIOD,
        ),
        "breakout_high": rolling_high(
            highs,
            BREAKOUT_PERIOD,
        ),
        "breakout_low": rolling_low(
            lows,
            BREAKOUT_PERIOD,
        ),
        "macd_histogram": macd_histogram,
    }


def signal_at(
    index: int,
    candles: list[Candle],
    indicators: dict[str, list[Any]],
) -> dict[str, Any]:
    candle = candles[index]

    required = [
        indicators["rsi"][index],
        indicators["atr"][index],
        indicators["volume_mean"][index],
        indicators["breakout_high"][index],
        indicators["breakout_low"][index],
    ]

    if any(value is None for value in required):
        return {
            "signal": "WAIT",
            "score": 0.0,
            "regime": "UNKNOWN",
            "reasons": ["Indicators are not ready"],
        }

    ema20 = float(indicators["ema20"][index])
    ema50 = float(indicators["ema50"][index])
    ema200 = float(indicators["ema200"][index])
    rsi_value = float(indicators["rsi"][index])
    atr_value = float(indicators["atr"][index])
    volume_mean = float(
        indicators["volume_mean"][index]
    )
    breakout_high = float(
        indicators["breakout_high"][index]
    )
    breakout_low = float(
        indicators["breakout_low"][index]
    )
    histogram = float(
        indicators["macd_histogram"][index]
    )
    previous_histogram = float(
        indicators["macd_histogram"][index - 1]
    )

    trend_up = (
        ema20 > ema50 > ema200
        and candle.close > ema200
    )
    trend_down = (
        ema20 < ema50 < ema200
        and candle.close < ema200
    )

    if trend_up:
        regime = "TRENDING_UP"
    elif trend_down:
        regime = "TRENDING_DOWN"
    else:
        regime = "RANGE_OR_TRANSITION"

    volume_ratio = (
        candle.volume / volume_mean
        if volume_mean > 0
        else 0.0
    )

    score = 0.0
    reasons: list[str] = []

    if trend_up:
        score += 0.30
        reasons.append("EMA structure is bullish")
    elif trend_down:
        score -= 0.30
        reasons.append("EMA structure is bearish")

    if histogram > 0 and histogram > previous_histogram:
        score += 0.20
        reasons.append("MACD momentum is improving")
    elif histogram < 0 and histogram < previous_histogram:
        score -= 0.20
        reasons.append("MACD momentum is weakening")

    if rsi_value <= 30:
        score += 0.20
        reasons.append("RSI is oversold")
    elif rsi_value >= 70:
        score -= 0.20
        reasons.append("RSI is overbought")
    elif 52 <= rsi_value <= 65 and trend_up:
        score += 0.10
    elif 35 <= rsi_value <= 48 and trend_down:
        score -= 0.10

    if candle.close > breakout_high:
        score += 0.20
        reasons.append("Price closed above the 2-hour range")
    elif candle.close < breakout_low:
        score -= 0.20
        reasons.append("Price closed below the 2-hour range")

    if volume_ratio >= 1.30:
        if score > 0:
            score += 0.10
        elif score < 0:
            score -= 0.10

        reasons.append("The move has strong volume")

    atr_percent = (
        atr_value / candle.close
    ) * 100

    if atr_percent > 1.20:
        score *= 0.60
        reasons.append("Volatility is unusually high")

    score = max(-1.0, min(1.0, score))

    if score >= MIN_SCORE:
        signal = "BUY"
    elif score <= -MIN_SCORE:
        signal = "SELL"
    else:
        signal = "WAIT"

    return {
        "signal": signal,
        "score": round(score, 4),
        "regime": regime,
        "rsi": round(rsi_value, 2),
        "atr": round(atr_value, 4),
        "volume_ratio": round(volume_ratio, 3),
        "reasons": reasons,
    }


def close_trade(
    trade: dict[str, Any],
    candle: Candle,
    exit_price: float,
    exit_reason: str,
    bars_held: int,
) -> Trade:
    side = trade["side"]
    entry = trade["entry_price"]
    quantity = trade["quantity_btc"]

    if side == "LONG":
        exit_fill = exit_price * (
            1 - SLIPPAGE_RATE
        )
        gross = (exit_fill - entry) * quantity
    else:
        exit_fill = exit_price * (
            1 + SLIPPAGE_RATE
        )
        gross = (entry - exit_fill) * quantity

    entry_fee = (
        entry * quantity * FEE_RATE_PER_SIDE
    )
    exit_fee = (
        exit_fill * quantity * FEE_RATE_PER_SIDE
    )
    fees = entry_fee + exit_fee

    return Trade(
        section=trade["section"],
        side=side,
        entry_time=trade["entry_time"],
        exit_time=candle.time,
        entry_price=round(entry, 4),
        exit_price=round(exit_fill, 4),
        stop_loss=round(trade["stop_loss"], 4),
        take_profit=round(trade["take_profit"], 4),
        quantity_btc=round(quantity, 8),
        gross_pnl=round(gross, 4),
        fees=round(fees, 4),
        net_pnl=round(gross - fees, 4),
        exit_reason=exit_reason,
        bars_held=bars_held,
        entry_score=round(trade["entry_score"], 4),
    )


def run_section(
    name: str,
    candles: list[Candle],
    indicators: dict[str, list[Any]],
    start_index: int,
    end_index: int,
) -> dict[str, Any]:
    capital = INITIAL_CAPITAL
    peak = INITIAL_CAPITAL
    max_drawdown = 0.0

    open_trade: dict[str, Any] | None = None
    cooldown_until = -1
    trades: list[Trade] = []
    decisions: list[dict[str, Any]] = []

    warmup = max(
        EMA_SLOW,
        BREAKOUT_PERIOD,
        VOLUME_PERIOD,
    ) + 5

    start_index = max(start_index, warmup)

    for index in range(start_index, end_index):
        candle = candles[index]
        decision = signal_at(
            index,
            candles,
            indicators,
        )

        decisions.append(
            {
                "section": name,
                "time": candle.time,
                "close": round(candle.close, 4),
                **decision,
            }
        )

        if open_trade is not None:
            bars_held = index - open_trade["entry_index"]

            stop_hit = False
            target_hit = False

            if open_trade["side"] == "LONG":
                stop_hit = (
                    candle.low
                    <= open_trade["stop_loss"]
                )
                target_hit = (
                    candle.high
                    >= open_trade["take_profit"]
                )
            else:
                stop_hit = (
                    candle.high
                    >= open_trade["stop_loss"]
                )
                target_hit = (
                    candle.low
                    <= open_trade["take_profit"]
                )

            closed_trade: Trade | None = None

            # Conservative: stop first if both levels occur.
            if stop_hit:
                closed_trade = close_trade(
                    open_trade,
                    candle,
                    open_trade["stop_loss"],
                    "STOP_LOSS",
                    bars_held,
                )
            elif target_hit:
                closed_trade = close_trade(
                    open_trade,
                    candle,
                    open_trade["take_profit"],
                    "TAKE_PROFIT",
                    bars_held,
                )
            elif bars_held >= MAX_HOLD_BARS:
                closed_trade = close_trade(
                    open_trade,
                    candle,
                    candle.close,
                    "TIME_EXIT",
                    bars_held,
                )

            if closed_trade is not None:
                trades.append(closed_trade)
                capital += closed_trade.net_pnl
                peak = max(peak, capital)
                drawdown = (
                    (peak - capital) / peak
                ) * 100
                max_drawdown = max(
                    max_drawdown,
                    drawdown,
                )
                open_trade = None
                cooldown_until = (
                    index + COOLDOWN_BARS
                )

            continue

        if index < cooldown_until:
            continue

        signal = decision["signal"]

        if signal not in {"BUY", "SELL"}:
            continue

        atr_value = indicators["atr"][index]

        if atr_value is None:
            continue

        entry_open = candles[index + 1].open

        if signal == "BUY":
            entry_fill = entry_open * (
                1 + SLIPPAGE_RATE
            )
            stop_loss = (
                entry_fill - float(atr_value) * STOP_ATR
            )
            take_profit = (
                entry_fill + float(atr_value) * TARGET_ATR
            )
            side = "LONG"
        else:
            entry_fill = entry_open * (
                1 - SLIPPAGE_RATE
            )
            stop_loss = (
                entry_fill + float(atr_value) * STOP_ATR
            )
            take_profit = (
                entry_fill - float(atr_value) * TARGET_ATR
            )
            side = "SHORT"

        position_value = (
            capital * POSITION_VALUE_PERCENT / 100
        )
        quantity = position_value / entry_fill

        open_trade = {
            "section": name,
            "side": side,
            "entry_time": candles[index + 1].time,
            "entry_index": index + 1,
            "entry_price": entry_fill,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "quantity_btc": quantity,
            "entry_score": decision["score"],
        }

    if open_trade is not None:
        final_candle = candles[end_index - 1]
        closed_trade = close_trade(
            open_trade,
            final_candle,
            final_candle.close,
            "END_OF_TEST",
            end_index - 1 - open_trade["entry_index"],
        )
        trades.append(closed_trade)
        capital += closed_trade.net_pnl

    wins = [
        trade for trade in trades
        if trade.net_pnl > 0
    ]
    losses = [
        trade for trade in trades
        if trade.net_pnl < 0
    ]

    gross_wins = sum(
        trade.net_pnl
        for trade in wins
    )
    gross_losses = abs(
        sum(
            trade.net_pnl
            for trade in losses
        )
    )

    profit_factor = (
        gross_wins / gross_losses
        if gross_losses > 0
        else None
    )

    return {
        "name": name,
        "initial_capital": INITIAL_CAPITAL,
        "final_capital": round(capital, 2),
        "return_percent": round(
            (capital / INITIAL_CAPITAL - 1) * 100,
            3,
        ),
        "trades": len(trades),
        "win_rate_percent": round(
            len(wins) / len(trades) * 100,
            2,
        )
        if trades
        else 0.0,
        "profit_factor": round(
            profit_factor,
            4,
        )
        if profit_factor is not None
        else None,
        "max_drawdown_percent": round(
            max_drawdown,
            3,
        ),
        "fees": round(
            sum(trade.fees for trade in trades),
            2,
        ),
        "trades_data": trades,
        "decisions_data": decisions,
    }


def save_outputs(results: list[dict[str, Any]]) -> None:
    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = []

    all_trades: list[Trade] = []
    all_decisions: list[dict[str, Any]] = []

    for result in results:
        summary.append(
            {
                key: value
                for key, value in result.items()
                if key not in {
                    "trades_data",
                    "decisions_data",
                }
            }
        )
        all_trades.extend(result["trades_data"])
        all_decisions.extend(result["decisions_data"])

    with SUMMARY_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    trade_fields = list(
        asdict(all_trades[0]).keys()
    ) if all_trades else [
        "section",
        "side",
        "entry_time",
        "exit_time",
        "entry_price",
        "exit_price",
        "stop_loss",
        "take_profit",
        "quantity_btc",
        "gross_pnl",
        "fees",
        "net_pnl",
        "exit_reason",
        "bars_held",
        "entry_score",
    ]

    with TRADES_FILE.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=trade_fields,
        )
        writer.writeheader()

        for trade in all_trades:
            writer.writerow(asdict(trade))

    decision_fields = [
        "section",
        "time",
        "close",
        "signal",
        "score",
        "regime",
        "rsi",
        "atr",
        "volume_ratio",
        "reasons",
    ]

    with DECISIONS_FILE.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=decision_fields,
        )
        writer.writeheader()

        for decision in all_decisions:
            row = decision.copy()
            row["reasons"] = " | ".join(
                row.get("reasons", [])
            )
            writer.writerow(row)


def main() -> None:
    candles = load_candles()
    indicators = build_indicators(candles)

    split_index = int(
        len(candles) * (1 - HOLDOUT_RATIO)
    )

    development = run_section(
        "DEVELOPMENT",
        candles,
        indicators,
        0,
        split_index,
    )

    holdout = run_section(
        "HOLDOUT",
        candles,
        indicators,
        split_index,
        len(candles) - 1,
    )

    results = [development, holdout]
    save_outputs(results)

    print("\nBTC 5M RESEARCH BACKTEST")
    print("=" * 72)

    for result in results:
        print(f"\n{result['name']}")
        print("-" * 72)
        print(
            f"Final capital: ${result['final_capital']:.2f}"
        )
        print(
            f"Return: {result['return_percent']:.3f}%"
        )
        print(f"Trades: {result['trades']}")
        print(
            "Win rate: "
            f"{result['win_rate_percent']:.2f}%"
        )
        print(
            f"Profit factor: {result['profit_factor']}"
        )
        print(
            "Max drawdown: "
            f"{result['max_drawdown_percent']:.3f}%"
        )
        print(f"Fees: ${result['fees']:.2f}")

    print(f"\nSummary: {SUMMARY_FILE}")
    print(f"Trades: {TRADES_FILE}")
    print(f"Decisions: {DECISIONS_FILE}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"5m research error: {error}")
        raise

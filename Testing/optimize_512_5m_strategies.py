from __future__ import annotations

import csv
import itertools
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "Data" / "btc_5m_candles.csv"
REPORTS_FOLDER = PROJECT_ROOT / "Reports"

CANDIDATES_FILE = (
    REPORTS_FOLDER / "btc_5m_512_candidates.csv"
)
SUMMARY_FILE = (
    REPORTS_FOLDER / "btc_5m_512_summary.json"
)
TEST_TRADES_FILE = (
    REPORTS_FOLDER / "btc_5m_512_final_test_trades.csv"
)

INITIAL_CAPITAL = 10_000.0
RISK_PER_TRADE_PERCENT = 0.25
MAX_POSITION_PERCENT = 20.0

FEE_RATE_PER_SIDE = 0.001
SLIPPAGE_RATE = 0.0002

EMA_FAST = 20
EMA_MEDIUM = 50
EMA_SLOW = 200
RSI_PERIOD = 14
ATR_PERIOD = 14
ADX_PERIOD = 14
VOLUME_PERIOD = 24

MAX_HOLD_BARS = 24
MAX_TRADES_PER_DAY = 3

TRAIN_RATIO = 0.50
VALIDATION_RATIO = 0.25
TEST_RATIO = 0.25


@dataclass(frozen=True)
class Candle:
    time: str
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class Parameters:
    side_mode: str
    entry_mode: str
    adx_min: float
    breakout_period: int
    volume_ratio_min: float
    cooldown_bars: int
    stop_atr: float
    target_atr: float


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
            f"5-minute candle file not found: {DATA_FILE}"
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

    if len(candles) < 10_000:
        raise ValueError(
            "At least 10,000 closed 5-minute candles are required"
        )

    return candles


def ema(values: list[float], period: int) -> list[float]:
    alpha = 2.0 / (period + 1.0)
    output = [values[0]]

    for value in values[1:]:
        output.append(
            alpha * value
            + (1.0 - alpha) * output[-1]
        )

    return output


def rsi(
    values: list[float],
    period: int,
) -> list[float | None]:
    output: list[float | None] = [None] * len(values)

    if len(values) <= period:
        return output

    gains = []
    losses = []

    for index in range(1, period + 1):
        change = values[index] - values[index - 1]
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))

    average_gain = sum(gains) / period
    average_loss = sum(losses) / period

    def current_value() -> float:
        if average_loss == 0:
            return 100.0

        relative_strength = (
            average_gain / average_loss
        )

        return 100.0 - (
            100.0 / (1.0 + relative_strength)
        )

    output[period] = current_value()

    for index in range(period + 1, len(values)):
        change = values[index] - values[index - 1]
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        average_gain = (
            average_gain * (period - 1)
            + gain
        ) / period

        average_loss = (
            average_loss * (period - 1)
            + loss
        ) / period

        output[index] = current_value()

    return output


def true_ranges(candles: list[Candle]) -> list[float]:
    values = [0.0]

    for index in range(1, len(candles)):
        current = candles[index]
        previous_close = candles[index - 1].close

        values.append(
            max(
                current.high - current.low,
                abs(current.high - previous_close),
                abs(current.low - previous_close),
            )
        )

    return values


def wilder_average(
    values: list[float],
    period: int,
) -> list[float | None]:
    output: list[float | None] = [None] * len(values)

    if len(values) <= period:
        return output

    current = sum(
        values[1:period + 1]
    ) / period

    output[period] = current

    for index in range(period + 1, len(values)):
        current = (
            current * (period - 1)
            + values[index]
        ) / period

        output[index] = current

    return output


def atr(
    candles: list[Candle],
    period: int,
) -> list[float | None]:
    return wilder_average(
        true_ranges(candles),
        period,
    )


def adx(
    candles: list[Candle],
    period: int,
) -> list[float | None]:
    length = len(candles)
    plus_dm = [0.0] * length
    minus_dm = [0.0] * length
    ranges = true_ranges(candles)

    for index in range(1, length):
        upward = (
            candles[index].high
            - candles[index - 1].high
        )
        downward = (
            candles[index - 1].low
            - candles[index].low
        )

        plus_dm[index] = (
            upward
            if upward > downward and upward > 0
            else 0.0
        )

        minus_dm[index] = (
            downward
            if downward > upward and downward > 0
            else 0.0
        )

    smoothed_tr = wilder_average(ranges, period)
    smoothed_plus = wilder_average(plus_dm, period)
    smoothed_minus = wilder_average(minus_dm, period)

    dx: list[float | None] = [None] * length

    for index in range(period, length):
        tr_value = smoothed_tr[index]
        plus_value = smoothed_plus[index]
        minus_value = smoothed_minus[index]

        if (
            tr_value is None
            or plus_value is None
            or minus_value is None
            or tr_value <= 0
        ):
            continue

        plus_di = 100.0 * plus_value / tr_value
        minus_di = 100.0 * minus_value / tr_value
        denominator = plus_di + minus_di

        if denominator <= 0:
            dx[index] = 0.0
        else:
            dx[index] = (
                100.0
                * abs(plus_di - minus_di)
                / denominator
            )

    output: list[float | None] = [None] * length
    usable = [
        value if value is not None else 0.0
        for value in dx
    ]

    first_adx_index = period * 2

    if length <= first_adx_index:
        return output

    current = sum(
        usable[period + 1:first_adx_index + 1]
    ) / period

    output[first_adx_index] = current

    for index in range(
        first_adx_index + 1,
        length,
    ):
        current = (
            current * (period - 1)
            + usable[index]
        ) / period

        output[index] = current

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


def build_indicators(
    candles: list[Candle],
    breakout_periods: set[int],
) -> dict[str, Any]:
    closes = [
        candle.close
        for candle in candles
    ]

    highs = [
        candle.high
        for candle in candles
    ]

    lows = [
        candle.low
        for candle in candles
    ]

    volumes = [
        candle.volume
        for candle in candles
    ]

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

    histogram = [
        line - signal
        for line, signal in zip(
            macd_line,
            macd_signal,
        )
    ]

    breakout_highs = {
        period: rolling_high(highs, period)
        for period in breakout_periods
    }

    breakout_lows = {
        period: rolling_low(lows, period)
        for period in breakout_periods
    }

    return {
        "ema20": ema20,
        "ema50": ema50,
        "ema200": ema200,
        "rsi": rsi(closes, RSI_PERIOD),
        "atr": atr(candles, ATR_PERIOD),
        "adx": adx(candles, ADX_PERIOD),
        "volume_mean": rolling_mean(
            volumes,
            VOLUME_PERIOD,
        ),
        "macd_histogram": histogram,
        "breakout_highs": breakout_highs,
        "breakout_lows": breakout_lows,
    }


def date_key(timestamp: str) -> str:
    return timestamp[:10]


def entry_signal(
    index: int,
    candles: list[Candle],
    indicators: dict[str, Any],
    parameters: Parameters,
) -> tuple[str, float]:
    candle = candles[index]

    rsi_value = indicators["rsi"][index]
    atr_value = indicators["atr"][index]
    adx_value = indicators["adx"][index]
    volume_mean = indicators["volume_mean"][index]

    breakout_high = indicators[
        "breakout_highs"
    ][parameters.breakout_period][index]

    breakout_low = indicators[
        "breakout_lows"
    ][parameters.breakout_period][index]

    required = [
        rsi_value,
        atr_value,
        adx_value,
        volume_mean,
        breakout_high,
        breakout_low,
    ]

    if any(value is None for value in required):
        return "WAIT", 0.0

    ema20_value = float(
        indicators["ema20"][index]
    )
    ema50_value = float(
        indicators["ema50"][index]
    )
    ema200_value = float(
        indicators["ema200"][index]
    )

    previous_ema20 = float(
        indicators["ema20"][index - 1]
    )

    histogram = float(
        indicators["macd_histogram"][index]
    )

    previous_histogram = float(
        indicators["macd_histogram"][index - 1]
    )

    rsi_number = float(rsi_value)
    atr_number = float(atr_value)
    adx_number = float(adx_value)
    volume_average = float(volume_mean)

    volume_ratio = (
        candle.volume / volume_average
        if volume_average > 0
        else 0.0
    )

    trend_gap = abs(
        ema20_value - ema50_value
    ) / candle.close

    if trend_gap < 0.0008:
        return "WAIT", 0.0

    if adx_number < parameters.adx_min:
        return "WAIT", 0.0

    if volume_ratio < parameters.volume_ratio_min:
        return "WAIT", 0.0

    atr_percent = (
        atr_number / candle.close
    ) * 100.0

    if atr_percent < 0.08 or atr_percent > 1.10:
        return "WAIT", 0.0

    trend_up = (
        ema20_value > ema50_value > ema200_value
        and candle.close > ema200_value
    )

    trend_down = (
        ema20_value < ema50_value < ema200_value
        and candle.close < ema200_value
    )

    short_allowed = (
        parameters.side_mode
        in {"SHORT_ONLY", "BOTH"}
    )

    long_allowed = (
        parameters.side_mode == "BOTH"
    )

    short_entry = False
    long_entry = False

    if parameters.entry_mode == "BREAKOUT":
        short_entry = (
            trend_down
            and candle.close < float(breakout_low)
            and histogram < 0
            and histogram < previous_histogram
            and 25.0 <= rsi_number <= 48.0
        )

        long_entry = (
            trend_up
            and candle.close > float(breakout_high)
            and histogram > 0
            and histogram > previous_histogram
            and 52.0 <= rsi_number <= 75.0
        )

    elif parameters.entry_mode == "PULLBACK":
        previous_close = candles[index - 1].close

        short_entry = (
            trend_down
            and previous_close >= previous_ema20
            and candle.close < ema20_value
            and histogram < 0
            and 30.0 <= rsi_number <= 48.0
        )

        long_entry = (
            trend_up
            and previous_close <= previous_ema20
            and candle.close > ema20_value
            and histogram > 0
            and 52.0 <= rsi_number <= 70.0
        )

    distance_from_ema20 = abs(
        candle.close - ema20_value
    )

    if distance_from_ema20 > atr_number * 1.75:
        return "WAIT", 0.0

    if short_allowed and short_entry:
        score = min(
            1.0,
            0.45
            + adx_number / 200.0
            + min(volume_ratio - 1.0, 1.0) * 0.20,
        )

        return "SELL", round(score, 4)

    if long_allowed and long_entry:
        score = min(
            1.0,
            0.45
            + adx_number / 200.0
            + min(volume_ratio - 1.0, 1.0) * 0.20,
        )

        return "BUY", round(score, 4)

    return "WAIT", 0.0


def position_size(
    capital: float,
    entry_price: float,
    stop_price: float,
) -> float:
    stop_distance = abs(
        entry_price - stop_price
    )

    if stop_distance <= 0:
        return 0.0

    risk_budget = (
        capital
        * RISK_PER_TRADE_PERCENT
        / 100.0
    )

    size_by_risk = (
        risk_budget / stop_distance
    )

    maximum_value = (
        capital
        * MAX_POSITION_PERCENT
        / 100.0
    )

    size_by_notional = (
        maximum_value / entry_price
    )

    return min(
        size_by_risk,
        size_by_notional,
    )


def close_trade(
    open_trade: dict[str, Any],
    candle: Candle,
    trigger_price: float,
    exit_reason: str,
    bars_held: int,
) -> Trade:
    side = open_trade["side"]
    entry = float(open_trade["entry_price"])
    quantity = float(open_trade["quantity_btc"])

    if side == "LONG":
        exit_fill = trigger_price * (
            1.0 - SLIPPAGE_RATE
        )
        gross_pnl = (
            exit_fill - entry
        ) * quantity
    else:
        exit_fill = trigger_price * (
            1.0 + SLIPPAGE_RATE
        )
        gross_pnl = (
            entry - exit_fill
        ) * quantity

    entry_fee = (
        entry
        * quantity
        * FEE_RATE_PER_SIDE
    )

    exit_fee = (
        exit_fill
        * quantity
        * FEE_RATE_PER_SIDE
    )

    fees = entry_fee + exit_fee

    return Trade(
        section=str(open_trade["section"]),
        side=side,
        entry_time=str(open_trade["entry_time"]),
        exit_time=candle.time,
        entry_price=round(entry, 4),
        exit_price=round(exit_fill, 4),
        stop_loss=round(
            float(open_trade["stop_loss"]),
            4,
        ),
        take_profit=round(
            float(open_trade["take_profit"]),
            4,
        ),
        quantity_btc=round(quantity, 8),
        gross_pnl=round(gross_pnl, 4),
        fees=round(fees, 4),
        net_pnl=round(
            gross_pnl - fees,
            4,
        ),
        exit_reason=exit_reason,
        bars_held=bars_held,
        entry_score=round(
            float(open_trade["entry_score"]),
            4,
        ),
    )


def run_backtest(
    section: str,
    candles: list[Candle],
    indicators: dict[str, Any],
    parameters: Parameters,
    start_index: int,
    end_index: int,
    collect_trades: bool = False,
) -> dict[str, Any]:
    capital = INITIAL_CAPITAL
    peak = INITIAL_CAPITAL
    max_drawdown = 0.0

    open_trade: dict[str, Any] | None = None
    cooldown_until = -1
    trades: list[Trade] = []
    daily_entries: dict[str, int] = {}

    warmup = max(
        EMA_SLOW,
        parameters.breakout_period,
        ADX_PERIOD * 2,
    ) + 5

    start_index = max(
        start_index,
        warmup,
    )

    for index in range(
        start_index,
        end_index,
    ):
        candle = candles[index]

        if open_trade is not None:
            bars_held = (
                index
                - int(open_trade["entry_index"])
            )

            if open_trade["side"] == "LONG":
                stop_hit = (
                    candle.low
                    <= float(open_trade["stop_loss"])
                )
                target_hit = (
                    candle.high
                    >= float(open_trade["take_profit"])
                )
            else:
                stop_hit = (
                    candle.high
                    >= float(open_trade["stop_loss"])
                )
                target_hit = (
                    candle.low
                    <= float(open_trade["take_profit"])
                )

            closed: Trade | None = None

            # Conservative: stop first if both occur.
            if stop_hit:
                closed = close_trade(
                    open_trade,
                    candle,
                    float(open_trade["stop_loss"]),
                    "STOP_LOSS",
                    bars_held,
                )
            elif target_hit:
                closed = close_trade(
                    open_trade,
                    candle,
                    float(open_trade["take_profit"]),
                    "TAKE_PROFIT",
                    bars_held,
                )
            elif bars_held >= MAX_HOLD_BARS:
                closed = close_trade(
                    open_trade,
                    candle,
                    candle.close,
                    "TIME_EXIT",
                    bars_held,
                )

            if closed is not None:
                trades.append(closed)
                capital += closed.net_pnl
                peak = max(peak, capital)

                drawdown = (
                    (peak - capital) / peak
                ) * 100.0

                max_drawdown = max(
                    max_drawdown,
                    drawdown,
                )

                open_trade = None
                cooldown_until = (
                    index
                    + parameters.cooldown_bars
                )

            continue

        if index < cooldown_until:
            continue

        day = date_key(candle.time)

        if daily_entries.get(day, 0) >= MAX_TRADES_PER_DAY:
            continue

        signal, score = entry_signal(
            index,
            candles,
            indicators,
            parameters,
        )

        if signal not in {"BUY", "SELL"}:
            continue

        if index + 1 >= end_index:
            continue

        atr_value = indicators["atr"][index]

        if atr_value is None:
            continue

        next_open = candles[index + 1].open

        if signal == "BUY":
            entry_fill = next_open * (
                1.0 + SLIPPAGE_RATE
            )
            stop_loss = (
                entry_fill
                - float(atr_value)
                * parameters.stop_atr
            )
            take_profit = (
                entry_fill
                + float(atr_value)
                * parameters.target_atr
            )
            side = "LONG"
        else:
            entry_fill = next_open * (
                1.0 - SLIPPAGE_RATE
            )
            stop_loss = (
                entry_fill
                + float(atr_value)
                * parameters.stop_atr
            )
            take_profit = (
                entry_fill
                - float(atr_value)
                * parameters.target_atr
            )
            side = "SHORT"

        quantity = position_size(
            capital,
            entry_fill,
            stop_loss,
        )

        if quantity <= 0:
            continue

        open_trade = {
            "section": section,
            "side": side,
            "entry_time": candles[index + 1].time,
            "entry_index": index + 1,
            "entry_price": entry_fill,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "quantity_btc": quantity,
            "entry_score": score,
        }

        daily_entries[day] = (
            daily_entries.get(day, 0)
            + 1
        )

    if open_trade is not None:
        final_candle = candles[end_index - 1]
        closed = close_trade(
            open_trade,
            final_candle,
            final_candle.close,
            "END_OF_SECTION",
            end_index - 1
            - int(open_trade["entry_index"]),
        )
        trades.append(closed)
        capital += closed.net_pnl

    winners = [
        trade
        for trade in trades
        if trade.net_pnl > 0
    ]

    losers = [
        trade
        for trade in trades
        if trade.net_pnl < 0
    ]

    gross_wins = sum(
        trade.net_pnl
        for trade in winners
    )

    gross_losses = abs(
        sum(
            trade.net_pnl
            for trade in losers
        )
    )

    profit_factor = (
        gross_wins / gross_losses
        if gross_losses > 0
        else None
    )

    result = {
        "section": section,
        "initial_capital": INITIAL_CAPITAL,
        "final_capital": round(capital, 2),
        "return_percent": round(
            (
                capital / INITIAL_CAPITAL
                - 1.0
            ) * 100.0,
            4,
        ),
        "trades": len(trades),
        "win_rate_percent": round(
            len(winners)
            / len(trades)
            * 100.0,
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
            4,
        ),
        "fees": round(
            sum(
                trade.fees
                for trade in trades
            ),
            2,
        ),
    }

    if collect_trades:
        result["trades_data"] = trades

    return result


def development_eligible(
    train: dict[str, Any],
    validation: dict[str, Any],
) -> bool:
    train_pf = (
        train["profit_factor"]
        if train["profit_factor"] is not None
        else 0.0
    )
    validation_pf = (
        validation["profit_factor"]
        if validation["profit_factor"] is not None
        else 0.0
    )

    return (
        train["trades"] >= 12
        and validation["trades"] >= 6
        and train["max_drawdown_percent"] <= 12.0
        and validation["max_drawdown_percent"] <= 12.0
        and train_pf >= 0.75
        and validation_pf >= 0.75
    )


def robust_objective(
    train: dict[str, Any],
    validation: dict[str, Any],
) -> float:
    if not development_eligible(
        train,
        validation,
    ):
        return -1_000_000.0

    train_pf = (
        train["profit_factor"]
        if train["profit_factor"] is not None
        else 0.0
    )

    validation_pf = (
        validation["profit_factor"]
        if validation["profit_factor"] is not None
        else 0.0
    )

    worst_return = min(
        train["return_percent"],
        validation["return_percent"],
    )

    average_return = (
        train["return_percent"]
        + validation["return_percent"]
    ) / 2.0

    worst_pf = min(
        train_pf,
        validation_pf,
    )

    worst_drawdown = max(
        train["max_drawdown_percent"],
        validation["max_drawdown_percent"],
    )

    turnover_penalty = (
        train["trades"]
        + validation["trades"]
    ) * 0.01

    return (
        worst_return
        + average_return * 0.35
        + (worst_pf - 1.0) * 5.0
        - worst_drawdown * 0.50
        - turnover_penalty
    )


def parameter_grid() -> list[Parameters]:
    # Exact grid size:
    # 2 * 2 * 4 * 4 * 2 * 2 * 2 = 512 strategies.
    stop_target_pairs = [
        (1.00, 1.50),
        (1.50, 2.50),
    ]

    combinations = itertools.product(
        ["SHORT_ONLY", "BOTH"],
        ["BREAKOUT", "PULLBACK"],
        [16.0, 20.0, 24.0, 28.0],
        [12, 24, 36, 72],
        [0.90, 1.15],
        [6, 12],
        stop_target_pairs,
    )

    parameters = []

    for (
        side_mode,
        entry_mode,
        adx_min,
        breakout_period,
        volume_ratio_min,
        cooldown_bars,
        stop_target,
    ) in combinations:
        parameters.append(
            Parameters(
                side_mode=side_mode,
                entry_mode=entry_mode,
                adx_min=adx_min,
                breakout_period=breakout_period,
                volume_ratio_min=volume_ratio_min,
                cooldown_bars=cooldown_bars,
                stop_atr=stop_target[0],
                target_atr=stop_target[1],
            )
        )

    return parameters


def buy_and_hold_return(
    candles: list[Candle],
    start_index: int,
    end_index: int,
) -> float:
    start_price = candles[start_index].open
    end_price = candles[end_index - 1].close

    return (
        end_price / start_price
        - 1.0
    ) * 100.0


def save_candidate_results(
    rows: list[dict[str, Any]],
) -> None:
    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not rows:
        return

    with CANDIDATES_FILE.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def save_test_trades(
    trades: list[Trade],
) -> None:
    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(
        asdict(trades[0]).keys()
    ) if trades else [
        field.name
        for field in Trade.__dataclass_fields__.values()
    ]

    with TEST_TRADES_FILE.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for trade in trades:
            writer.writerow(asdict(trade))


def main() -> None:
    candles = load_candles()
    parameters = parameter_grid()

    breakout_periods = {
        item.breakout_period
        for item in parameters
    }

    indicators = build_indicators(
        candles,
        breakout_periods,
    )

    total = len(candles)
    train_end = int(
        total * TRAIN_RATIO
    )
    validation_end = int(
        total * (
            TRAIN_RATIO
            + VALIDATION_RATIO
        )
    )

    if validation_end >= total - 100:
        raise ValueError(
            "The train/validation/test split is invalid"
        )

    candidate_rows: list[dict[str, Any]] = []
    best_parameters: Parameters | None = None
    best_objective = -math.inf
    best_train: dict[str, Any] | None = None
    best_validation: dict[str, Any] | None = None

    print("\nROBUST BTC 5M — 512 STRATEGY OPTIMIZER")
    print("=" * 72)
    print(f"Candles: {total}")
    print(f"Candidates: {len(parameters)}")
    print("Testing 512 strategies on TRAIN + VALIDATION only...")

    for number, candidate in enumerate(
        parameters,
        start=1,
    ):
        train = run_backtest(
            "TRAIN",
            candles,
            indicators,
            candidate,
            0,
            train_end,
        )

        validation = run_backtest(
            "VALIDATION",
            candles,
            indicators,
            candidate,
            train_end,
            validation_end,
        )

        objective = robust_objective(
            train,
            validation,
        )

        row = {
            **asdict(candidate),
            "objective": round(objective, 6),
            "train_return": train["return_percent"],
            "train_trades": train["trades"],
            "train_pf": train["profit_factor"],
            "train_dd": train["max_drawdown_percent"],
            "validation_return": validation["return_percent"],
            "validation_trades": validation["trades"],
            "validation_pf": validation["profit_factor"],
            "validation_dd": validation["max_drawdown_percent"],
            "development_eligible": development_eligible(
                train,
                validation,
            ),
        }

        candidate_rows.append(row)

        if (
            row["development_eligible"]
            and objective > best_objective
        ):
            best_objective = objective
            best_parameters = candidate
            best_train = train
            best_validation = validation

        if number % 16 == 0:
            print(
                f"Checked {number}/{len(parameters)} candidates"
            )

    save_candidate_results(candidate_rows)

    eligible_rows = [
        row
        for row in candidate_rows
        if row["development_eligible"]
    ]

    eligible_rows.sort(
        key=lambda row: row["objective"],
        reverse=True,
    )

    print(
        "\nDevelopment-eligible strategies: "
        f"{len(eligible_rows)}/{len(candidate_rows)}"
    )

    if eligible_rows:
        print("\nTOP 10 DEVELOPMENT STRATEGIES")
        print("-" * 72)

        for rank, row in enumerate(
            eligible_rows[:10],
            start=1,
        ):
            print(
                f"#{rank} objective={row['objective']:.4f} "
                f"train={row['train_return']:.3f}% "
                f"validation={row['validation_return']:.3f}% "
                f"train_pf={row['train_pf']} "
                f"validation_pf={row['validation_pf']}"
            )

    if (
        best_parameters is None
        or best_train is None
        or best_validation is None
    ):
        summary = {
            "generated_at_utc": datetime.utcnow().isoformat()
            + "Z",
            "data_rows": total,
            "candidates_tested": len(parameters),
            "development_eligible_count": 0,
            "verdict": "NO_VALID_DEVELOPMENT_STRATEGY",
            "important_note": (
                "None of the 512 strategies met the minimum "
                "development sample and robustness rules. "
                "The untouched final test was not opened."
            ),
        }

        REPORTS_FOLDER.mkdir(
            parents=True,
            exist_ok=True,
        )

        with SUMMARY_FILE.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                summary,
                file,
                indent=4,
            )

        print("\nVERDICT")
        print("-" * 72)
        print("NO_VALID_DEVELOPMENT_STRATEGY")
        print(
            "The final test remains untouched because "
            "no strategy qualified."
        )
        print(f"\nSummary: {SUMMARY_FILE}")
        print(f"Candidates: {CANDIDATES_FILE}")
        return

    final_test = run_backtest(
        "FINAL_TEST",
        candles,
        indicators,
        best_parameters,
        validation_end,
        total - 1,
        collect_trades=True,
    )

    test_trades = final_test.pop(
        "trades_data",
        [],
    )

    save_test_trades(test_trades)

    test_buy_hold = buy_and_hold_return(
        candles,
        validation_end,
        total - 1,
    )

    test_pf = (
        final_test["profit_factor"]
        if final_test["profit_factor"] is not None
        else 0.0
    )

    passed = (
        final_test["return_percent"] > 0
        and test_pf >= 1.10
        and final_test["trades"] >= 8
        and final_test["max_drawdown_percent"] <= 8.0
    )

    verdict = (
        "PAPER_TEST_CANDIDATE"
        if passed
        else "RESEARCH_ONLY"
    )

    summary = {
        "generated_at_utc": datetime.utcnow().isoformat()
        + "Z",
        "data_rows": total,
        "split": {
            "train_end_index": train_end,
            "validation_end_index": validation_end,
            "test_start_index": validation_end,
        },
        "candidates_tested": len(parameters),
        "development_eligible_count": len(
            eligible_rows
        ),
        "selection_objective": round(
            best_objective,
            6,
        ),
        "selected_parameters": asdict(
            best_parameters
        ),
        "train": best_train,
        "validation": best_validation,
        "final_test": final_test,
        "final_test_buy_and_hold_percent": round(
            test_buy_hold,
            4,
        ),
        "verdict": verdict,
        "important_note": (
            "The final test was not used to select parameters. "
            "Do not change the rules based only on the final-test result."
        ),
    }

    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    with SUMMARY_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\nSELECTED PARAMETERS")
    print("-" * 72)

    for key, value in asdict(best_parameters).items():
        print(f"{key}: {value}")

    print("\nTRAIN")
    print("-" * 72)
    print(json.dumps(best_train, indent=4))

    print("\nVALIDATION")
    print("-" * 72)
    print(json.dumps(best_validation, indent=4))

    print("\nFINAL TEST — NOT USED FOR SELECTION")
    print("-" * 72)
    print(json.dumps(final_test, indent=4))
    print(
        "Buy and hold on final test: "
        f"{test_buy_hold:.4f}%"
    )

    print("\nVERDICT")
    print("-" * 72)
    print(verdict)

    print(f"\nSummary: {SUMMARY_FILE}")
    print(f"Candidates: {CANDIDATES_FILE}")
    print(f"Final-test trades: {TEST_TRADES_FILE}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"512-strategy optimizer error: {error}")
        raise

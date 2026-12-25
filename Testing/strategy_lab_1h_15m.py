from __future__ import annotations

import bisect
import csv
import itertools
import json
import math
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

HOURLY_FILE = (
    PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"
)
FIFTEEN_MINUTE_FILE = (
    PROJECT_ROOT / "Data" / "btc_15m_candles.csv"
)

REPORTS_FOLDER = PROJECT_ROOT / "Reports"
CANDIDATES_FILE = (
    REPORTS_FOLDER / "strategy_lab_candidates.csv"
)
SUMMARY_FILE = (
    REPORTS_FOLDER / "strategy_lab_summary.json"
)
FINAL_TRADES_FILE = (
    REPORTS_FOLDER / "strategy_lab_final_trades.csv"
)

INITIAL_CAPITAL = 10_000.0
RISK_PER_TRADE_PERCENT = 0.25
MAX_POSITION_PERCENT = 20.0
FEE_RATE_PER_SIDE = 0.001
SLIPPAGE_RATE = 0.0002

FINAL_HOLDOUT_DAYS = 90
ROBUSTNESS_BLOCKS = 5
MAX_TRADES_PER_DAY = 3
MAX_HOLD_BARS = 32

EMA_FAST = 20
EMA_MEDIUM = 50
EMA_SLOW = 200
RSI_PERIOD = 14
ATR_PERIOD = 14
ADX_PERIOD = 14
VOLUME_PERIOD = 20
BOLLINGER_PERIOD = 20


@dataclass(frozen=True)
class Candle:
    open_time: datetime
    close_time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class Candidate:
    family: str
    side_mode: str
    hourly_adx: float
    breakout_period: int
    volume_ratio: float
    cooldown_bars: int
    stop_atr: float
    target_atr: float
    rsi_low: float
    rsi_high: float


@dataclass
class Trade:
    block: str
    family: str
    side: str
    entry_time_utc: str
    exit_time_utc: str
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
    signal_score: float


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def parse_datetime(value: Any) -> datetime:
    raw = str(value).strip()

    if not raw:
        raise ValueError("Empty datetime")

    if raw.isdigit():
        number = int(raw)
        seconds = (
            number / 1000
            if number > 10_000_000_000
            else number
        )
        return datetime.fromtimestamp(
            seconds,
            tz=timezone.utc,
        )

    parsed = datetime.fromisoformat(
        raw.replace("Z", "+00:00")
    )

    if parsed.tzinfo is None:
        parsed = parsed.replace(
            tzinfo=timezone.utc
        )

    return parsed.astimezone(timezone.utc)


def find_column(
    fieldnames: list[str],
    candidates: tuple[str, ...],
) -> str | None:
    normalized = {
        field.strip().lower(): field
        for field in fieldnames
    }

    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]

    return None


def load_candles(
    path: Path,
    expected_minutes: int,
) -> list[Candle]:
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}"
        )

    candles: list[Candle] = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or []

        open_column = find_column(
            fieldnames,
            (
                "open_time_utc",
                "open_time",
                "time",
                "timestamp",
                "datetime",
                "date",
            ),
        )

        close_column = find_column(
            fieldnames,
            (
                "close_time_utc",
                "close_time",
            ),
        )

        if open_column is None:
            raise ValueError(
                f"Could not identify time column in {path}"
            )

        for row in reader:
            try:
                open_time = parse_datetime(
                    row.get(open_column)
                )
            except (TypeError, ValueError):
                continue

            if close_column:
                try:
                    close_time = parse_datetime(
                        row.get(close_column)
                    )
                except (TypeError, ValueError):
                    close_time = (
                        open_time
                        + timedelta(
                            minutes=expected_minutes
                        )
                    )
            else:
                close_time = (
                    open_time
                    + timedelta(
                        minutes=expected_minutes
                    )
                )

            candle = Candle(
                open_time=open_time,
                close_time=close_time,
                open=safe_float(row.get("open")),
                high=safe_float(row.get("high")),
                low=safe_float(row.get("low")),
                close=safe_float(row.get("close")),
                volume=safe_float(row.get("volume")),
            )

            if (
                candle.open > 0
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

    candles.sort(
        key=lambda candle: candle.open_time
    )

    unique = {
        candle.open_time: candle
        for candle in candles
    }

    return [
        unique[key]
        for key in sorted(unique)
    ]


def ema(values: list[float], period: int) -> list[float]:
    alpha = 2.0 / (period + 1.0)
    output = [values[0]]

    for value in values[1:]:
        output.append(
            alpha * value
            + (1.0 - alpha) * output[-1]
        )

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


def rolling_std(
    values: list[float],
    period: int,
) -> list[float | None]:
    output: list[float | None] = [None] * len(values)

    for index in range(period - 1, len(values)):
        window = values[
            index - period + 1:index + 1
        ]
        output[index] = statistics.pstdev(window)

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


def rsi(
    values: list[float],
    period: int,
) -> list[float | None]:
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

    def current_value() -> float:
        if average_loss == 0:
            return 100.0

        rs = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + rs)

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
    output = [0.0]

    for index in range(1, len(candles)):
        current = candles[index]
        previous_close = candles[index - 1].close

        output.append(
            max(
                current.high - current.low,
                abs(current.high - previous_close),
                abs(current.low - previous_close),
            )
        )

    return output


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

    smoothed_range = wilder_average(ranges, period)
    smoothed_plus = wilder_average(plus_dm, period)
    smoothed_minus = wilder_average(minus_dm, period)

    dx: list[float | None] = [None] * length

    for index in range(period, length):
        tr_value = smoothed_range[index]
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

        dx[index] = (
            0.0
            if denominator <= 0
            else (
                100.0
                * abs(plus_di - minus_di)
                / denominator
            )
        )

    output: list[float | None] = [None] * length
    first_index = period * 2

    if length <= first_index:
        return output

    usable = [
        value if value is not None else 0.0
        for value in dx
    ]

    current = sum(
        usable[period + 1:first_index + 1]
    ) / period
    output[first_index] = current

    for index in range(first_index + 1, length):
        current = (
            current * (period - 1)
            + usable[index]
        ) / period
        output[index] = current

    return output


def build_hourly_indicators(
    candles: list[Candle],
) -> dict[str, list[Any]]:
    closes = [candle.close for candle in candles]

    return {
        "ema50": ema(closes, 50),
        "ema200": ema(closes, 200),
        "adx": adx(candles, ADX_PERIOD),
    }


def build_entry_indicators(
    candles: list[Candle],
    breakout_periods: set[int],
) -> dict[str, Any]:
    closes = [candle.close for candle in candles]
    highs = [candle.high for candle in candles]
    lows = [candle.low for candle in candles]
    volumes = [candle.volume for candle in candles]

    ema20 = ema(closes, 20)
    ema50 = ema(closes, 50)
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

    mean20 = rolling_mean(
        closes,
        BOLLINGER_PERIOD,
    )
    std20 = rolling_std(
        closes,
        BOLLINGER_PERIOD,
    )

    return {
        "ema20": ema20,
        "ema50": ema50,
        "rsi": rsi(closes, RSI_PERIOD),
        "atr": atr(candles, ATR_PERIOD),
        "macd_histogram": macd_histogram,
        "volume_mean": rolling_mean(
            volumes,
            VOLUME_PERIOD,
        ),
        "mean20": mean20,
        "std20": std20,
        "breakout_highs": {
            period: rolling_high(highs, period)
            for period in breakout_periods
        },
        "breakout_lows": {
            period: rolling_low(lows, period)
            for period in breakout_periods
        },
    }


def build_hourly_lookup(
    hourly_candles: list[Candle],
    entry_candles: list[Candle],
) -> list[int | None]:
    hourly_close_times = [
        candle.close_time.timestamp()
        for candle in hourly_candles
    ]

    lookup: list[int | None] = []

    for candle in entry_candles:
        position = bisect.bisect_right(
            hourly_close_times,
            candle.open_time.timestamp(),
        ) - 1

        lookup.append(
            position if position >= 0 else None
        )

    return lookup


def candidate_grid() -> list[Candidate]:
    candidates: list[Candidate] = []

    # 1) Trend pullback.
    for values in itertools.product(
        ["BOTH", "SHORT_ONLY"],
        [18.0, 24.0],
        [0.8, 1.0],
        [4, 8],
        [(1.2, 2.0), (1.5, 2.5)],
    ):
        side_mode, hourly_adx, volume_ratio, cooldown, stop_target = values
        candidates.append(
            Candidate(
                family="TREND_PULLBACK",
                side_mode=side_mode,
                hourly_adx=hourly_adx,
                breakout_period=24,
                volume_ratio=volume_ratio,
                cooldown_bars=cooldown,
                stop_atr=stop_target[0],
                target_atr=stop_target[1],
                rsi_low=35.0,
                rsi_high=65.0,
            )
        )

    # 2) Trend breakout.
    for values in itertools.product(
        ["BOTH", "SHORT_ONLY"],
        [18.0, 24.0],
        [16, 32],
        [1.0, 1.2],
        [(1.2, 2.0), (1.5, 2.5)],
    ):
        side_mode, hourly_adx, breakout_period, volume_ratio, stop_target = values
        candidates.append(
            Candidate(
                family="TREND_BREAKOUT",
                side_mode=side_mode,
                hourly_adx=hourly_adx,
                breakout_period=breakout_period,
                volume_ratio=volume_ratio,
                cooldown_bars=8,
                stop_atr=stop_target[0],
                target_atr=stop_target[1],
                rsi_low=30.0,
                rsi_high=70.0,
            )
        )

    # 3) Trend momentum.
    for values in itertools.product(
        ["BOTH", "SHORT_ONLY"],
        [20.0, 26.0],
        [0.9, 1.1],
        [4, 8],
        [(1.2, 2.0), (1.5, 2.5)],
    ):
        side_mode, hourly_adx, volume_ratio, cooldown, stop_target = values
        candidates.append(
            Candidate(
                family="TREND_MOMENTUM",
                side_mode=side_mode,
                hourly_adx=hourly_adx,
                breakout_period=24,
                volume_ratio=volume_ratio,
                cooldown_bars=cooldown,
                stop_atr=stop_target[0],
                target_atr=stop_target[1],
                rsi_low=35.0,
                rsi_high=65.0,
            )
        )

    # 4) Range mean reversion.
    for values in itertools.product(
        [16.0, 20.0],
        [(25.0, 75.0), (30.0, 70.0)],
        [4, 8],
        [(1.0, 1.5), (1.2, 1.8)],
    ):
        hourly_adx, rsi_pair, cooldown, stop_target = values
        candidates.append(
            Candidate(
                family="RANGE_MEAN_REVERSION",
                side_mode="BOTH",
                hourly_adx=hourly_adx,
                breakout_period=24,
                volume_ratio=1.5,
                cooldown_bars=cooldown,
                stop_atr=stop_target[0],
                target_atr=stop_target[1],
                rsi_low=rsi_pair[0],
                rsi_high=rsi_pair[1],
            )
        )

    return candidates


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
    size_by_risk = risk_budget / stop_distance

    maximum_notional = (
        capital
        * MAX_POSITION_PERCENT
        / 100.0
    )
    size_by_notional = (
        maximum_notional / entry_price
    )

    return min(size_by_risk, size_by_notional)


def detect_signal(
    index: int,
    hourly_index: int,
    hourly_candles: list[Candle],
    entry_candles: list[Candle],
    hourly_indicators: dict[str, list[Any]],
    entry_indicators: dict[str, Any],
    candidate: Candidate,
) -> tuple[str, float, float | None]:
    hourly_adx_value = (
        hourly_indicators["adx"][hourly_index]
    )
    rsi_value = entry_indicators["rsi"][index]
    atr_value = entry_indicators["atr"][index]
    volume_mean = (
        entry_indicators["volume_mean"][index]
    )
    mean20 = entry_indicators["mean20"][index]
    std20 = entry_indicators["std20"][index]

    required = [
        hourly_adx_value,
        rsi_value,
        atr_value,
        volume_mean,
        mean20,
        std20,
    ]

    if any(value is None for value in required):
        return "WAIT", 0.0, None

    hourly_candle = hourly_candles[hourly_index]
    candle = entry_candles[index]

    hourly_ema50 = float(
        hourly_indicators["ema50"][hourly_index]
    )
    hourly_ema200 = float(
        hourly_indicators["ema200"][hourly_index]
    )
    hourly_adx_number = float(hourly_adx_value)

    ema20 = float(entry_indicators["ema20"][index])
    ema50 = float(entry_indicators["ema50"][index])
    previous_ema20 = float(
        entry_indicators["ema20"][index - 1]
    )
    histogram = float(
        entry_indicators["macd_histogram"][index]
    )
    previous_histogram = float(
        entry_indicators["macd_histogram"][index - 1]
    )
    rsi_number = float(rsi_value)
    atr_number = float(atr_value)
    volume_average = float(volume_mean)
    mean_number = float(mean20)
    std_number = float(std20)

    volume_ratio = (
        candle.volume / volume_average
        if volume_average > 0
        else 0.0
    )

    trend_up = (
        hourly_ema50 > hourly_ema200
        and hourly_candle.close > hourly_ema200
        and hourly_adx_number >= candidate.hourly_adx
    )
    trend_down = (
        hourly_ema50 < hourly_ema200
        and hourly_candle.close < hourly_ema200
        and hourly_adx_number >= candidate.hourly_adx
    )
    hourly_gap = abs(
        hourly_ema50 - hourly_ema200
    ) / hourly_candle.close
    hourly_range = (
        hourly_adx_number <= candidate.hourly_adx
        and hourly_gap <= 0.006
    )

    allow_long = candidate.side_mode == "BOTH"
    allow_short = candidate.side_mode in {
        "BOTH",
        "SHORT_ONLY",
    }

    if candidate.family == "TREND_PULLBACK":
        if volume_ratio < candidate.volume_ratio:
            return "WAIT", 0.0, None

        previous_close = entry_candles[index - 1].close

        long_signal = (
            allow_long
            and trend_up
            and previous_close <= previous_ema20
            and candle.close > ema20
            and histogram > 0
            and 45.0 <= rsi_number <= candidate.rsi_high
        )
        short_signal = (
            allow_short
            and trend_down
            and previous_close >= previous_ema20
            and candle.close < ema20
            and histogram < 0
            and candidate.rsi_low <= rsi_number <= 50.0
        )

    elif candidate.family == "TREND_BREAKOUT":
        if volume_ratio < candidate.volume_ratio:
            return "WAIT", 0.0, None

        breakout_high = entry_indicators[
            "breakout_highs"
        ][candidate.breakout_period][index]
        breakout_low = entry_indicators[
            "breakout_lows"
        ][candidate.breakout_period][index]

        if breakout_high is None or breakout_low is None:
            return "WAIT", 0.0, None

        long_signal = (
            allow_long
            and trend_up
            and candle.close > float(breakout_high)
            and histogram > 0
            and 50.0 <= rsi_number <= candidate.rsi_high
        )
        short_signal = (
            allow_short
            and trend_down
            and candle.close < float(breakout_low)
            and histogram < 0
            and candidate.rsi_low <= rsi_number <= 50.0
        )

    elif candidate.family == "TREND_MOMENTUM":
        if volume_ratio < candidate.volume_ratio:
            return "WAIT", 0.0, None

        long_signal = (
            allow_long
            and trend_up
            and ema20 > ema50
            and histogram > 0
            and histogram > previous_histogram
            and 52.0 <= rsi_number <= candidate.rsi_high
        )
        short_signal = (
            allow_short
            and trend_down
            and ema20 < ema50
            and histogram < 0
            and histogram < previous_histogram
            and candidate.rsi_low <= rsi_number <= 48.0
        )

    else:
        upper_band = mean_number + 2.0 * std_number
        lower_band = mean_number - 2.0 * std_number

        long_signal = (
            hourly_range
            and candle.close < lower_band
            and rsi_number <= candidate.rsi_low
            and volume_ratio <= candidate.volume_ratio
        )
        short_signal = (
            hourly_range
            and candle.close > upper_band
            and rsi_number >= candidate.rsi_high
            and volume_ratio <= candidate.volume_ratio
        )

    if long_signal:
        score = min(
            1.0,
            0.45
            + hourly_adx_number / 250.0
            + max(volume_ratio - 1.0, 0.0) * 0.10,
        )
        mean_target = (
            mean_number
            if candidate.family == "RANGE_MEAN_REVERSION"
            else None
        )
        return "BUY", round(score, 4), mean_target

    if short_signal:
        score = min(
            1.0,
            0.45
            + hourly_adx_number / 250.0
            + max(volume_ratio - 1.0, 0.0) * 0.10,
        )
        mean_target = (
            mean_number
            if candidate.family == "RANGE_MEAN_REVERSION"
            else None
        )
        return "SELL", round(score, 4), mean_target

    return "WAIT", 0.0, None


def close_trade(
    open_trade: dict[str, Any],
    candle: Candle,
    trigger_price: float,
    exit_reason: str,
    bars_held: int,
) -> Trade:
    side = str(open_trade["side"])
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

    fees = (
        entry * quantity * FEE_RATE_PER_SIDE
        + exit_fill * quantity * FEE_RATE_PER_SIDE
    )

    return Trade(
        block=str(open_trade["block"]),
        family=str(open_trade["family"]),
        side=side,
        entry_time_utc=str(
            open_trade["entry_time_utc"]
        ),
        exit_time_utc=candle.open_time.isoformat(),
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
        net_pnl=round(gross_pnl - fees, 4),
        exit_reason=exit_reason,
        bars_held=bars_held,
        signal_score=round(
            float(open_trade["signal_score"]),
            4,
        ),
    )


def run_backtest(
    block_name: str,
    hourly_candles: list[Candle],
    entry_candles: list[Candle],
    hourly_lookup: list[int | None],
    hourly_indicators: dict[str, list[Any]],
    entry_indicators: dict[str, Any],
    candidate: Candidate,
    start_index: int,
    end_index: int,
    collect_trades: bool = False,
) -> dict[str, Any]:
    capital = INITIAL_CAPITAL
    peak = INITIAL_CAPITAL
    max_drawdown = 0.0

    open_trade: dict[str, Any] | None = None
    cooldown_until = -1
    daily_entries: dict[str, int] = {}
    trades: list[Trade] = []

    warmup = 220
    start_index = max(start_index, warmup)

    for index in range(start_index, end_index):
        candle = entry_candles[index]

        if open_trade is not None:
            bars_held = (
                index - int(open_trade["entry_index"])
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
                    index + candidate.cooldown_bars
                )

            continue

        if index < cooldown_until:
            continue

        hourly_index = hourly_lookup[index]

        if (
            hourly_index is None
            or hourly_index < EMA_SLOW
        ):
            continue

        day = candle.open_time.date().isoformat()

        if (
            daily_entries.get(day, 0)
            >= MAX_TRADES_PER_DAY
        ):
            continue

        signal, score, mean_target = detect_signal(
            index,
            hourly_index,
            hourly_candles,
            entry_candles,
            hourly_indicators,
            entry_indicators,
            candidate,
        )

        if signal not in {"BUY", "SELL"}:
            continue

        if index + 1 >= end_index:
            continue

        atr_value = entry_indicators["atr"][index]

        if atr_value is None:
            continue

        next_open = entry_candles[index + 1].open

        if signal == "BUY":
            entry_fill = next_open * (
                1.0 + SLIPPAGE_RATE
            )
            stop_loss = (
                entry_fill
                - float(atr_value) * candidate.stop_atr
            )
            atr_target = (
                entry_fill
                + float(atr_value) * candidate.target_atr
            )
            take_profit = (
                min(atr_target, mean_target)
                if (
                    mean_target is not None
                    and mean_target > entry_fill
                )
                else atr_target
            )
            side = "LONG"
        else:
            entry_fill = next_open * (
                1.0 - SLIPPAGE_RATE
            )
            stop_loss = (
                entry_fill
                + float(atr_value) * candidate.stop_atr
            )
            atr_target = (
                entry_fill
                - float(atr_value) * candidate.target_atr
            )
            take_profit = (
                max(atr_target, mean_target)
                if (
                    mean_target is not None
                    and mean_target < entry_fill
                )
                else atr_target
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
            "block": block_name,
            "family": candidate.family,
            "side": side,
            "entry_time_utc": (
                entry_candles[index + 1]
                .open_time.isoformat()
            ),
            "entry_index": index + 1,
            "entry_price": entry_fill,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "quantity_btc": quantity,
            "signal_score": score,
        }

        daily_entries[day] = (
            daily_entries.get(day, 0) + 1
        )

    if open_trade is not None:
        final_candle = entry_candles[end_index - 1]
        closed = close_trade(
            open_trade,
            final_candle,
            final_candle.close,
            "END_OF_BLOCK",
            end_index - 1
            - int(open_trade["entry_index"]),
        )
        trades.append(closed)
        capital += closed.net_pnl

    winners = [
        trade for trade in trades
        if trade.net_pnl > 0
    ]
    losers = [
        trade for trade in trades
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

    result: dict[str, Any] = {
        "block": block_name,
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
            (
                len(winners) / len(trades) * 100.0
            )
            if trades
            else 0.0,
            2,
        ),
        "profit_factor": (
            round(profit_factor, 4)
            if profit_factor is not None
            else None
        ),
        "max_drawdown_percent": round(
            max_drawdown,
            4,
        ),
        "fees": round(
            sum(trade.fees for trade in trades),
            2,
        ),
    }

    if collect_trades:
        result["trades_data"] = trades

    return result


def candidate_score(
    block_results: list[dict[str, Any]],
) -> tuple[float, dict[str, Any]]:
    returns = [
        result["return_percent"]
        for result in block_results
    ]
    trades = sum(
        result["trades"]
        for result in block_results
    )
    profitable_blocks = sum(
        1
        for value in returns
        if value > 0
    )
    profit_factors = [
        (
            result["profit_factor"]
            if result["profit_factor"] is not None
            else 0.0
        )
        for result in block_results
    ]
    drawdowns = [
        result["max_drawdown_percent"]
        for result in block_results
    ]

    median_return = statistics.median(returns)
    worst_return = min(returns)
    median_pf = statistics.median(profit_factors)
    worst_dd = max(drawdowns)

    eligible = (
        trades >= 30
        and profitable_blocks >= 3
        and median_return > 0
        and median_pf >= 1.0
        and worst_dd <= 12.0
    )

    score = (
        median_return
        + worst_return * 0.35
        + (median_pf - 1.0) * 6.0
        + profitable_blocks * 0.25
        - worst_dd * 0.25
        - trades * 0.002
    )

    if not eligible:
        score -= 1000.0

    summary = {
        "eligible": eligible,
        "total_trades": trades,
        "profitable_blocks": profitable_blocks,
        "median_return": round(median_return, 4),
        "worst_return": round(worst_return, 4),
        "median_profit_factor": round(median_pf, 4),
        "worst_drawdown": round(worst_dd, 4),
        "score": round(score, 6),
    }

    return score, summary


def save_candidates(rows: list[dict[str, Any]]) -> None:
    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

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


def save_trades(trades: list[Trade]) -> None:
    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = (
        list(asdict(trades[0]).keys())
        if trades
        else list(Trade.__dataclass_fields__.keys())
    )

    with FINAL_TRADES_FILE.open(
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
    hourly_candles = load_candles(
        HOURLY_FILE,
        60,
    )
    entry_candles = load_candles(
        FIFTEEN_MINUTE_FILE,
        15,
    )

    overlap_start = max(
        hourly_candles[0].close_time,
        entry_candles[0].open_time,
    )
    overlap_end = min(
        hourly_candles[-1].close_time,
        entry_candles[-1].close_time,
    )

    entry_candles = [
        candle
        for candle in entry_candles
        if (
            overlap_start
            <= candle.open_time
            <= overlap_end
        )
    ]

    if len(entry_candles) < 40_000:
        raise ValueError(
            "Not enough overlapping 15-minute candles"
        )

    candidates = candidate_grid()
    breakout_periods = {
        candidate.breakout_period
        for candidate in candidates
    }

    hourly_indicators = build_hourly_indicators(
        hourly_candles
    )
    entry_indicators = build_entry_indicators(
        entry_candles,
        breakout_periods,
    )
    hourly_lookup = build_hourly_lookup(
        hourly_candles,
        entry_candles,
    )

    final_holdout_start_time = (
        entry_candles[-1].open_time
        - timedelta(days=FINAL_HOLDOUT_DAYS)
    )

    final_start = next(
        index
        for index, candle in enumerate(entry_candles)
        if candle.open_time >= final_holdout_start_time
    )

    development_start = 220
    development_length = (
        final_start - development_start
    )
    block_size = (
        development_length // ROBUSTNESS_BLOCKS
    )

    blocks: list[tuple[str, int, int]] = []

    for block_number in range(ROBUSTNESS_BLOCKS):
        start_index = (
            development_start
            + block_number * block_size
        )
        end_index = (
            final_start
            if block_number == ROBUSTNESS_BLOCKS - 1
            else start_index + block_size
        )
        blocks.append(
            (
                f"BLOCK_{block_number + 1}",
                start_index,
                end_index,
            )
        )

    print("\nPHASE 5 STRATEGY LAB")
    print("=" * 76)
    print(f"Hourly candles: {len(hourly_candles)}")
    print(f"15m overlap candles: {len(entry_candles)}")
    print(f"Candidate strategies: {len(candidates)}")
    print(
        "Families: trend pullback, trend breakout, "
        "trend momentum, range mean reversion"
    )
    print(
        f"Development robustness blocks: {ROBUSTNESS_BLOCKS}"
    )
    print(
        f"Untouched final holdout: {FINAL_HOLDOUT_DAYS} days"
    )

    candidate_rows: list[dict[str, Any]] = []
    best_candidate: Candidate | None = None
    best_score = -math.inf
    best_block_results: list[dict[str, Any]] | None = None

    for number, candidate in enumerate(
        candidates,
        start=1,
    ):
        block_results = [
            run_backtest(
                block_name,
                hourly_candles,
                entry_candles,
                hourly_lookup,
                hourly_indicators,
                entry_indicators,
                candidate,
                start_index,
                end_index,
            )
            for (
                block_name,
                start_index,
                end_index,
            ) in blocks
        ]

        score, robust_summary = candidate_score(
            block_results
        )

        row = {
            **asdict(candidate),
            **robust_summary,
            "block_returns": json.dumps(
                [
                    result["return_percent"]
                    for result in block_results
                ]
            ),
            "block_profit_factors": json.dumps(
                [
                    result["profit_factor"]
                    for result in block_results
                ]
            ),
        }

        candidate_rows.append(row)

        if (
            robust_summary["eligible"]
            and score > best_score
        ):
            best_score = score
            best_candidate = candidate
            best_block_results = block_results

        if number % 16 == 0:
            print(
                f"Checked {number}/{len(candidates)} candidates"
            )

    save_candidates(candidate_rows)

    eligible_rows = [
        row
        for row in candidate_rows
        if row["eligible"]
    ]
    eligible_rows.sort(
        key=lambda row: row["score"],
        reverse=True,
    )

    print(
        "\nRobust development candidates: "
        f"{len(eligible_rows)}/{len(candidate_rows)}"
    )

    if eligible_rows:
        print("\nTOP 10 ROBUST CANDIDATES")
        print("-" * 76)

        for rank, row in enumerate(
            eligible_rows[:10],
            start=1,
        ):
            print(
                f"#{rank} {row['family']} {row['side_mode']} | "
                f"median={row['median_return']:.3f}% "
                f"worst={row['worst_return']:.3f}% "
                f"PF={row['median_profit_factor']:.3f} "
                f"blocks={row['profitable_blocks']}/5 "
                f"trades={row['total_trades']}"
            )

    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    if (
        best_candidate is None
        or best_block_results is None
    ):
        summary = {
            "candidate_count": len(candidates),
            "families": sorted(
                {
                    candidate.family
                    for candidate in candidates
                }
            ),
            "development_eligible_count": 0,
            "final_holdout_opened": False,
            "verdict": "NO_ROBUST_STRATEGY_FAMILY",
            "next_action": (
                "Do not add more parameter combinations. "
                "Move to non-price inputs or keep the hourly "
                "system as the only paper-trading candidate."
            ),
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

        print("\nVERDICT")
        print("-" * 76)
        print("NO_ROBUST_STRATEGY_FAMILY")
        print(
            "The final 90-day holdout remains untouched."
        )
        print(f"\nCandidates: {CANDIDATES_FILE}")
        print(f"Summary: {SUMMARY_FILE}")
        return

    final_result = run_backtest(
        "FINAL_90_DAYS",
        hourly_candles,
        entry_candles,
        hourly_lookup,
        hourly_indicators,
        entry_indicators,
        best_candidate,
        final_start,
        len(entry_candles) - 1,
        collect_trades=True,
    )

    final_trades = final_result.pop(
        "trades_data",
        [],
    )
    save_trades(final_trades)

    final_pf = (
        final_result["profit_factor"]
        if final_result["profit_factor"] is not None
        else 0.0
    )

    passed = (
        final_result["return_percent"] > 0
        and final_pf >= 1.10
        and final_result["trades"] >= 8
        and final_result["max_drawdown_percent"] <= 10.0
    )

    verdict = (
        "PAPER_TEST_CANDIDATE"
        if passed
        else "RESEARCH_ONLY"
    )

    summary = {
        "candidate_count": len(candidates),
        "families": sorted(
            {
                candidate.family
                for candidate in candidates
            }
        ),
        "selected_candidate": asdict(best_candidate),
        "development_score": round(best_score, 6),
        "development_blocks": best_block_results,
        "final_holdout_days": FINAL_HOLDOUT_DAYS,
        "final_result": final_result,
        "verdict": verdict,
        "important_note": (
            "The final 90-day period was not used to select "
            "the strategy family or parameters."
        ),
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

    print("\nSELECTED CANDIDATE")
    print("-" * 76)

    for key, value in asdict(best_candidate).items():
        print(f"{key}: {value}")

    print("\nDEVELOPMENT BLOCKS")
    print("-" * 76)

    for result in best_block_results:
        print(json.dumps(result, indent=4))

    print("\nFINAL 90-DAY HOLDOUT")
    print("-" * 76)
    print(json.dumps(final_result, indent=4))

    print("\nVERDICT")
    print("-" * 76)
    print(verdict)

    print(f"\nCandidates: {CANDIDATES_FILE}")
    print(f"Summary: {SUMMARY_FILE}")
    print(f"Final trades: {FINAL_TRADES_FILE}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Strategy lab error: {error}")
        raise

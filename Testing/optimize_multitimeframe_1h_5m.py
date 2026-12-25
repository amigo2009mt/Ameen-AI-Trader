from __future__ import annotations

import bisect
import csv
import itertools
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

HOURLY_FILE = (
    PROJECT_ROOT
    / "Data"
    / "btc_hourly_candles.csv"
)

FIVE_MINUTE_FILE = (
    PROJECT_ROOT
    / "Data"
    / "btc_5m_candles.csv"
)

REPORTS_FOLDER = PROJECT_ROOT / "Reports"

CANDIDATES_FILE = (
    REPORTS_FOLDER
    / "btc_multitimeframe_1h_5m_candidates.csv"
)

SUMMARY_FILE = (
    REPORTS_FOLDER
    / "btc_multitimeframe_1h_5m_summary.json"
)

FINAL_TRADES_FILE = (
    REPORTS_FOLDER
    / "btc_multitimeframe_1h_5m_final_trades.csv"
)

INITIAL_CAPITAL = 10_000.0
RISK_PER_TRADE_PERCENT = 0.25
MAX_POSITION_PERCENT = 20.0

FEE_RATE_PER_SIDE = 0.001
SLIPPAGE_RATE = 0.0002

MAX_HOLD_5M_BARS = 24
MAX_TRADES_PER_DAY = 2

TRAIN_RATIO = 0.50
VALIDATION_RATIO = 0.25

EMA_FAST = 20
EMA_MEDIUM = 50
EMA_SLOW = 200
RSI_PERIOD = 14
ATR_PERIOD = 14
ADX_PERIOD = 14
VOLUME_PERIOD = 24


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
class Parameters:
    hourly_adx_min: float
    hourly_gap_min: float
    entry_mode: str
    breakout_period: int
    volume_ratio_min: float
    cooldown_bars: int
    stop_atr: float
    target_atr: float


@dataclass
class Trade:
    section: str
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
    hourly_adx: float
    entry_score: float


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

        if number > 10_000_000_000:
            timestamp = number / 1000.0
        else:
            timestamp = float(number)

        return datetime.fromtimestamp(
            timestamp,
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
        key = candidate.lower()

        if key in normalized:
            return normalized[key]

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

        open_time_column = find_column(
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

        close_time_column = find_column(
            fieldnames,
            (
                "close_time_utc",
                "close_time",
            ),
        )

        if open_time_column is None:
            raise ValueError(
                f"Could not identify open-time column in {path}"
            )

        for row in reader:
            try:
                open_time = parse_datetime(
                    row.get(open_time_column)
                )
            except (TypeError, ValueError):
                continue

            if close_time_column:
                try:
                    close_time = parse_datetime(
                        row.get(close_time_column)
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


def ema(
    values: list[float],
    period: int,
) -> list[float]:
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
    output: list[float | None] = [
        None
    ] * len(values)

    if len(values) <= period:
        return output

    gains = []
    losses = []

    for index in range(1, period + 1):
        change = (
            values[index]
            - values[index - 1]
        )
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))

    average_gain = sum(gains) / period
    average_loss = sum(losses) / period

    def current_value() -> float:
        if average_loss == 0:
            return 100.0

        strength = (
            average_gain / average_loss
        )

        return (
            100.0
            - 100.0 / (1.0 + strength)
        )

    output[period] = current_value()

    for index in range(
        period + 1,
        len(values),
    ):
        change = (
            values[index]
            - values[index - 1]
        )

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


def true_ranges(
    candles: list[Candle],
) -> list[float]:
    values = [0.0]

    for index in range(1, len(candles)):
        current = candles[index]
        previous_close = (
            candles[index - 1].close
        )

        values.append(
            max(
                current.high - current.low,
                abs(
                    current.high
                    - previous_close
                ),
                abs(
                    current.low
                    - previous_close
                ),
            )
        )

    return values


def wilder_average(
    values: list[float],
    period: int,
) -> list[float | None]:
    output: list[float | None] = [
        None
    ] * len(values)

    if len(values) <= period:
        return output

    current = sum(
        values[1:period + 1]
    ) / period

    output[period] = current

    for index in range(
        period + 1,
        len(values),
    ):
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
            if (
                upward > downward
                and upward > 0
            )
            else 0.0
        )

        minus_dm[index] = (
            downward
            if (
                downward > upward
                and downward > 0
            )
            else 0.0
        )

    smoothed_range = wilder_average(
        ranges,
        period,
    )

    smoothed_plus = wilder_average(
        plus_dm,
        period,
    )

    smoothed_minus = wilder_average(
        minus_dm,
        period,
    )

    dx: list[float | None] = [
        None
    ] * length

    for index in range(period, length):
        range_value = smoothed_range[index]
        plus_value = smoothed_plus[index]
        minus_value = smoothed_minus[index]

        if (
            range_value is None
            or plus_value is None
            or minus_value is None
            or range_value <= 0
        ):
            continue

        plus_di = (
            100.0
            * plus_value
            / range_value
        )

        minus_di = (
            100.0
            * minus_value
            / range_value
        )

        denominator = (
            plus_di + minus_di
        )

        if denominator <= 0:
            dx[index] = 0.0
        else:
            dx[index] = (
                100.0
                * abs(
                    plus_di - minus_di
                )
                / denominator
            )

    output: list[float | None] = [
        None
    ] * length

    first_adx_index = period * 2

    if length <= first_adx_index:
        return output

    usable = [
        value
        if value is not None
        else 0.0
        for value in dx
    ]

    current = sum(
        usable[
            period + 1:
            first_adx_index + 1
        ]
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
    output: list[float | None] = [
        None
    ] * len(values)

    running = 0.0

    for index, value in enumerate(values):
        running += value

        if index >= period:
            running -= values[
                index - period
            ]

        if index >= period - 1:
            output[index] = (
                running / period
            )

    return output


def rolling_high(
    values: list[float],
    period: int,
) -> list[float | None]:
    output: list[float | None] = [
        None
    ] * len(values)

    for index in range(
        period,
        len(values),
    ):
        output[index] = max(
            values[
                index - period:index
            ]
        )

    return output


def rolling_low(
    values: list[float],
    period: int,
) -> list[float | None]:
    output: list[float | None] = [
        None
    ] * len(values)

    for index in range(
        period,
        len(values),
    ):
        output[index] = min(
            values[
                index - period:index
            ]
        )

    return output


def build_hourly_indicators(
    candles: list[Candle],
) -> dict[str, list[Any]]:
    closes = [
        candle.close
        for candle in candles
    ]

    ema20 = ema(closes, EMA_FAST)
    ema50 = ema(closes, EMA_MEDIUM)
    ema200 = ema(closes, EMA_SLOW)

    ema12 = ema(closes, 12)
    ema26 = ema(closes, 26)

    macd_line = [
        fast - slow
        for fast, slow in zip(
            ema12,
            ema26,
        )
    ]

    macd_signal = ema(
        macd_line,
        9,
    )

    histogram = [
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
        "adx": adx(
            candles,
            ADX_PERIOD,
        ),
        "macd_histogram": histogram,
    }


def build_5m_indicators(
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

    ema12 = ema(closes, 12)
    ema26 = ema(closes, 26)

    macd_line = [
        fast - slow
        for fast, slow in zip(
            ema12,
            ema26,
        )
    ]

    macd_signal = ema(
        macd_line,
        9,
    )

    histogram = [
        line - signal
        for line, signal in zip(
            macd_line,
            macd_signal,
        )
    ]

    return {
        "ema20": ema20,
        "rsi": rsi(
            closes,
            RSI_PERIOD,
        ),
        "atr": atr(
            candles,
            ATR_PERIOD,
        ),
        "volume_mean": rolling_mean(
            volumes,
            VOLUME_PERIOD,
        ),
        "macd_histogram": histogram,
        "breakout_lows": {
            period: rolling_low(
                lows,
                period,
            )
            for period in breakout_periods
        },
        "breakout_highs": {
            period: rolling_high(
                highs,
                period,
            )
            for period in breakout_periods
        },
    }


def build_hourly_lookup(
    hourly_candles: list[Candle],
    five_minute_candles: list[Candle],
) -> list[int | None]:
    hourly_close_times = [
        candle.close_time.timestamp()
        for candle in hourly_candles
    ]

    lookup: list[int | None] = []

    for candle in five_minute_candles:
        position = bisect.bisect_right(
            hourly_close_times,
            candle.open_time.timestamp(),
        ) - 1

        lookup.append(
            position
            if position >= 0
            else None
        )

    return lookup


def parameter_grid() -> list[Parameters]:
    stop_target_pairs = [
        (1.20, 2.00),
        (1.50, 2.50),
    ]

    combinations = itertools.product(
        [18.0, 22.0, 26.0, 30.0],
        [0.0005, 0.0010],
        ["BREAKOUT", "PULLBACK"],
        [12, 24],
        [1.00, 1.20],
        [12, 24],
        stop_target_pairs,
    )

    return [
        Parameters(
            hourly_adx_min=hourly_adx_min,
            hourly_gap_min=hourly_gap_min,
            entry_mode=entry_mode,
            breakout_period=breakout_period,
            volume_ratio_min=volume_ratio_min,
            cooldown_bars=cooldown_bars,
            stop_atr=stop_target[0],
            target_atr=stop_target[1],
        )
        for (
            hourly_adx_min,
            hourly_gap_min,
            entry_mode,
            breakout_period,
            volume_ratio_min,
            cooldown_bars,
            stop_target,
        ) in combinations
    ]


def entry_signal(
    index: int,
    hourly_index: int,
    hourly_candles: list[Candle],
    five_minute_candles: list[Candle],
    hourly_indicators: dict[str, list[Any]],
    five_minute_indicators: dict[str, Any],
    parameters: Parameters,
) -> tuple[bool, float, float]:
    hourly_adx = (
        hourly_indicators["adx"][
            hourly_index
        ]
    )

    five_rsi = (
        five_minute_indicators["rsi"][
            index
        ]
    )

    five_atr = (
        five_minute_indicators["atr"][
            index
        ]
    )

    volume_mean = (
        five_minute_indicators[
            "volume_mean"
        ][index]
    )

    breakout_low = (
        five_minute_indicators[
            "breakout_lows"
        ][parameters.breakout_period][index]
    )

    required = [
        hourly_adx,
        five_rsi,
        five_atr,
        volume_mean,
        breakout_low,
    ]

    if any(
        value is None
        for value in required
    ):
        return False, 0.0, 0.0

    hourly_candle = (
        hourly_candles[hourly_index]
    )

    five_candle = (
        five_minute_candles[index]
    )

    hourly_ema20 = float(
        hourly_indicators["ema20"][
            hourly_index
        ]
    )

    hourly_ema50 = float(
        hourly_indicators["ema50"][
            hourly_index
        ]
    )

    hourly_ema200 = float(
        hourly_indicators["ema200"][
            hourly_index
        ]
    )

    hourly_histogram = float(
        hourly_indicators[
            "macd_histogram"
        ][hourly_index]
    )

    previous_hourly_histogram = float(
        hourly_indicators[
            "macd_histogram"
        ][hourly_index - 1]
    )

    hourly_gap = abs(
        hourly_ema20 - hourly_ema50
    ) / hourly_candle.close

    strong_hourly_downtrend = (
        hourly_ema20
        < hourly_ema50
        < hourly_ema200
        and hourly_candle.close
        < hourly_ema200
        and float(hourly_adx)
        >= parameters.hourly_adx_min
        and hourly_gap
        >= parameters.hourly_gap_min
        and hourly_histogram < 0
    )

    if not strong_hourly_downtrend:
        return False, 0.0, float(hourly_adx)

    five_ema20 = float(
        five_minute_indicators["ema20"][
            index
        ]
    )

    previous_five_ema20 = float(
        five_minute_indicators["ema20"][
            index - 1
        ]
    )

    five_histogram = float(
        five_minute_indicators[
            "macd_histogram"
        ][index]
    )

    previous_five_histogram = float(
        five_minute_indicators[
            "macd_histogram"
        ][index - 1]
    )

    rsi_value = float(five_rsi)
    atr_value = float(five_atr)
    volume_average = float(
        volume_mean
    )

    volume_ratio = (
        five_candle.volume
        / volume_average
        if volume_average > 0
        else 0.0
    )

    if (
        volume_ratio
        < parameters.volume_ratio_min
    ):
        return False, 0.0, float(hourly_adx)

    atr_percent = (
        atr_value / five_candle.close
    ) * 100.0

    if (
        atr_percent < 0.06
        or atr_percent > 1.00
    ):
        return False, 0.0, float(hourly_adx)

    if parameters.entry_mode == "BREAKOUT":
        entry = (
            five_candle.close
            < float(breakout_low)
            and five_histogram < 0
            and five_histogram
            < previous_five_histogram
            and 25.0 <= rsi_value <= 48.0
        )
    else:
        previous_close = (
            five_minute_candles[
                index - 1
            ].close
        )

        entry = (
            previous_close
            >= previous_five_ema20
            and five_candle.close
            < five_ema20
            and five_histogram < 0
            and 30.0 <= rsi_value <= 50.0
        )

    if not entry:
        return False, 0.0, float(hourly_adx)

    distance_from_ema = abs(
        five_candle.close
        - five_ema20
    )

    if (
        distance_from_ema
        > atr_value * 1.75
    ):
        return False, 0.0, float(hourly_adx)

    score = min(
        1.0,
        0.45
        + float(hourly_adx) / 200.0
        + min(
            max(
                volume_ratio - 1.0,
                0.0,
            ),
            1.0,
        ) * 0.20,
    )

    return (
        True,
        round(score, 4),
        float(hourly_adx),
    )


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

    maximum_notional = (
        capital
        * MAX_POSITION_PERCENT
        / 100.0
    )

    size_by_notional = (
        maximum_notional / entry_price
    )

    return min(
        size_by_risk,
        size_by_notional,
    )


def close_short(
    open_trade: dict[str, Any],
    candle: Candle,
    trigger_price: float,
    exit_reason: str,
    bars_held: int,
) -> Trade:
    entry = float(
        open_trade["entry_price"]
    )

    quantity = float(
        open_trade["quantity_btc"]
    )

    exit_fill = (
        trigger_price
        * (1.0 + SLIPPAGE_RATE)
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
        section=str(
            open_trade["section"]
        ),
        side="SHORT",
        entry_time_utc=str(
            open_trade["entry_time_utc"]
        ),
        exit_time_utc=(
            candle.open_time.isoformat()
        ),
        entry_price=round(entry, 4),
        exit_price=round(
            exit_fill,
            4,
        ),
        stop_loss=round(
            float(
                open_trade["stop_loss"]
            ),
            4,
        ),
        take_profit=round(
            float(
                open_trade["take_profit"]
            ),
            4,
        ),
        quantity_btc=round(
            quantity,
            8,
        ),
        gross_pnl=round(
            gross_pnl,
            4,
        ),
        fees=round(
            fees,
            4,
        ),
        net_pnl=round(
            gross_pnl - fees,
            4,
        ),
        exit_reason=exit_reason,
        bars_held=bars_held,
        hourly_adx=round(
            float(
                open_trade["hourly_adx"]
            ),
            4,
        ),
        entry_score=round(
            float(
                open_trade["entry_score"]
            ),
            4,
        ),
    )


def run_backtest(
    section: str,
    hourly_candles: list[Candle],
    five_minute_candles: list[Candle],
    hourly_lookup: list[int | None],
    hourly_indicators: dict[str, list[Any]],
    five_minute_indicators: dict[str, Any],
    parameters: Parameters,
    start_index: int,
    end_index: int,
    collect_trades: bool = False,
) -> dict[str, Any]:
    capital = INITIAL_CAPITAL
    peak = INITIAL_CAPITAL
    maximum_drawdown = 0.0

    open_trade: dict[str, Any] | None = None
    cooldown_until = -1
    daily_entries: dict[str, int] = {}
    trades: list[Trade] = []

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
        candle = (
            five_minute_candles[index]
        )

        if open_trade is not None:
            bars_held = (
                index
                - int(
                    open_trade[
                        "entry_index"
                    ]
                )
            )

            stop_hit = (
                candle.high
                >= float(
                    open_trade[
                        "stop_loss"
                    ]
                )
            )

            target_hit = (
                candle.low
                <= float(
                    open_trade[
                        "take_profit"
                    ]
                )
            )

            closed_trade: Trade | None = None

            if stop_hit:
                closed_trade = close_short(
                    open_trade,
                    candle,
                    float(
                        open_trade[
                            "stop_loss"
                        ]
                    ),
                    "STOP_LOSS",
                    bars_held,
                )
            elif target_hit:
                closed_trade = close_short(
                    open_trade,
                    candle,
                    float(
                        open_trade[
                            "take_profit"
                        ]
                    ),
                    "TAKE_PROFIT",
                    bars_held,
                )
            elif (
                bars_held
                >= MAX_HOLD_5M_BARS
            ):
                closed_trade = close_short(
                    open_trade,
                    candle,
                    candle.close,
                    "TIME_EXIT",
                    bars_held,
                )

            if closed_trade is not None:
                trades.append(
                    closed_trade
                )

                capital += (
                    closed_trade.net_pnl
                )

                peak = max(
                    peak,
                    capital,
                )

                drawdown = (
                    (peak - capital)
                    / peak
                ) * 100.0

                maximum_drawdown = max(
                    maximum_drawdown,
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

        hourly_index = (
            hourly_lookup[index]
        )

        if (
            hourly_index is None
            or hourly_index < EMA_SLOW
        ):
            continue

        day = (
            candle.open_time.date().isoformat()
        )

        if (
            daily_entries.get(day, 0)
            >= MAX_TRADES_PER_DAY
        ):
            continue

        should_enter, score, hourly_adx = (
            entry_signal(
                index,
                hourly_index,
                hourly_candles,
                five_minute_candles,
                hourly_indicators,
                five_minute_indicators,
                parameters,
            )
        )

        if not should_enter:
            continue

        if index + 1 >= end_index:
            continue

        atr_value = (
            five_minute_indicators[
                "atr"
            ][index]
        )

        if atr_value is None:
            continue

        next_open = (
            five_minute_candles[
                index + 1
            ].open
        )

        entry_fill = (
            next_open
            * (1.0 - SLIPPAGE_RATE)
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

        quantity = position_size(
            capital,
            entry_fill,
            stop_loss,
        )

        if quantity <= 0:
            continue

        open_trade = {
            "section": section,
            "entry_time_utc": (
                five_minute_candles[
                    index + 1
                ].open_time.isoformat()
            ),
            "entry_index": index + 1,
            "entry_price": entry_fill,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "quantity_btc": quantity,
            "hourly_adx": hourly_adx,
            "entry_score": score,
        }

        daily_entries[day] = (
            daily_entries.get(day, 0)
            + 1
        )

    if open_trade is not None:
        final_candle = (
            five_minute_candles[
                end_index - 1
            ]
        )

        closed_trade = close_short(
            open_trade,
            final_candle,
            final_candle.close,
            "END_OF_SECTION",
            (
                end_index - 1
                - int(
                    open_trade[
                        "entry_index"
                    ]
                )
            ),
        )

        trades.append(
            closed_trade
        )

        capital += (
            closed_trade.net_pnl
        )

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

    result: dict[str, Any] = {
        "section": section,
        "initial_capital": INITIAL_CAPITAL,
        "final_capital": round(
            capital,
            2,
        ),
        "return_percent": round(
            (
                capital
                / INITIAL_CAPITAL
                - 1.0
            ) * 100.0,
            4,
        ),
        "trades": len(trades),
        "win_rate_percent": round(
            (
                len(winners)
                / len(trades)
                * 100.0
            )
            if trades
            else 0.0,
            2,
        ),
        "profit_factor": (
            round(
                profit_factor,
                4,
            )
            if profit_factor is not None
            else None
        ),
        "max_drawdown_percent": round(
            maximum_drawdown,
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
        if train["profit_factor"]
        is not None
        else 0.0
    )

    validation_pf = (
        validation["profit_factor"]
        if validation["profit_factor"]
        is not None
        else 0.0
    )

    return (
        train["trades"] >= 10
        and validation["trades"] >= 5
        and train_pf >= 0.80
        and validation_pf >= 0.80
        and train[
            "max_drawdown_percent"
        ] <= 10.0
        and validation[
            "max_drawdown_percent"
        ] <= 10.0
    )


def objective(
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
        or 0.0
    )

    validation_pf = (
        validation["profit_factor"]
        or 0.0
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
        train[
            "max_drawdown_percent"
        ],
        validation[
            "max_drawdown_percent"
        ],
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


def save_candidates(
    rows: list[dict[str, Any]],
) -> None:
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
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


def save_trades(
    trades: list[Trade],
) -> None:
    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = (
        list(
            asdict(
                trades[0]
            ).keys()
        )
        if trades
        else [
            field.name
            for field in (
                Trade.__dataclass_fields__
            ).values()
        ]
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
            writer.writerow(
                asdict(trade)
            )


def main() -> None:
    hourly_candles = load_candles(
        HOURLY_FILE,
        60,
    )

    five_minute_candles = load_candles(
        FIVE_MINUTE_FILE,
        5,
    )

    overlap_start = max(
        hourly_candles[0].close_time,
        five_minute_candles[0].open_time,
    )

    overlap_end = min(
        hourly_candles[-1].close_time,
        five_minute_candles[-1].close_time,
    )

    if overlap_end <= overlap_start:
        raise ValueError(
            "Hourly and 5-minute data do not overlap"
        )

    five_minute_candles = [
        candle
        for candle in five_minute_candles
        if (
            overlap_start
            <= candle.open_time
            <= overlap_end
        )
    ]

    parameters = parameter_grid()

    breakout_periods = {
        item.breakout_period
        for item in parameters
    }

    hourly_indicators = (
        build_hourly_indicators(
            hourly_candles
        )
    )

    five_minute_indicators = (
        build_5m_indicators(
            five_minute_candles,
            breakout_periods,
        )
    )

    hourly_lookup = build_hourly_lookup(
        hourly_candles,
        five_minute_candles,
    )

    total = len(
        five_minute_candles
    )

    train_end = int(
        total * TRAIN_RATIO
    )

    validation_end = int(
        total
        * (
            TRAIN_RATIO
            + VALIDATION_RATIO
        )
    )

    print(
        "\nMULTI-TIMEFRAME OPTIMIZER"
    )
    print("=" * 72)
    print(
        f"Hourly candles: {len(hourly_candles)}"
    )
    print(
        f"5-minute overlap candles: {total}"
    )
    print(
        f"Candidates: {len(parameters)}"
    )
    print(
        "Architecture: 1H downtrend filter + 5m short entry"
    )

    candidate_rows: list[
        dict[str, Any]
    ] = []

    best_parameters: (
        Parameters | None
    ) = None

    best_train: (
        dict[str, Any] | None
    ) = None

    best_validation: (
        dict[str, Any] | None
    ) = None

    best_objective = -math.inf

    for number, candidate in enumerate(
        parameters,
        start=1,
    ):
        train = run_backtest(
            "TRAIN",
            hourly_candles,
            five_minute_candles,
            hourly_lookup,
            hourly_indicators,
            five_minute_indicators,
            candidate,
            0,
            train_end,
        )

        validation = run_backtest(
            "VALIDATION",
            hourly_candles,
            five_minute_candles,
            hourly_lookup,
            hourly_indicators,
            five_minute_indicators,
            candidate,
            train_end,
            validation_end,
        )

        score = objective(
            train,
            validation,
        )

        eligible = (
            development_eligible(
                train,
                validation,
            )
        )

        row = {
            **asdict(candidate),
            "objective": round(
                score,
                6,
            ),
            "eligible": eligible,
            "train_return": train[
                "return_percent"
            ],
            "train_trades": train[
                "trades"
            ],
            "train_pf": train[
                "profit_factor"
            ],
            "train_dd": train[
                "max_drawdown_percent"
            ],
            "validation_return": validation[
                "return_percent"
            ],
            "validation_trades": validation[
                "trades"
            ],
            "validation_pf": validation[
                "profit_factor"
            ],
            "validation_dd": validation[
                "max_drawdown_percent"
            ],
        }

        candidate_rows.append(row)

        if (
            eligible
            and score > best_objective
        ):
            best_objective = score
            best_parameters = candidate
            best_train = train
            best_validation = validation

        if number % 32 == 0:
            print(
                f"Checked {number}/{len(parameters)} candidates"
            )

    save_candidates(
        candidate_rows
    )

    eligible_rows = [
        row
        for row in candidate_rows
        if row["eligible"]
    ]

    eligible_rows.sort(
        key=lambda row: row["objective"],
        reverse=True,
    )

    print(
        "\nDevelopment-eligible: "
        f"{len(eligible_rows)}/{len(candidate_rows)}"
    )

    if eligible_rows:
        print(
            "\nTOP 10 DEVELOPMENT RESULTS"
        )
        print("-" * 72)

        for rank, row in enumerate(
            eligible_rows[:10],
            start=1,
        ):
            print(
                f"#{rank} "
                f"train={row['train_return']:.3f}% "
                f"PF={row['train_pf']} "
                f"trades={row['train_trades']} | "
                f"validation={row['validation_return']:.3f}% "
                f"PF={row['validation_pf']} "
                f"trades={row['validation_trades']}"
            )

    REPORTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    if (
        best_parameters is None
        or best_train is None
        or best_validation is None
    ):
        summary = {
            "architecture": (
                "1H downtrend filter "
                "+ 5m short entry"
            ),
            "hourly_rows": len(
                hourly_candles
            ),
            "five_minute_rows": total,
            "candidates_tested": len(
                parameters
            ),
            "development_eligible": 0,
            "verdict": (
                "NO_VALID_MULTITIMEFRAME_STRATEGY"
            ),
            "important_note": (
                "The final test remained untouched "
                "because no strategy qualified on "
                "TRAIN and VALIDATION."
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
        print("-" * 72)
        print(
            "NO_VALID_MULTITIMEFRAME_STRATEGY"
        )
        print(
            "The final test remains untouched."
        )
        print(
            f"\nCandidates: {CANDIDATES_FILE}"
        )
        print(
            f"Summary: {SUMMARY_FILE}"
        )
        return

    final_test = run_backtest(
        "FINAL_TEST",
        hourly_candles,
        five_minute_candles,
        hourly_lookup,
        hourly_indicators,
        five_minute_indicators,
        best_parameters,
        validation_end,
        total - 1,
        collect_trades=True,
    )

    final_trades = final_test.pop(
        "trades_data",
        [],
    )

    save_trades(
        final_trades
    )

    final_pf = (
        final_test["profit_factor"]
        if final_test["profit_factor"]
        is not None
        else 0.0
    )

    passed = (
        final_test[
            "return_percent"
        ] > 0
        and final_pf >= 1.10
        and final_test["trades"] >= 8
        and final_test[
            "max_drawdown_percent"
        ] <= 8.0
    )

    verdict = (
        "PAPER_TEST_CANDIDATE"
        if passed
        else "RESEARCH_ONLY"
    )

    summary = {
        "architecture": (
            "1H downtrend filter "
            "+ 5m short entry"
        ),
        "hourly_rows": len(
            hourly_candles
        ),
        "five_minute_rows": total,
        "candidates_tested": len(
            parameters
        ),
        "development_eligible": len(
            eligible_rows
        ),
        "selected_parameters": asdict(
            best_parameters
        ),
        "selection_objective": round(
            best_objective,
            6,
        ),
        "train": best_train,
        "validation": best_validation,
        "final_test": final_test,
        "verdict": verdict,
        "important_note": (
            "The final test was not used to select "
            "the parameters."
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

    print("\nSELECTED PARAMETERS")
    print("-" * 72)

    for key, value in asdict(
        best_parameters
    ).items():
        print(f"{key}: {value}")

    print("\nTRAIN")
    print("-" * 72)
    print(
        json.dumps(
            best_train,
            indent=4,
        )
    )

    print("\nVALIDATION")
    print("-" * 72)
    print(
        json.dumps(
            best_validation,
            indent=4,
        )
    )

    print(
        "\nFINAL TEST — NOT USED FOR SELECTION"
    )
    print("-" * 72)
    print(
        json.dumps(
            final_test,
            indent=4,
        )
    )

    print("\nVERDICT")
    print("-" * 72)
    print(verdict)

    print(
        f"\nCandidates: {CANDIDATES_FILE}"
    )
    print(
        f"Summary: {SUMMARY_FILE}"
    )
    print(
        f"Final trades: {FINAL_TRADES_FILE}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"Multi-timeframe optimizer error: {error}"
        )
        raise

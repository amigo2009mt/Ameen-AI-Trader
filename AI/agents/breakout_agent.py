import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANDLES_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"

LOOKBACK_HOURS = 48
VOLUME_LOOKBACK = 24
ATR_PERIOD = 14


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_candles():
    if not CANDLES_FILE.exists():
        raise FileNotFoundError(
            f"Candles file not found: {CANDLES_FILE}"
        )

    candles = []

    with CANDLES_FILE.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for raw_row in reader:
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

            if (
                open_price is not None
                and high is not None
                and low is not None
                and close is not None
                and open_price > 0
                and high > 0
                and low > 0
                and close > 0
            ):
                candles.append(
                    {
                        "open": open_price,
                        "high": high,
                        "low": low,
                        "close": close,
                        "volume": volume,
                    }
                )

    minimum_rows = LOOKBACK_HOURS + ATR_PERIOD + 10

    if len(candles) < minimum_rows:
        raise ValueError(
            "Not enough candle data for breakout analysis"
        )

    return candles


def calculate_atr(candles):
    true_ranges = []

    for index in range(1, len(candles)):
        current = candles[index]
        previous_close = candles[index - 1]["close"]

        true_range = max(
            current["high"] - current["low"],
            abs(current["high"] - previous_close),
            abs(current["low"] - previous_close),
        )

        true_ranges.append(true_range)

    return sum(true_ranges[-ATR_PERIOD:]) / ATR_PERIOD


def calculate_volume_ratio(candles):
    current_volume = candles[-1]["volume"]

    previous_volumes = [
        candle["volume"]
        for candle in candles[-(VOLUME_LOOKBACK + 1):-1]
        if candle["volume"] is not None
        and candle["volume"] > 0
    ]

    if (
        current_volume is None
        or current_volume <= 0
        or not previous_volumes
    ):
        return None

    average_volume = (
        sum(previous_volumes) / len(previous_volumes)
    )

    if average_volume <= 0:
        return None

    return current_volume / average_volume


def analyze_breakout(candles):
    current = candles[-1]

    previous_range = candles[
        -(LOOKBACK_HOURS + 1):-1
    ]

    resistance = max(
        candle["high"] for candle in previous_range
    )

    support = min(
        candle["low"] for candle in previous_range
    )

    atr = calculate_atr(candles)
    volume_ratio = calculate_volume_ratio(candles)

    breakout_buffer = max(
        atr * 0.10,
        current["close"] * 0.0005,
    )

    score = 0.0
    reasons = []
    breakout_type = "NONE"

    bullish_candle = current["close"] > current["open"]
    bearish_candle = current["close"] < current["open"]

    candle_range = current["high"] - current["low"]

    if candle_range > 0:
        close_position = (
            current["close"] - current["low"]
        ) / candle_range
    else:
        close_position = 0.5

    upward_breakout = (
        current["close"]
        > resistance + breakout_buffer
    )

    downward_breakout = (
        current["close"]
        < support - breakout_buffer
    )

    if upward_breakout:
        breakout_type = "UPWARD"
        score += 0.60

        reasons.append(
            "Price closed above the recent resistance range"
        )

        if volume_ratio is not None:
            if volume_ratio >= 1.50:
                score += 0.25
                reasons.append(
                    "Breakout is confirmed by very strong volume"
                )
            elif volume_ratio >= 1.20:
                score += 0.15
                reasons.append(
                    "Breakout is supported by above-average volume"
                )
            elif volume_ratio < 0.80:
                score -= 0.20
                reasons.append(
                    "Breakout volume is weak"
                )

        if bullish_candle and close_position >= 0.75:
            score += 0.15
            reasons.append(
                "Candle closed strongly near its high"
            )

    elif downward_breakout:
        breakout_type = "DOWNWARD"
        score -= 0.60

        reasons.append(
            "Price closed below the recent support range"
        )

        if volume_ratio is not None:
            if volume_ratio >= 1.50:
                score -= 0.25
                reasons.append(
                    "Breakdown is confirmed by very strong volume"
                )
            elif volume_ratio >= 1.20:
                score -= 0.15
                reasons.append(
                    "Breakdown is supported by above-average volume"
                )
            elif volume_ratio < 0.80:
                score += 0.20
                reasons.append(
                    "Breakdown volume is weak"
                )

        if bearish_candle and close_position <= 0.25:
            score -= 0.15
            reasons.append(
                "Candle closed strongly near its low"
            )

    else:
        if (
            current["high"] > resistance
            and current["close"] <= resistance
        ):
            reasons.append(
                "Price moved above resistance but failed to close above it"
            )
            reasons.append(
                "Possible false upward breakout"
            )

        elif (
            current["low"] < support
            and current["close"] >= support
        ):
            reasons.append(
                "Price moved below support but recovered before closing"
            )
            reasons.append(
                "Possible false downward breakout"
            )

        else:
            reasons.append(
                "No confirmed breakout from the recent range"
            )

    score = max(-1.0, min(1.0, score))
    confidence = round(abs(score) * 100, 2)

    if score >= 0.40:
        signal = "BUY"
    elif score <= -0.40:
        signal = "SELL"
    else:
        signal = "WAIT"

    range_width_percent = (
        (resistance - support) / current["close"]
    ) * 100

    return {
        "agent": "breakout",
        "signal": signal,
        "score": round(score, 4),
        "confidence": confidence,
        "breakout_type": breakout_type,
        "current_price": round(current["close"], 2),
        "recent_resistance": round(resistance, 2),
        "recent_support": round(support, 2),
        "range_width_percent": round(
            range_width_percent,
            3,
        ),
        "volume_ratio": (
            round(volume_ratio, 3)
            if volume_ratio is not None
            else None
        ),
        "atr": round(atr, 2),
        "reasons": reasons,
    }


def main():
    candles = load_candles()
    result = analyze_breakout(candles)

    print("\nBREAKOUT AGENT RESULT")
    print("=" * 50)
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Breakout agent error: {error}")
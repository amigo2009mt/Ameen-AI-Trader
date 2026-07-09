import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANDLES_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"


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

    with CANDLES_FILE.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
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

            timestamp = (
                row.get("timestamp")
                or row.get("datetime")
                or row.get("date")
                or row.get("time")
            )

            if (
                open_price is not None
                and high is not None
                and low is not None
                and close is not None
                and open_price > 0
                and high > 0
                and low > 0
                and close > 0
                and high >= max(open_price, close)
                and low <= min(open_price, close)
            ):
                candles.append(
                    {
                        "open": open_price,
                        "high": high,
                        "low": low,
                        "close": close,
                        "timestamp": timestamp,
                    }
                )

    if len(candles) < 10:
        raise ValueError(
            "Not enough candle data for candlestick analysis"
        )

    return candles


def candle_details(candle):
    open_price = candle["open"]
    high = candle["high"]
    low = candle["low"]
    close = candle["close"]

    candle_range = high - low
    body = abs(close - open_price)

    upper_wick = high - max(open_price, close)
    lower_wick = min(open_price, close) - low

    if candle_range > 0:
        body_ratio = body / candle_range
        close_position = (close - low) / candle_range
    else:
        body_ratio = 0.0
        close_position = 0.5

    return {
        "body": body,
        "range": candle_range,
        "upper_wick": upper_wick,
        "lower_wick": lower_wick,
        "body_ratio": body_ratio,
        "close_position": close_position,
        "bullish": close > open_price,
        "bearish": close < open_price,
    }


def analyze_candlestick(candles, ignore_last_open=True):
    if ignore_last_open:
        current = candles[-2]
        previous = candles[-3]
        earlier = candles[-4]
        last_three_closed = candles[-4:-1]
    else:
        current = candles[-1]
        previous = candles[-2]
        earlier = candles[-3]
        last_three_closed = candles[-3:]

    current_info = candle_details(current)
    previous_info = candle_details(previous)

    score = 0.0
    reasons = []
    patterns = []

    current_body = max(current_info["body"], 0.00000001)

    # Bullish engulfing
    bullish_engulfing = (
        current_info["bullish"]
        and previous_info["bearish"]
        and current["open"] <= previous["close"]
        and current["close"] >= previous["open"]
    )

    if bullish_engulfing:
        score += 0.80
        patterns.append("BULLISH_ENGULFING")
        reasons.append(
            "Bullish engulfing pattern detected"
        )

    # Bearish engulfing
    bearish_engulfing = (
        current_info["bearish"]
        and previous_info["bullish"]
        and current["open"] >= previous["close"]
        and current["close"] <= previous["open"]
    )

    if bearish_engulfing:
        score -= 0.80
        patterns.append("BEARISH_ENGULFING")
        reasons.append(
            "Bearish engulfing pattern detected"
        )

    # Hammer
    hammer = (
        current_info["lower_wick"] >= current_body * 2
        and current_info["upper_wick"] <= current_body
        and current_info["close_position"] >= 0.60
    )

    previous_downward_move = (
        previous["close"] < earlier["close"]
    )

    if hammer and previous_downward_move:
        score += 0.60
        patterns.append("HAMMER")
        reasons.append(
            "Hammer appeared after downward price movement"
        )

    # Shooting star
    shooting_star = (
        current_info["upper_wick"] >= current_body * 2
        and current_info["lower_wick"] <= current_body
        and current_info["close_position"] <= 0.40
    )

    previous_upward_move = (
        previous["close"] > earlier["close"]
    )

    if shooting_star and previous_upward_move:
        score -= 0.60
        patterns.append("SHOOTING_STAR")
        reasons.append(
            "Shooting star appeared after upward price movement"
        )

    # Doji
    if current_info["body_ratio"] <= 0.10:
        patterns.append("DOJI")
        reasons.append(
            "Doji candle shows market indecision"
        )

        score *= 0.60

    # Strong directional candle
    elif current_info["body_ratio"] >= 0.65:
        if current_info["bullish"]:
            score += 0.35
            patterns.append("STRONG_BULLISH_CANDLE")
            reasons.append(
                "Candle has a strong bullish body"
            )

        elif current_info["bearish"]:
            score -= 0.35
            patterns.append("STRONG_BEARISH_CANDLE")
            reasons.append(
                "Candle has a strong bearish body"
            )

    # Three consecutive bullish or bearish closes

    if all(
        candle["close"] > candle["open"]
        for candle in last_three_closed
    ):
        score += 0.25
        patterns.append("THREE_BULLISH_CANDLES")
        reasons.append(
            "Three consecutive closed candles are bullish"
        )

    elif all(
        candle["close"] < candle["open"]
        for candle in last_three_closed
    ):
        score -= 0.25
        patterns.append("THREE_BEARISH_CANDLES")
        reasons.append(
            "Three consecutive closed candles are bearish"
        )

    if not patterns:
        reasons.append(
            "No important candlestick pattern detected"
        )

    score = max(-1.0, min(1.0, score))
    confidence = round(abs(score) * 100, 2)

    if score >= 0.40:
        signal = "BUY"
    elif score <= -0.40:
        signal = "SELL"
    else:
        signal = "WAIT"

    return {
        "agent": "candlestick",
        "signal": signal,
        "score": round(score, 4),
        "confidence": confidence,
        "analyzed_candle_time": current["timestamp"],
        "open": round(current["open"], 2),
        "high": round(current["high"], 2),
        "low": round(current["low"], 2),
        "close": round(current["close"], 2),
        "body_ratio": round(
            current_info["body_ratio"],
            4,
        ),
        "patterns": patterns,
        "reasons": reasons,
    }


def main():
    candles = load_candles()
    result = analyze_candlestick(candles)

    print("\nCANDLESTICK AGENT RESULT")
    print("=" * 50)
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Candlestick agent error: {error}")
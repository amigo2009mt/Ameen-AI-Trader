import csv
import json
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANDLES_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"

REGIME_PERIOD = 72
CHOPPINESS_PERIOD = 48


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

    minimum_rows = max(
        REGIME_PERIOD,
        CHOPPINESS_PERIOD,
    ) + 10

    if len(candles) < minimum_rows:
        raise ValueError(
            "Not enough candle data for market regime analysis"
        )

    # تجاهل آخر شمعة لأنها قد تكون ما زالت مفتوحة
    return candles[:-1]


def calculate_true_range(current, previous_close):
    return max(
        current["high"] - current["low"],
        abs(current["high"] - previous_close),
        abs(current["low"] - previous_close),
    )


def calculate_choppiness(candles, period):
    recent = candles[-period:]

    true_ranges = []

    for index in range(1, len(recent)):
        true_range = calculate_true_range(
            recent[index],
            recent[index - 1]["close"],
        )

        true_ranges.append(true_range)

    highest_high = max(
        candle["high"] for candle in recent
    )

    lowest_low = min(
        candle["low"] for candle in recent
    )

    price_range = highest_high - lowest_low

    if price_range <= 0:
        return 100.0

    true_range_sum = sum(true_ranges)

    if true_range_sum <= 0:
        return 100.0

    choppiness = (
        100
        * math.log10(true_range_sum / price_range)
        / math.log10(period)
    )

    return max(0.0, min(100.0, choppiness))


def calculate_trend_regression(closes):
    log_prices = [
        math.log(price)
        for price in closes
    ]

    count = len(log_prices)
    x_values = list(range(count))

    x_mean = sum(x_values) / count
    y_mean = sum(log_prices) / count

    numerator = sum(
        (x - x_mean) * (y - y_mean)
        for x, y in zip(x_values, log_prices)
    )

    denominator = sum(
        (x - x_mean) ** 2
        for x in x_values
    )

    if denominator == 0:
        return 0.0, 0.0

    slope = numerator / denominator
    intercept = y_mean - slope * x_mean

    predicted = [
        intercept + slope * x
        for x in x_values
    ]

    total_variation = sum(
        (value - y_mean) ** 2
        for value in log_prices
    )

    unexplained_variation = sum(
        (actual - estimate) ** 2
        for actual, estimate in zip(
            log_prices,
            predicted,
        )
    )

    if total_variation == 0:
        r_squared = 0.0
    else:
        r_squared = (
            1
            - unexplained_variation
            / total_variation
        )

    hourly_slope_percent = (
        math.exp(slope) - 1
    ) * 100

    return hourly_slope_percent, max(
        0.0,
        min(1.0, r_squared),
    )


def calculate_return_percent(candles, period):
    recent = candles[-period:]

    first_close = recent[0]["close"]
    last_close = recent[-1]["close"]

    return (
        (last_close - first_close)
        / first_close
    ) * 100


def analyze_market_regime(candles):
    recent = candles[-REGIME_PERIOD:]
    closes = [
        candle["close"]
        for candle in recent
    ]

    choppiness = calculate_choppiness(
        candles,
        CHOPPINESS_PERIOD,
    )

    slope_percent, r_squared = (
        calculate_trend_regression(closes)
    )

    return_percent = calculate_return_percent(
        candles,
        REGIME_PERIOD,
    )

    reasons = []

    if (
        choppiness <= 38.2
        and r_squared >= 0.45
        and return_percent >= 1.0
    ):
        regime = "TRENDING_UP"
        trend_bias = "BULLISH"
        strategy_preference = "TREND_FOLLOWING"

        reasons.append(
            "Market movement is directional rather than choppy"
        )
        reasons.append(
            "Regression confirms a consistent upward trend"
        )

    elif (
        choppiness <= 38.2
        and r_squared >= 0.45
        and return_percent <= -1.0
    ):
        regime = "TRENDING_DOWN"
        trend_bias = "BEARISH"
        strategy_preference = "TREND_FOLLOWING"

        reasons.append(
            "Market movement is directional rather than choppy"
        )
        reasons.append(
            "Regression confirms a consistent downward trend"
        )

    elif choppiness >= 61.8:
        regime = "RANGE"
        trend_bias = "NEUTRAL"
        strategy_preference = "MEAN_REVERSION"

        reasons.append(
            "Market movement is highly choppy"
        )
        reasons.append(
            "Support, resistance and RSI should receive more weight"
        )

    elif (
        r_squared <= 0.20
        and abs(return_percent) < 1.0
    ):
        regime = "RANGE"
        trend_bias = "NEUTRAL"
        strategy_preference = "MEAN_REVERSION"

        reasons.append(
            "No reliable directional trend was detected"
        )
        reasons.append(
            "Price movement is mostly sideways"
        )

    else:
        regime = "TRANSITION"
        trend_bias = (
            "BULLISH"
            if return_percent > 0
            else "BEARISH"
            if return_percent < 0
            else "NEUTRAL"
        )

        strategy_preference = "CAUTIOUS"

        reasons.append(
            "The market is transitioning between regimes"
        )
        reasons.append(
            "Final decisions should require stronger agreement"
        )

    if regime in {"TRENDING_UP", "TRENDING_DOWN"}:
        recommended_weights = {
            "trend": 1.30,
            "macd": 1.20,
            "breakout": 1.20,
            "rsi": 0.70,
            "support_resistance": 0.80,
        }

    elif regime == "RANGE":
        recommended_weights = {
            "trend": 0.65,
            "macd": 0.75,
            "breakout": 0.70,
            "rsi": 1.25,
            "support_resistance": 1.30,
        }

    else:
        recommended_weights = {
            "trend": 0.80,
            "macd": 0.80,
            "breakout": 0.75,
            "rsi": 0.90,
            "support_resistance": 1.00,
        }

    confidence = round(
        min(
            100.0,
            (
                abs(50 - choppiness)
                + r_squared * 50
            ),
        ),
        2,
    )

    return {
        "agent": "market_regime",
        "regime": regime,
        "trend_bias": trend_bias,
        "strategy_preference": strategy_preference,
        "confidence": confidence,
        "return_72h_percent": round(
            return_percent,
            3,
        ),
        "hourly_trend_slope_percent": round(
            slope_percent,
            5,
        ),
        "trend_r_squared": round(
            r_squared,
            4,
        ),
        "choppiness_index": round(
            choppiness,
            2,
        ),
        "recommended_weights": recommended_weights,
        "reasons": reasons,
    }


def main():
    candles = load_candles()
    result = analyze_market_regime(candles)

    print("\nMARKET REGIME AGENT RESULT")
    print("=" * 50)
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Market regime agent error: {error}")
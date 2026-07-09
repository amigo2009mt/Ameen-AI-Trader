import csv
import json
import statistics
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANDLES_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"

ATR_PERIOD = 14
HISTORY_HOURS = 720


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

            high = safe_float(row.get("high"))
            low = safe_float(row.get("low"))
            close = safe_float(row.get("close"))

            if (
                high is not None
                and low is not None
                and close is not None
                and high > 0
                and low > 0
                and close > 0
            ):
                candles.append(
                    {
                        "high": high,
                        "low": low,
                        "close": close,
                    }
                )

    if len(candles) < 100:
        raise ValueError(
            "Not enough candle data for volatility analysis"
        )

    return candles


def calculate_true_ranges(candles):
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

    return true_ranges


def calculate_atr_percent_series(candles):
    true_ranges = calculate_true_ranges(candles)
    atr_percent_values = []

    for index in range(ATR_PERIOD - 1, len(true_ranges)):
        atr = sum(
            true_ranges[
                index - ATR_PERIOD + 1:
                index + 1
            ]
        ) / ATR_PERIOD

        close_index = index + 1
        close = candles[close_index]["close"]

        atr_percent = (atr / close) * 100
        atr_percent_values.append(atr_percent)

    return atr_percent_values


def calculate_return_volatility(candles, hours=24):
    recent = candles[-(hours + 1):]
    returns = []

    for index in range(1, len(recent)):
        previous_close = recent[index - 1]["close"]
        current_close = recent[index]["close"]

        hourly_return = (
            (current_close - previous_close)
            / previous_close
        ) * 100

        returns.append(hourly_return)

    if len(returns) < 2:
        return 0.0

    return statistics.stdev(returns)


def percentile_rank(values, current_value):
    if not values:
        return 0.0

    count = sum(
        1
        for value in values
        if value <= current_value
    )

    return (count / len(values)) * 100


def analyze_volatility(candles):
    atr_percent_series = calculate_atr_percent_series(candles)

    if not atr_percent_series:
        raise ValueError("Could not calculate ATR volatility")

    current_atr_percent = atr_percent_series[-1]

    history = atr_percent_series[-HISTORY_HOURS:]

    atr_percentile = percentile_rank(
        history,
        current_atr_percent,
    )

    hourly_volatility_24h = calculate_return_volatility(
        candles,
        hours=24,
    )

    reasons = []

    if atr_percentile >= 95:
        risk_level = "EXTREME"
        trade_allowed = False
        position_size_multiplier = 0.0
        risk_score = -1.0

        reasons.append(
            "Current volatility is among the highest 5% "
            "of recent market conditions"
        )
        reasons.append(
            "New trades should be blocked"
        )

    elif atr_percentile >= 80:
        risk_level = "HIGH"
        trade_allowed = True
        position_size_multiplier = 0.35
        risk_score = -0.75

        reasons.append(
            "Volatility is significantly above normal"
        )
        reasons.append(
            "Position size should be strongly reduced"
        )

    elif atr_percentile >= 60:
        risk_level = "ELEVATED"
        trade_allowed = True
        position_size_multiplier = 0.65
        risk_score = -0.40

        reasons.append(
            "Volatility is moderately above normal"
        )
        reasons.append(
            "Use a reduced position size"
        )

    elif atr_percentile <= 20:
        risk_level = "LOW"
        trade_allowed = True
        position_size_multiplier = 0.75
        risk_score = -0.15

        reasons.append(
            "Volatility is unusually low"
        )
        reasons.append(
            "A future breakout is possible, so avoid oversized trades"
        )

    else:
        risk_level = "NORMAL"
        trade_allowed = True
        position_size_multiplier = 1.0
        risk_score = 0.0

        reasons.append(
            "Volatility is within the normal recent range"
        )

    return {
        "agent": "volatility",
        "risk_level": risk_level,
        "trade_allowed": trade_allowed,
        "position_size_multiplier": (
            position_size_multiplier
        ),
        "risk_score": risk_score,
        "atr_14_percent": round(
            current_atr_percent,
            4,
        ),
        "atr_percentile": round(
            atr_percentile,
            2,
        ),
        "hourly_volatility_24h": round(
            hourly_volatility_24h,
            4,
        ),
        "reasons": reasons,
    }


def main():
    candles = load_candles()
    result = analyze_volatility(candles)

    print("\nVOLATILITY AGENT RESULT")
    print("=" * 50)
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Volatility agent error: {error}")
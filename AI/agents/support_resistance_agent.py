import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANDLES_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"

LOOKBACK_HOURS = 240
PIVOT_LEFT = 3
PIVOT_RIGHT = 3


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
            "Not enough candle data for support/resistance analysis"
        )

    return candles


def calculate_atr(candles, period=14):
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

    if len(true_ranges) < period:
        raise ValueError("Not enough data to calculate ATR")

    return sum(true_ranges[-period:]) / period


def find_pivot_levels(candles):
    recent = candles[
        -(LOOKBACK_HOURS + PIVOT_LEFT + PIVOT_RIGHT):
    ]

    support_candidates = []
    resistance_candidates = []

    for index in range(
        PIVOT_LEFT,
        len(recent) - PIVOT_RIGHT,
    ):
        current = recent[index]

        window = recent[
            index - PIVOT_LEFT:
            index + PIVOT_RIGHT + 1
        ]

        window_lows = [candle["low"] for candle in window]
        window_highs = [candle["high"] for candle in window]

        if current["low"] == min(window_lows):
            support_candidates.append(current["low"])

        if current["high"] == max(window_highs):
            resistance_candidates.append(current["high"])

    return support_candidates, resistance_candidates


def cluster_levels(levels, tolerance):
    if not levels:
        return []

    sorted_levels = sorted(levels)
    clusters = []

    for level in sorted_levels:
        added = False

        for cluster in clusters:
            cluster_average = (
                sum(cluster["values"]) / len(cluster["values"])
            )

            if abs(level - cluster_average) <= tolerance:
                cluster["values"].append(level)
                added = True
                break

        if not added:
            clusters.append({"values": [level]})

    results = []

    for cluster in clusters:
        average_level = (
            sum(cluster["values"]) / len(cluster["values"])
        )

        results.append(
            {
                "level": average_level,
                "touches": len(cluster["values"]),
            }
        )

    return results


def nearest_level(levels, current_price, level_type):
    if level_type == "support":
        valid = [
            level
            for level in levels
            if level["level"] <= current_price
        ]

        if not valid:
            return None

        return max(valid, key=lambda item: item["level"])

    valid = [
        level
        for level in levels
        if level["level"] >= current_price
    ]

    if not valid:
        return None

    return min(valid, key=lambda item: item["level"])


def analyze_support_resistance(candles):
    current_price = candles[-1]["close"]
    atr = calculate_atr(candles)

    support_candidates, resistance_candidates = (
        find_pivot_levels(candles)
    )

    cluster_tolerance = max(
        atr * 0.75,
        current_price * 0.0025,
    )

    support_levels = cluster_levels(
        support_candidates,
        cluster_tolerance,
    )

    resistance_levels = cluster_levels(
        resistance_candidates,
        cluster_tolerance,
    )

    support = nearest_level(
        support_levels,
        current_price,
        "support",
    )

    resistance = nearest_level(
        resistance_levels,
        current_price,
        "resistance",
    )

    score = 0.0
    reasons = []

    zone_width = max(
        atr * 0.60,
        current_price * 0.002,
    )

    support_distance_percent = None
    resistance_distance_percent = None

    if support is not None:
        support_distance = current_price - support["level"]

        support_distance_percent = (
            support_distance / current_price
        ) * 100

        if support_distance <= zone_width:
            touch_strength = min(
                support["touches"] / 4,
                1.0,
            )

            support_score = 0.45 + (0.30 * touch_strength)
            score += support_score

            reasons.append(
                "Price is close to a confirmed support zone"
            )
            reasons.append(
                f"Support zone has {support['touches']} pivot touches"
            )
        else:
            reasons.append(
                "Nearest support is not close enough for a buy signal"
            )
    else:
        reasons.append("No confirmed support below the current price")

    if resistance is not None:
        resistance_distance = (
            resistance["level"] - current_price
        )

        resistance_distance_percent = (
            resistance_distance / current_price
        ) * 100

        if resistance_distance <= zone_width:
            touch_strength = min(
                resistance["touches"] / 4,
                1.0,
            )

            resistance_score = 0.45 + (
                0.30 * touch_strength
            )

            score -= resistance_score

            reasons.append(
                "Price is close to a confirmed resistance zone"
            )
            reasons.append(
                f"Resistance zone has "
                f"{resistance['touches']} pivot touches"
            )
        else:
            reasons.append(
                "Nearest resistance is not close enough "
                "for a sell signal"
            )
    else:
        reasons.append(
            "No confirmed resistance above the current price"
        )

    score = max(-1.0, min(1.0, score))
    confidence = round(abs(score) * 100, 2)

    if score >= 0.35:
        signal = "BUY"
    elif score <= -0.35:
        signal = "SELL"
    else:
        signal = "WAIT"

    return {
        "agent": "support_resistance",
        "signal": signal,
        "score": round(score, 4),
        "confidence": confidence,
        "current_price": round(current_price, 2),
        "support": (
            round(support["level"], 2)
            if support is not None
            else None
        ),
        "support_touches": (
            support["touches"]
            if support is not None
            else 0
        ),
        "support_distance_percent": (
            round(support_distance_percent, 3)
            if support_distance_percent is not None
            else None
        ),
        "resistance": (
            round(resistance["level"], 2)
            if resistance is not None
            else None
        ),
        "resistance_touches": (
            resistance["touches"]
            if resistance is not None
            else 0
        ),
        "resistance_distance_percent": (
            round(resistance_distance_percent, 3)
            if resistance_distance_percent is not None
            else None
        ),
        "atr": round(atr, 2),
        "reasons": reasons,
    }


def main():
    candles = load_candles()
    result = analyze_support_resistance(candles)

    print("\nSUPPORT AND RESISTANCE AGENT RESULT")
    print("=" * 55)
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"Support/resistance agent error: {error}"
        )
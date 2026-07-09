import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"
OUTPUT_FILE = PROJECT_ROOT / "Data" / "btc_ml_features.csv"

SMA_SHORT = 20
SMA_LONG = 50
MOMENTUM_WINDOW = 6
VOLATILITY_WINDOW = 24
TARGET_HOURS = 6
TARGET_THRESHOLD = 0.01


def load_candles():
    if not INPUT_FILE.exists():
        raise FileNotFoundError("Hourly candle file was not found.")

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    candles = []

    for row in rows:
        candles.append(
            {
                "time": row["open_time_utc"],
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
                "trades": int(row["trades"]),
            }
        )

    minimum_rows = max(
        SMA_LONG,
        MOMENTUM_WINDOW,
        VOLATILITY_WINDOW,
    ) + TARGET_HOURS

    if len(candles) < minimum_rows:
        raise ValueError("Not enough candle data to create features.")

    return candles


def average(values):
    return sum(values) / len(values)


def calculate_standard_deviation(values):
    mean_value = average(values)

    variance = sum(
        (value - mean_value) ** 2
        for value in values
    ) / len(values)

    return variance ** 0.5


def build_features(candles):
    feature_rows = []

    start_index = max(
        SMA_LONG,
        MOMENTUM_WINDOW,
        VOLATILITY_WINDOW,
    )

    end_index = len(candles) - TARGET_HOURS

    for index in range(start_index, end_index):
        candle = candles[index]
        close_price = candle["close"]

        short_closes = [
            candles[position]["close"]
            for position in range(
                index - SMA_SHORT + 1,
                index + 1,
            )
        ]

        long_closes = [
            candles[position]["close"]
            for position in range(
                index - SMA_LONG + 1,
                index + 1,
            )
        ]

        volatility_closes = [
            candles[position]["close"]
            for position in range(
                index - VOLATILITY_WINDOW + 1,
                index + 1,
            )
        ]

        volume_values = [
            candles[position]["volume"]
            for position in range(
                index - VOLATILITY_WINDOW + 1,
                index + 1,
            )
        ]

        sma_short = average(short_closes)
        sma_long = average(long_closes)

        previous_momentum_price = candles[
            index - MOMENTUM_WINDOW
        ]["close"]

        momentum_percent = (
            (close_price - previous_momentum_price)
            / previous_momentum_price
        ) * 100

        volatility_percent = (
            calculate_standard_deviation(volatility_closes)
            / average(volatility_closes)
        ) * 100

        average_volume = average(volume_values)

        if average_volume == 0:
            volume_ratio = 0.0
        else:
            volume_ratio = candle["volume"] / average_volume

        candle_range_percent = (
            (candle["high"] - candle["low"])
            / candle["open"]
        ) * 100

        body_percent = (
            (candle["close"] - candle["open"])
            / candle["open"]
        ) * 100

        future_close = candles[index + TARGET_HOURS]["close"]

        future_return = (
            (future_close - close_price)
            / close_price
        )

        target_up = 1 if future_return >= TARGET_THRESHOLD else 0

        feature_rows.append(
            {
                "time": candle["time"],
                "close": close_price,
                "sma_20": sma_short,
                "sma_50": sma_long,
                "sma_ratio": sma_short / sma_long,
                "momentum_6h_percent": momentum_percent,
                "volatility_24h_percent": volatility_percent,
                "volume_ratio_24h": volume_ratio,
                "candle_range_percent": candle_range_percent,
                "candle_body_percent": body_percent,
                "trades": candle["trades"],
                "future_return_6h_percent": future_return * 100,
                "target_up_1pct_6h": target_up,
            }
        )

    return feature_rows


def save_features(feature_rows):
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "time",
        "close",
        "sma_20",
        "sma_50",
        "sma_ratio",
        "momentum_6h_percent",
        "volatility_24h_percent",
        "volume_ratio_24h",
        "candle_range_percent",
        "candle_body_percent",
        "trades",
        "future_return_6h_percent",
        "target_up_1pct_6h",
    ]

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(feature_rows)


def print_summary(feature_rows):
    positive_targets = sum(
        row["target_up_1pct_6h"]
        for row in feature_rows
    )

    negative_targets = len(feature_rows) - positive_targets

    positive_percent = (
        positive_targets / len(feature_rows)
    ) * 100

    print("ML FEATURE PREPARATION")
    print("----------------------")
    print(f"Feature rows created: {len(feature_rows)}")
    print(f"Positive targets: {positive_targets}")
    print(f"Negative targets: {negative_targets}")
    print(f"Positive target rate: {positive_percent:.2f}%")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    try:
        candle_data = load_candles()
        features = build_features(candle_data)
        save_features(features)
        print_summary(features)

    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"Feature preparation error: {error}")
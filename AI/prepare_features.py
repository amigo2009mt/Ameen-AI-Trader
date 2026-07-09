import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"
OUTPUT_FILE = PROJECT_ROOT / "Data" / "btc_ml_features.csv"

SMA_SHORT = 20
SMA_LONG = 50
SMA_TREND = 200

RSI_WINDOW = 14
ATR_WINDOW = 14
VOLATILITY_WINDOW = 24
VOLUME_WINDOW = 24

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
        SMA_TREND,
        RSI_WINDOW + 1,
        ATR_WINDOW + 1,
        VOLATILITY_WINDOW,
        VOLUME_WINDOW,
        24,
    ) + TARGET_HOURS

    if len(candles) < minimum_rows:
        raise ValueError("Not enough candle data to create features.")

    return candles


def average(values):
    return sum(values) / len(values)


def standard_deviation(values):
    mean_value = average(values)

    variance = sum(
        (value - mean_value) ** 2
        for value in values
    ) / len(values)

    return variance ** 0.5


def percentage_return(current_price, previous_price):
    if previous_price == 0:
        return 0.0

    return (
        (current_price - previous_price)
        / previous_price
    ) * 100


def calculate_rsi(candles, index, window):
    gains = []
    losses = []

    start_index = index - window + 1

    for position in range(start_index, index + 1):
        current_close = candles[position]["close"]
        previous_close = candles[position - 1]["close"]

        change = current_close - previous_close

        if change > 0:
            gains.append(change)
            losses.append(0.0)
        else:
            gains.append(0.0)
            losses.append(abs(change))

    average_gain = average(gains)
    average_loss = average(losses)

    if average_loss == 0:
        return 100.0

    relative_strength = average_gain / average_loss

    return 100 - (
        100 / (1 + relative_strength)
    )


def calculate_atr(candles, index, window):
    true_ranges = []

    start_index = index - window + 1

    for position in range(start_index, index + 1):
        high = candles[position]["high"]
        low = candles[position]["low"]
        previous_close = candles[position - 1]["close"]

        true_range = max(
            high - low,
            abs(high - previous_close),
            abs(low - previous_close),
        )

        true_ranges.append(true_range)

    return average(true_ranges)


def build_features(candles):
    feature_rows = []

    start_index = max(
        SMA_TREND,
        RSI_WINDOW + 1,
        ATR_WINDOW + 1,
        VOLATILITY_WINDOW,
        VOLUME_WINDOW,
        24,
    )

    end_index = len(candles) - TARGET_HOURS

    for index in range(start_index, end_index):
        candle = candles[index]
        close_price = candle["close"]

        sma_20_values = [
            candles[position]["close"]
            for position in range(
                index - SMA_SHORT + 1,
                index + 1,
            )
        ]

        sma_50_values = [
            candles[position]["close"]
            for position in range(
                index - SMA_LONG + 1,
                index + 1,
            )
        ]

        sma_200_values = [
            candles[position]["close"]
            for position in range(
                index - SMA_TREND + 1,
                index + 1,
            )
        ]

        volatility_values = [
            candles[position]["close"]
            for position in range(
                index - VOLATILITY_WINDOW + 1,
                index + 1,
            )
        ]

        volume_values = [
            candles[position]["volume"]
            for position in range(
                index - VOLUME_WINDOW + 1,
                index + 1,
            )
        ]

        sma_20 = average(sma_20_values)
        sma_50 = average(sma_50_values)
        sma_200 = average(sma_200_values)

        volatility_percent = (
            standard_deviation(volatility_values)
            / average(volatility_values)
        ) * 100

        average_volume = average(volume_values)

        volume_ratio = (
            candle["volume"] / average_volume
            if average_volume != 0
            else 0.0
        )

        previous_volume_6h = candles[index - 6]["volume"]

        volume_change_6h_percent = percentage_return(
            candle["volume"],
            previous_volume_6h,
        )

        candle_range_percent = (
            (candle["high"] - candle["low"])
            / candle["open"]
        ) * 100

        candle_body_percent = (
            (candle["close"] - candle["open"])
            / candle["open"]
        ) * 100

        rsi_14 = calculate_rsi(
            candles,
            index,
            RSI_WINDOW,
        )

        atr_14 = calculate_atr(
            candles,
            index,
            ATR_WINDOW,
        )

        atr_14_percent = (
            atr_14 / close_price
        ) * 100

        future_close = candles[
            index + TARGET_HOURS
        ]["close"]

        future_return = percentage_return(
            future_close,
            close_price,
        )

        target_up = (
            1
            if future_return >= TARGET_THRESHOLD * 100
            else 0
        )

        feature_rows.append(
            {
                "time": candle["time"],
                "close": close_price,
                "sma_20": sma_20,
                "sma_50": sma_50,
                "sma_200": sma_200,
                "sma_20_50_ratio": sma_20 / sma_50,
                "price_to_sma_200_ratio": close_price / sma_200,
                "return_1h_percent": percentage_return(
                    close_price,
                    candles[index - 1]["close"],
                ),
                "return_3h_percent": percentage_return(
                    close_price,
                    candles[index - 3]["close"],
                ),
                "return_6h_percent": percentage_return(
                    close_price,
                    candles[index - 6]["close"],
                ),
                "return_12h_percent": percentage_return(
                    close_price,
                    candles[index - 12]["close"],
                ),
                "return_24h_percent": percentage_return(
                    close_price,
                    candles[index - 24]["close"],
                ),
                "rsi_14": rsi_14,
                "atr_14_percent": atr_14_percent,
                "volatility_24h_percent": volatility_percent,
                "volume_ratio_24h": volume_ratio,
                "volume_change_6h_percent": volume_change_6h_percent,
                "candle_range_percent": candle_range_percent,
                "candle_body_percent": candle_body_percent,
                "trades": candle["trades"],
                "future_return_6h_percent": future_return,
                "target_up_1pct_6h": target_up,
            }
        )

    return feature_rows


def save_features(feature_rows):
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "time",
        "close",
        "sma_20",
        "sma_50",
        "sma_200",
        "sma_20_50_ratio",
        "price_to_sma_200_ratio",
        "return_1h_percent",
        "return_3h_percent",
        "return_6h_percent",
        "return_12h_percent",
        "return_24h_percent",
        "rsi_14",
        "atr_14_percent",
        "volatility_24h_percent",
        "volume_ratio_24h",
        "volume_change_6h_percent",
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

    negative_targets = (
        len(feature_rows) - positive_targets
    )

    positive_rate = (
        positive_targets / len(feature_rows)
    ) * 100

    print("ADVANCED ML FEATURE PREPARATION")
    print("-------------------------------")
    print(f"Feature rows created: {len(feature_rows)}")
    print(f"Positive targets: {positive_targets}")
    print(f"Negative targets: {negative_targets}")
    print(f"Positive target rate: {positive_rate:.2f}%")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    try:
        candle_data = load_candles()
        features = build_features(candle_data)
        save_features(features)
        print_summary(features)

    except (
        FileNotFoundError,
        ValueError,
        KeyError,
        ZeroDivisionError,
    ) as error:
        print(f"Feature preparation error: {error}")
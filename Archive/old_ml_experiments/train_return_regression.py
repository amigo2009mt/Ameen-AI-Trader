import csv
import math
from pathlib import Path

from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_FILE = PROJECT_ROOT / "Data" / "btc_ml_features.csv"

TARGET_COLUMN = "future_return_24h_percent"

FEATURE_COLUMNS = [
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
    "trades_log",
]


def load_dataset():
    if not FEATURES_FILE.exists():
        raise FileNotFoundError("ML features file was not found.")

    with FEATURES_FILE.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("ML features file is empty.")

    features = []
    targets = []
    times = []

    for row in rows:
        feature_row = [
            float(row[column])
            for column in FEATURE_COLUMNS
        ]

        target = float(row[TARGET_COLUMN])

        if not all(math.isfinite(value) for value in feature_row):
            continue

        if not math.isfinite(target):
            continue

        features.append(feature_row)
        targets.append(target)
        times.append(row["time"])

    return features, targets, times


def create_model():
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "regressor",
                Ridge(
                    alpha=10.0,
                ),
            ),
        ]
    )


def calculate_direction_accuracy(actual, predicted):
    correct = 0

    for actual_value, predicted_value in zip(actual, predicted):
        actual_direction = actual_value > 0
        predicted_direction = predicted_value > 0

        if actual_direction == predicted_direction:
            correct += 1

    return correct / len(actual)


def calculate_correlation(actual, predicted):
    actual_mean = sum(actual) / len(actual)
    predicted_mean = sum(predicted) / len(predicted)

    numerator = sum(
        (actual_value - actual_mean)
        * (predicted_value - predicted_mean)
        for actual_value, predicted_value
        in zip(actual, predicted)
    )

    actual_variance = sum(
        (value - actual_mean) ** 2
        for value in actual
    )

    predicted_variance = sum(
        (value - predicted_mean) ** 2
        for value in predicted
    )

    denominator = (
        actual_variance * predicted_variance
    ) ** 0.5

    if denominator == 0:
        return 0.0

    return numerator / denominator


def main():
    features, targets, times = load_dataset()

    total_rows = len(features)

    train_end = int(total_rows * 0.60)
    validation_end = int(total_rows * 0.80)

    x_train = features[:train_end]
    y_train = targets[:train_end]

    x_validation = features[train_end:validation_end]
    y_validation = targets[train_end:validation_end]

    x_test = features[validation_end:]
    y_test = targets[validation_end:]

    test_times = times[validation_end:]

    model = create_model()
    model.fit(x_train, y_train)

    validation_predictions = model.predict(x_validation)
    test_predictions = model.predict(x_test)

    validation_mae = mean_absolute_error(
        y_validation,
        validation_predictions,
    )

    validation_rmse = mean_squared_error(
        y_validation,
        validation_predictions,
    ) ** 0.5

    test_mae = mean_absolute_error(
        y_test,
        test_predictions,
    )

    test_rmse = mean_squared_error(
        y_test,
        test_predictions,
    ) ** 0.5

    test_r2 = r2_score(
        y_test,
        test_predictions,
    )

    direction_accuracy = calculate_direction_accuracy(
        y_test,
        test_predictions,
    )

    correlation = calculate_correlation(
        y_test,
        test_predictions,
    )

    zero_prediction_mae = mean_absolute_error(
        y_test,
        [0.0] * len(y_test),
    )

    print("BTC RETURN REGRESSION")
    print("=====================")
    print()
    print(f"Total rows: {total_rows}")
    print(f"Training rows: {len(x_train)}")
    print(f"Validation rows: {len(x_validation)}")
    print(f"Final testing rows: {len(x_test)}")
    print(f"Final test from: {test_times[0]}")
    print(f"Final test to:   {test_times[-1]}")
    print()

    print("VALIDATION RESULTS")
    print("------------------")
    print(f"MAE:  {validation_mae:.4f}%")
    print(f"RMSE: {validation_rmse:.4f}%")
    print()

    print("FINAL UNSEEN TEST RESULTS")
    print("-------------------------")
    print(f"Model MAE: {test_mae:.4f}%")
    print(f"Zero-prediction MAE: {zero_prediction_mae:.4f}%")
    print(f"RMSE: {test_rmse:.4f}%")
    print(f"R²: {test_r2:.4f}")
    print(
        "Direction accuracy: "
        f"{direction_accuracy * 100:.2f}%"
    )
    print(f"Prediction correlation: {correlation:.4f}")
    print()

    if test_mae < zero_prediction_mae:
        print("Result: The model beat the zero-return baseline.")
    else:
        print("Result: The model did not beat the zero-return baseline.")

    print()
    print(
        "Important: This predicts a future return estimate, "
        "not a guaranteed trading signal."
    )


if __name__ == "__main__":
    try:
        main()

    except (
        FileNotFoundError,
        ValueError,
        KeyError,
    ) as error:
        print(f"Regression training error: {error}")
import csv
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_FILE = PROJECT_ROOT / "Data" / "btc_ml_features.csv"
MODEL_FILE = PROJECT_ROOT / "Models" / "btc_baseline_model.joblib"

TRAIN_RATIO = 0.70
TARGET_COLUMN = "target_up_1pct_6h"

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
    timestamps = []

    for row in rows:
        feature_row = []

        for column in FEATURE_COLUMNS:
            feature_row.append(float(row[column]))

        features.append(feature_row)
        targets.append(int(row[TARGET_COLUMN]))
        timestamps.append(row["time"])

    return features, targets, timestamps


def create_model():
    return Pipeline(
        steps=[
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42,
                ),
            ),
        ]
    )


def print_confusion_matrix(matrix):
    true_negative = matrix[0][0]
    false_positive = matrix[0][1]
    false_negative = matrix[1][0]
    true_positive = matrix[1][1]

    print("CONFUSION MATRIX")
    print("----------------")
    print(f"True negatives:  {true_negative}")
    print(f"False positives: {false_positive}")
    print(f"False negatives: {false_negative}")
    print(f"True positives:  {true_positive}")
    print()


def main():
    features, targets, timestamps = load_dataset()

    split_index = int(len(features) * TRAIN_RATIO)

    x_train = features[:split_index]
    y_train = targets[:split_index]

    x_test = features[split_index:]
    y_test = targets[split_index:]

    test_times = timestamps[split_index:]

    if not x_train or not x_test:
        raise ValueError("Training or testing data is empty.")

    if len(set(y_train)) < 2:
        raise ValueError(
            "Training data must contain both target classes."
        )

    model = create_model()
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities,
    )

    average_precision = average_precision_score(
        y_test,
        probabilities,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    majority_accuracy = (
        max(y_test.count(0), y_test.count(1))
        / len(y_test)
    )

    MODEL_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
            "target_column": TARGET_COLUMN,
            "train_ratio": TRAIN_RATIO,
        },
        MODEL_FILE,
    )

    print("BTC ADVANCED LOGISTIC REGRESSION")
    print("================================")
    print()
    print(f"Total rows: {len(features)}")
    print(f"Training rows: {len(x_train)}")
    print(f"Testing rows: {len(x_test)}")
    print(f"Features used: {len(FEATURE_COLUMNS)}")
    print(f"Testing from: {test_times[0]}")
    print(f"Testing to:   {test_times[-1]}")
    print()

    print("MODEL METRICS")
    print("-------------")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(
        "Majority baseline accuracy: "
        f"{majority_accuracy * 100:.2f}%"
    )
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1 score:  {f1 * 100:.2f}%")
    print(f"ROC AUC:   {roc_auc:.4f}")
    print(f"PR AUC:    {average_precision:.4f}")
    print()

    print_confusion_matrix(matrix)

    print("CLASSIFICATION REPORT")
    print("---------------------")
    print(
        classification_report(
            y_test,
            predictions,
            digits=4,
            zero_division=0,
        )
    )

    print(f"Model saved to: {MODEL_FILE}")
    print()
    print(
        "Compare these results with the previous baseline: "
        "F1 22.22%, ROC AUC 0.6155, PR AUC 0.1773."
    )


if __name__ == "__main__":
    try:
        main()

    except (
        FileNotFoundError,
        ValueError,
        KeyError,
        ZeroDivisionError,
    ) as error:
        print(f"Model training error: {error}")
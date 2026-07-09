import csv
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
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

THRESHOLDS = [
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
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
        features.append(
            [
                float(row[column])
                for column in FEATURE_COLUMNS
            ]
        )
        targets.append(int(row[TARGET_COLUMN]))
        times.append(row["time"])

    return features, targets, times


def create_model():
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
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


def predictions_from_threshold(probabilities, threshold):
    return [
        1 if probability >= threshold else 0
        for probability in probabilities
    ]


def choose_threshold(model, x_validation, y_validation):
    probabilities = model.predict_proba(x_validation)[:, 1]

    best_threshold = None
    best_f1 = -1.0

    print("VALIDATION THRESHOLD RESULTS")
    print("----------------------------")

    for threshold in THRESHOLDS:
        predictions = predictions_from_threshold(
            probabilities,
            threshold,
        )

        precision = precision_score(
            y_validation,
            predictions,
            zero_division=0,
        )
        recall = recall_score(
            y_validation,
            predictions,
            zero_division=0,
        )
        f1 = f1_score(
            y_validation,
            predictions,
            zero_division=0,
        )

        print(
            f"Threshold {threshold:.2f} | "
            f"Precision {precision * 100:.2f}% | "
            f"Recall {recall * 100:.2f}% | "
            f"F1 {f1 * 100:.2f}%"
        )

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    return best_threshold, best_f1


def evaluate_final_test(
    model,
    x_test,
    y_test,
    threshold,
):
    probabilities = model.predict_proba(x_test)[:, 1]

    predictions = predictions_from_threshold(
        probabilities,
        threshold,
    )

    accuracy = accuracy_score(y_test, predictions)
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
    roc_auc = roc_auc_score(y_test, probabilities)
    pr_auc = average_precision_score(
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

    print()
    print("FINAL UNSEEN TEST RESULTS")
    print("-------------------------")
    print(f"Chosen threshold: {threshold:.2f}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(
        "Majority baseline accuracy: "
        f"{majority_accuracy * 100:.2f}%"
    )
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"F1 score: {f1 * 100:.2f}%")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"PR AUC: {pr_auc:.4f}")
    print()
    print(f"True negatives:  {matrix[0][0]}")
    print(f"False positives: {matrix[0][1]}")
    print(f"False negatives: {matrix[1][0]}")
    print(f"True positives:  {matrix[1][1]}")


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

    print("FINAL HOLDOUT TEST")
    print("==================")
    print(f"Total rows: {total_rows}")
    print(f"Training rows: {len(x_train)}")
    print(f"Validation rows: {len(x_validation)}")
    print(f"Final testing rows: {len(x_test)}")
    print()
    print(f"Training:   {times[0]} -> {times[train_end - 1]}")
    print(
        f"Validation: {times[train_end]} -> "
        f"{times[validation_end - 1]}"
    )
    print(
        f"Final test: {times[validation_end]} -> "
        f"{times[-1]}"
    )
    print()

    model = create_model()
    model.fit(x_train, y_train)

    best_threshold, validation_f1 = choose_threshold(
        model,
        x_validation,
        y_validation,
    )

    print()
    print(f"Selected threshold: {best_threshold:.2f}")
    print(f"Validation F1: {validation_f1 * 100:.2f}%")

    evaluate_final_test(
        model,
        x_test,
        y_test,
        best_threshold,
    )

    print()
    print(
        "Important: The final test period was not used "
        "for training or threshold selection."
    )


if __name__ == "__main__":
    try:
        main()

    except (
        FileNotFoundError,
        ValueError,
        KeyError,
    ) as error:
        print(f"Final holdout test error: {error}")
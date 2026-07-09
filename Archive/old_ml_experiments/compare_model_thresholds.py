import csv
from pathlib import Path

import joblib
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURES_FILE = PROJECT_ROOT / "Data" / "btc_ml_features.csv"
LOGISTIC_MODEL_FILE = (
    PROJECT_ROOT / "Models" / "btc_baseline_model.joblib"
)
RANDOM_FOREST_FILE = (
    PROJECT_ROOT / "Models" / "btc_random_forest.joblib"
)

TRAIN_RATIO = 0.70
TARGET_COLUMN = "target_up_1pct_6h"

THRESHOLDS = [
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
]


def load_test_data(feature_columns):
    if not FEATURES_FILE.exists():
        raise FileNotFoundError("ML features file was not found.")

    with FEATURES_FILE.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("ML features file is empty.")

    split_index = int(len(rows) * TRAIN_RATIO)
    test_rows = rows[split_index:]

    x_test = []
    y_test = []

    for row in test_rows:
        x_test.append(
            [
                float(row[column])
                for column in feature_columns
            ]
        )

        y_test.append(int(row[TARGET_COLUMN]))

    return x_test, y_test


def load_saved_model(model_file):
    if not model_file.exists():
        raise FileNotFoundError(
            f"Saved model was not found: {model_file}"
        )

    saved_data = joblib.load(model_file)

    return (
        saved_data["model"],
        saved_data["feature_columns"],
    )


def evaluate_thresholds(
    model_name,
    model,
    x_test,
    y_test,
):
    probabilities = model.predict_proba(x_test)[:, 1]

    results = []

    print()
    print(model_name)
    print("=" * len(model_name))

    for threshold in THRESHOLDS:
        predictions = [
            1 if probability >= threshold else 0
            for probability in probabilities
        ]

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

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1],
        )

        true_negatives = matrix[0][0]
        false_positives = matrix[0][1]
        false_negatives = matrix[1][0]
        true_positives = matrix[1][1]

        results.append(
            {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "true_positives": true_positives,
                "false_positives": false_positives,
                "false_negatives": false_negatives,
                "true_negatives": true_negatives,
            }
        )

        print(
            f"Threshold {threshold:.2f} | "
            f"Precision {precision * 100:6.2f}% | "
            f"Recall {recall * 100:6.2f}% | "
            f"F1 {f1 * 100:6.2f}% | "
            f"TP {true_positives:3d} | "
            f"FP {false_positives:4d}"
        )

    best_f1 = max(
        results,
        key=lambda item: item["f1"],
    )

    print()
    print("BEST F1 THRESHOLD")
    print("-----------------")
    print(f"Threshold: {best_f1['threshold']:.2f}")
    print(f"Precision: {best_f1['precision'] * 100:.2f}%")
    print(f"Recall: {best_f1['recall'] * 100:.2f}%")
    print(f"F1 score: {best_f1['f1'] * 100:.2f}%")
    print(f"True positives: {best_f1['true_positives']}")
    print(f"False positives: {best_f1['false_positives']}")
    print(f"False negatives: {best_f1['false_negatives']}")

    return best_f1


def main():
    logistic_model, logistic_features = load_saved_model(
        LOGISTIC_MODEL_FILE
    )

    random_forest_model, random_forest_features = load_saved_model(
        RANDOM_FOREST_FILE
    )

    if logistic_features != random_forest_features:
        raise ValueError(
            "The two models use different feature columns."
        )

    x_test, y_test = load_test_data(logistic_features)

    print("MODEL THRESHOLD COMPARISON")
    print("==========================")
    print(f"Testing rows: {len(x_test)}")
    print(f"Positive targets: {sum(y_test)}")
    print(f"Negative targets: {len(y_test) - sum(y_test)}")

    logistic_best = evaluate_thresholds(
        "LOGISTIC REGRESSION",
        logistic_model,
        x_test,
        y_test,
    )

    forest_best = evaluate_thresholds(
        "RANDOM FOREST",
        random_forest_model,
        x_test,
        y_test,
    )

    print()
    print("FINAL COMPARISON")
    print("================")

    if logistic_best["f1"] > forest_best["f1"]:
        print("Best model by F1: Logistic Regression")
        winner = logistic_best
    elif forest_best["f1"] > logistic_best["f1"]:
        print("Best model by F1: Random Forest")
        winner = forest_best
    else:
        print("Both models have the same best F1.")
        winner = logistic_best

    print(f"Best threshold: {winner['threshold']:.2f}")
    print(f"Best F1: {winner['f1'] * 100:.2f}%")
    print()
    print(
        "Important: The best test threshold is still provisional "
        "and must later be validated on another time period."
    )


if __name__ == "__main__":
    try:
        main()

    except (
        FileNotFoundError,
        ValueError,
        KeyError,
    ) as error:
        print(f"Threshold comparison error: {error}")
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_FILE = PROJECT_ROOT / "Data" / "btc_ml_features.csv"

TARGET_COLUMN = "target_up_1pct_6h"
TRAIN_RATIO = 0.70


def load_targets():
    if not FEATURES_FILE.exists():
        raise FileNotFoundError("ML features file was not found.")

    with FEATURES_FILE.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("ML features file is empty.")

    targets = []

    for row in rows:
        targets.append(int(row[TARGET_COLUMN]))

    return targets


def calculate_summary(targets):
    total = len(targets)
    positive = sum(targets)
    negative = total - positive

    positive_rate = (positive / total) * 100
    negative_rate = (negative / total) * 100

    majority_count = max(positive, negative)
    baseline_accuracy = (majority_count / total) * 100

    return {
        "total": total,
        "positive": positive,
        "negative": negative,
        "positive_rate": positive_rate,
        "negative_rate": negative_rate,
        "baseline_accuracy": baseline_accuracy,
    }


def print_section(title, targets):
    summary = calculate_summary(targets)

    print(title)
    print("-" * len(title))
    print(f"Rows: {summary['total']}")
    print(f"Positive targets: {summary['positive']}")
    print(f"Negative targets: {summary['negative']}")
    print(f"Positive rate: {summary['positive_rate']:.2f}%")
    print(f"Negative rate: {summary['negative_rate']:.2f}%")
    print(
        "Majority-class baseline accuracy: "
        f"{summary['baseline_accuracy']:.2f}%"
    )
    print()


def main():
    targets = load_targets()

    split_index = int(len(targets) * TRAIN_RATIO)

    training_targets = targets[:split_index]
    testing_targets = targets[split_index:]

    print("TARGET BALANCE REPORT")
    print("=====================")
    print()

    print_section("FULL DATASET", targets)
    print_section("TRAINING DATA", training_targets)
    print_section("TESTING DATA", testing_targets)

    full_summary = calculate_summary(targets)

    if full_summary["positive_rate"] < 10:
        print("Result: The target is severely imbalanced.")
    elif full_summary["positive_rate"] < 25:
        print("Result: The target is moderately imbalanced.")
    else:
        print("Result: The target balance is acceptable.")

    print()
    print(
        "Any AI model must beat the majority-class baseline, "
        "not only report high accuracy."
    )


if __name__ == "__main__":
    try:
        main()

    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"Target inspection error: {error}")
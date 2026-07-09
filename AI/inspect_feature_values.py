import csv
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_FILE = PROJECT_ROOT / "Data" / "btc_ml_features.csv"

EXCLUDED_COLUMNS = {
    "time",
    "target_up_1pct_6h",
}


def load_rows():
    if not FEATURES_FILE.exists():
        raise FileNotFoundError("ML features file was not found.")

    with FEATURES_FILE.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError("Features file has no header.")

        rows = list(reader)

    if not rows:
        raise ValueError("Features file is empty.")

    return rows, reader.fieldnames


def inspect_columns(rows, fieldnames):
    feature_columns = [
        column
        for column in fieldnames
        if column not in EXCLUDED_COLUMNS
    ]

    problems_found = 0

    print("FEATURE VALUE INSPECTION")
    print("========================")
    print(f"Rows inspected: {len(rows)}")
    print()

    for column in feature_columns:
        values = []
        nan_count = 0
        inf_count = 0
        invalid_count = 0

        for row in rows:
            try:
                value = float(row[column])
            except (ValueError, TypeError):
                invalid_count += 1
                continue

            if math.isnan(value):
                nan_count += 1
                continue

            if math.isinf(value):
                inf_count += 1
                continue

            values.append(value)

        if values:
            minimum = min(values)
            maximum = max(values)
            average = sum(values) / len(values)
            absolute_max = max(abs(minimum), abs(maximum))
        else:
            minimum = None
            maximum = None
            average = None
            absolute_max = None

        suspicious = (
            nan_count > 0
            or inf_count > 0
            or invalid_count > 0
            or (
                absolute_max is not None
                and absolute_max > 1_000_000
            )
        )

        if suspicious:
            problems_found += 1
            status = "CHECK"
        else:
            status = "OK"

        print(f"{column}")
        print(f"  Status: {status}")
        print(f"  Valid values: {len(values)}")
        print(f"  NaN values: {nan_count}")
        print(f"  Infinite values: {inf_count}")
        print(f"  Invalid values: {invalid_count}")
        print(f"  Minimum: {minimum}")
        print(f"  Maximum: {maximum}")
        print(f"  Average: {average}")
        print()

    print("SUMMARY")
    print("-------")

    if problems_found == 0:
        print("No obvious invalid or extreme feature values were found.")
    else:
        print(
            f"Columns requiring inspection: {problems_found}"
        )


if __name__ == "__main__":
    try:
        feature_rows, columns = load_rows()
        inspect_columns(feature_rows, columns)

    except (
        FileNotFoundError,
        ValueError,
        KeyError,
    ) as error:
        print(f"Feature inspection error: {error}")
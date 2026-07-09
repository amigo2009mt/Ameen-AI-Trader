import csv
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"

EXPECTED_COLUMNS = {
    "open_time_utc",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time_utc",
    "trades",
}


def load_rows():
    if not CSV_FILE.exists():
        raise FileNotFoundError("Hourly candle file was not found.")

    with CSV_FILE.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError("CSV file has no header.")

        missing_columns = EXPECTED_COLUMNS - set(reader.fieldnames)

        if missing_columns:
            raise ValueError(
                f"Missing columns: {sorted(missing_columns)}"
            )

        return list(reader)


def validate_rows(rows):
    duplicate_times = 0
    invalid_numeric_rows = 0
    invalid_price_rows = 0
    invalid_time_rows = 0
    non_positive_volume_rows = 0
    time_gap_count = 0

    seen_times = set()
    parsed_rows = []

    for row_number, row in enumerate(rows, start=2):
        open_time_text = row["open_time_utc"]

        if open_time_text in seen_times:
            duplicate_times += 1
        else:
            seen_times.add(open_time_text)

        try:
            open_time = datetime.fromisoformat(open_time_text)

            open_price = float(row["open"])
            high_price = float(row["high"])
            low_price = float(row["low"])
            close_price = float(row["close"])
            volume = float(row["volume"])
            trades = int(row["trades"])

        except ValueError:
            invalid_numeric_rows += 1
            continue

        if high_price < max(open_price, close_price):
            invalid_price_rows += 1

        if low_price > min(open_price, close_price):
            invalid_price_rows += 1

        if high_price < low_price:
            invalid_price_rows += 1

        if volume < 0 or trades < 0:
            non_positive_volume_rows += 1

        parsed_rows.append(
            {
                "time": open_time,
                "row_number": row_number,
            }
        )

    parsed_rows.sort(key=lambda item: item["time"])

    for previous, current in zip(parsed_rows, parsed_rows[1:]):
        difference_seconds = (
            current["time"] - previous["time"]
        ).total_seconds()

        if difference_seconds != 3600:
            time_gap_count += 1

    return {
        "total_rows": len(rows),
        "unique_times": len(seen_times),
        "duplicate_times": duplicate_times,
        "invalid_numeric_rows": invalid_numeric_rows,
        "invalid_price_rows": invalid_price_rows,
        "non_positive_volume_rows": non_positive_volume_rows,
        "time_gap_count": time_gap_count,
        "first_time": parsed_rows[0]["time"] if parsed_rows else None,
        "last_time": parsed_rows[-1]["time"] if parsed_rows else None,
        "invalid_time_rows": invalid_time_rows,
    }


def print_report(report):
    print("CANDLE DATA QUALITY REPORT")
    print("--------------------------")
    print(f"Total rows: {report['total_rows']}")
    print(f"Unique timestamps: {report['unique_times']}")
    print(f"Duplicate timestamps: {report['duplicate_times']}")
    print(f"Invalid numeric rows: {report['invalid_numeric_rows']}")
    print(f"Invalid price rows: {report['invalid_price_rows']}")
    print(
        "Invalid volume/trades rows: "
        f"{report['non_positive_volume_rows']}"
    )
    print(f"Unexpected time gaps: {report['time_gap_count']}")
    print(f"First timestamp: {report['first_time']}")
    print(f"Last timestamp:  {report['last_time']}")

    problems = (
        report["duplicate_times"]
        + report["invalid_numeric_rows"]
        + report["invalid_price_rows"]
        + report["non_positive_volume_rows"]
        + report["time_gap_count"]
    )

    print()

    if problems == 0:
        print("Result: Data quality check passed.")
    else:
        print(f"Result: Found {problems} potential problems.")


if __name__ == "__main__":
    try:
        candle_rows = load_rows()
        quality_report = validate_rows(candle_rows)
        print_report(quality_report)

    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"Validation error: {error}")
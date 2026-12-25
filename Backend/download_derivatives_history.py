from __future__ import annotations

import csv
import io
import json
import math
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_FOLDER = PROJECT_ROOT / "Data" / "derivatives_cache"
OUTPUT_FILE = PROJECT_ROOT / "Data" / "btc_derivatives_15m.csv"

SYMBOL = "BTCUSDT"
DAYS = 730
MAX_WORKERS = 12

METRICS_BASE = (
    "https://data.binance.vision/data/futures/um/daily/"
    "metrics/BTCUSDT"
)
FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"


def safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    if math.isfinite(number):
        return number

    return None


def parse_datetime(value: Any) -> datetime:
    raw = str(value).strip()

    if not raw:
        raise ValueError("Empty timestamp")

    if raw.replace(".", "", 1).isdigit():
        number = float(raw)

        if number > 10_000_000_000_000:
            number /= 1_000_000
        elif number > 10_000_000_000:
            number /= 1_000

        return datetime.fromtimestamp(
            number,
            tz=timezone.utc,
        )

    parsed = datetime.fromisoformat(
        raw.replace("Z", "+00:00")
    )

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)

    return parsed.astimezone(timezone.utc)


def floor_15m(timestamp: datetime) -> datetime:
    minute = (timestamp.minute // 15) * 15

    return timestamp.replace(
        minute=minute,
        second=0,
        microsecond=0,
    )


def metric_url(day: date) -> str:
    stamp = day.isoformat()

    return (
        f"{METRICS_BASE}/"
        f"{SYMBOL}-metrics-{stamp}.zip"
    )


def cache_path(day: date) -> Path:
    return (
        CACHE_FOLDER
        / f"{SYMBOL}-metrics-{day.isoformat()}.zip"
    )


def download_one_day(day: date) -> tuple[date, str]:
    path = cache_path(day)

    if path.exists() and path.stat().st_size > 100:
        return day, "cached"

    request = Request(
        metric_url(day),
        headers={
            "User-Agent": "Ameen-AI-Trader/1.0",
            "Accept": "application/zip",
        },
    )

    last_error: Exception | None = None

    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                content = response.read()

            if len(content) < 100:
                raise RuntimeError("Archive is unexpectedly small")

            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

            return day, "downloaded"

        except HTTPError as error:
            if error.code == 404:
                return day, "missing"

            last_error = error

        except (URLError, TimeoutError, OSError) as error:
            last_error = error

        time.sleep(0.5 * (attempt + 1))

    return day, f"error:{last_error}"


def find_column(
    fieldnames: list[str],
    candidates: tuple[str, ...],
) -> str | None:
    normalized = {
        field.strip().lower(): field
        for field in fieldnames
    }

    for candidate in candidates:
        key = candidate.lower()

        if key in normalized:
            return normalized[key]

    return None


def read_metrics_archive(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with zipfile.ZipFile(path) as archive:
        names = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if not names:
            return rows

        with archive.open(names[0]) as binary:
            text = io.TextIOWrapper(
                binary,
                encoding="utf-8-sig",
                newline="",
            )

            reader = csv.DictReader(text)
            fieldnames = reader.fieldnames or []

            time_column = find_column(
                fieldnames,
                (
                    "create_time",
                    "timestamp",
                    "time",
                    "datetime",
                ),
            )

            if time_column is None:
                return rows

            oi_column = find_column(
                fieldnames,
                ("sum_open_interest",),
            )
            oi_value_column = find_column(
                fieldnames,
                ("sum_open_interest_value",),
            )
            top_account_column = find_column(
                fieldnames,
                ("count_toptrader_long_short_ratio",),
            )
            top_position_column = find_column(
                fieldnames,
                ("sum_toptrader_long_short_ratio",),
            )
            global_ratio_column = find_column(
                fieldnames,
                ("count_long_short_ratio",),
            )
            taker_ratio_column = find_column(
                fieldnames,
                ("sum_taker_long_short_vol_ratio",),
            )

            required = [
                oi_column,
                oi_value_column,
                top_account_column,
                top_position_column,
                global_ratio_column,
                taker_ratio_column,
            ]

            if any(column is None for column in required):
                return rows

            for raw in reader:
                try:
                    timestamp = parse_datetime(
                        raw.get(time_column)
                    )
                except (TypeError, ValueError):
                    continue

                values = {
                    "timestamp": timestamp,
                    "open_interest": safe_float(
                        raw.get(oi_column)
                    ),
                    "open_interest_value": safe_float(
                        raw.get(oi_value_column)
                    ),
                    "top_account_ratio": safe_float(
                        raw.get(top_account_column)
                    ),
                    "top_position_ratio": safe_float(
                        raw.get(top_position_column)
                    ),
                    "global_account_ratio": safe_float(
                        raw.get(global_ratio_column)
                    ),
                    "taker_buy_sell_ratio": safe_float(
                        raw.get(taker_ratio_column)
                    ),
                }

                if all(
                    values[key] is not None
                    for key in values
                    if key != "timestamp"
                ):
                    rows.append(values)

    return rows


def download_metrics() -> tuple[list[dict[str, Any]], dict[str, int]]:
    today = datetime.now(timezone.utc).date()

    # Daily public archives are normally available the next UTC day.
    end_day = today - timedelta(days=1)
    start_day = end_day - timedelta(days=DAYS - 1)

    days = [
        start_day + timedelta(days=offset)
        for offset in range(DAYS)
    ]

    counts: dict[str, int] = defaultdict(int)

    print("\nDOWNLOADING BINANCE FUTURES METRICS")
    print("=" * 70)
    print(f"Requested days: {len(days)}")
    print(f"Range: {start_day} to {end_day}")

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:
        futures = {
            executor.submit(download_one_day, day): day
            for day in days
        }

        completed = 0

        for future in as_completed(futures):
            _, status = future.result()
            completed += 1

            category = status.split(":", 1)[0]
            counts[category] += 1

            if completed % 50 == 0 or completed == len(days):
                print(
                    f"Archives checked: {completed}/{len(days)} "
                    f"(downloaded={counts['downloaded']}, "
                    f"cached={counts['cached']}, "
                    f"missing={counts['missing']}, "
                    f"errors={counts['error']})"
                )

    metric_rows: list[dict[str, Any]] = []

    valid_paths = sorted(
        path
        for path in CACHE_FOLDER.glob(
            f"{SYMBOL}-metrics-*.zip"
        )
        if path.stat().st_size > 100
    )

    print("\nREADING METRICS ARCHIVES")
    print("=" * 70)

    for index, path in enumerate(valid_paths, start=1):
        metric_rows.extend(
            read_metrics_archive(path)
        )

        if index % 100 == 0 or index == len(valid_paths):
            print(
                f"Parsed archives: {index}/{len(valid_paths)}"
            )

    metric_rows.sort(
        key=lambda row: row["timestamp"]
    )

    return metric_rows, dict(counts)


def request_json(
    url: str,
    params: dict[str, Any],
) -> Any:
    request = Request(
        f"{url}?{urlencode(params)}",
        headers={
            "User-Agent": "Ameen-AI-Trader/1.0",
            "Accept": "application/json",
        },
    )

    with urlopen(request, timeout=30) as response:
        return json.loads(
            response.read().decode("utf-8")
        )


def download_funding() -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=DAYS)

    cursor = int(start.timestamp() * 1000)
    end_ms = int(now.timestamp() * 1000)

    output: list[dict[str, Any]] = []

    print("\nDOWNLOADING FUNDING-RATE HISTORY")
    print("=" * 70)

    while cursor <= end_ms:
        payload = request_json(
            FUNDING_URL,
            {
                "symbol": SYMBOL,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 1000,
            },
        )

        if not isinstance(payload, list) or not payload:
            break

        for item in payload:
            funding_time = int(item["fundingTime"])

            output.append(
                {
                    "timestamp": datetime.fromtimestamp(
                        funding_time / 1000,
                        tz=timezone.utc,
                    ),
                    "funding_rate": float(
                        item["fundingRate"]
                    ),
                    "mark_price": safe_float(
                        item.get("markPrice")
                    ),
                }
            )

        last_time = int(payload[-1]["fundingTime"])
        next_cursor = last_time + 1

        if next_cursor <= cursor:
            break

        cursor = next_cursor
        print(f"Funding rows: {len(output)}")

        if len(payload) < 1000:
            break

        time.sleep(0.2)

    unique = {
        row["timestamp"]: row
        for row in output
    }

    return [
        unique[key]
        for key in sorted(unique)
    ]


def aggregate_to_15m(
    metric_rows: list[dict[str, Any]],
    funding_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    buckets: dict[
        datetime,
        list[dict[str, Any]],
    ] = defaultdict(list)

    for row in metric_rows:
        buckets[
            floor_15m(row["timestamp"])
        ].append(row)

    funding_rows.sort(
        key=lambda row: row["timestamp"]
    )

    funding_index = 0
    latest_funding = 0.0
    latest_mark_price: float | None = None

    output: list[dict[str, Any]] = []

    for timestamp in sorted(buckets):
        rows = sorted(
            buckets[timestamp],
            key=lambda row: row["timestamp"],
        )
        last = rows[-1]

        while (
            funding_index < len(funding_rows)
            and funding_rows[funding_index]["timestamp"]
            <= timestamp
        ):
            latest_funding = float(
                funding_rows[funding_index][
                    "funding_rate"
                ]
            )
            latest_mark_price = funding_rows[
                funding_index
            ]["mark_price"]
            funding_index += 1

        def average(key: str) -> float:
            return sum(
                float(row[key])
                for row in rows
            ) / len(rows)

        output.append(
            {
                "timestamp_utc": timestamp.isoformat(),
                "open_interest": float(
                    last["open_interest"]
                ),
                "open_interest_value": float(
                    last["open_interest_value"]
                ),
                "top_account_ratio": average(
                    "top_account_ratio"
                ),
                "top_position_ratio": average(
                    "top_position_ratio"
                ),
                "global_account_ratio": average(
                    "global_account_ratio"
                ),
                "taker_buy_sell_ratio": average(
                    "taker_buy_sell_ratio"
                ),
                "funding_rate": latest_funding,
                "funding_mark_price": (
                    latest_mark_price
                    if latest_mark_price is not None
                    else ""
                ),
                "samples_in_bucket": len(rows),
            }
        )

    return output


def save_output(rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(
            "No derivatives rows were produced"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(rows[0].keys())

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    metric_rows, archive_counts = download_metrics()
    funding_rows = download_funding()

    rows = aggregate_to_15m(
        metric_rows,
        funding_rows,
    )

    save_output(rows)

    print("\nDERIVATIVES DATASET COMPLETE")
    print("=" * 70)
    print(f"Raw metric rows: {len(metric_rows)}")
    print(f"Funding rows: {len(funding_rows)}")
    print(f"15m rows: {len(rows)}")
    print(f"First: {rows[0]['timestamp_utc']}")
    print(f"Last:  {rows[-1]['timestamp_utc']}")
    print(f"Archive status: {archive_counts}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Derivatives download error: {error}")
        raise

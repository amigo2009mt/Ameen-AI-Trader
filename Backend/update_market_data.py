from __future__ import annotations

import csv
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"
BACKUP_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles_before_update.csv"

SYMBOL = "BTCUSDT"
INTERVAL = "1h"
REQUEST_LIMIT = 1000

BASE_URLS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
]

TIMESTAMP_KEYS = (
    "time",
    "timestamp",
    "datetime",
    "date",
    "open_time",
    "open_time_utc",
    "open time",
)


def normalize(value: str) -> str:
    return value.strip().lower().replace("-", "_")


def utc_iso(milliseconds: int) -> str:
    return datetime.fromtimestamp(
        milliseconds / 1000,
        tz=timezone.utc,
    ).isoformat()


def parse_timestamp(value: str) -> int:
    raw = str(value).strip()

    if not raw:
        raise ValueError("Empty timestamp value")

    if raw.isdigit():
        number = int(raw)

        if number > 10_000_000_000:
            return number

        return number * 1000

    cleaned = raw.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(cleaned)

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)

    return int(parsed.timestamp() * 1000)


def request_json(
    path: str,
    params: dict[str, Any],
) -> Any:
    query = urlencode(params)
    last_error: Exception | None = None

    for base_url in BASE_URLS:
        url = f"{base_url}{path}?{query}"
        request = Request(
            url,
            headers={
                "User-Agent": "Ameen-AI-Trader/1.0",
                "Accept": "application/json",
            },
        )

        try:
            with urlopen(request, timeout=20) as response:
                return json.loads(
                    response.read().decode("utf-8")
                )
        except (HTTPError, URLError, TimeoutError) as error:
            last_error = error

    raise RuntimeError(
        f"Market-data request failed: {last_error}"
    )


def identify_timestamp_field(
    fieldnames: list[str],
) -> str:
    normalized = {
        normalize(field): field
        for field in fieldnames
    }

    for candidate in TIMESTAMP_KEYS:
        key = normalize(candidate)

        if key in normalized:
            return normalized[key]

    raise ValueError(
        "Could not identify the candle timestamp column"
    )


def format_timestamp_like(
    milliseconds: int,
    example: str,
) -> str:
    raw = str(example).strip()

    if raw.isdigit():
        if len(raw) >= 13:
            return str(milliseconds)

        return str(milliseconds // 1000)

    return utc_iso(milliseconds)


def kline_to_standard(kline: list[Any]) -> dict[str, Any]:
    return {
        "open_time_ms": int(kline[0]),
        "open": str(kline[1]),
        "high": str(kline[2]),
        "low": str(kline[3]),
        "close": str(kline[4]),
        "volume": str(kline[5]),
        "close_time_ms": int(kline[6]),
        "quote_volume": str(kline[7]),
        "trades": str(kline[8]),
        "taker_buy_base_volume": str(kline[9]),
        "taker_buy_quote_volume": str(kline[10]),
    }


def value_for_field(
    field: str,
    candle: dict[str, Any],
    timestamp_example: str,
) -> str:
    key = normalize(field)

    mapping = {
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume",
        "base_volume": "volume",
        "quote_volume": "quote_volume",
        "trades": "trades",
        "trade_count": "trades",
        "number_of_trades": "trades",
        "taker_buy_base_volume": "taker_buy_base_volume",
        "taker_buy_quote_volume": "taker_buy_quote_volume",
    }

    if key in {
        normalize(candidate)
        for candidate in TIMESTAMP_KEYS
    }:
        return format_timestamp_like(
            candle["open_time_ms"],
            timestamp_example,
        )

    source_key = mapping.get(key)

    if source_key is None:
        return ""

    return str(candle[source_key])


def load_existing() -> tuple[
    list[str],
    list[dict[str, str]],
    str,
    str,
]:
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Candle file not found: {DATA_FILE}"
        )

    with DATA_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    if not fieldnames:
        raise ValueError("Candle CSV has no header")

    if not rows:
        raise ValueError("Candle CSV is empty")

    timestamp_field = identify_timestamp_field(
        fieldnames
    )

    timestamp_example = rows[-1].get(
        timestamp_field,
        "",
    )

    return (
        fieldnames,
        rows,
        timestamp_field,
        timestamp_example,
    )


def fetch_closed_klines(
    start_time_ms: int,
) -> list[dict[str, Any]]:
    now_ms = int(time.time() * 1000)
    next_start = start_time_ms
    collected: list[dict[str, Any]] = []

    while next_start < now_ms:
        payload = request_json(
            "/api/v3/klines",
            {
                "symbol": SYMBOL,
                "interval": INTERVAL,
                "startTime": next_start,
                "limit": REQUEST_LIMIT,
            },
        )

        if not isinstance(payload, list) or not payload:
            break

        parsed = [
            kline_to_standard(item)
            for item in payload
        ]

        closed = [
            item
            for item in parsed
            if item["close_time_ms"] < now_ms
        ]

        collected.extend(closed)

        last_open = parsed[-1]["open_time_ms"]
        next_start = last_open + 3_600_000

        if len(payload) < REQUEST_LIMIT:
            break

    unique = {
        item["open_time_ms"]: item
        for item in collected
    }

    return [
        unique[key]
        for key in sorted(unique)
    ]


def update_market_data() -> dict[str, Any]:
    (
        fieldnames,
        rows,
        timestamp_field,
        timestamp_example,
    ) = load_existing()

    indexed_rows: dict[int, dict[str, str]] = {}

    for row in rows:
        timestamp_value = row.get(
            timestamp_field,
            "",
        )

        try:
            timestamp_ms = parse_timestamp(
                timestamp_value
            )
        except ValueError:
            continue

        indexed_rows[timestamp_ms] = row

    if not indexed_rows:
        raise ValueError(
            "No valid timestamps were found in candle CSV"
        )

    last_existing_ms = max(indexed_rows)

    new_candles = fetch_closed_klines(
        last_existing_ms
    )

    inserted = 0
    replaced = 0

    for candle in new_candles:
        row = {
            field: value_for_field(
                field,
                candle,
                timestamp_example,
            )
            for field in fieldnames
        }

        key = candle["open_time_ms"]

        if key in indexed_rows:
            replaced += 1
        else:
            inserted += 1

        indexed_rows[key] = row

    ordered_rows = [
        indexed_rows[key]
        for key in sorted(indexed_rows)
    ]

    shutil.copy2(DATA_FILE, BACKUP_FILE)

    temporary = DATA_FILE.with_suffix(".tmp")

    with temporary.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(ordered_rows)

    temporary.replace(DATA_FILE)

    result = {
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "rows_before": len(rows),
        "rows_after": len(ordered_rows),
        "inserted": inserted,
        "replaced": replaced,
        "latest_open_time_utc": utc_iso(
            max(indexed_rows)
        ),
        "file": str(DATA_FILE),
        "backup": str(BACKUP_FILE),
    }

    return result


def main() -> None:
    result = update_market_data()

    print("\nMARKET DATA UPDATE")
    print("=" * 60)

    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Market-data update error: {error}")
        raise

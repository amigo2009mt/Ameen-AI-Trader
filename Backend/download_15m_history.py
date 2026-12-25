from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FILE = PROJECT_ROOT / "Data" / "btc_15m_candles.csv"

SYMBOL = "BTCUSDT"
INTERVAL = "15m"
DAYS = 730
LIMIT = 1000

BASE_URLS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
]


def request_json(path: str, params: dict[str, Any]) -> Any:
    query = urlencode(params)
    last_error: Exception | None = None

    for base_url in BASE_URLS:
        request = Request(
            f"{base_url}{path}?{query}",
            headers={
                "User-Agent": "Ameen-AI-Trader/1.0",
                "Accept": "application/json",
            },
        )

        try:
            with urlopen(request, timeout=30) as response:
                return json.loads(
                    response.read().decode("utf-8")
                )
        except (HTTPError, URLError, TimeoutError) as error:
            last_error = error

    raise RuntimeError(
        f"Could not download 15-minute candles: {last_error}"
    )


def utc_iso(milliseconds: int) -> str:
    return datetime.fromtimestamp(
        milliseconds / 1000,
        tz=timezone.utc,
    ).isoformat()


def fetch_history() -> list[dict[str, str]]:
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=DAYS)

    start_ms = int(start.timestamp() * 1000)
    now_ms = int(now.timestamp() * 1000)

    rows: list[dict[str, str]] = []
    request_count = 0

    while start_ms < now_ms:
        payload = request_json(
            "/api/v3/klines",
            {
                "symbol": SYMBOL,
                "interval": INTERVAL,
                "startTime": start_ms,
                "limit": LIMIT,
            },
        )

        if not isinstance(payload, list) or not payload:
            break

        for item in payload:
            open_time = int(item[0])
            close_time = int(item[6])

            if close_time >= now_ms:
                continue

            rows.append(
                {
                    "open_time_utc": utc_iso(open_time),
                    "open": str(item[1]),
                    "high": str(item[2]),
                    "low": str(item[3]),
                    "close": str(item[4]),
                    "volume": str(item[5]),
                    "close_time_utc": utc_iso(close_time),
                    "trades": str(item[8]),
                }
            )

        last_open = int(payload[-1][0])
        next_start = last_open + 900_000

        if next_start <= start_ms:
            raise RuntimeError(
                "The market-data cursor did not advance"
            )

        start_ms = next_start
        request_count += 1

        if request_count % 10 == 0:
            print(
                f"Downloaded {len(rows)} closed candles..."
            )

        if len(payload) < LIMIT:
            break

        time.sleep(0.05)

    unique = {
        row["open_time_utc"]: row
        for row in rows
    }

    return [
        unique[key]
        for key in sorted(unique)
    ]


def main() -> None:
    rows = fetch_history()

    if len(rows) < 40_000:
        raise RuntimeError(
            f"Only {len(rows)} rows were downloaded; "
            "this is not enough for the two-year lab."
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "open_time_utc",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time_utc",
        "trades",
    ]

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

    print("\nBTC 15M HISTORY DOWNLOAD")
    print("=" * 68)
    print(f"Rows:  {len(rows)}")
    print(f"First: {rows[0]['open_time_utc']}")
    print(f"Last:  {rows[-1]['open_time_utc']}")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"15m download error: {error}")
        raise

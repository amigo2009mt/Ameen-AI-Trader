import csv
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE_URL = "https://api.binance.com/api/v3/klines"

SYMBOL = "BTCUSDT"
INTERVAL = "1h"
LIMIT = 1000
DAYS_TO_DOWNLOAD = 1825

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"


def request_candles(start_time_ms: int) -> list[list]:
    params = urllib.parse.urlencode(
        {
            "symbol": SYMBOL,
            "interval": INTERVAL,
            "startTime": start_time_ms,
            "limit": LIMIT,
        }
    )

    url = f"{BASE_URL}?{params}"

    with urllib.request.urlopen(url, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def download_one_year() -> list[list]:
    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(days=DAYS_TO_DOWNLOAD)

    current_start_ms = int(start_time.timestamp() * 1000)
    end_time_ms = int(end_time.timestamp() * 1000)

    all_candles: list[list] = []

    while current_start_ms < end_time_ms:
        candles = request_candles(current_start_ms)

        if not candles:
            break

        all_candles.extend(candles)

        last_open_time_ms = candles[-1][0]
        current_start_ms = last_open_time_ms + 1

        print(f"Downloaded so far: {len(all_candles)}")

        time.sleep(0.2)

        if len(candles) < LIMIT:
            break

    unique_candles = {
        candle[0]: candle
        for candle in all_candles
        if candle[0] <= end_time_ms
    }

    return [unique_candles[key] for key in sorted(unique_candles)]


def save_candles(candles: list[list]) -> None:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "open_time_utc",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "close_time_utc",
                "trades",
            ]
        )

        for candle in candles:
            open_time = datetime.fromtimestamp(
                candle[0] / 1000,
                tz=timezone.utc,
            ).isoformat()

            close_time = datetime.fromtimestamp(
                candle[6] / 1000,
                tz=timezone.utc,
            ).isoformat()

            writer.writerow(
                [
                    open_time,
                    candle[1],
                    candle[2],
                    candle[3],
                    candle[4],
                    candle[5],
                    close_time,
                    candle[8],
                ]
            )


if __name__ == "__main__":
    try:
        candles = download_one_year()
        save_candles(candles)

        print(f"Total candles downloaded: {len(candles)}")
        print(f"Saved to: {OUTPUT_FILE}")

    except Exception as error:
        print(f"Download failed: {error}")
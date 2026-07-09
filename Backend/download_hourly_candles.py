import csv
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_URL = "https://api.binance.com/api/v3/klines"
SYMBOL = "BTCUSDT"
INTERVAL = "1h"
LIMIT = 1000

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"


def download_candles() -> list[list]:
    params = urllib.parse.urlencode(
        {
            "symbol": SYMBOL,
            "interval": INTERVAL,
            "limit": LIMIT,
        }
    )

    url = f"{BASE_URL}?{params}"

    with urllib.request.urlopen(url, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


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
        candles = download_candles()
        save_candles(candles)

        print(f"Downloaded candles: {len(candles)}")
        print(f"Saved to: {OUTPUT_FILE}")

    except Exception as error:
        print(f"Download failed: {error}")
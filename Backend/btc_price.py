import csv
import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API_URL = "https://api.binance.com/api/v3/ticker/price?symbol=BTCUSDT"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_FILE = PROJECT_ROOT / "Data" / "btc_prices.csv"


def get_btc_price() -> float:
    try:
        with urllib.request.urlopen(API_URL, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
            return float(data["price"])

    except (urllib.error.URLError, KeyError, ValueError) as error:
        raise RuntimeError(f"Could not retrieve BTC price: {error}") from error


def save_price(price: float) -> None:
    CSV_FILE.parent.mkdir(parents=True, exist_ok=True)
    file_exists = CSV_FILE.exists()

    with CSV_FILE.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(["timestamp_utc", "symbol", "price_usdt"])

        timestamp = datetime.now(timezone.utc).isoformat()
        writer.writerow([timestamp, "BTCUSDT", f"{price:.2f}"])


if __name__ == "__main__":
    try:
        btc_price = get_btc_price()
        save_price(btc_price)

        print(f"BTC/USDT price: ${btc_price:,.2f}")
        print(f"Saved to: {CSV_FILE}")

    except RuntimeError as error:
        print(error)
import json
import urllib.error
import urllib.request

API_URL = "https://api.binance.com/api/v3/ticker/price?symbol=BTCUSDT"


def get_btc_price() -> float:
    try:
        with urllib.request.urlopen(API_URL, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
            return float(data["price"])

    except (urllib.error.URLError, KeyError, ValueError) as error:
        raise RuntimeError(f"Could not retrieve BTC price: {error}") from error


if __name__ == "__main__":
    try:
        price = get_btc_price()
        print(f"BTC/USDT price: ${price:,.2f}")
    except RuntimeError as error:
        print(error)
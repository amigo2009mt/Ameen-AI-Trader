import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"


def load_candles() -> list[dict[str, str]]:
    if not CSV_FILE.exists():
        raise FileNotFoundError("Hourly candle file was not found.")

    with CSV_FILE.open("r", encoding="utf-8") as file:
        candles = list(csv.DictReader(file))

    if not candles:
        raise ValueError("The candle file is empty.")

    return candles


def analyze_year(candles: list[dict[str, str]]) -> None:
    opens = [float(candle["open"]) for candle in candles]
    highs = [float(candle["high"]) for candle in candles]
    lows = [float(candle["low"]) for candle in candles]
    closes = [float(candle["close"]) for candle in candles]
    volumes = [float(candle["volume"]) for candle in candles]

    first_price = opens[0]
    last_price = closes[-1]

    yearly_change = last_price - first_price
    yearly_change_percent = (yearly_change / first_price) * 100

    bullish_candles = 0
    bearish_candles = 0
    neutral_candles = 0

    for candle in candles:
        open_price = float(candle["open"])
        close_price = float(candle["close"])

        if close_price > open_price:
            bullish_candles += 1
        elif close_price < open_price:
            bearish_candles += 1
        else:
            neutral_candles += 1

    highest_price = max(highs)
    lowest_price = min(lows)
    average_close = sum(closes) / len(closes)
    total_volume = sum(volumes)

    print("BTC YEARLY ANALYSIS")
    print("-------------------")
    print(f"Total candles: {len(candles)}")
    print(f"First price: ${first_price:,.2f}")
    print(f"Last price:  ${last_price:,.2f}")
    print(f"Highest price: ${highest_price:,.2f}")
    print(f"Lowest price:  ${lowest_price:,.2f}")
    print(f"Average close: ${average_close:,.2f}")
    print(f"Yearly change: {yearly_change_percent:.2f}%")
    print(f"Bullish candles: {bullish_candles}")
    print(f"Bearish candles: {bearish_candles}")
    print(f"Neutral candles: {neutral_candles}")
    print(f"Total BTC volume: {total_volume:,.2f}")


if __name__ == "__main__":
    try:
        candle_data = load_candles()
        analyze_year(candle_data)

    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"Yearly analysis error: {error}")
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_FILE = PROJECT_ROOT / "Data" / "btc_prices.csv"

WINDOW_SIZE = 5
BUY_THRESHOLD = 0.05
SELL_THRESHOLD = -0.05


def load_recent_prices() -> list[float]:
    if not CSV_FILE.exists():
        raise FileNotFoundError("Price history file does not exist yet.")

    with CSV_FILE.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if len(rows) < WINDOW_SIZE:
        raise ValueError(
            f"At least {WINDOW_SIZE} price records are required. "
            f"Current records: {len(rows)}"
        )

    return [float(row["price_usdt"]) for row in rows[-WINDOW_SIZE:]]


def count_movements(prices: list[float]) -> tuple[int, int, int]:
    upward_moves = 0
    downward_moves = 0
    unchanged_moves = 0

    for previous, current in zip(prices, prices[1:]):
        if current > previous:
            upward_moves += 1
        elif current < previous:
            downward_moves += 1
        else:
            unchanged_moves += 1

    return upward_moves, downward_moves, unchanged_moves


def make_decision(
    change_percent: float,
    upward_moves: int,
    downward_moves: int
) -> str:
    bullish_trend = upward_moves >= 3
    bearish_trend = downward_moves >= 3

    if change_percent >= BUY_THRESHOLD and bullish_trend:
        return "BUY"

    if change_percent <= SELL_THRESHOLD and bearish_trend:
        return "SELL"

    return "WAIT"


def analyze_prices(prices: list[float]) -> None:
    current_price = prices[-1]
    average_price = sum(prices) / len(prices)

    difference = current_price - average_price
    change_percent = (difference / average_price) * 100

    upward_moves, downward_moves, unchanged_moves = count_movements(prices)

    if difference > 0:
        position = "ABOVE AVERAGE"
    elif difference < 0:
        position = "BELOW AVERAGE"
    else:
        position = "AT AVERAGE"

    if upward_moves > downward_moves:
        trend = "BULLISH"
    elif downward_moves > upward_moves:
        trend = "BEARISH"
    else:
        trend = "MIXED"

    decision = make_decision(
        change_percent,
        upward_moves,
        downward_moves
    )

    print(f"Recent prices: {prices}")
    print(f"5-price average: ${average_price:,.2f}")
    print(f"Current price:   ${current_price:,.2f}")
    print(f"Position: {position}")
    print(f"Difference: {change_percent:.4f}%")
    print(f"Upward moves: {upward_moves}")
    print(f"Downward moves: {downward_moves}")
    print(f"Unchanged moves: {unchanged_moves}")
    print(f"Short trend: {trend}")
    print(f"Experimental decision: {decision}")
    print("Warning: This is a basic test, not financial advice.")


if __name__ == "__main__":
    try:
        recent_prices = load_recent_prices()
        analyze_prices(recent_prices)

    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"Analysis error: {error}")
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_FILE = PROJECT_ROOT / "Data" / "btc_prices.csv"

BUY_THRESHOLD = 0.05
SELL_THRESHOLD = -0.05


def load_last_two_prices() -> tuple[float, float]:
    if not CSV_FILE.exists():
        raise FileNotFoundError("Price history file does not exist yet.")

    with CSV_FILE.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if len(rows) < 2:
        raise ValueError("At least two price records are required.")

    previous_price = float(rows[-2]["price_usdt"])
    current_price = float(rows[-1]["price_usdt"])

    return previous_price, current_price


def make_decision(change_percent: float) -> str:
    if change_percent >= BUY_THRESHOLD:
        return "BUY"
    if change_percent <= SELL_THRESHOLD:
        return "SELL"
    return "WAIT"


def analyze_change(previous_price: float, current_price: float) -> None:
    change = current_price - previous_price
    change_percent = (change / previous_price) * 100
    decision = make_decision(change_percent)

    if change > 0:
        direction = "UP"
    elif change < 0:
        direction = "DOWN"
    else:
        direction = "UNCHANGED"

    print(f"Previous price: ${previous_price:,.2f}")
    print(f"Current price:  ${current_price:,.2f}")
    print(f"Direction: {direction}")
    print(f"Change: {change_percent:.4f}%")
    print(f"Experimental decision: {decision}")
    print("Warning: This is a basic test, not financial advice.")


if __name__ == "__main__":
    try:
        previous, current = load_last_two_prices()
        analyze_change(previous, current)

    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"Analysis error: {error}")
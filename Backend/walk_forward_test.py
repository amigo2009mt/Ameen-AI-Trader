import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"

STARTING_BALANCE = 1000.0
TRADING_FEE = 0.001

FAST_WINDOW = 50
SLOW_WINDOW = 200
STOP_LOSS_PERCENT = 0.02
TAKE_PROFIT_PERCENT = 0.04

TRAIN_RATIO = 0.70


def load_candles():
    if not CSV_FILE.exists():
        raise FileNotFoundError("Hourly candle file was not found.")

    with CSV_FILE.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    candles = []

    for row in rows:
        candles.append(
            {
                "time": row["open_time_utc"],
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            }
        )

    if len(candles) < SLOW_WINDOW + 1:
        raise ValueError("Not enough candle data.")

    return candles


def moving_average(prices, end_index, window):
    start_index = end_index - window + 1
    values = prices[start_index : end_index + 1]
    return sum(values) / window


def run_backtest(candles):
    closes = [candle["close"] for candle in candles]

    cash = STARTING_BALANCE
    btc = 0.0
    in_position = False

    entry_price = 0.0
    entry_value = 0.0

    trades = 0
    wins = 0
    losses = 0

    for index in range(SLOW_WINDOW, len(candles)):
        candle = candles[index]
        current_price = candle["close"]

        fast_previous = moving_average(
            closes,
            index - 1,
            FAST_WINDOW,
        )

        slow_previous = moving_average(
            closes,
            index - 1,
            SLOW_WINDOW,
        )

        fast_current = moving_average(
            closes,
            index,
            FAST_WINDOW,
        )

        slow_current = moving_average(
            closes,
            index,
            SLOW_WINDOW,
        )

        bullish_cross = (
            fast_previous <= slow_previous
            and fast_current > slow_current
        )

        bearish_cross = (
            fast_previous >= slow_previous
            and fast_current < slow_current
        )

        if bullish_cross and not in_position:
            buy_fee = cash * TRADING_FEE
            investable_cash = cash - buy_fee

            btc = investable_cash / current_price
            entry_price = current_price
            entry_value = cash

            cash = 0.0
            in_position = True
            continue

        if not in_position:
            continue

        stop_price = entry_price * (1 - STOP_LOSS_PERCENT)
        take_price = entry_price * (1 + TAKE_PROFIT_PERCENT)

        exit_price = None

        if candle["low"] <= stop_price:
            exit_price = stop_price

        elif candle["high"] >= take_price:
            exit_price = take_price

        elif bearish_cross:
            exit_price = current_price

        if exit_price is None:
            continue

        gross_value = btc * exit_price
        sell_fee = gross_value * TRADING_FEE
        cash = gross_value - sell_fee

        trades += 1

        if cash > entry_value:
            wins += 1
        else:
            losses += 1

        btc = 0.0
        in_position = False
        entry_price = 0.0
        entry_value = 0.0

    if in_position:
        gross_value = btc * closes[-1]
        sell_fee = gross_value * TRADING_FEE
        final_balance = gross_value - sell_fee
    else:
        final_balance = cash

    return_percent = (
        (final_balance - STARTING_BALANCE)
        / STARTING_BALANCE
    ) * 100

    win_rate = (
        (wins / trades) * 100
        if trades > 0
        else 0.0
    )

    return {
        "final_balance": final_balance,
        "return_percent": return_percent,
        "trades": trades,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
    }


def main():
    candles = load_candles()

    split_index = int(len(candles) * TRAIN_RATIO)

    training_data = candles[:split_index]
    testing_data = candles[split_index:]

    training_result = run_backtest(training_data)
    testing_result = run_backtest(testing_data)

    print("WALK-FORWARD TEST")
    print("-----------------")
    print(f"Total candles: {len(candles)}")
    print(f"Training candles: {len(training_data)}")
    print(f"Testing candles: {len(testing_data)}")
    print()

    print("TRAINING PERIOD")
    print("---------------")
    print(f"From: {training_data[0]['time']}")
    print(f"To:   {training_data[-1]['time']}")
    print(f"Final balance: ${training_result['final_balance']:.2f}")
    print(f"Return: {training_result['return_percent']:.2f}%")
    print(f"Trades: {training_result['trades']}")
    print(f"Win rate: {training_result['win_rate']:.2f}%")
    print()

    print("TESTING PERIOD")
    print("--------------")
    print(f"From: {testing_data[0]['time']}")
    print(f"To:   {testing_data[-1]['time']}")
    print(f"Final balance: ${testing_result['final_balance']:.2f}")
    print(f"Return: {testing_result['return_percent']:.2f}%")
    print(f"Trades: {testing_result['trades']}")
    print(f"Win rate: {testing_result['win_rate']:.2f}%")
    print()

    if testing_result["return_percent"] > 0:
        print("Result: The strategy remained profitable on unseen data.")
    else:
        print("Result: The strategy failed on unseen data.")

    print("Warning: This is still a simplified historical test.")


if __name__ == "__main__":
    try:
        main()

    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"Walk-forward test error: {error}")
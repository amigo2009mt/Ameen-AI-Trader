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


def calculate_max_drawdown(equity_curve):
    peak = equity_curve[0]
    max_drawdown = 0.0

    for equity in equity_curve:
        if equity > peak:
            peak = equity

        drawdown = ((equity - peak) / peak) * 100

        if drawdown < max_drawdown:
            max_drawdown = drawdown

    return max_drawdown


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

    equity_curve = [STARTING_BALANCE]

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

        if in_position:
            stop_price = entry_price * (1 - STOP_LOSS_PERCENT)
            take_price = entry_price * (1 + TAKE_PROFIT_PERCENT)

            exit_price = None

            if candle["low"] <= stop_price:
                exit_price = stop_price

            elif candle["high"] >= take_price:
                exit_price = take_price

            elif bearish_cross:
                exit_price = current_price

            if exit_price is not None:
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
            current_equity = btc * current_price
        else:
            current_equity = cash

        equity_curve.append(current_equity)

    final_price = closes[-1]

    if in_position:
        gross_value = btc * final_price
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

    max_drawdown = calculate_max_drawdown(equity_curve)

    buy_and_hold_btc = (
        STARTING_BALANCE * (1 - TRADING_FEE)
    ) / closes[0]

    buy_and_hold_final = (
        buy_and_hold_btc
        * closes[-1]
        * (1 - TRADING_FEE)
    )

    buy_and_hold_return = (
        (buy_and_hold_final - STARTING_BALANCE)
        / STARTING_BALANCE
    ) * 100

    return {
        "final_balance": final_balance,
        "return_percent": return_percent,
        "trades": trades,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "max_drawdown": max_drawdown,
        "buy_and_hold_return": buy_and_hold_return,
    }


def print_result(title, candles, result):
    print(title)
    print("-" * len(title))
    print(f"From: {candles[0]['time']}")
    print(f"To:   {candles[-1]['time']}")
    print(f"Final balance: ${result['final_balance']:.2f}")
    print(f"Strategy return: {result['return_percent']:.2f}%")
    print(f"Buy and hold: {result['buy_and_hold_return']:.2f}%")
    print(f"Max drawdown: {result['max_drawdown']:.2f}%")
    print(f"Trades: {result['trades']}")
    print(f"Wins: {result['wins']}")
    print(f"Losses: {result['losses']}")
    print(f"Win rate: {result['win_rate']:.2f}%")
    print()


def main():
    candles = load_candles()

    split_index = int(len(candles) * TRAIN_RATIO)

    training_data = candles[:split_index]
    testing_data = candles[split_index:]

    training_result = run_backtest(training_data)
    testing_result = run_backtest(testing_data)

    print("WALK-FORWARD TEST WITH RISK METRICS")
    print("-----------------------------------")
    print(f"Total candles: {len(candles)}")
    print(f"Training candles: {len(training_data)}")
    print(f"Testing candles: {len(testing_data)}")
    print()

    print_result(
        "TRAINING PERIOD",
        training_data,
        training_result,
    )

    print_result(
        "TESTING PERIOD",
        testing_data,
        testing_result,
    )

    if testing_result["return_percent"] > 0:
        print("Result: Profitable on unseen data.")
    else:
        print("Result: Not profitable on unseen data.")

    if testing_result["return_percent"] > testing_result["buy_and_hold_return"]:
        print("The strategy outperformed buy and hold.")
    else:
        print("Buy and hold performed better.")

    print("Warning: This is still a simplified historical test.")


if __name__ == "__main__":
    try:
        main()

    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"Walk-forward test error: {error}")
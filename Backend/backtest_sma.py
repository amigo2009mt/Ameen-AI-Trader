import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"

STARTING_BALANCE = 1000.0

FAST_WINDOW = 20
SLOW_WINDOW = 50

TRADING_FEE = 0.001
STOP_LOSS_PERCENT = 0.03
TAKE_PROFIT_PERCENT = 0.06


def load_candles() -> list[dict[str, float]]:
    if not CSV_FILE.exists():
        raise FileNotFoundError("Hourly candle file was not found.")

    with CSV_FILE.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    candles = []

    for row in rows:
        candles.append(
            {
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            }
        )

    if len(candles) < SLOW_WINDOW + 1:
        raise ValueError("Not enough candle data for the backtest.")

    return candles


def simple_moving_average(
    prices: list[float],
    end_index: int,
    window: int,
) -> float:
    start_index = end_index - window + 1
    values = prices[start_index : end_index + 1]

    return sum(values) / window


def run_backtest(candles: list[dict[str, float]]) -> None:
    closing_prices = [candle["close"] for candle in candles]

    cash = STARTING_BALANCE
    btc = 0.0
    in_position = False

    entry_price = 0.0
    entry_value = 0.0

    completed_trades = 0
    winning_trades = 0
    losing_trades = 0

    stop_loss_exits = 0
    take_profit_exits = 0
    crossover_exits = 0

    for index in range(SLOW_WINDOW, len(candles)):
        candle = candles[index]
        current_price = candle["close"]

        fast_previous = simple_moving_average(
            closing_prices,
            index - 1,
            FAST_WINDOW,
        )

        slow_previous = simple_moving_average(
            closing_prices,
            index - 1,
            SLOW_WINDOW,
        )

        fast_current = simple_moving_average(
            closing_prices,
            index,
            FAST_WINDOW,
        )

        slow_current = simple_moving_average(
            closing_prices,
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

        stop_loss_price = entry_price * (1 - STOP_LOSS_PERCENT)
        take_profit_price = entry_price * (1 + TAKE_PROFIT_PERCENT)

        exit_price = None
        exit_reason = None

        if candle["low"] <= stop_loss_price:
            exit_price = stop_loss_price
            exit_reason = "STOP_LOSS"

        elif candle["high"] >= take_profit_price:
            exit_price = take_profit_price
            exit_reason = "TAKE_PROFIT"

        elif bearish_cross:
            exit_price = current_price
            exit_reason = "CROSSOVER"

        if exit_price is None:
            continue

        gross_value = btc * exit_price
        sell_fee = gross_value * TRADING_FEE
        cash = gross_value - sell_fee

        completed_trades += 1

        if cash > entry_value:
            winning_trades += 1
        else:
            losing_trades += 1

        if exit_reason == "STOP_LOSS":
            stop_loss_exits += 1
        elif exit_reason == "TAKE_PROFIT":
            take_profit_exits += 1
        else:
            crossover_exits += 1

        btc = 0.0
        in_position = False
        entry_price = 0.0
        entry_value = 0.0

    final_price = closing_prices[-1]

    if in_position:
        gross_value = btc * final_price
        sell_fee = gross_value * TRADING_FEE
        final_balance = gross_value - sell_fee
    else:
        final_balance = cash

    strategy_return = (
        (final_balance - STARTING_BALANCE)
        / STARTING_BALANCE
    ) * 100

    buy_and_hold_btc = (
        STARTING_BALANCE * (1 - TRADING_FEE)
    ) / closing_prices[0]

    buy_and_hold_value = (
        buy_and_hold_btc
        * final_price
        * (1 - TRADING_FEE)
    )

    buy_and_hold_return = (
        (buy_and_hold_value - STARTING_BALANCE)
        / STARTING_BALANCE
    ) * 100

    win_rate = (
        (winning_trades / completed_trades) * 100
        if completed_trades > 0
        else 0.0
    )

    print("SMA BACKTEST WITH RISK MANAGEMENT")
    print("---------------------------------")
    print(f"Starting balance:  ${STARTING_BALANCE:,.2f}")
    print(f"Final balance:     ${final_balance:,.2f}")
    print(f"Strategy return:   {strategy_return:.2f}%")
    print(f"Buy and hold:      {buy_and_hold_return:.2f}%")
    print(f"Completed trades:  {completed_trades}")
    print(f"Winning trades:    {winning_trades}")
    print(f"Losing trades:     {losing_trades}")
    print(f"Win rate:          {win_rate:.2f}%")
    print(f"Stop-loss exits:   {stop_loss_exits}")
    print(f"Take-profit exits: {take_profit_exits}")
    print(f"Crossover exits:   {crossover_exits}")
    print()
    print("Settings:")
    print(f"- SMA {FAST_WINDOW} / SMA {SLOW_WINDOW}")
    print(f"- Stop loss: {STOP_LOSS_PERCENT * 100:.1f}%")
    print(f"- Take profit: {TAKE_PROFIT_PERCENT * 100:.1f}%")
    print(f"- Fee: {TRADING_FEE * 100:.1f}% per operation")
    print("- No slippage")
    print("- Historical results do not guarantee future profit")


if __name__ == "__main__":
    try:
        candle_data = load_candles()
        run_backtest(candle_data)

    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"Backtest error: {error}")
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"

STARTING_BALANCE = 1000.0
TRADING_FEE = 0.001

FAST_WINDOWS = [10, 20, 50]
SLOW_WINDOWS = [30, 50, 100, 200]
STOP_LOSSES = [0.02, 0.03, 0.05]
TAKE_PROFITS = [0.04, 0.06, 0.10]


def load_candles():
    if not CSV_FILE.exists():
        raise FileNotFoundError("Hourly candle file was not found.")

    with CSV_FILE.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    candles = []

    for row in rows:
        candles.append(
            {
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            }
        )

    if not candles:
        raise ValueError("No candle data found.")

    return candles


def moving_average(prices, end_index, window):
    start_index = end_index - window + 1
    values = prices[start_index : end_index + 1]

    return sum(values) / window


def run_single_backtest(
    candles,
    fast_window,
    slow_window,
    stop_loss_percent,
    take_profit_percent,
):
    closes = [candle["close"] for candle in candles]

    cash = STARTING_BALANCE
    btc = 0.0
    in_position = False

    entry_price = 0.0
    entry_value = 0.0

    trades = 0
    wins = 0
    losses = 0

    for index in range(slow_window, len(candles)):
        candle = candles[index]
        current_price = candle["close"]

        fast_previous = moving_average(
            closes,
            index - 1,
            fast_window,
        )

        slow_previous = moving_average(
            closes,
            index - 1,
            slow_window,
        )

        fast_current = moving_average(
            closes,
            index,
            fast_window,
        )

        slow_current = moving_average(
            closes,
            index,
            slow_window,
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

        stop_price = entry_price * (1 - stop_loss_percent)
        take_price = entry_price * (1 + take_profit_percent)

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

    strategy_return = (
        (final_balance - STARTING_BALANCE)
        / STARTING_BALANCE
    ) * 100

    if trades > 0:
        win_rate = (wins / trades) * 100
    else:
        win_rate = 0.0

    return {
        "fast": fast_window,
        "slow": slow_window,
        "stop_loss": stop_loss_percent,
        "take_profit": take_profit_percent,
        "final_balance": final_balance,
        "return_percent": strategy_return,
        "trades": trades,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
    }


def optimize(candles):
    results = []

    for fast in FAST_WINDOWS:
        for slow in SLOW_WINDOWS:
            if fast >= slow:
                continue

            for stop_loss in STOP_LOSSES:
                for take_profit in TAKE_PROFITS:
                    result = run_single_backtest(
                        candles,
                        fast,
                        slow,
                        stop_loss,
                        take_profit,
                    )

                    results.append(result)

    if not results:
        raise ValueError("No valid configurations were tested.")

    results.sort(
        key=lambda item: item["final_balance"],
        reverse=True,
    )

    print("TOP 10 SMA CONFIGURATIONS")
    print("-------------------------")

    for index, result in enumerate(results[:10], start=1):
        print(
            f"{index}. "
            f"SMA {result['fast']}/{result['slow']} | "
            f"SL {result['stop_loss'] * 100:.0f}% | "
            f"TP {result['take_profit'] * 100:.0f}% | "
            f"Balance ${result['final_balance']:.2f} | "
            f"Return {result['return_percent']:.2f}% | "
            f"Trades {result['trades']} | "
            f"Win rate {result['win_rate']:.2f}%"
        )

    best = results[0]

    print()
    print("BEST CONFIGURATION")
    print("------------------")
    print(f"Fast SMA: {best['fast']}")
    print(f"Slow SMA: {best['slow']}")
    print(f"Stop loss: {best['stop_loss'] * 100:.1f}%")
    print(f"Take profit: {best['take_profit'] * 100:.1f}%")
    print(f"Final balance: ${best['final_balance']:.2f}")
    print(f"Return: {best['return_percent']:.2f}%")
    print(f"Trades: {best['trades']}")
    print(f"Wins: {best['wins']}")
    print(f"Losses: {best['losses']}")
    print(f"Win rate: {best['win_rate']:.2f}%")
    print()
    print("Warning: Best historical result may be overfitted.")


if __name__ == "__main__":
    try:
        candle_data = load_candles()
        optimize(candle_data)

    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"Optimization error: {error}")
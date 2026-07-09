import csv
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_FILE = PROJECT_ROOT / "Data" / "btc_ml_features.csv"

STARTING_BALANCE = 1000.0
TRADING_FEE = 0.001

TRAIN_RATIO = 0.60
VALIDATION_RATIO = 0.20

ENTRY_THRESHOLD = 0.45
EXIT_THRESHOLD = 0.30
MAX_HOLD_HOURS = 6

TARGET_COLUMN = "target_up_1pct_6h"

FEATURE_COLUMNS = [
    "sma_20_50_ratio",
    "price_to_sma_200_ratio",
    "return_1h_percent",
    "return_3h_percent",
    "return_6h_percent",
    "return_12h_percent",
    "return_24h_percent",
    "rsi_14",
    "atr_14_percent",
    "volatility_24h_percent",
    "volume_ratio_24h",
    "volume_change_6h_percent",
    "candle_range_percent",
    "candle_body_percent",
    "trades_log",
]


def load_dataset():
    if not FEATURES_FILE.exists():
        raise FileNotFoundError("ML features file was not found.")

    with FEATURES_FILE.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("ML features file is empty.")

    features = []
    targets = []
    prices = []
    times = []

    for row in rows:
        features.append(
            [
                float(row[column])
                for column in FEATURE_COLUMNS
            ]
        )

        targets.append(int(row[TARGET_COLUMN]))
        prices.append(float(row["close"]))
        times.append(row["time"])

    return features, targets, prices, times


def create_model():
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42,
                ),
            ),
        ]
    )


def calculate_max_drawdown(equity_curve):
    peak = equity_curve[0]
    max_drawdown = 0.0

    for equity in equity_curve:
        if equity > peak:
            peak = equity

        drawdown = (
            (equity - peak)
            / peak
        ) * 100

        if drawdown < max_drawdown:
            max_drawdown = drawdown

    return max_drawdown


def run_ai_backtest(
    model,
    x_test,
    prices,
):
    probabilities = model.predict_proba(x_test)[:, 1]

    cash = STARTING_BALANCE
    btc = 0.0
    in_position = False

    entry_price = 0.0
    entry_value = 0.0
    entry_index = 0

    trades = 0
    wins = 0
    losses = 0

    equity_curve = [STARTING_BALANCE]

    for index, price in enumerate(prices):
        probability = probabilities[index]

        if not in_position and probability >= ENTRY_THRESHOLD:
            buy_fee = cash * TRADING_FEE
            investable_cash = cash - buy_fee

            btc = investable_cash / price
            entry_price = price
            entry_value = cash
            entry_index = index

            cash = 0.0
            in_position = True

        elif in_position:
            hours_held = index - entry_index

            should_exit = (
                probability <= EXIT_THRESHOLD
                or hours_held >= MAX_HOLD_HOURS
            )

            if should_exit:
                gross_value = btc * price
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
            current_equity = btc * price
        else:
            current_equity = cash

        equity_curve.append(current_equity)

    if in_position:
        final_price = prices[-1]
        gross_value = btc * final_price
        sell_fee = gross_value * TRADING_FEE
        final_balance = gross_value - sell_fee

        trades += 1

        if final_balance > entry_value:
            wins += 1
        else:
            losses += 1
    else:
        final_balance = cash

    return_percent = (
        (final_balance - STARTING_BALANCE)
        / STARTING_BALANCE
    ) * 100

    win_rate = (
        wins / trades * 100
        if trades > 0
        else 0.0
    )

    max_drawdown = calculate_max_drawdown(equity_curve)

    return {
        "final_balance": final_balance,
        "return_percent": return_percent,
        "trades": trades,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "max_drawdown": max_drawdown,
    }


def calculate_buy_and_hold(prices):
    btc = (
        STARTING_BALANCE
        * (1 - TRADING_FEE)
    ) / prices[0]

    final_balance = (
        btc
        * prices[-1]
        * (1 - TRADING_FEE)
    )

    return_percent = (
        (final_balance - STARTING_BALANCE)
        / STARTING_BALANCE
    ) * 100

    return final_balance, return_percent


def main():
    features, targets, prices, times = load_dataset()

    total_rows = len(features)

    train_end = int(total_rows * TRAIN_RATIO)
    validation_end = int(
        total_rows
        * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    x_train = features[:train_end]
    y_train = targets[:train_end]

    x_test = features[validation_end:]
    test_prices = prices[validation_end:]
    test_times = times[validation_end:]

    model = create_model()
    model.fit(x_train, y_train)

    ai_result = run_ai_backtest(
        model,
        x_test,
        test_prices,
    )

    buy_hold_balance, buy_hold_return = (
        calculate_buy_and_hold(test_prices)
    )

    print("AI SIGNAL BACKTEST")
    print("==================")
    print()
    print(f"Testing from: {test_times[0]}")
    print(f"Testing to:   {test_times[-1]}")
    print(f"Testing rows: {len(x_test)}")
    print()

    print("AI STRATEGY")
    print("-----------")
    print(
        f"Final balance: "
        f"${ai_result['final_balance']:.2f}"
    )
    print(
        f"Return: "
        f"{ai_result['return_percent']:.2f}%"
    )
    print(
        f"Max drawdown: "
        f"{ai_result['max_drawdown']:.2f}%"
    )
    print(f"Trades: {ai_result['trades']}")
    print(f"Wins: {ai_result['wins']}")
    print(f"Losses: {ai_result['losses']}")
    print(
        f"Win rate: "
        f"{ai_result['win_rate']:.2f}%"
    )
    print()

    print("BUY AND HOLD")
    print("------------")
    print(
        f"Final balance: "
        f"${buy_hold_balance:.2f}"
    )
    print(
        f"Return: "
        f"{buy_hold_return:.2f}%"
    )
    print()

    if ai_result["return_percent"] > buy_hold_return:
        print("Result: AI strategy outperformed buy and hold.")
    else:
        print("Result: Buy and hold performed better.")

    print()
    print(
        "Important: This is still a simplified historical test "
        "with no slippage."
    )


if __name__ == "__main__":
    try:
        main()

    except (
        FileNotFoundError,
        ValueError,
        KeyError,
        ZeroDivisionError,
    ) as error:
        print(f"AI backtest error: {error}")
import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRADES_FILE = (
    PROJECT_ROOT
    / "Reports"
    / "multi_agent_backtest_v2_trades.csv"
)

INITIAL_CAPITAL = 10_000.0


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def load_trades():
    if not TRADES_FILE.exists():
        raise FileNotFoundError(
            f"Trades file not found: {TRADES_FILE}"
        )

    trades = []

    with TRADES_FILE.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            row["net_pnl"] = safe_float(row.get("net_pnl"))
            row["fees"] = safe_float(row.get("fees"))
            row["confidence"] = safe_float(
                row.get("confidence")
            )

            # net_pnl = gross_pnl - fees
            row["gross_pnl"] = (
                row["net_pnl"] + row["fees"]
            )

            trades.append(row)

    if not trades:
        raise ValueError("Trades file is empty")

    return trades


def confidence_bucket(confidence):
    if confidence < 10:
        return "0-10%"
    if confidence < 20:
        return "10-20%"
    if confidence < 30:
        return "20-30%"
    if confidence < 40:
        return "30-40%"
    if confidence < 50:
        return "40-50%"
    return "50%+"


def calculate_stats(trades):
    total = len(trades)

    winners = [
        trade for trade in trades
        if trade["net_pnl"] > 0
    ]

    losers = [
        trade for trade in trades
        if trade["net_pnl"] < 0
    ]

    net_pnl = sum(
        trade["net_pnl"]
        for trade in trades
    )

    gross_pnl = sum(
        trade["gross_pnl"]
        for trade in trades
    )

    fees = sum(
        trade["fees"]
        for trade in trades
    )

    average_win = (
        sum(trade["net_pnl"] for trade in winners)
        / len(winners)
        if winners
        else 0.0
    )

    average_loss = (
        sum(trade["net_pnl"] for trade in losers)
        / len(losers)
        if losers
        else 0.0
    )

    win_rate = (
        len(winners) / total * 100
        if total
        else 0.0
    )

    expectancy = (
        net_pnl / total
        if total
        else 0.0
    )

    return {
        "trades": total,
        "wins": len(winners),
        "losses": len(losers),
        "win_rate": win_rate,
        "gross_pnl": gross_pnl,
        "fees": fees,
        "net_pnl": net_pnl,
        "average_win": average_win,
        "average_loss": average_loss,
        "expectancy": expectancy,
    }


def print_stats(title, trades):
    stats = calculate_stats(trades)

    print(f"\n{title}")
    print("=" * 65)
    print(f"Trades:        {stats['trades']}")
    print(f"Win rate:      {stats['win_rate']:.2f}%")
    print(f"Gross PnL:     ${stats['gross_pnl']:.2f}")
    print(f"Fees:          ${stats['fees']:.2f}")
    print(f"Net PnL:       ${stats['net_pnl']:.2f}")
    print(f"Average win:   ${stats['average_win']:.2f}")
    print(f"Average loss:  ${stats['average_loss']:.2f}")
    print(f"Per-trade EV:  ${stats['expectancy']:.2f}")


def print_grouped_stats(trades, column, title):
    groups = defaultdict(list)

    for trade in trades:
        key = trade.get(column) or "UNKNOWN"
        groups[key].append(trade)

    print(f"\n{title}")
    print("=" * 90)

    for key, group in sorted(groups.items()):
        stats = calculate_stats(group)

        print(
            f"{key:<20}"
            f" trades={stats['trades']:<5}"
            f" win={stats['win_rate']:>6.2f}%"
            f" gross=${stats['gross_pnl']:>9.2f}"
            f" fees=${stats['fees']:>8.2f}"
            f" net=${stats['net_pnl']:>9.2f}"
            f" EV=${stats['expectancy']:>7.2f}"
        )


def calculate_max_drawdown(trades):
    capital = INITIAL_CAPITAL
    peak = INITIAL_CAPITAL
    maximum_drawdown = 0.0

    for trade in trades:
        capital += trade["net_pnl"]
        peak = max(peak, capital)

        drawdown = (
            (peak - capital) / peak
        ) * 100

        maximum_drawdown = max(
            maximum_drawdown,
            drawdown,
        )

    return maximum_drawdown


def main():
    trades = load_trades()

    for trade in trades:
        trade["confidence_bucket"] = confidence_bucket(
            trade["confidence"]
        )

    print_stats(
        "OVERALL RESULTS",
        trades,
    )

    max_drawdown = calculate_max_drawdown(trades)

    print(f"\nMaximum drawdown: {max_drawdown:.2f}%")

    print_grouped_stats(
        trades,
        "side",
        "LONG VS SHORT",
    )

    print_grouped_stats(
        trades,
        "exit_reason",
        "RESULTS BY EXIT REASON",
    )

    print_grouped_stats(
        trades,
        "market_regime",
        "RESULTS BY MARKET REGIME",
    )

    print_grouped_stats(
        trades,
        "confidence_bucket",
        "RESULTS BY CONFIDENCE",
    )

    total_gross = sum(
        trade["gross_pnl"]
        for trade in trades
    )

    total_fees = sum(
        trade["fees"]
        for trade in trades
    )

    print("\nMAIN DIAGNOSIS")
    print("=" * 65)

    if total_gross > 0:
        print(
            "The strategy was profitable before fees, "
            "but costs destroyed the result."
        )
    else:
        print(
            "The strategy was already losing before fees; "
            "reducing fees alone will not fix it."
        )

    print(f"Gross result before fees: ${total_gross:.2f}")
    print(f"Total trading fees:       ${total_fees:.2f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Analysis error: {error}")
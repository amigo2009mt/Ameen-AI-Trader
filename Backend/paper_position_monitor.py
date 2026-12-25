from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Database.trading_db import (
    close_paper_position,
    get_open_positions,
    initialize_database,
)


SYMBOL = "BTCUSDT"
FEE_RATE_PER_SIDE = 0.001
SLIPPAGE_RATE = 0.0002

BASE_URLS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
]


def request_json(
    path: str,
    params: dict[str, Any],
) -> Any:
    query = urlencode(params)
    last_error: Exception | None = None

    for base_url in BASE_URLS:
        request = Request(
            f"{base_url}{path}?{query}",
            headers={
                "User-Agent": "Ameen-AI-Trader/1.0",
                "Accept": "application/json",
            },
        )

        try:
            with urlopen(request, timeout=20) as response:
                return json.loads(
                    response.read().decode("utf-8")
                )
        except (HTTPError, URLError, TimeoutError) as error:
            last_error = error

    raise RuntimeError(
        f"Price request failed: {last_error}"
    )


def latest_market_snapshot() -> dict[str, float]:
    payload = request_json(
        "/api/v3/klines",
        {
            "symbol": SYMBOL,
            "interval": "1h",
            "limit": 2,
        },
    )

    if not isinstance(payload, list) or not payload:
        raise RuntimeError("No kline data returned")

    current = payload[-1]

    return {
        "open": float(current[1]),
        "high": float(current[2]),
        "low": float(current[3]),
        "close": float(current[4]),
    }


def monitor_positions() -> list[dict[str, Any]]:
    initialize_database()
    positions = get_open_positions()

    if not positions:
        return []

    market = latest_market_snapshot()
    closed: list[dict[str, Any]] = []

    for position in positions:
        if position["side"] != "SHORT":
            continue

        entry = float(position["entry_price"])
        stop = float(position["stop_loss"])
        target = float(position["take_profit"])
        quantity = float(position["position_size_btc"])

        stop_hit = market["high"] >= stop
        target_hit = market["low"] <= target

        exit_reason: str | None = None
        trigger_price: float | None = None

        # Conservative rule when both levels appear in one candle:
        # assume the stop was reached first.
        if stop_hit:
            exit_reason = "STOP_LOSS"
            trigger_price = stop
        elif target_hit:
            exit_reason = "TAKE_PROFIT"
            trigger_price = target

        if exit_reason is None or trigger_price is None:
            continue

        exit_fill = trigger_price * (
            1 + SLIPPAGE_RATE
        )

        gross_pnl = (
            entry - exit_fill
        ) * quantity

        entry_fee = (
            entry * quantity * FEE_RATE_PER_SIDE
        )

        exit_fee = (
            exit_fill * quantity * FEE_RATE_PER_SIDE
        )

        fees = entry_fee + exit_fee
        net_pnl = gross_pnl - fees

        close_paper_position(
            int(position["id"]),
            exit_fill,
            exit_reason,
            gross_pnl,
            fees,
            net_pnl,
        )

        closed.append(
            {
                "position_id": int(position["id"]),
                "side": "SHORT",
                "exit_reason": exit_reason,
                "exit_price": round(exit_fill, 2),
                "gross_pnl_usd": round(
                    gross_pnl,
                    2,
                ),
                "fees_usd": round(fees, 2),
                "net_pnl_usd": round(
                    net_pnl,
                    2,
                ),
            }
        )

    return closed


def main() -> None:
    closed = monitor_positions()

    print("\nPAPER POSITION MONITOR")
    print("=" * 60)

    if not closed:
        print("No paper position was closed.")
        return

    for result in closed:
        print(json.dumps(result, indent=4))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Position-monitor error: {error}")
        raise

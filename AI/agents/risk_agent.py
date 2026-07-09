import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANDLES_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"

PAPER_ACCOUNT_USD = 10_000.0
RISK_PER_TRADE_PERCENT = 0.50
MAX_POSITION_PERCENT = 20.0

ATR_PERIOD = 14
LEVEL_LOOKBACK = 72


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_candles():
    if not CANDLES_FILE.exists():
        raise FileNotFoundError(
            f"Candles file not found: {CANDLES_FILE}"
        )

    candles = []

    with CANDLES_FILE.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for raw_row in reader:
            row = {
                str(key).strip().lower(): value
                for key, value in raw_row.items()
            }

            open_price = safe_float(row.get("open"))
            high = safe_float(row.get("high"))
            low = safe_float(row.get("low"))
            close = safe_float(row.get("close"))

            if (
                open_price is not None
                and high is not None
                and low is not None
                and close is not None
                and open_price > 0
                and high > 0
                and low > 0
                and close > 0
                and high >= max(open_price, close)
                and low <= min(open_price, close)
            ):
                candles.append(
                    {
                        "open": open_price,
                        "high": high,
                        "low": low,
                        "close": close,
                    }
                )

    minimum_rows = max(
        ATR_PERIOD,
        LEVEL_LOOKBACK,
    ) + 10

    if len(candles) < minimum_rows:
        raise ValueError(
            "Not enough candle data for risk analysis"
        )

    # تجاهل آخر شمعة لأنها قد تكون ما زالت مفتوحة
    return candles[:-1]


def calculate_atr(candles):
    true_ranges = []

    for index in range(1, len(candles)):
        current = candles[index]
        previous_close = candles[index - 1]["close"]

        true_range = max(
            current["high"] - current["low"],
            abs(current["high"] - previous_close),
            abs(current["low"] - previous_close),
        )

        true_ranges.append(true_range)

    if len(true_ranges) < ATR_PERIOD:
        raise ValueError("Not enough data to calculate ATR")

    return sum(
        true_ranges[-ATR_PERIOD:]
    ) / ATR_PERIOD


def find_recent_levels(candles):
    recent = candles[-(LEVEL_LOOKBACK + 1):-1]

    support = min(
        candle["low"]
        for candle in recent
    )

    resistance = max(
        candle["high"]
        for candle in recent
    )

    return support, resistance


def calculate_position_plan(
    entry_price,
    stop_price,
    target_price,
):
    stop_distance = abs(entry_price - stop_price)

    if stop_distance <= 0:
        raise ValueError("Stop distance must be positive")

    risk_amount_usd = (
        PAPER_ACCOUNT_USD
        * RISK_PER_TRADE_PERCENT
        / 100
    )

    raw_position_btc = (
        risk_amount_usd / stop_distance
    )

    maximum_position_value = (
        PAPER_ACCOUNT_USD
        * MAX_POSITION_PERCENT
        / 100
    )

    maximum_position_btc = (
        maximum_position_value / entry_price
    )

    position_size_btc = min(
        raw_position_btc,
        maximum_position_btc,
    )

    position_value_usd = (
        position_size_btc * entry_price
    )

    actual_risk_usd = (
        position_size_btc * stop_distance
    )

    reward_distance = abs(
        target_price - entry_price
    )

    risk_reward_ratio = (
        reward_distance / stop_distance
    )

    return {
        "entry_price": round(entry_price, 2),
        "stop_loss": round(stop_price, 2),
        "take_profit": round(target_price, 2),
        "stop_distance_percent": round(
            (stop_distance / entry_price) * 100,
            3,
        ),
        "position_size_btc": round(
            position_size_btc,
            6,
        ),
        "position_value_usd": round(
            position_value_usd,
            2,
        ),
        "maximum_loss_usd": round(
            actual_risk_usd,
            2,
        ),
        "risk_reward_ratio": round(
            risk_reward_ratio,
            2,
        ),
    }


def analyze_risk(candles):
    current_price = candles[-1]["close"]
    atr = calculate_atr(candles)

    atr_percent = (
        atr / current_price
    ) * 100

    support, resistance = find_recent_levels(
        candles
    )

    reasons = []

    if atr_percent >= 2.50:
        risk_level = "EXTREME"
        trade_allowed = False
        recommended_risk_percent = 0.0

        reasons.append(
            "ATR volatility is extremely high"
        )
        reasons.append(
            "New trades should be blocked"
        )

    elif atr_percent >= 1.75:
        risk_level = "HIGH"
        trade_allowed = True
        recommended_risk_percent = 0.20

        reasons.append(
            "ATR volatility is high"
        )
        reasons.append(
            "Use a much smaller risk amount"
        )

    elif atr_percent >= 1.00:
        risk_level = "ELEVATED"
        trade_allowed = True
        recommended_risk_percent = 0.35

        reasons.append(
            "ATR volatility is above normal"
        )
        reasons.append(
            "Reduce risk per trade"
        )

    else:
        risk_level = "NORMAL"
        trade_allowed = True
        recommended_risk_percent = (
            RISK_PER_TRADE_PERCENT
        )

        reasons.append(
            "Market risk is within the normal range"
        )

    atr_stop_distance = atr * 1.50

    long_atr_stop = (
        current_price - atr_stop_distance
    )

    short_atr_stop = (
        current_price + atr_stop_distance
    )

    support_distance = (
        current_price - support
    )

    resistance_distance = (
        resistance - current_price
    )

    # نستخدم الدعم إذا كان قريبًا، وإلا نعتمد ATR
    if (
        support < current_price
        and support_distance <= atr * 3
    ):
        long_stop = min(
            long_atr_stop,
            support - atr * 0.25,
        )

        reasons.append(
            "Long stop considers recent support"
        )
    else:
        long_stop = long_atr_stop

    # نستخدم المقاومة إذا كانت قريبة، وإلا نعتمد ATR
    if (
        resistance > current_price
        and resistance_distance <= atr * 3
    ):
        short_stop = max(
            short_atr_stop,
            resistance + atr * 0.25,
        )

        reasons.append(
            "Short stop considers recent resistance"
        )
    else:
        short_stop = short_atr_stop

    long_risk_distance = (
        current_price - long_stop
    )

    short_risk_distance = (
        short_stop - current_price
    )

    long_target = (
        current_price
        + long_risk_distance * 2
    )

    short_target = (
        current_price
        - short_risk_distance * 2
    )

    long_plan = calculate_position_plan(
        current_price,
        long_stop,
        long_target,
    )

    short_plan = calculate_position_plan(
        current_price,
        short_stop,
        short_target,
    )

    if (
        long_plan["stop_distance_percent"] > 5
        or short_plan["stop_distance_percent"] > 5
    ):
        trade_allowed = False
        risk_level = "EXTREME"
        recommended_risk_percent = 0.0

        reasons.append(
            "Required stop distance is too large"
        )

    return {
        "agent": "risk",
        "risk_level": risk_level,
        "trade_allowed": trade_allowed,
        "paper_account_usd": PAPER_ACCOUNT_USD,
        "default_risk_per_trade_percent": (
            RISK_PER_TRADE_PERCENT
        ),
        "recommended_risk_per_trade_percent": (
            recommended_risk_percent
        ),
        "max_position_percent": (
            MAX_POSITION_PERCENT
        ),
        "current_price": round(
            current_price,
            2,
        ),
        "atr_14": round(
            atr,
            2,
        ),
        "atr_14_percent": round(
            atr_percent,
            4,
        ),
        "recent_support": round(
            support,
            2,
        ),
        "recent_resistance": round(
            resistance,
            2,
        ),
        "long_plan": long_plan,
        "short_plan": short_plan,
        "reasons": reasons,
    }


def main():
    candles = load_candles()
    result = analyze_risk(candles)

    print("\nRISK AGENT RESULT")
    print("=" * 50)
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Risk agent error: {error}")
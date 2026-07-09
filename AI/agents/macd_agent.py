import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANDLES_FILE = PROJECT_ROOT / "Data" / "btc_hourly_candles.csv"


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_closing_prices():
    if not CANDLES_FILE.exists():
        raise FileNotFoundError(
            f"Candles file not found: {CANDLES_FILE}"
        )

    closes = []

    with CANDLES_FILE.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            close = safe_float(row.get("close"))

            if close is not None and close > 0:
                closes.append(close)

    if len(closes) < 50:
        raise ValueError("Not enough candle data to calculate MACD")

    return closes


def calculate_ema_series(values, period):
    multiplier = 2 / (period + 1)
    ema_values = [values[0]]

    for value in values[1:]:
        new_ema = (
            value * multiplier
            + ema_values[-1] * (1 - multiplier)
        )
        ema_values.append(new_ema)

    return ema_values


def analyze_macd(closes):
    ema_12 = calculate_ema_series(closes, 12)
    ema_26 = calculate_ema_series(closes, 26)

    macd_series = [
        fast - slow
        for fast, slow in zip(ema_12, ema_26)
    ]

    signal_series = calculate_ema_series(macd_series, 9)

    macd = macd_series[-1]
    signal_line = signal_series[-1]
    histogram = macd - signal_line

    previous_histogram = (
        macd_series[-2] - signal_series[-2]
    )

    latest_close = closes[-1]

    macd_percent = (macd / latest_close) * 100
    signal_percent = (signal_line / latest_close) * 100
    histogram_percent = (histogram / latest_close) * 100

    score = 0.0
    reasons = []

    # MACD مقارنة بخط الإشارة
    if macd > signal_line:
        score += 0.50
        reasons.append("MACD is above the signal line")
    elif macd < signal_line:
        score -= 0.50
        reasons.append("MACD is below the signal line")
    else:
        reasons.append("MACD is equal to the signal line")

    # موقع MACD بالنسبة للصفر
    if macd > 0:
        score += 0.25
        reasons.append("MACD is above the zero line")
    elif macd < 0:
        score -= 0.25
        reasons.append("MACD is below the zero line")

    # هل قوة الزخم تتحسن أم تضعف؟
    if histogram > previous_histogram:
        score += 0.25
        reasons.append("MACD momentum is improving")
    elif histogram < previous_histogram:
        score -= 0.25
        reasons.append("MACD momentum is weakening")
    else:
        reasons.append("MACD momentum is unchanged")

    score = max(-1.0, min(1.0, score))
    confidence = round(abs(score) * 100, 2)

    if score >= 0.35:
        signal = "BUY"
    elif score <= -0.35:
        signal = "SELL"
    else:
        signal = "WAIT"

    return {
        "agent": "macd",
        "signal": signal,
        "score": round(score, 4),
        "confidence": confidence,
        "macd_percent": round(macd_percent, 5),
        "signal_line_percent": round(signal_percent, 5),
        "histogram_percent": round(histogram_percent, 5),
        "reasons": reasons,
    }


def main():
    closes = load_closing_prices()
    result = analyze_macd(closes)

    print("\nMACD AGENT RESULT")
    print("=" * 50)
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"MACD agent error: {error}")
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_FILE = PROJECT_ROOT / "Data" / "btc_ml_features.csv"


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_latest_row():
    if not FEATURES_FILE.exists():
        raise FileNotFoundError(
            f"Features file not found: {FEATURES_FILE}"
        )

    latest_row = None

    with FEATURES_FILE.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            latest_row = row

    if latest_row is None:
        raise ValueError("Features file is empty")

    return latest_row


def analyze_moving_averages(row):
    sma_20_50_ratio = safe_float(row.get("sma_20_50_ratio"))
    price_to_sma_200_ratio = safe_float(
        row.get("price_to_sma_200_ratio")
    )

    if sma_20_50_ratio is None or price_to_sma_200_ratio is None:
        return {
            "agent": "moving_average",
            "signal": "WAIT",
            "score": 0.0,
            "confidence": 0.0,
            "reasons": ["Required moving-average data is missing"],
        }

    score = 0.0
    reasons = []

    # مقارنة SMA 20 مع SMA 50
    if sma_20_50_ratio >= 1.01:
        score += 0.55
        reasons.append("SMA 20 is clearly above SMA 50")
    elif sma_20_50_ratio > 1.002:
        score += 0.35
        reasons.append("SMA 20 is slightly above SMA 50")
    elif sma_20_50_ratio <= 0.99:
        score -= 0.55
        reasons.append("SMA 20 is clearly below SMA 50")
    elif sma_20_50_ratio < 0.998:
        score -= 0.35
        reasons.append("SMA 20 is slightly below SMA 50")
    else:
        reasons.append("SMA 20 and SMA 50 are very close")

    # مقارنة السعر مع SMA 200
    if price_to_sma_200_ratio >= 1.03:
        score += 0.45
        reasons.append("Price is clearly above SMA 200")
    elif price_to_sma_200_ratio > 1.01:
        score += 0.25
        reasons.append("Price is slightly above SMA 200")
    elif price_to_sma_200_ratio <= 0.97:
        score -= 0.45
        reasons.append("Price is clearly below SMA 200")
    elif price_to_sma_200_ratio < 0.99:
        score -= 0.25
        reasons.append("Price is slightly below SMA 200")
    else:
        reasons.append("Price is close to SMA 200")

    score = max(-1.0, min(1.0, score))
    confidence = round(abs(score) * 100, 2)

    if score >= 0.35:
        signal = "BUY"
    elif score <= -0.35:
        signal = "SELL"
    else:
        signal = "WAIT"

    return {
        "agent": "moving_average",
        "signal": signal,
        "score": round(score, 4),
        "confidence": confidence,
        "sma_20_50_ratio": round(sma_20_50_ratio, 5),
        "price_to_sma_200_ratio": round(
            price_to_sma_200_ratio,
            5,
        ),
        "reasons": reasons,
    }


def main():
    latest_row = load_latest_row()
    result = analyze_moving_averages(latest_row)

    print("\nMOVING AVERAGE AGENT RESULT")
    print("=" * 50)
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Moving-average agent error: {error}")
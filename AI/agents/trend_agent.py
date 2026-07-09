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


def analyze_trend(row):
    sma_ratio = safe_float(row.get("sma_20_50_ratio"))
    price_sma200_ratio = safe_float(
        row.get("price_to_sma_200_ratio")
    )
    return_6h = safe_float(row.get("return_6h_percent"))
    return_24h = safe_float(row.get("return_24h_percent"))

    values = [
        sma_ratio,
        price_sma200_ratio,
        return_6h,
        return_24h,
    ]

    if any(value is None for value in values):
        return {
            "agent": "trend",
            "signal": "WAIT",
            "score": 0.0,
            "confidence": 0.0,
            "reasons": ["Missing required trend data"],
        }

    score = 0.0
    reasons = []

    # SMA 20 compared with SMA 50
    if sma_ratio > 1.002:
        score += 0.35
        reasons.append("SMA 20 is above SMA 50")
    elif sma_ratio < 0.998:
        score -= 0.35
        reasons.append("SMA 20 is below SMA 50")
    else:
        reasons.append("SMA 20 and SMA 50 are close")

    # Price compared with SMA 200
    if price_sma200_ratio > 1.01:
        score += 0.35
        reasons.append("Price is above SMA 200")
    elif price_sma200_ratio < 0.99:
        score -= 0.35
        reasons.append("Price is below SMA 200")
    else:
        reasons.append("Price is near SMA 200")

    # Six-hour momentum
    if return_6h > 0.25:
        score += 0.15
        reasons.append("Six-hour momentum is positive")
    elif return_6h < -0.25:
        score -= 0.15
        reasons.append("Six-hour momentum is negative")
    else:
        reasons.append("Six-hour momentum is neutral")

    # Twenty-four-hour momentum
    if return_24h > 0.50:
        score += 0.15
        reasons.append("Twenty-four-hour momentum is positive")
    elif return_24h < -0.50:
        score -= 0.15
        reasons.append("Twenty-four-hour momentum is negative")
    else:
        reasons.append("Twenty-four-hour momentum is neutral")

    score = max(-1.0, min(1.0, score))
    confidence = round(abs(score) * 100, 2)

    if score >= 0.35:
        signal = "BUY"
    elif score <= -0.35:
        signal = "SELL"
    else:
        signal = "WAIT"

    return {
        "agent": "trend",
        "signal": signal,
        "score": round(score, 4),
        "confidence": confidence,
        "reasons": reasons,
    }


def main():
    latest_row = load_latest_row()
    result = analyze_trend(latest_row)

    print("\nTREND AGENT RESULT")
    print("=" * 50)
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Trend agent error: {error}")
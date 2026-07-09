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


def analyze_rsi(row):
    rsi = safe_float(row.get("rsi_14"))

    if rsi is None:
        return {
            "agent": "rsi",
            "signal": "WAIT",
            "score": 0.0,
            "confidence": 0.0,
            "rsi": None,
            "reasons": ["RSI data is missing"],
        }

    reasons = []

    if rsi <= 25:
        signal = "BUY"
        score = 0.90
        reasons.append("RSI is extremely oversold")

    elif rsi <= 30:
        signal = "BUY"
        score = 0.75
        reasons.append("RSI is oversold")

    elif rsi < 40:
        signal = "WAIT"
        score = 0.30
        reasons.append("RSI is weak but not fully oversold")

    elif rsi <= 60:
        signal = "WAIT"
        score = 0.0
        reasons.append("RSI is in the neutral range")

    elif rsi < 70:
        signal = "WAIT"
        score = -0.30
        reasons.append("RSI is strong but not fully overbought")

    elif rsi < 75:
        signal = "SELL"
        score = -0.75
        reasons.append("RSI is overbought")

    else:
        signal = "SELL"
        score = -0.90
        reasons.append("RSI is extremely overbought")

    confidence = round(abs(score) * 100, 2)

    return {
        "agent": "rsi",
        "signal": signal,
        "score": round(score, 4),
        "confidence": confidence,
        "rsi": round(rsi, 2),
        "reasons": reasons,
    }


def main():
    latest_row = load_latest_row()
    result = analyze_rsi(latest_row)

    print("\nRSI AGENT RESULT")
    print("=" * 50)
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"RSI agent error: {error}")
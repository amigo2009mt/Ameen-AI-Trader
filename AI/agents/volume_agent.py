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


def analyze_volume(row):
    volume_ratio = safe_float(row.get("volume_ratio_24h"))
    volume_change = safe_float(row.get("volume_change_6h_percent"))
    return_6h = safe_float(row.get("return_6h_percent"))

    if volume_ratio is None or volume_change is None or return_6h is None:
        return {
            "agent": "volume",
            "signal": "WAIT",
            "score": 0.0,
            "confidence": 0.0,
            "reasons": ["Required volume data is missing"],
        }

    score = 0.0
    reasons = []

    # هل حجم التداول أعلى من متوسط 24 ساعة؟
    if volume_ratio >= 1.50:
        volume_strength = 0.60
        reasons.append("Trading volume is much higher than average")
    elif volume_ratio >= 1.15:
        volume_strength = 0.40
        reasons.append("Trading volume is above average")
    elif volume_ratio <= 0.70:
        volume_strength = 0.10
        reasons.append("Trading volume is very weak")
    else:
        volume_strength = 0.20
        reasons.append("Trading volume is near average")

    # اتجاه السعر مع قوة الحجم
    if return_6h > 0.25:
        score += volume_strength
        reasons.append("Rising price is supported by volume")
    elif return_6h < -0.25:
        score -= volume_strength
        reasons.append("Falling price is supported by volume")
    else:
        reasons.append("Price movement is currently limited")

    # تغير الحجم خلال 6 ساعات
    if volume_change > 25:
        if return_6h > 0:
            score += 0.25
            reasons.append("Volume is rapidly increasing during an upward move")
        elif return_6h < 0:
            score -= 0.25
            reasons.append("Volume is rapidly increasing during a downward move")
    elif volume_change < -25:
        score *= 0.70
        reasons.append("Volume is decreasing, so the move is less reliable")
    else:
        reasons.append("Volume change is moderate")

    score = max(-1.0, min(1.0, score))
    confidence = round(abs(score) * 100, 2)

    if score >= 0.35:
        signal = "BUY"
    elif score <= -0.35:
        signal = "SELL"
    else:
        signal = "WAIT"

    return {
        "agent": "volume",
        "signal": signal,
        "score": round(score, 4),
        "confidence": confidence,
        "volume_ratio_24h": round(volume_ratio, 4),
        "volume_change_6h_percent": round(volume_change, 2),
        "reasons": reasons,
    }


def main():
    latest_row = load_latest_row()
    result = analyze_volume(latest_row)

    print("\nVOLUME AGENT RESULT")
    print("=" * 50)
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Volume agent error: {error}")
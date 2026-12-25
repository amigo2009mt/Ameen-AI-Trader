from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_FILE = (
    PROJECT_ROOT
    / "Reports"
    / "btc_5m_512_candidates.csv"
)
REPORT_FILE = (
    PROJECT_ROOT
    / "Reports"
    / "btc_5m_512_diagnostics.json"
)

MIN_TRAIN_TRADES = 12
MIN_VALIDATION_TRADES = 6
MIN_TRAIN_PF = 0.75
MIN_VALIDATION_PF = 0.75
MAX_TRAIN_DD = 12.0
MAX_VALIDATION_DD = 12.0


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def safe_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def load_rows() -> list[dict[str, Any]]:
    if not CANDIDATES_FILE.exists():
        raise FileNotFoundError(
            f"Candidates file not found: {CANDIDATES_FILE}"
        )

    rows: list[dict[str, Any]] = []

    with CANDIDATES_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for raw in reader:
            row = dict(raw)

            for key in (
                "objective",
                "train_return",
                "train_pf",
                "train_dd",
                "validation_return",
                "validation_pf",
                "validation_dd",
            ):
                row[key] = safe_float(row.get(key))

            for key in (
                "train_trades",
                "validation_trades",
            ):
                row[key] = safe_int(row.get(key))

            rows.append(row)

    if not rows:
        raise ValueError("Candidates file is empty")

    return rows


def failure_reasons(row: dict[str, Any]) -> list[str]:
    reasons: list[str] = []

    if row["train_trades"] < MIN_TRAIN_TRADES:
        reasons.append("LOW_TRAIN_TRADES")

    if row["validation_trades"] < MIN_VALIDATION_TRADES:
        reasons.append("LOW_VALIDATION_TRADES")

    if row["train_pf"] < MIN_TRAIN_PF:
        reasons.append("LOW_TRAIN_PF")

    if row["validation_pf"] < MIN_VALIDATION_PF:
        reasons.append("LOW_VALIDATION_PF")

    if row["train_dd"] > MAX_TRAIN_DD:
        reasons.append("HIGH_TRAIN_DRAWDOWN")

    if row["validation_dd"] > MAX_VALIDATION_DD:
        reasons.append("HIGH_VALIDATION_DRAWDOWN")

    return reasons


def robust_rank(row: dict[str, Any]) -> float:
    worst_return = min(
        row["train_return"],
        row["validation_return"],
    )

    worst_pf = min(
        row["train_pf"],
        row["validation_pf"],
    )

    trade_sample = min(
        row["train_trades"] / MIN_TRAIN_TRADES,
        row["validation_trades"] / MIN_VALIDATION_TRADES,
        2.0,
    )

    drawdown_penalty = max(
        row["train_dd"],
        row["validation_dd"],
    ) * 0.35

    return (
        worst_return
        + (worst_pf - 1.0) * 8.0
        + trade_sample
        - drawdown_penalty
    )


def compact(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "side_mode": row.get("side_mode"),
        "entry_mode": row.get("entry_mode"),
        "adx_min": row.get("adx_min"),
        "breakout_period": row.get("breakout_period"),
        "volume_ratio_min": row.get("volume_ratio_min"),
        "cooldown_bars": row.get("cooldown_bars"),
        "stop_atr": row.get("stop_atr"),
        "target_atr": row.get("target_atr"),
        "train_return": row["train_return"],
        "train_trades": row["train_trades"],
        "train_pf": row["train_pf"],
        "train_dd": row["train_dd"],
        "validation_return": row["validation_return"],
        "validation_trades": row["validation_trades"],
        "validation_pf": row["validation_pf"],
        "validation_dd": row["validation_dd"],
        "failure_reasons": failure_reasons(row),
        "diagnostic_rank": round(
            robust_rank(row),
            6,
        ),
    }


def main() -> None:
    rows = load_rows()

    reason_counts: Counter[str] = Counter()
    exact_failure_sets: Counter[str] = Counter()

    for row in rows:
        reasons = failure_reasons(row)

        for reason in reasons:
            reason_counts[reason] += 1

        key = (
            "ELIGIBLE"
            if not reasons
            else " + ".join(sorted(reasons))
        )
        exact_failure_sets[key] += 1

    top_robust = sorted(
        rows,
        key=robust_rank,
        reverse=True,
    )[:15]

    top_validation_return = sorted(
        rows,
        key=lambda row: row["validation_return"],
        reverse=True,
    )[:10]

    top_validation_pf = sorted(
        rows,
        key=lambda row: (
            row["validation_pf"],
            row["validation_trades"],
        ),
        reverse=True,
    )[:10]

    most_active = sorted(
        rows,
        key=lambda row: (
            row["validation_trades"],
            row["train_trades"],
        ),
        reverse=True,
    )[:10]

    report = {
        "total_candidates": len(rows),
        "eligible_candidates": sum(
            1
            for row in rows
            if not failure_reasons(row)
        ),
        "failure_reason_counts": dict(reason_counts),
        "exact_failure_combinations": dict(
            exact_failure_sets.most_common()
        ),
        "top_robust_near_misses": [
            compact(row)
            for row in top_robust
        ],
        "top_validation_return": [
            compact(row)
            for row in top_validation_return
        ],
        "top_validation_profit_factor": [
            compact(row)
            for row in top_validation_pf
        ],
        "most_active_strategies": [
            compact(row)
            for row in most_active
        ],
    }

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with REPORT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print("\n512-STRATEGY DIAGNOSTIC")
    print("=" * 72)
    print(f"Candidates: {len(rows)}")
    print(
        "Eligible: "
        f"{report['eligible_candidates']}"
    )

    print("\nFAILURE COUNTS")
    print("-" * 72)

    for reason, count in reason_counts.most_common():
        percentage = count / len(rows) * 100.0

        print(
            f"{reason:<28}"
            f"{count:>4} "
            f"({percentage:>6.2f}%)"
        )

    print("\nTOP 10 ROBUST NEAR-MISSES")
    print("-" * 72)

    for rank, row in enumerate(
        top_robust[:10],
        start=1,
    ):
        reasons = failure_reasons(row)

        print(
            f"#{rank:<2} "
            f"{row.get('side_mode')} "
            f"{row.get('entry_mode')} | "
            f"train={row['train_return']:.3f}% "
            f"PF={row['train_pf']:.3f} "
            f"trades={row['train_trades']} | "
            f"validation={row['validation_return']:.3f}% "
            f"PF={row['validation_pf']:.3f} "
            f"trades={row['validation_trades']} | "
            f"failed={','.join(reasons)}"
        )

    print("\nLOGICAL NEXT STEP")
    print("-" * 72)

    dominant = {
        reason
        for reason, count in reason_counts.items()
        if count >= len(rows) * 0.50
    }

    if (
        "LOW_TRAIN_PF" in dominant
        or "LOW_VALIDATION_PF" in dominant
    ):
        print(
            "The main problem is weak edge, not merely strict filters."
        )
        print(
            "Next design: use the 1-hour trend as the market filter "
            "and 5-minute candles only for entry timing."
        )
    elif (
        "LOW_TRAIN_TRADES" in dominant
        or "LOW_VALIDATION_TRADES" in dominant
    ):
        print(
            "The main problem is too few signals."
        )
        print(
            "Next design: keep the safety filters but test a longer "
            "history and broaden entry timing carefully."
        )
    else:
        print(
            "The failures are mixed."
        )
        print(
            "Next design: move to a multi-timeframe strategy and "
            "use longer data before changing thresholds."
        )

    print(f"\nSaved report: {REPORT_FILE}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Diagnostic error: {error}")
        raise

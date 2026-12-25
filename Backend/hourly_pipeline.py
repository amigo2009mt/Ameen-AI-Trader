from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Backend.automated_cycle import main as run_cycle
from Backend.paper_position_monitor import (
    monitor_positions,
)
from Backend.update_market_data import (
    update_market_data,
)


def run_feature_preparation() -> None:
    command = [
        sys.executable,
        str(
            PROJECT_ROOT
            / "AI"
            / "prepare_features.py"
        ),
    ]

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
    )


def main() -> None:
    started = datetime.now(
        timezone.utc
    ).isoformat()

    print("\nHOURLY PAPER-TRADING PIPELINE")
    print("=" * 65)
    print(f"Started UTC: {started}")

    print("\n1) Updating closed BTC hourly candles...")
    update_result = update_market_data()
    print(
        "   Inserted: "
        f"{update_result['inserted']}, "
        "replaced: "
        f"{update_result['replaced']}"
    )
    print(
        "   Latest candle: "
        f"{update_result['latest_open_time_utc']}"
    )

    print("\n2) Rebuilding features...")
    run_feature_preparation()
    print("   Features rebuilt successfully.")

    print("\n3) Monitoring existing paper positions...")
    closed_positions = monitor_positions()
    print(
        "   Positions closed: "
        f"{len(closed_positions)}"
    )

    print("\n4) Running all agents and judge...")
    run_cycle()

    print("\nPipeline finished successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Hourly pipeline error: {error}")
        raise

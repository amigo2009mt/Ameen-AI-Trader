from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
AI_FOLDER = PROJECT_ROOT / "AI"

for path in (PROJECT_ROOT, AI_FOLDER):
    path_text = str(path)

    if path_text not in sys.path:
        sys.path.insert(0, path_text)

from run_all_agents import run_all_agents
from judge_agent import make_final_decision
from policy_engine import apply_policy
from Database.trading_db import (
    finish_run,
    initialize_database,
    open_paper_short,
    save_agent_results,
    save_decision,
    start_run,
)


REPORTS_FOLDER = PROJECT_ROOT / "Reports"
LATEST_CYCLE_FILE = REPORTS_FOLDER / "latest_automated_cycle.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_cycle_report(
    run_id: int,
    agent_results: list[dict[str, Any]],
    decision: dict[str, Any],
    policy: dict[str, Any],
    paper_position_id: int | None,
) -> None:
    REPORTS_FOLDER.mkdir(parents=True, exist_ok=True)

    payload = {
        "run_id": run_id,
        "generated_at_utc": utc_now(),
        "agent_results": agent_results,
        "judge_decision": decision,
        "policy": policy,
        "paper_position_id": paper_position_id,
    }

    with LATEST_CYCLE_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            payload,
            file,
            indent=4,
            ensure_ascii=False,
        )


def print_summary(
    run_id: int,
    decision: dict[str, Any],
    policy: dict[str, Any],
    paper_position_id: int | None,
) -> None:
    print("\nAUTOMATED PAPER-TRADING CYCLE")
    print("=" * 65)
    print(f"Run ID:          {run_id}")
    print(
        "Judge signal:    "
        f"{decision.get('final_signal', 'UNKNOWN')}"
    )
    print(
        "Judge confidence:"
        f" {float(decision.get('confidence', 0.0)):.2f}%"
    )
    print(
        "Market regime:   "
        f"{decision.get('market_regime', 'UNKNOWN')}"
    )
    print(
        "Policy action:   "
        f"{policy.get('policy_action', 'WAIT')}"
    )
    print(
        "Policy allowed:  "
        f"{policy.get('policy_allowed', False)}"
    )
    print(
        "Reason:          "
        f"{policy.get('reason', '')}"
    )

    if paper_position_id is None:
        print("Paper position:  No new position opened")
    else:
        print(
            "Paper position:  "
            f"Opened position #{paper_position_id}"
        )

    print(f"Database:        Database/trading_system.db")
    print(f"Latest report:   {LATEST_CYCLE_FILE}")


def main() -> None:
    initialize_database()
    run_id = start_run()

    try:
        agent_results = run_all_agents()
        decision = make_final_decision(agent_results)
        policy = apply_policy(decision)

        save_agent_results(run_id, agent_results)
        save_decision(run_id, decision, policy)

        paper_position_id = open_paper_short(
            run_id,
            policy,
        )

        save_cycle_report(
            run_id,
            agent_results,
            decision,
            policy,
            paper_position_id,
        )

        finish_run(run_id, "SUCCESS")

        print_summary(
            run_id,
            decision,
            policy,
            paper_position_id,
        )

    except Exception as error:
        finish_run(
            run_id,
            "ERROR",
            str(error),
        )

        print(
            f"Automated cycle error: {error}"
        )
        raise


if __name__ == "__main__":
    main()

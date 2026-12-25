from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_FOLDER = PROJECT_ROOT / "Database"
DATABASE_PATH = DATABASE_FOLDER / "trading_system.db"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect() -> sqlite3.Connection:
    DATABASE_FOLDER.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


def _column_names(
    connection: sqlite3.Connection,
    table: str,
) -> set[str]:
    rows = connection.execute(
        f"PRAGMA table_info({table})"
    ).fetchall()

    return {
        str(row["name"])
        for row in rows
    }


def _ensure_column(
    connection: sqlite3.Connection,
    table: str,
    column: str,
    definition: str,
) -> None:
    if column in _column_names(connection, table):
        return

    connection.execute(
        f"ALTER TABLE {table} "
        f"ADD COLUMN {column} {definition}"
    )


def initialize_database() -> None:
    with connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS automation_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at_utc TEXT NOT NULL,
                completed_at_utc TEXT,
                status TEXT NOT NULL,
                error_message TEXT
            );

            CREATE TABLE IF NOT EXISTS agent_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                agent_name TEXT NOT NULL,
                signal TEXT,
                score REAL,
                confidence REAL,
                payload_json TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                FOREIGN KEY (run_id)
                    REFERENCES automation_runs(id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS judge_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL UNIQUE,
                final_signal TEXT NOT NULL,
                confidence REAL,
                final_score REAL,
                market_regime TEXT,
                risk_level TEXT,
                volatility_level TEXT,
                judge_trade_allowed INTEGER NOT NULL,
                policy_action TEXT NOT NULL,
                policy_allowed INTEGER NOT NULL,
                policy_reason TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                FOREIGN KEY (run_id)
                    REFERENCES automation_runs(id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS paper_positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_run_id INTEGER NOT NULL,
                side TEXT NOT NULL,
                status TEXT NOT NULL,
                entry_time_utc TEXT NOT NULL,
                entry_price REAL NOT NULL,
                stop_loss REAL NOT NULL,
                take_profit REAL NOT NULL,
                position_size_btc REAL NOT NULL,
                position_value_usd REAL NOT NULL,
                exit_time_utc TEXT,
                exit_price REAL,
                exit_reason TEXT,
                pnl_usd REAL,
                payload_json TEXT NOT NULL,
                FOREIGN KEY (source_run_id)
                    REFERENCES automation_runs(id)
            );

            CREATE INDEX IF NOT EXISTS idx_agent_results_run_id
                ON agent_results(run_id);

            CREATE INDEX IF NOT EXISTS idx_decisions_created_at
                ON judge_decisions(created_at_utc);

            CREATE INDEX IF NOT EXISTS idx_positions_status
                ON paper_positions(status);
            """
        )

        _ensure_column(
            connection,
            "paper_positions",
            "gross_pnl_usd",
            "REAL",
        )
        _ensure_column(
            connection,
            "paper_positions",
            "fees_usd",
            "REAL",
        )


def start_run() -> int:
    with connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO automation_runs (
                started_at_utc,
                status
            )
            VALUES (?, ?)
            """,
            (utc_now(), "RUNNING"),
        )
        return int(cursor.lastrowid)


def finish_run(
    run_id: int,
    status: str,
    error_message: str | None = None,
) -> None:
    with connect() as connection:
        connection.execute(
            """
            UPDATE automation_runs
            SET completed_at_utc = ?,
                status = ?,
                error_message = ?
            WHERE id = ?
            """,
            (utc_now(), status, error_message, run_id),
        )


def save_agent_results(
    run_id: int,
    results: Iterable[dict[str, Any]],
) -> None:
    rows = []

    for result in results:
        rows.append(
            (
                run_id,
                str(result.get("agent", "unknown")),
                result.get("signal"),
                result.get("score"),
                result.get("confidence"),
                json.dumps(result, ensure_ascii=False),
                utc_now(),
            )
        )

    with connect() as connection:
        connection.executemany(
            """
            INSERT INTO agent_results (
                run_id,
                agent_name,
                signal,
                score,
                confidence,
                payload_json,
                created_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def save_decision(
    run_id: int,
    decision: dict[str, Any],
    policy: dict[str, Any],
) -> None:
    combined_payload = {
        "decision": decision,
        "policy": policy,
    }

    with connect() as connection:
        connection.execute(
            """
            INSERT INTO judge_decisions (
                run_id,
                final_signal,
                confidence,
                final_score,
                market_regime,
                risk_level,
                volatility_level,
                judge_trade_allowed,
                policy_action,
                policy_allowed,
                policy_reason,
                payload_json,
                created_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                str(decision.get("final_signal", "WAIT")),
                decision.get("confidence"),
                decision.get("final_score"),
                decision.get("market_regime"),
                decision.get("risk_level"),
                decision.get("volatility_level"),
                int(bool(decision.get("trade_allowed", False))),
                str(policy.get("policy_action", "WAIT")),
                int(bool(policy.get("policy_allowed", False))),
                str(policy.get("reason", "")),
                json.dumps(combined_payload, ensure_ascii=False),
                utc_now(),
            ),
        )


def has_open_position() -> bool:
    with connect() as connection:
        row = connection.execute(
            """
            SELECT 1
            FROM paper_positions
            WHERE status = 'OPEN'
            LIMIT 1
            """
        ).fetchone()

    return row is not None


def open_paper_short(
    run_id: int,
    policy: dict[str, Any],
) -> int | None:
    if not policy.get("policy_allowed"):
        return None

    if policy.get("policy_action") != "OPEN_SHORT":
        return None

    if has_open_position():
        return None

    plan = policy.get("trade_plan")

    if not isinstance(plan, dict):
        return None

    required_fields = {
        "entry_price",
        "stop_loss",
        "take_profit",
        "position_size_btc",
        "position_value_usd",
    }

    if not required_fields.issubset(plan):
        return None

    with connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO paper_positions (
                source_run_id,
                side,
                status,
                entry_time_utc,
                entry_price,
                stop_loss,
                take_profit,
                position_size_btc,
                position_value_usd,
                payload_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                "SHORT",
                "OPEN",
                utc_now(),
                float(plan["entry_price"]),
                float(plan["stop_loss"]),
                float(plan["take_profit"]),
                float(plan["position_size_btc"]),
                float(plan["position_value_usd"]),
                json.dumps(policy, ensure_ascii=False),
            ),
        )
        return int(cursor.lastrowid)


def get_open_positions() -> list[dict[str, Any]]:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM paper_positions
            WHERE status = 'OPEN'
            ORDER BY id
            """
        ).fetchall()

    return [dict(row) for row in rows]


def close_paper_position(
    position_id: int,
    exit_price: float,
    exit_reason: str,
    gross_pnl_usd: float,
    fees_usd: float,
    net_pnl_usd: float,
) -> None:
    with connect() as connection:
        connection.execute(
            """
            UPDATE paper_positions
            SET status = 'CLOSED',
                exit_time_utc = ?,
                exit_price = ?,
                exit_reason = ?,
                gross_pnl_usd = ?,
                fees_usd = ?,
                pnl_usd = ?
            WHERE id = ?
              AND status = 'OPEN'
            """,
            (
                utc_now(),
                exit_price,
                exit_reason,
                gross_pnl_usd,
                fees_usd,
                net_pnl_usd,
                position_id,
            ),
        )


def recent_decisions(limit: int = 20) -> list[dict[str, Any]]:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT
                run_id,
                final_signal,
                confidence,
                final_score,
                market_regime,
                risk_level,
                policy_action,
                policy_allowed,
                created_at_utc
            FROM judge_decisions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [dict(row) for row in rows]

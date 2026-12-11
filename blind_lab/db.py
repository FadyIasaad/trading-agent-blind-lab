"""Append-only relational database (SQLite) with Section 7 schema, triggers, and SHA-256 hash chaining."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    started_at_utc TEXT,
    completed_at_utc TEXT,
    config_version TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    sampling_policy TEXT NOT NULL,
    notes TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS market_datasets (
    dataset_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    venue TEXT NOT NULL,
    instrument TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    start_time_utc TEXT NOT NULL,
    end_time_utc TEXT NOT NULL,
    retrieved_at_utc TEXT NOT NULL,
    source_version TEXT NOT NULL,
    raw_data_hash TEXT NOT NULL,
    normalized_data_hash TEXT NOT NULL,
    quality_status TEXT NOT NULL,
    quality_report TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS test_cases (
    test_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id),
    dataset_id TEXT NOT NULL REFERENCES market_datasets(dataset_id),
    instrument TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    decision_time_utc TEXT NOT NULL,
    partition_name TEXT NOT NULL,
    snapshot_hash TEXT NOT NULL,
    snapshot_schema_version TEXT NOT NULL,
    eligibility_status TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_versions (
    model_version_id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    provider TEXT NOT NULL,
    model_release TEXT NOT NULL,
    system_prompt_hash TEXT NOT NULL,
    decision_prompt_hash TEXT NOT NULL,
    training_data_version TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    notes TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS decision_records (
    decision_id TEXT PRIMARY KEY,
    test_id TEXT NOT NULL UNIQUE REFERENCES test_cases(test_id),
    model_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    decision_schema_version TEXT NOT NULL,
    raw_response TEXT NOT NULL,
    normalized_decision TEXT NOT NULL,
    entry_price REAL,
    stop_loss REAL,
    take_profit REAL,
    risk_reward_submitted REAL,
    risk_reward_verified REAL,
    confidence REAL NOT NULL,
    strategy_tag TEXT NOT NULL,
    reasoning TEXT NOT NULL,
    server_received_at_utc TEXT NOT NULL,
    committed_at_utc TEXT NOT NULL,
    decision_hash TEXT NOT NULL,
    previous_record_hash TEXT NOT NULL,
    validation_status TEXT NOT NULL,
    validation_report TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluation_records (
    evaluation_id TEXT PRIMARY KEY,
    decision_id TEXT NOT NULL REFERENCES decision_records(decision_id),
    supersedes_evaluation_id TEXT,
    evaluator_version TEXT NOT NULL,
    rule_set_version TEXT NOT NULL,
    evaluation_status TEXT NOT NULL,
    entry_fill_price REAL,
    exit_price REAL,
    exit_time_utc TEXT,
    exit_reason TEXT NOT NULL,
    gross_pnl REAL NOT NULL,
    net_pnl REAL NOT NULL,
    realized_r_multiple REAL NOT NULL,
    fees REAL NOT NULL,
    spread_cost REAL NOT NULL,
    slippage_cost REAL NOT NULL,
    funding_cost REAL NOT NULL DEFAULT 0.0,
    ambiguity_flag INTEGER NOT NULL DEFAULT 0,
    evidence_hash TEXT NOT NULL,
    evaluated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback_records (
    feedback_id TEXT PRIMARY KEY,
    decision_id TEXT NOT NULL REFERENCES decision_records(decision_id),
    evaluation_id TEXT NOT NULL REFERENCES evaluation_records(evaluation_id),
    feedback_version TEXT NOT NULL,
    feedback_text TEXT NOT NULL,
    missed_factors TEXT NOT NULL,
    strengths TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_events (
    audit_event_id TEXT PRIMARY KEY,
    actor_type TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    event_time_utc TEXT NOT NULL,
    request_id TEXT NOT NULL,
    details TEXT NOT NULL,
    previous_event_hash TEXT NOT NULL,
    event_hash TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS no_update_decision_records
BEFORE UPDATE ON decision_records
BEGIN
    SELECT RAISE(ABORT, 'decision_records is append-only: UPDATE forbidden');
END;

CREATE TRIGGER IF NOT EXISTS no_delete_decision_records
BEFORE DELETE ON decision_records
BEGIN
    SELECT RAISE(ABORT, 'decision_records is append-only: DELETE forbidden');
END;

CREATE TRIGGER IF NOT EXISTS no_update_evaluation_records
BEFORE UPDATE ON evaluation_records
BEGIN
    SELECT RAISE(ABORT, 'evaluation_records is append-only: UPDATE forbidden');
END;

CREATE TRIGGER IF NOT EXISTS no_delete_evaluation_records
BEFORE DELETE ON evaluation_records
BEGIN
    SELECT RAISE(ABORT, 'evaluation_records is append-only: DELETE forbidden');
END;

CREATE TRIGGER IF NOT EXISTS no_update_audit_events
BEFORE UPDATE ON audit_events
BEGIN
    SELECT RAISE(ABORT, 'audit_events is append-only: UPDATE forbidden');
END;

CREATE TRIGGER IF NOT EXISTS no_delete_audit_events
BEFORE DELETE ON audit_events
BEGIN
    SELECT RAISE(ABORT, 'audit_events is append-only: DELETE forbidden');
END;
"""


class BlindLabDB:
    """Thread-safe SQLite wrapper enforcing append-only records and audit hash chains."""

    def __init__(self, db_path: str | Path = "data/blind_lab.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def get_last_decision_hash(self) -> str:
        row = self.conn.execute(
            "SELECT decision_hash FROM decision_records ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        return str(row["decision_hash"]) if row else "GENESIS_DECISION"

    def get_last_audit_hash(self) -> str:
        row = self.conn.execute(
            "SELECT event_hash FROM audit_events ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        return str(row["event_hash"]) if row else "GENESIS_AUDIT"

    def log_audit_event(
        self,
        *,
        audit_event_id: str,
        actor_type: str,
        actor_id: str,
        event_type: str,
        entity_type: str,
        entity_id: str,
        request_id: str,
        details: dict[str, Any],
    ) -> str:
        prev_hash = self.get_last_audit_hash()
        now_utc = datetime.now(timezone.utc).isoformat()
        details_str = canonical_json(details)
        event_hash = sha256_obj(
            {
                "audit_event_id": audit_event_id,
                "actor_type": actor_type,
                "actor_id": actor_id,
                "event_type": event_type,
                "entity_type": entity_type,
                "entity_id": entity_id,
                "event_time_utc": now_utc,
                "request_id": request_id,
                "details": details_str,
                "previous_event_hash": prev_hash,
            }
        )
        self.conn.execute(
            """
            INSERT INTO audit_events (
                audit_event_id, actor_type, actor_id, event_type, entity_type,
                entity_id, event_time_utc, request_id, details, previous_event_hash, event_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                audit_event_id,
                actor_type,
                actor_id,
                event_type,
                entity_type,
                entity_id,
                now_utc,
                request_id,
                details_str,
                prev_hash,
                event_hash,
            ),
        )
        self.conn.commit()
        return event_hash

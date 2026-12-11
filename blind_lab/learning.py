"""Versioned Learning Dataset Builder: learns ONLY from locked DEV/VAL cases (never HOLDOUT)."""

from __future__ import annotations

import json
from typing import Any

from blind_lab.analytics import compute_metrics_from_rows, fetch_joined_results
from blind_lab.db import BlindLabDB, sha256_obj


def build_learning_dataset(
    db: BlindLabDB,
    *,
    allowed_partitions: tuple[str, ...] = ("DEV", "VAL"),
    max_notes: int = 10,
) -> dict[str, Any]:
    """Extract versioned learning notes strictly from non-HOLDOUT completed evaluations."""
    if "HOLDOUT" in allowed_partitions:
        raise ValueError("HOLDOUT partition must NEVER be used to build learning datasets.")

    placeholders = ",".join("?" for _ in allowed_partitions)
    rows = db.conn.execute(
        f"""
        SELECT
            t.test_id, t.partition_name, d.strategy_tag, d.normalized_decision,
            e.exit_reason, e.realized_r_multiple, e.ambiguity_flag, f.feedback_text
        FROM decision_records d
        JOIN test_cases t ON t.test_id = d.test_id
        JOIN evaluation_records e ON e.decision_id = d.decision_id
        LEFT JOIN feedback_records f ON f.evaluation_id = e.evaluation_id
        WHERE t.partition_name IN ({placeholders})
          AND e.evaluation_status IN ('EVALUATED', 'AMBIGUOUS')
        ORDER BY t.decision_time_utc ASC
        """,
        allowed_partitions,
    ).fetchall()

    source_ids = [str(r["test_id"]) for r in rows]
    notes: list[str] = []
    by_tag: dict[str, list[float]] = {}
    for r in rows:
        tag = str(r["strategy_tag"])
        by_tag.setdefault(tag, []).append(float(r["realized_r_multiple"]))

    for tag, r_vals in sorted(by_tag.items()):
        if tag == "HOLD_NO_SETUP":
            continue
        avg_r = sum(r_vals) / len(r_vals)
        notes.append(f"Strategy {tag} (n={len(r_vals)}): avg realized {avg_r:+.2f}R.")

    dataset_hash = sha256_obj({"source_test_ids": source_ids, "notes": notes})
    return {
        "dataset_version": f"learn_{dataset_hash[:10]}",
        "partitions": list(allowed_partitions),
        "sample_count": len(source_ids),
        "source_test_ids": source_ids,
        "notes": notes[:max_notes],
    }


def compare_model_versions(
    db: BlindLabDB,
    *,
    baseline_model_id: str,
    updated_model_id: str,
    partition_name: str = "HOLDOUT",
) -> dict[str, Any]:
    """Compare original vs updated model on unseen chronological partition under identical rules."""
    base_rows = fetch_joined_results(db, partition_name=partition_name, model_id=baseline_model_id)
    upd_rows = fetch_joined_results(db, partition_name=partition_name, model_id=updated_model_id)

    base_m = compute_metrics_from_rows(base_rows)
    upd_m = compute_metrics_from_rows(upd_rows)

    improved_expectancy = upd_m["expectancy_r"] > base_m["expectancy_r"]
    acceptable_dd = upd_m["max_drawdown_pct"] <= max(base_m["max_drawdown_pct"] * 1.15, 5.0)
    return {
        "partition": partition_name,
        "baseline_model": baseline_model_id,
        "updated_model": updated_model_id,
        "baseline_metrics": base_m,
        "updated_metrics": upd_m,
        "promote_recommended": bool(improved_expectancy and acceptable_dd and upd_m["actionable_trades"] > 0),
        "summary_json": json.dumps(
            {
                "baseline_expectancy_r": base_m["expectancy_r"],
                "updated_expectancy_r": upd_m["expectancy_r"],
            }
        ),
    }

"""End-to-End Chronological Blind Historical Replay Runner."""

from __future__ import annotations

import argparse
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from blind_lab.ai_adapter import BlindAIAdapter
from blind_lab.analytics import compute_daily_and_alltime_table, generate_full_report
from blind_lab.db import BlindLabDB, sha256_obj
from blind_lab.evaluator import IndependentEvaluator
from blind_lab.ingestion import fetch_yahoo_history, make_synthetic_bars, register_dataset
from blind_lab.replay import BlindReplayController
from blind_lab.telegram_bot import (
    format_analytics_summary,
    format_blind_case_message,
    format_daily_table_arabic,
    format_evaluation_result_message,
    format_locked_decision_message,
    render_daily_table_image,
    send_training_photo,
    send_training_telegram,
)
from blind_lab.validator import DecisionValidationError, DecisionValidator


def run_blind_experiment(
    *,
    config_path: str | Path = "config/lab_config.yaml",
    db_path: str | Path = "data/blind_lab.db",
    synthetic_demo: bool = False,
    use_llm: bool = True,
    max_cases_per_symbol: int = 10,
) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    db = BlindLabDB(db_path)
    exp_cfg = cfg["experiment"]
    part_cfg = cfg["partitions"]
    exec_cfg = cfg["execution_rules"]
    ai_cfg = cfg["ai"]

    config_hash = sha256_obj(cfg)
    exp_id = f"exp_{uuid.uuid4().hex[:10]}"
    now_utc = datetime.now(timezone.utc).isoformat()
    db.conn.execute(
        """
        INSERT INTO experiments (
            experiment_id, batch_id, name, description, status,
            created_at_utc, started_at_utc, config_version, config_hash, sampling_policy
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            exp_id,
            f"batch_{now_utc[:10]}",
            exp_cfg["name"],
            "Chronological blind historical replay",
            "RUNNING",
            now_utc,
            now_utc,
            "1.0",
            config_hash,
            f"every_{exp_cfg['decision_interval_bars']}_bars",
        ),
    )
    db.conn.commit()

    replay = BlindReplayController(
        db,
        anonymize=bool(exp_cfg.get("anonymize_symbols_and_dates", True)),
        dev_end_utc=part_cfg["dev_end_utc"],
        val_end_utc=part_cfg["val_end_utc"],
    )
    ai = BlindAIAdapter(
        model_id=ai_cfg["model_id"],
        prompt_version=ai_cfg["prompt_version"],
        timeout_seconds=int(ai_cfg.get("timeout_seconds", 20)),
    )
    validator = DecisionValidator(
        db,
        min_rr=float(ai_cfg.get("min_rr", 1.2)),
        max_risk_pct=float(ai_cfg.get("max_risk_pct", 3.0)),
    )
    evaluator = IndependentEvaluator(
        db,
        max_hold_bars=int(exec_cfg["max_hold_bars"]),
        fee_bps_per_side=float(exec_cfg["fee_bps_per_side"]),
        slippage_bps_per_side=float(exec_cfg["slippage_bps_per_side"]),
        spread_bps=float(exec_cfg["spread_bps"]),
        capital_usd=float(exec_cfg["initial_capital_usd"]),
        risk_per_trade_pct=float(exec_cfg["risk_per_trade_pct"]),
    )

    symbols = ["SYNTH_01"] if synthetic_demo else list(exp_cfg["instruments"])
    warmup = int(exp_cfg["warmup_bars"])
    step = int(exp_cfg["decision_interval_bars"])
    max_hold = int(exec_cfg["max_hold_bars"])

    for idx, sym in enumerate(symbols, start=1):
        raw_df = (
            make_synthetic_bars(sym, bars=200, seed=42 + idx)
            if synthetic_demo
            else fetch_yahoo_history(sym, interval=exp_cfg["timeframe"], range_period="1y")
        )
        if raw_df is None or len(raw_df) < warmup + max_hold + 5:
            continue

        dataset_id, norm_df = register_dataset(
            db,
            provider="synthetic" if synthetic_demo else "yahoo_finance",
            venue="US_EQUITIES",
            instrument=sym,
            timeframe=exp_cfg["timeframe"],
            raw_df=raw_df,
        )

        taken_cases = 0
        for bar_i in range(warmup, len(norm_df) - max_hold - 1, step):
            if taken_cases >= max_cases_per_symbol:
                break
            cutoff_ts = norm_df.iloc[bar_i]["timestamp"]
            snap = replay.build_snapshot(
                experiment_id=exp_id,
                dataset_id=dataset_id,
                real_instrument=sym,
                timeframe=exp_cfg["timeframe"],
                full_df=norm_df,
                cutoff_ts=cutoff_ts,
                lookback_bars=warmup,
                asset_alias=f"ASSET_{idx:02d}",
            )
            model_used, raw_resp, payload = ai.get_decision(snap, use_llm=use_llm)
            try:
                decision_id = validator.validate_and_commit(
                    snap=snap,
                    model_id=model_used,
                    model_version="v1.0",
                    prompt_version=ai_cfg["prompt_version"],
                    raw_response=raw_resp,
                    payload=payload,
                    config_hash=config_hash,
                )
            except DecisionValidationError as exc:
                db.log_audit_event(
                    audit_event_id=f"aud_{uuid.uuid4().hex[:10]}",
                    actor_type="VALIDATOR",
                    actor_id="validator-v1",
                    event_type="DECISION_REJECTED",
                    entity_type="test_case",
                    entity_id=snap.test_id,
                    request_id=snap.test_id,
                    details={"error": str(exc)},
                )
                continue

            dec_row = db.conn.execute(
                "SELECT * FROM decision_records WHERE decision_id = ?", (decision_id,)
            ).fetchone()
            dec_side = str(payload.get("decision", "HOLD")).upper()

            # Publish actionable tests individually to AI Training BEFORE evaluation
            if dec_side in ("BUY", "SELL"):
                send_training_telegram(format_blind_case_message(snap), channel="training")
                send_training_telegram(
                    format_locked_decision_message(
                        test_id=snap.test_id,
                        decision=dec_side,
                        entry=dec_row["entry_price"],
                        sl=dec_row["stop_loss"],
                        tp=dec_row["take_profit"],
                        rr=dec_row["risk_reward_verified"],
                        confidence=float(dec_row["confidence"]),
                        committed_at_utc=str(dec_row["committed_at_utc"]),
                        decision_hash=str(dec_row["decision_hash"]),
                    ),
                    channel="training",
                )

            eval_id = evaluator.evaluate_committed_decision(decision_id=decision_id, full_df=norm_df)

            if dec_side in ("BUY", "SELL"):
                ev_row = db.conn.execute(
                    """
                    SELECT e.*, f.feedback_text
                    FROM evaluation_records e
                    LEFT JOIN feedback_records f ON f.evaluation_id = e.evaluation_id
                    WHERE e.evaluation_id = ?
                    """,
                    (eval_id,),
                ).fetchone()
                send_training_telegram(
                    format_evaluation_result_message(
                        test_id=snap.test_id,
                        original_decision=dec_side,
                        exit_reason=str(ev_row["exit_reason"]),
                        net_r=float(ev_row["realized_r_multiple"]),
                        net_pnl_usd=float(ev_row["net_pnl"]),
                        ambiguity_flag=int(ev_row["ambiguity_flag"]),
                        evaluator_version=str(ev_row["evaluator_version"]),
                        feedback_text=str(ev_row["feedback_text"] or ""),
                    ),
                    channel="evaluation",
                )
            taken_cases += 1

    db.conn.execute(
        "UPDATE experiments SET status = 'COMPLETED', completed_at_utc = ? WHERE experiment_id = ?",
        (datetime.now(timezone.utc).isoformat(), exp_id),
    )
    db.conn.commit()

    report = generate_full_report(db, experiment_id=exp_id)
    risk_usd = float(exec_cfg["initial_capital_usd"]) * (float(exec_cfg["risk_per_trade_pct"]) / 100.0)
    table_data = compute_daily_and_alltime_table(
        db,
        date_prefix_utc=now_utc[:10],
        risk_per_trade_usd=risk_usd,
    )
    table_caption = format_daily_table_arabic(table_data)
    table_img = render_daily_table_image(table_data, out_path="data/daily_summary_table.png")
    if table_img and send_training_photo(table_img, caption=table_caption, channel="evaluation"):
        pass
    else:
        send_training_telegram(table_caption, channel="evaluation")

    db.close()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Blind Historical Trading Experiment")
    parser.add_argument("--synthetic-demo", action="store_true", help="Run offline deterministic demo")
    parser.add_argument("--no-llm", action="store_true", help="Use deterministic baseline only")
    parser.add_argument("--max-cases", type=int, default=10, help="Max cases per instrument")
    args = parser.parse_args()

    report = run_blind_experiment(
        synthetic_demo=args.synthetic_demo,
        use_llm=not args.no_llm,
        max_cases_per_symbol=args.max_cases,
    )
    print(format_analytics_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

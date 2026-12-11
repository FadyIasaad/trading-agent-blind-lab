"""End-to-End 15-Minute Continuous Blind Historical Replay Runner (v2.2: Fast, Timeout-Proof 10-Trade Cycle)."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from blind_lab.ai_adapter import BlindAIAdapter
from blind_lab.analytics import compute_daily_and_alltime_table, generate_full_report
from blind_lab.db import BlindLabDB, sha256_obj
from blind_lab.evaluator import IndependentEvaluator
from blind_lab.ingestion import fetch_yahoo_history, make_synthetic_bars, register_dataset
from blind_lab.learning import build_learning_dataset
from blind_lab.replay import BlindReplayController, compute_point_in_time_indicators
from blind_lab.reporting import export_daily_performance_sheets
from blind_lab.telegram_bot import (
    format_analytics_summary,
    format_blind_case_message,
    format_daily_table_caption,
    format_evaluation_result_message,
    format_locked_decision_message,
    render_daily_table_image,
    send_training_photo,
    send_training_telegram,
)
from blind_lab.validator import DecisionValidationError, DecisionValidator


def _load_cursor(cursor_path: Path) -> dict[str, int]:
    if not cursor_path.exists():
        return {}
    try:
        return json.loads(cursor_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cursor(cursor_path: Path, data: dict[str, int]) -> None:
    cursor_path.parent.mkdir(parents=True, exist_ok=True)
    cursor_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _passes_causal_prefilter(
    prefix_df: pd.DataFrame,
    benchmark_prefix_df: pd.DataFrame | None = None,
) -> bool:
    """Fast strictly-causal (<= T) activity filter so quiet bars do not waste LLM calls."""
    if len(prefix_df) < 30:
        return False
    ind = compute_point_in_time_indicators(prefix_df, benchmark_prefix_df=benchmark_prefix_df)
    regime = str(ind.get("regime", "RANGE_CHOP"))
    rsi = float(ind.get("rsi14", 50.0))
    bb_pos = float(ind.get("bb_pos", 0.5))
    vol_ratio = float(ind.get("volume_ratio", 1.0))
    roc10 = abs(float(ind.get("roc10_pct", 0.0)))
    pattern = str(ind.get("candle_pattern", "NEUTRAL"))

    if regime in ("STRONG_UPTREND", "STRONG_DOWNTREND"):
        return True
    if rsi <= 36.0 or rsi >= 64.0:
        return True
    if bb_pos <= 0.15 or bb_pos >= 0.85:
        return True
    if vol_ratio >= 1.25 or roc10 >= 1.2:
        return True
    if pattern not in ("NEUTRAL", "INSIDE_BAR"):
        return True
    return False


def run_blind_experiment(
    *,
    config_path: str | Path = "config/lab_config.yaml",
    db_path: str | Path = "data/blind_lab.db",
    cursor_path: str | Path = "data/replay_cursor.json",
    csv_log_path: str | Path = "data/daily_performance_log.csv",
    xlsx_log_path: str | Path = "data/daily_performance_log.xlsx",
    table_img_path: str | Path = "data/daily_summary_table.png",
    synthetic_demo: bool = False,
    use_llm: bool = True,
    target_trades: int = 10,
) -> dict[str, Any]:
    run_start = time.monotonic()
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
            f"Continuous blind replay v2.2 ({target_trades} actionable trades/cycle, timeout-proof)",
            "RUNNING",
            now_utc,
            now_utc,
            "2.2",
            config_hash,
            f"round_robin_causal_prefilter_every_{exp_cfg['decision_interval_bars']}_bars",
        ),
    )
    db.conn.commit()

    # Load approved experience notes strictly from non-HOLDOUT past evaluations
    learning_bundle = build_learning_dataset(db, allowed_partitions=("DEV", "VAL"), max_notes=10)
    learning_notes: list[str] = learning_bundle["notes"]

    min_rr = float(ai_cfg.get("min_rr", 1.5))
    max_risk_pct = float(ai_cfg.get("max_risk_pct", 2.5))

    replay = BlindReplayController(
        db,
        anonymize=bool(exp_cfg.get("anonymize_symbols_and_dates", True)),
        dev_end_utc=part_cfg["dev_end_utc"],
        val_end_utc=part_cfg["val_end_utc"],
    )
    ai = BlindAIAdapter(
        model_id=ai_cfg["model_id"],
        prompt_version=ai_cfg["prompt_version"],
        timeout_seconds=int(ai_cfg.get("timeout_seconds", 10)),
        min_rr=min_rr,
        max_risk_pct=max_risk_pct,
    )
    validator = DecisionValidator(
        db,
        min_rr=min_rr,
        max_risk_pct=max_risk_pct,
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

    symbols = (
        ["SYNTH_01", "SYNTH_02", "SYNTH_03", "SYNTH_04"]
        if synthetic_demo
        else list(exp_cfg["instruments"])
    )
    warmup = int(exp_cfg["warmup_bars"])
    step = int(exp_cfg["decision_interval_bars"])
    max_hold = int(exec_cfg["max_hold_bars"])
    max_scan = int(exp_cfg.get("max_scan_bars_per_run", 600))
    max_llm_calls = int(exp_cfg.get("max_llm_calls_per_run", 20))
    max_consecutive_llm_holds = int(exp_cfg.get("max_consecutive_llm_holds", 5))
    max_runtime_seconds = float(exp_cfg.get("max_runtime_seconds", 300))

    print(
        f"[LAB] Starting {exp_id} | target={target_trades} trades | "
        f"symbols={len(symbols)} | budget={max_runtime_seconds:.0f}s",
        flush=True,
    )

    # Fetch broader market benchmark (SPY) once for causal market context
    bench_df: pd.DataFrame | None = None
    if synthetic_demo:
        bench_df = make_synthetic_bars("BENCH", bars=320, seed=99)
    else:
        bench_df = fetch_yahoo_history("SPY", interval=exp_cfg["timeframe"], range_period="1y")

    # Pre-load and register all eligible symbols for Round-Robin rotation
    c_path = Path(cursor_path)
    cursor_map = _load_cursor(c_path)
    symbol_states: list[dict[str, Any]] = []

    for idx, sym in enumerate(symbols, start=1):
        raw_df = (
            make_synthetic_bars(sym, bars=320, seed=42 + idx)
            if synthetic_demo
            else (
                bench_df
                if sym == "SPY" and bench_df is not None
                else fetch_yahoo_history(sym, interval=exp_cfg["timeframe"], range_period="1y")
            )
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
        max_bar_idx = len(norm_df) - max_hold - 1
        start_bar = int(cursor_map.get(sym, warmup))
        if start_bar >= max_bar_idx or start_bar < warmup:
            start_bar = warmup

        symbol_states.append(
            {
                "sym": sym,
                "alias": f"ASSET_{idx:02d}",
                "dataset_id": dataset_id,
                "norm_df": norm_df,
                "bar_i": start_bar,
                "max_bar_idx": max_bar_idx,
            }
        )

    print(
        f"[LAB] Loaded {len(symbol_states)}/{len(symbols)} datasets in {time.monotonic() - run_start:.1f}s.",
        flush=True,
    )

    actionable_completed = 0
    scanned_total = 0
    llm_calls_used = 0
    consecutive_llm_holds = 0
    llm_paused_for_cycle = False
    per_symbol_scan_cap = 20

    # Round-Robin loop across all 10 instruments until target_trades (10) completed
    while symbol_states and actionable_completed < target_trades and scanned_total < max_scan:
        if (time.monotonic() - run_start) >= max_runtime_seconds:
            print(
                f"[LAB] Hard runtime budget ({max_runtime_seconds:.0f}s) reached; finalizing cleanly.",
                flush=True,
            )
            break

        made_progress = False
        for state in symbol_states:
            elapsed = time.monotonic() - run_start
            if actionable_completed >= target_trades or scanned_total >= max_scan or elapsed >= max_runtime_seconds:
                break

            sym = state["sym"]
            norm_df: pd.DataFrame = state["norm_df"]
            max_bar_idx: int = state["max_bar_idx"]

            found_active_bar = False
            local_scans = 0
            cutoff_ts = None

            while local_scans < per_symbol_scan_cap and scanned_total < max_scan:
                if state["bar_i"] >= max_bar_idx:
                    state["bar_i"] = warmup
                bar_idx = state["bar_i"]
                cutoff_ts = norm_df.iloc[bar_idx]["timestamp"]
                state["bar_i"] = bar_idx + step
                cursor_map[sym] = state["bar_i"]
                scanned_total += 1
                local_scans += 1
                made_progress = True

                prefix_df = norm_df.iloc[: bar_idx + 1]
                bench_prefix = (
                    bench_df[bench_df["timestamp"] <= cutoff_ts]
                    if bench_df is not None
                    else None
                )
                if _passes_causal_prefilter(prefix_df, bench_prefix):
                    found_active_bar = True
                    break

            if not found_active_bar or cutoff_ts is None:
                continue

            snap = replay.build_snapshot(
                experiment_id=exp_id,
                dataset_id=state["dataset_id"],
                real_instrument=sym,
                timeframe=exp_cfg["timeframe"],
                full_df=norm_df,
                cutoff_ts=cutoff_ts,
                lookback_bars=warmup,
                asset_alias=state["alias"],
                benchmark_df=bench_df,
            )

            # Automatically switch to fast deterministic engine if LLM budget/time/HOLD cap is reached
            llm_time_ok = (time.monotonic() - run_start) < (max_runtime_seconds * 0.65)
            allow_llm_now = (
                use_llm
                and not llm_paused_for_cycle
                and llm_time_ok
                and (llm_calls_used < max_llm_calls)
            )
            if allow_llm_now:
                llm_calls_used += 1

            model_used, raw_resp, payload = ai.get_decision(
                snap,
                use_llm=allow_llm_now,
                learning_notes=learning_notes,
            )

            dec_side = str(payload.get("decision", "HOLD")).upper()
            if allow_llm_now and not model_used.startswith("deterministic:"):
                if dec_side == "HOLD":
                    consecutive_llm_holds += 1
                    if consecutive_llm_holds >= max_consecutive_llm_holds:
                        llm_paused_for_cycle = True
                        print(
                            f"[LAB] LLM returned {consecutive_llm_holds} consecutive HOLDs; "
                            "switching to deterministic engine to finish 10-trade cycle.",
                            flush=True,
                        )
                else:
                    consecutive_llm_holds = 0

            try:
                decision_id = validator.validate_and_commit(
                    snap=snap,
                    model_id=model_used,
                    model_version="v2.2",
                    prompt_version=ai_cfg["prompt_version"],
                    raw_response=raw_resp,
                    payload=payload,
                    config_hash=config_hash,
                )
            except DecisionValidationError as exc:
                db.log_audit_event(
                    audit_event_id=f"aud_{uuid.uuid4().hex[:10]}",
                    actor_type="VALIDATOR",
                    actor_id="validator-v2.2",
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
                        strategy_tag=str(dec_row["strategy_tag"]),
                        model_id=str(dec_row["model_id"]),
                    ),
                    channel="training",
                )

            eval_id = evaluator.evaluate_committed_decision(decision_id=decision_id, full_df=norm_df)

            if dec_side in ("BUY", "SELL"):
                actionable_completed += 1
                ev_row = db.conn.execute(
                    """
                    SELECT e.*, f.feedback_text
                    FROM evaluation_records e
                    LEFT JOIN feedback_records f ON f.evaluation_id = e.evaluation_id
                    WHERE e.evaluation_id = ?
                    """,
                    (eval_id,),
                ).fetchone()
                print(
                    f"[LAB] Trade {actionable_completed}/{target_trades} | {sym} ({dec_side}) | "
                    f"model={model_used} | exit={ev_row['exit_reason']} | "
                    f"net=${float(ev_row['net_pnl']):+.2f} | t={time.monotonic() - run_start:.1f}s",
                    flush=True,
                )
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

        if not made_progress:
            break

    _save_cursor(c_path, cursor_map)

    db.conn.execute(
        "UPDATE experiments SET status = 'COMPLETED', completed_at_utc = ? WHERE experiment_id = ?",
        (datetime.now(timezone.utc).isoformat(), exp_id),
    )
    db.conn.commit()

    report = generate_full_report(db, experiment_id=exp_id)
    risk_usd = float(exec_cfg["initial_capital_usd"]) * (float(exec_cfg["risk_per_trade_pct"]) / 100.0)

    # Export cumulative Daily Performance Sheet (CSV + Excel .xlsx) saved in repo
    export_daily_performance_sheets(
        db,
        csv_path=csv_log_path,
        xlsx_path=xlsx_log_path,
        risk_per_trade_usd=risk_usd,
    )

    # Auto-send crisp English 2-row PNG table immediately after finishing the 10-trade task
    table_data = compute_daily_and_alltime_table(
        db,
        date_prefix_utc=now_utc[:10],
        risk_per_trade_usd=risk_usd,
    )
    caption = format_daily_table_caption(table_data, cycle_trades=actionable_completed)
    img_path = render_daily_table_image(table_data, out_path=table_img_path)
    if img_path and send_training_photo(img_path, caption=caption, channel="evaluation"):
        pass
    else:
        send_training_telegram(caption, channel="evaluation")

    print(
        f"[LAB] Completed {exp_id}: {actionable_completed} trades in {time.monotonic() - run_start:.1f}s.",
        flush=True,
    )
    db.close()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Blind Historical Trading Experiment")
    parser.add_argument("--synthetic-demo", action="store_true", help="Run offline deterministic demo")
    parser.add_argument("--no-llm", action="store_true", help="Use deterministic baseline only")
    parser.add_argument("--target-trades", type=int, default=10, help="Target actionable trades per cycle")
    args = parser.parse_args()

    report = run_blind_experiment(
        synthetic_demo=args.synthetic_demo,
        use_llm=not args.no_llm,
        target_trades=args.target_trades,
    )
    print(format_analytics_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

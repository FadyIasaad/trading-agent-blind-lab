"""Acceptance & Anti-Cheating Tests for Blind Historical Trading System (Section 15)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from blind_lab.ai_adapter import BlindAIAdapter
from blind_lab.analytics import compute_metrics_from_rows
from blind_lab.db import BlindLabDB
from blind_lab.evaluator import CommitBeforeRevealError, IndependentEvaluator
from blind_lab.ingestion import make_synthetic_bars, register_dataset
from blind_lab.learning import build_learning_dataset
from blind_lab.replay import BlindReplayController
from blind_lab.runner import run_blind_experiment
from blind_lab.telegram_bot import is_authorized_command
from blind_lab.validator import DecisionValidationError, DecisionValidator


def _setup_exp(db: BlindLabDB) -> str:
    db.conn.execute(
        """
        INSERT INTO experiments (
            experiment_id, batch_id, name, description, status,
            created_at_utc, config_version, config_hash, sampling_policy
        ) VALUES ('exp_1', 'b_1', 'test', 'test', 'RUNNING', '2026-01-01T00:00:00Z', '1.0', 'h1', 'fixed')
        """
    )
    db.conn.commit()
    return "exp_1"


def test_strict_blindness_no_future_leakage_and_anonymization(tmp_path: Path) -> None:
    db = BlindLabDB(tmp_path / "lab.db")
    exp_id = _setup_exp(db)
    df = make_synthetic_bars("NVDA", bars=120, seed=7)
    ds_id, norm_df = register_dataset(
        db, provider="synth", venue="US", instrument="NVDA", timeframe="1h", raw_df=df
    )

    cutoff_ts = norm_df.iloc[80]["timestamp"]
    ctrl = BlindReplayController(db, anonymize=True)
    snap1 = ctrl.build_snapshot(
        experiment_id=exp_id,
        dataset_id=ds_id,
        real_instrument="NVDA",
        timeframe="1h",
        full_df=norm_df,
        cutoff_ts=cutoff_ts,
        asset_alias="ASSET_01",
    )

    # Mutate all future bars after cutoff_ts -> snapshot_hash MUST remain identical
    mutated = norm_df.copy()
    mutated.loc[mutated["timestamp"] > cutoff_ts, ["open", "high", "low", "close"]] *= 3.5
    snap2 = ctrl.build_snapshot(
        experiment_id=exp_id,
        dataset_id=ds_id,
        real_instrument="NVDA",
        timeframe="1h",
        full_df=mutated,
        cutoff_ts=cutoff_ts,
        asset_alias="ASSET_01",
    )

    assert snap1.snapshot_hash == snap2.snapshot_hash
    assert snap1.display_instrument == "ASSET_01"
    assert "NVDA" not in snap1.display_instrument
    assert "2025" not in snap1.decision_time_label
    db.close()


def test_append_only_triggers_prevent_update_and_delete(tmp_path: Path) -> None:
    db = BlindLabDB(tmp_path / "lab.db")
    exp_id = _setup_exp(db)
    df = make_synthetic_bars("SPY", bars=100, seed=11)
    ds_id, norm_df = register_dataset(
        db, provider="synth", venue="US", instrument="SPY", timeframe="1h", raw_df=df
    )
    ctrl = BlindReplayController(db, anonymize=True)
    snap = ctrl.build_snapshot(
        experiment_id=exp_id,
        dataset_id=ds_id,
        real_instrument="SPY",
        timeframe="1h",
        full_df=norm_df,
        cutoff_ts=norm_df.iloc[70]["timestamp"],
    )

    validator = DecisionValidator(db)
    dec_id = validator.validate_and_commit(
        snap=snap,
        model_id="test-model",
        model_version="v1",
        prompt_version="p1",
        raw_response="{}",
        payload={
            "decision": "HOLD",
            "instrument": snap.display_instrument,
            "timeframe": snap.timeframe,
            "entry_price": None,
            "stop_loss": None,
            "take_profit": None,
            "risk_reward": None,
            "confidence": 55,
            "strategy_tag": "HOLD_NO_SETUP",
            "reasoning": "No clean setup.",
        },
        config_hash="cfg1",
    )

    with pytest.raises(sqlite3.IntegrityError):
        db.conn.execute("UPDATE decision_records SET confidence = 99 WHERE decision_id = ?", (dec_id,))
    with pytest.raises(sqlite3.IntegrityError):
        db.conn.execute("DELETE FROM decision_records WHERE decision_id = ?", (dec_id,))
    db.close()


def test_commit_before_reveal_and_sl_first_ambiguity(tmp_path: Path) -> None:
    db = BlindLabDB(tmp_path / "lab.db")
    exp_id = _setup_exp(db)
    ev = IndependentEvaluator(db)

    with pytest.raises(CommitBeforeRevealError):
        ev.evaluate_committed_decision(decision_id="nonexistent_dec", full_df=pd.DataFrame())

    # Build deterministic bars where the bar after entry touches BOTH SL and TP
    dates = pd.date_range("2025-02-01 10:00:00", periods=65, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": dates,
            "open": [100.0] * 65,
            "high": [101.0] * 65,
            "low": [99.0] * 65,
            "close": [100.0] * 65,
            "volume": [100_000.0] * 65,
        }
    )
    # Bar 61 is entry open=100.0; Bar 62 hits both SL=98.0 and TP=104.0
    df.loc[62, "low"] = 97.5
    df.loc[62, "high"] = 105.0

    ds_id, norm_df = register_dataset(
        db, provider="synth", venue="US", instrument="QQQ", timeframe="1h", raw_df=df
    )
    ctrl = BlindReplayController(db, anonymize=True)
    snap = ctrl.build_snapshot(
        experiment_id=exp_id,
        dataset_id=ds_id,
        real_instrument="QQQ",
        timeframe="1h",
        full_df=norm_df,
        cutoff_ts=norm_df.iloc[60]["timestamp"],
    )
    dec_id = DecisionValidator(db).validate_and_commit(
        snap=snap,
        model_id="m1",
        model_version="v1",
        prompt_version="p1",
        raw_response="{}",
        payload={
            "decision": "BUY",
            "instrument": snap.display_instrument,
            "timeframe": "1h",
            "entry_price": 100.0,
            "stop_loss": 98.0,
            "take_profit": 104.0,
            "risk_reward": 2.0,
            "confidence": 80,
            "strategy_tag": "BREAKOUT",
            "reasoning": "Test setup",
        },
        config_hash="cfg",
    )

    eval_id = ev.evaluate_committed_decision(decision_id=dec_id, full_df=norm_df)
    row = db.conn.execute("SELECT * FROM evaluation_records WHERE evaluation_id = ?", (eval_id,)).fetchone()
    assert row["evaluation_status"] == "AMBIGUOUS"
    assert row["exit_reason"] == "STOP_LOSS"
    assert row["ambiguity_flag"] == 1
    assert row["net_pnl"] < 0
    db.close()


def test_validator_rejects_invalid_rr_and_holdout_learning_blocked(tmp_path: Path) -> None:
    db = BlindLabDB(tmp_path / "lab.db")
    with pytest.raises(ValueError, match="HOLDOUT"):
        build_learning_dataset(db, allowed_partitions=("DEV", "HOLDOUT"))

    exp_id = _setup_exp(db)
    df = make_synthetic_bars("AAPL", bars=90, seed=3)
    ds_id, norm_df = register_dataset(
        db, provider="synth", venue="US", instrument="AAPL", timeframe="1h", raw_df=df
    )
    snap = BlindReplayController(db).build_snapshot(
        experiment_id=exp_id,
        dataset_id=ds_id,
        real_instrument="AAPL",
        timeframe="1h",
        full_df=norm_df,
        cutoff_ts=norm_df.iloc[50]["timestamp"],
    )
    with pytest.raises(DecisionValidationError):
        DecisionValidator(db, min_rr=1.5).validate_and_commit(
            snap=snap,
            model_id="m1",
            model_version="v1",
            prompt_version="p1",
            raw_response="{}",
            payload={
                "decision": "BUY",
                "instrument": snap.display_instrument,
                "timeframe": "1h",
                "entry_price": 100.0,
                "stop_loss": 98.0,
                "take_profit": 101.0,  # R:R = 0.5 < 1.5
                "risk_reward": 0.5,
                "confidence": 70,
                "strategy_tag": "BREAKOUT",
                "reasoning": "Weak RR",
            },
            config_hash="cfg",
        )

    # Verify sanitizer repairs LLM SL/TP/R:R rounding drift cleanly
    adapter = BlindAIAdapter(min_rr=1.5, max_risk_pct=2.5, max_provider_failures=2)
    fixed = adapter._sanitize_decision_payload(
        {
            "decision": "BUY",
            "entry_price": snap.indicators["last_close"],
            "stop_loss": snap.indicators["last_close"] * 0.90,
            "take_profit": snap.indicators["last_close"] * 1.005,
            "risk_reward": 9.9,
            "confidence": 75,
            "strategy_tag": "TREND_PULLBACK",
            "reasoning": "Testing sanitizer.",
        },
        snap,
    )
    dec_id = DecisionValidator(db, min_rr=1.5, max_risk_pct=2.5).validate_and_commit(
        snap=snap,
        model_id="m1",
        model_version="v2.2",
        prompt_version="p2.2",
        raw_response="{}",
        payload=fixed,
        config_hash="cfg",
    )
    assert dec_id.startswith("dec_")

    # Verify provider circuit breaker trips after max_provider_failures
    adapter._record_provider_failure("gemini", "Timeout")
    assert "gemini" not in adapter._provider_disabled
    adapter._record_provider_failure("gemini", "Timeout")
    assert "gemini" in adapter._provider_disabled
    db.close()


def test_analytics_metrics_telegram_allowlist_and_end_to_end_demo(tmp_path: Path) -> None:
    rows = [
        {"decision": "BUY", "net_pnl": 200.0, "realized_r_multiple": 2.0,
         "ambiguity_flag": 0, "exit_reason": "TAKE_PROFIT"},
        {"decision": "SELL", "net_pnl": -100.0, "realized_r_multiple": -1.0,
         "ambiguity_flag": 0, "exit_reason": "STOP_LOSS"},
        {"decision": "HOLD", "net_pnl": 0.0, "realized_r_multiple": 0.0,
         "ambiguity_flag": 0, "exit_reason": "HOLD_OBSERVED"},
    ]
    m = compute_metrics_from_rows(rows, initial_capital=10000.0)
    assert m["win_rate_excl_breakeven_pct"] == 50.0
    assert m["profit_factor"] == 2.0
    assert m["expectancy_r"] == 0.5
    assert m["hold_decisions"] == 1

    # Production isolation: training bot rejects /buy or unauthorized user
    assert is_authorized_command("admin1", "/buy NVDA", {"admin1"}) is False
    assert is_authorized_command("hacker", "/start_test", {"admin1"}) is False
    assert is_authorized_command("admin1", "/start_test", {"admin1"}) is True

    csv_file = tmp_path / "daily.csv"
    xlsx_file = tmp_path / "daily.xlsx"
    cursor_file = tmp_path / "cursor.json"
    img_file = tmp_path / "table.png"

    report = run_blind_experiment(
        config_path="config/lab_config.yaml",
        db_path=tmp_path / "demo.db",
        cursor_path=cursor_file,
        csv_log_path=csv_file,
        xlsx_log_path=xlsx_file,
        table_img_path=img_file,
        synthetic_demo=True,
        use_llm=False,
        target_trades=10,
    )
    assert report["overall"]["actionable_trades"] == 10
    assert csv_file.exists() and csv_file.stat().st_size > 50
    assert xlsx_file.exists() and xlsx_file.stat().st_size > 1000
    assert img_file.exists() and img_file.stat().st_size > 1000
    assert cursor_file.exists()


def test_daily_and_alltime_table_and_english_image_render(tmp_path: Path) -> None:
    from datetime import datetime, timezone

    from blind_lab.analytics import compute_daily_and_alltime_table
    from blind_lab.telegram_bot import format_daily_table_caption, render_daily_table_image

    db_file = tmp_path / "table_demo.db"
    run_blind_experiment(
        config_path="config/lab_config.yaml",
        db_path=db_file,
        cursor_path=tmp_path / "cursor.json",
        csv_log_path=tmp_path / "daily.csv",
        xlsx_log_path=tmp_path / "daily.xlsx",
        table_img_path=tmp_path / "summary_run.png",
        synthetic_demo=True,
        use_llm=False,
        target_trades=5,
    )
    db = BlindLabDB(db_file)
    today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    tbl = compute_daily_and_alltime_table(db, date_prefix_utc=today_prefix, risk_per_trade_usd=100.0)
    db.close()

    assert "today" in tbl and "all_time" in tbl
    caption = format_daily_table_caption(tbl, cycle_trades=5)
    assert "Today:" in caption and "All-Time:" in caption

    img_path = render_daily_table_image(tbl, out_path=tmp_path / "summary.png")
    assert img_path is not None and img_path.exists() and img_path.stat().st_size > 1000

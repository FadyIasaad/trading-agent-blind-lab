"""Isolated 2-Channel Training & Evaluation Telegram Bot (zero live trading credentials or order commands)."""

from __future__ import annotations

import os
from typing import Any

import requests

from blind_lab.replay import PointInTimeSnapshot

ALLOWED_TRAINING_COMMANDS = {"/start_test", "/pause_test", "/resume_test", "/status", "/report", "/help"}


def is_authorized_command(user_id: str, command: str, allowlist: set[str]) -> bool:
    """Enforce admin allowlist and strictly reject any non-training/order command."""
    cmd = command.strip().split()[0].lower() if command.strip() else ""
    if cmd not in ALLOWED_TRAINING_COMMANDS:
        return False
    if allowlist and str(user_id) not in allowlist:
        return False
    return True


def format_blind_case_message(snap: PointInTimeSnapshot) -> str:
    """Format AI Training message with ZERO future candles, dates, or outcome labels."""
    ind = snap.indicators
    return (
        f"Historical Test #{snap.test_id}\n"
        "BLIND TEST\n\n"
        f"Instrument: {snap.display_instrument}\n"
        f"Timeframe: {snap.timeframe}\n"
        f"Decision bar: {snap.decision_time_label}\n"
        f"Close: {ind['last_close']} | EMA20: {ind['ema20']} | EMA50: {ind['ema50']}\n"
        f"RSI14: {ind['rsi14']} | ATR14: {ind['atr14']} | VolRatio: {ind['volume_ratio']}x\n\n"
        "Status: Awaiting AI decision (BUY / SELL / HOLD)"
    )


def format_locked_decision_message(
    *,
    test_id: str,
    decision: str,
    entry: float | None,
    sl: float | None,
    tp: float | None,
    rr: float | None,
    confidence: float,
    committed_at_utc: str,
    decision_hash: str,
) -> str:
    return (
        f"Historical Test #{test_id}\n"
        "DECISION LOCKED\n\n"
        f"Decision: {decision}\n"
        f"Entry: {entry} | SL: {sl} | TP: {tp} | R:R: {rr}\n"
        f"Confidence: {confidence:.0f}%\n"
        f"Commit timestamp: {committed_at_utc}\n"
        f"Decision hash: {decision_hash[:12]}\n\n"
        "The decision is immutable. Evaluation has been queued."
    )


def format_evaluation_result_message(
    *,
    test_id: str,
    original_decision: str,
    exit_reason: str,
    net_r: float,
    net_pnl_usd: float,
    ambiguity_flag: int,
    evaluator_version: str,
    feedback_text: str,
) -> str:
    amb_txt = " [AMBIGUOUS: SL-first applied]" if ambiguity_flag else ""
    return (
        f"Historical Test #{test_id}\n"
        "EVALUATION COMPLETE\n\n"
        f"Outcome: {exit_reason}{amb_txt}\n"
        f"Net result: {net_r:+.2f}R (${net_pnl_usd:+.2f})\n"
        f"Original AI decision: {original_decision} (Verified & Unchanged)\n"
        f"Evaluator: {evaluator_version}\n\n"
        f"Feedback:\n{feedback_text}"
    )


def send_training_telegram(text: str, *, channel: str = "training") -> bool:
    """Send message using ONLY isolated TRAINING_TELEGRAM_BOT_TOKEN (never production token)."""
    token = os.getenv("TRAINING_TELEGRAM_BOT_TOKEN", "").strip()
    chat_env = "AI_TRAINING_CHAT_ID" if channel == "training" else "PERF_EVAL_CHAT_ID"
    chat_id = os.getenv(chat_env, "").strip()
    if not token or not chat_id:
        return False
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text},
            timeout=10,
        )
        return resp.status_code == 200
    except Exception:
        return False


def format_analytics_summary(report: dict[str, Any]) -> str:
    ov = report["overall"]
    pf = "INF" if ov["profit_factor"] == float("inf") else ov["profit_factor"]
    return (
        "📊 BLIND LAB PERFORMANCE SUMMARY\n"
        f"Total Cases: {ov['total_cases']} (Actionable: {ov['actionable_trades']}, "
        f"HOLD: {ov['hold_decisions']}, Ambiguous: {ov['ambiguous_cases']})\n"
        f"Win Rate (excl. BE): {ov['win_rate_excl_breakeven_pct']}% | Profit Factor: {pf}\n"
        f"Expectancy: {ov['expectancy_r']:+.3f}R (${ov['expectancy_usd']:+.2f}/trade)\n"
        f"Net P/L: ${ov['net_pnl_usd']:+.2f} | "
        f"Max Drawdown: {ov['max_drawdown_pct']:.2f}% (${ov['max_drawdown_usd']:.2f})"
    )

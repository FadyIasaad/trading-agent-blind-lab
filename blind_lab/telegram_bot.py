"""Isolated 2-Channel Training & Evaluation Telegram Bot with Crisp English 2-Row Summary Table PNG."""

from __future__ import annotations

import os
from pathlib import Path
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
        f"BLIND TEST #{snap.test_id}\n"
        f"Asset: {snap.display_instrument} | TF: {snap.timeframe} | Bar: {snap.decision_time_label}\n"
        f"Regime: {ind.get('regime')} | Market: {ind.get('market_benchmark_regime')}\n"
        f"Close: {ind['last_close']} | EMA20: {ind['ema20']} | EMA50: {ind['ema50']}\n"
        f"RSI14: {ind['rsi14']} | MACD: {ind.get('macd_hist')} | Vol: {ind['volume_ratio']}x | "
        f"Pattern: {ind.get('candle_pattern')}"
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
    strategy_tag: str = "",
    model_id: str = "",
) -> str:
    return (
        f"DECISION LOCKED #{test_id}\n"
        f"Action: {decision} ({strategy_tag}) | Conf: {confidence:.0f}% | Model: {model_id}\n"
        f"Entry: {entry} | SL: {sl} | TP: {tp} | R:R = 1:{rr}\n"
        f"Committed: {committed_at_utc[:19]} UTC | Hash: {decision_hash[:12]}"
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
    icon = "WIN" if net_pnl_usd > 0 else "LOSS" if net_pnl_usd < 0 else "BE"
    amb_txt = " [AMBIGUOUS: SL-first]" if ambiguity_flag else ""
    return (
        f"[{icon}] TEST #{test_id}\n"
        f"Decision: {original_decision} -> Exit: {exit_reason}{amb_txt}\n"
        f"Net Result: {net_r:+.2f}R (${net_pnl_usd:+.2f}) | Eval: {evaluator_version}\n"
        f"Note: {feedback_text}"
    )


def send_training_telegram(text: str, *, channel: str = "training") -> bool:
    """Send text message using ONLY isolated TRAINING_TELEGRAM_BOT_TOKEN."""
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


def send_training_photo(image_path: str | Path, caption: str = "", *, channel: str = "evaluation") -> bool:
    """Send table image using ONLY isolated TRAINING_TELEGRAM_BOT_TOKEN."""
    token = os.getenv("TRAINING_TELEGRAM_BOT_TOKEN", "").strip()
    chat_env = "AI_TRAINING_CHAT_ID" if channel == "training" else "PERF_EVAL_CHAT_ID"
    chat_id = os.getenv(chat_env, "").strip()
    p = Path(image_path)
    if not token or not chat_id or not p.exists():
        return False
    try:
        with p.open("rb") as fh:
            resp = requests.post(
                f"https://api.telegram.org/bot{token}/sendPhoto",
                data={"chat_id": chat_id, "caption": caption[:1024]},
                files={"photo": fh},
                timeout=15,
            )
        return resp.status_code == 200
    except Exception:
        return False


def render_daily_table_image(
    table_data: dict[str, dict[str, Any]],
    out_path: str | Path = "data/daily_summary_table.png",
) -> Path | None:
    """Render crisp English 2-row orange-header summary table PNG (Today + All-Time)."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return None

    t = table_data["today"]
    a = table_data["all_time"]

    width, height = 1440, 270
    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    font_path = None
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ):
        if Path(candidate).exists():
            font_path = candidate
            break
    font_hdr = ImageFont.truetype(font_path, 16) if font_path else ImageFont.load_default()
    font_val = ImageFont.truetype(font_path, 24) if font_path else ImageFont.load_default()

    col_w = width // 6
    orange = "#C84B00"
    gold = "#FFE066"
    black = "#111111"

    def draw_row_pair(y_top: int, headers: list[str], values: list[str]) -> None:
        draw.rectangle([0, y_top, width, y_top + 52], fill=orange, outline=black, width=2)
        draw.rectangle([0, y_top + 52, width, y_top + 114], fill="#FFFFFF", outline=black, width=2)
        for idx in range(6):
            x1 = idx * col_w
            x2 = (idx + 1) * col_w
            draw.rectangle([x1, y_top, x2, y_top + 52], outline=black, width=2)
            draw.rectangle([x1, y_top + 52, x2, y_top + 114], outline=black, width=2)
            cx = (x1 + x2) // 2
            draw.text((cx, y_top + 26), headers[idx], fill="#FFFFFF", font=font_hdr, anchor="mm")
            val_color = (
                "#0B7A3B" if values[idx].startswith("+$") else "#B91C1C" if values[idx].startswith("-$") else black
            )
            draw.text((cx, y_top + 83), values[idx], fill=val_color, font=font_val, anchor="mm")

    headers_today = [
        "Total Risked Today",
        "Net P/L Today",
        "Wins Today",
        "Losses Today",
        "Win Rate Today",
        "Profit/Loss Ratio Today",
    ]
    vals_today = [
        f"${t['total_amount_usd']:.0f}",
        f"{'+' if t['net_pnl_usd'] >= 0 else '-'}${abs(t['net_pnl_usd']):.2f}",
        str(t["wins"]),
        str(t["losses"]),
        f"{t['win_rate_pct']:.1f}%",
        str(t["profit_loss_ratio"]),
    ]

    headers_all = [
        "Total Risked All-Time",
        "Net P/L All-Time",
        "Wins All-Time",
        "Losses All-Time",
        "Win Rate All-Time",
        "Profit/Loss Ratio All-Time",
    ]
    vals_all = [
        f"${a['total_amount_usd']:.0f}",
        f"{'+' if a['net_pnl_usd'] >= 0 else '-'}${abs(a['net_pnl_usd']):.2f}",
        str(a["wins"]),
        str(a["losses"]),
        f"{a['win_rate_pct']:.1f}%",
        str(a["profit_loss_ratio"]),
    ]

    draw_row_pair(0, headers_today, vals_today)
    draw.rectangle([0, 114, width, 156], fill=gold)
    draw_row_pair(156, headers_all, vals_all)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def format_daily_table_caption(table_data: dict[str, dict[str, Any]], cycle_trades: int = 10) -> str:
    t = table_data["today"]
    a = table_data["all_time"]
    return (
        f"BLIND LAB REPORT ({cycle_trades} Trades Cycle Completed)\n\n"
        f"Today: {t['wins']}W / {t['losses']}L | Risked ${t['total_amount_usd']:.0f} | "
        f"Net {t['net_pnl_usd']:+.2f}$ | WR {t['win_rate_pct']:.1f}% | PF {t['profit_loss_ratio']}\n"
        f"All-Time: {a['wins']}W / {a['losses']}L | Risked ${a['total_amount_usd']:.0f} | "
        f"Net {a['net_pnl_usd']:+.2f}$ | WR {a['win_rate_pct']:.1f}% | PF {a['profit_loss_ratio']}"
    )


def format_analytics_summary(report: dict[str, Any]) -> str:
    ov = report["overall"]
    pf = "INF" if ov["profit_factor"] == float("inf") else ov["profit_factor"]
    return (
        "BLIND LAB PERFORMANCE SUMMARY\n"
        f"Total Cases: {ov['total_cases']} (Actionable: {ov['actionable_trades']}, "
        f"HOLD: {ov['hold_decisions']}, Ambiguous: {ov['ambiguous_cases']})\n"
        f"Win Rate (excl. BE): {ov['win_rate_excl_breakeven_pct']}% | Profit Factor: {pf}\n"
        f"Expectancy: {ov['expectancy_r']:+.3f}R (${ov['expectancy_usd']:+.2f}/trade)\n"
        f"Net P/L: ${ov['net_pnl_usd']:+.2f} | "
        f"Max Drawdown: {ov['max_drawdown_pct']:.2f}% (${ov['max_drawdown_usd']:.2f})"
    )

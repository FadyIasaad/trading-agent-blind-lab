"""Isolated 2-Channel Training & Evaluation Telegram Bot with Arabic 2-Row Summary Table Image."""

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
        f"🧪 اختبار أعمى #{snap.test_id}\n"
        f"الرمز المعمّى: {snap.display_instrument} | الفريم: {snap.timeframe}\n"
        f"الشمعة: {snap.decision_time_label}\n"
        f"الإغلاق: {ind['last_close']} | EMA20: {ind['ema20']} | EMA50: {ind['ema50']}\n"
        f"RSI14: {ind['rsi14']} | السيولة: {ind['volume_ratio']}x"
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
        f"🔒 تثبيت القرار #{test_id}\n"
        f"القرار: {decision} (ثقة {confidence:.0f}%)\n"
        f"الدخول: {entry} | الوقف: {sl} | الهدف: {tp} | R:R = 1:{rr}\n"
        f"وقت التثبيت: {committed_at_utc[:19]} UTC\n"
        f"البصمة (Hash): {decision_hash[:12]}"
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
    icon = "✅" if net_pnl_usd > 0 else "❌" if net_pnl_usd < 0 else "➖"
    amb_txt = " [شمعة مزدوجة: تم احتساب الوقف أولاً]" if ambiguity_flag else ""
    return (
        f"{icon} نتيجة الاختبار #{test_id}\n"
        f"القرار المثبت: {original_decision} -> النتيجة: {exit_reason}{amb_txt}\n"
        f"صافي العائد: {net_r:+.2f}R (${net_pnl_usd:+.2f})\n"
        f"التقييم: {feedback_text}"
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


def _shape_ar(text: str) -> str:
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text


def render_daily_table_image(
    table_data: dict[str, dict[str, Any]],
    out_path: str | Path = "data/daily_summary_table.png",
) -> Path | None:
    """Render 2-row orange-header Arabic summary table PNG matching the user's template."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return None

    t = table_data["today"]
    a = table_data["all_time"]

    width, height = 1440, 260
    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    font_path = None
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ):
        if Path(candidate).exists():
            font_path = candidate
            break
    font_hdr = ImageFont.truetype(font_path, 17) if font_path else ImageFont.load_default()
    font_val = ImageFont.truetype(font_path, 22) if font_path else ImageFont.load_default()

    col_w = width // 6
    orange = "#C84B00"
    gold = "#FFE066"
    black = "#111111"

    def draw_row_pair(y_top: int, headers: list[str], values: list[str]) -> None:
        # Orange header row (y_top to y_top + 48)
        draw.rectangle([0, y_top, width, y_top + 48], fill=orange, outline=black, width=2)
        # White value row (y_top + 48 to y_top + 108)
        draw.rectangle([0, y_top + 48, width, y_top + 108], fill="#FFFFFF", outline=black, width=2)
        for idx in range(6):
            # RTL order: col 0 on right -> col 5 on left
            x1 = width - (idx + 1) * col_w
            x2 = width - idx * col_w
            draw.rectangle([x1, y_top, x2, y_top + 48], outline=black, width=2)
            draw.rectangle([x1, y_top + 48, x2, y_top + 108], outline=black, width=2)
            cx = (x1 + x2) // 2
            draw.text((cx, y_top + 24), _shape_ar(headers[idx]), fill="#FFFFFF", font=font_hdr, anchor="mm")
            val_color = (
                "#0B7A3B" if values[idx].startswith("+$") else "#B91C1C" if values[idx].startswith("-$") else black
            )
            draw.text((cx, y_top + 78), values[idx], fill=val_color, font=font_val, anchor="mm")

    headers_today = [
        "إجمالي مبلغ الصفقات اليوم",
        "مبلغ الربح أو الخسارة اليوم",
        "عدد الصفقات الرابحة اليوم",
        "عدد الصفقات الخاسرة اليوم",
        "نسبة الرابحة للخاسرة اليوم",
        "نسبة الربح للخسارة اليوم",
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
        "إجمالي مبلغ الصفقات بالكامل",
        "مبلغ الربح أو الخسارة بالكامل",
        "عدد الصفقات الرابحة بالكامل",
        "عدد الصفقات الخاسرة بالكامل",
        "نسبة الرابحة للخاسرة بالكامل",
        "نسبة الربح للخسارة بالكامل",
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
    draw.rectangle([0, 108, width, 152], fill=gold)
    draw_row_pair(152, headers_all, vals_all)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def format_daily_table_arabic(table_data: dict[str, dict[str, Any]]) -> str:
    t = table_data["today"]
    a = table_data["all_time"]
    return (
        "📊 التقرير اليومي للمختبر الأعمى (10:00 مساءً)\n\n"
        f"📅 اليوم: صفقات {t['wins'] + t['losses']} (ربح {t['wins']} / خسارة {t['losses']}) | "
        f"المبلغ ${t['total_amount_usd']:.0f} | الصافي {t['net_pnl_usd']:+.2f}$ | "
        f"نسبة النجاح {t['win_rate_pct']:.1f}% | الربح/الخسارة {t['profit_loss_ratio']}\n"
        f"🗂️ بالكامل: صفقات {a['wins'] + a['losses']} (ربح {a['wins']} / خسارة {a['losses']}) | "
        f"المبلغ ${a['total_amount_usd']:.0f} | الصافي {a['net_pnl_usd']:+.2f}$ | "
        f"نسبة النجاح {a['win_rate_pct']:.1f}% | الربح/الخسارة {a['profit_loss_ratio']}"
    )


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

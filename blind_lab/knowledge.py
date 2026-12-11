"""Institutional Trading Knowledge Base: Distilled Books, Courses, Price Action & Quant Playbook."""

from __future__ import annotations

INSTITUTIONAL_BOOKS_AND_COURSES_PLAYBOOK: list[str] = [
    (
        "[Minervini / O'Neil - Trend & Volume] Only buy breakouts or pullbacks in confirmed uptrends "
        "(Price > EMA20 > EMA50) backed by relative volume >= 1.2x; low-volume breakouts are traps."
    ),
    (
        "[Al Brooks - Price Action & Structure] Respect swing highs/lows and HH/HL structure. "
        "Reject entries directly into major resistance (< 0.4% room) without momentum + volume."
    ),
    (
        "[Alexander Elder - Triple Screen] Align trade direction with broader MARKET_BENCHMARK regime "
        "and MACD histogram slope; avoid counter-trend trades during strong directional impulses."
    ),
    (
        "[Wyckoff & Liquidity Sweeps] Watch for spring/rejection pin bars or engulfing candles at key "
        "support/resistance with expanding volume as high-probability institutional footprints."
    ),
    (
        "[Connors / Chan - Mean Reversion vs Trend] In RANGE_CHOP, fade Bollinger extremes with "
        "RSI < 32 (long) or RSI > 68 (short) back to EMA20; in STRONG trends, trade with trend."
    ),
    (
        "[Van Tharp - Risk & Expectancy] Enforce minimum 1.5:1 Reward:Risk, place stops beyond "
        "structural swing or 1.2x-1.8x ATR noise, and output HOLD whenever edge is unclear."
    ),
]

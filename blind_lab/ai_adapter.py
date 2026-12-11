"""Isolated Blind AI Adapter with Institutional Playbook, Experience Memory, and Multi-Provider Fallback."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import requests

from blind_lab.knowledge import INSTITUTIONAL_BOOKS_AND_COURSES_PLAYBOOK
from blind_lab.replay import PointInTimeSnapshot


class BlindAIAdapter:
    """Queries LLM (Gemini -> Cloudflare -> Cohere -> Quant Engine) using ONLY the blind snapshot."""

    def __init__(
        self,
        model_id: str = "gemini-2.5-flash",
        prompt_version: str = "blind-institutional-v2.0",
        timeout_seconds: int = 20,
    ) -> None:
        self.model_id = model_id
        self.prompt_version = prompt_version
        self.timeout_seconds = timeout_seconds
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.cf_account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
        self.cf_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
        self.cohere_key = os.getenv("COHERE_API_KEY", "").strip()

    def build_prompt(self, snap: PointInTimeSnapshot, learning_notes: list[str] | None = None) -> str:
        recent_bars = snap.candles[-15:]
        playbook_txt = "\n".join(f"- {r}" for r in INSTITUTIONAL_BOOKS_AND_COURSES_PLAYBOOK)
        notes_txt = "\n".join(f"- {n}" for n in (learning_notes or [])) or "No prior closed-trade notes yet."
        return f"""You are an institutional financial markets analyst in a STRICT BLIND historical test.
You receive ONLY point-in-time candles and causal indicators up to the cutoff bar. Never guess the real ticker or date.

=== INSTITUTIONAL BOOKS & COURSES PLAYBOOK ===
{playbook_txt}

=== APPROVED EXPERIENCE FROM PAST COMPLETED BLIND TESTS (NON-HOLDOUT) ===
{notes_txt}

=== CURRENT BLIND SNAPSHOT ===
Test ID: {snap.test_id}
Instrument (anonymized): {snap.display_instrument}
Timeframe: {snap.timeframe}
Decision Bar Label: {snap.decision_time_label}
Causal Market & Technical Indicators: {json.dumps(snap.indicators)}
Last 15 Closed Bars: {json.dumps(recent_bars)}

Task:
1. Analyze EMA9/20/50/200 trend, RSI14/MACD/ROC10 momentum, swing S/R, candle pattern, OBV, and MARKET_BENCHMARK.
2. Take BUY/SELL only with institutional edge (R:R >= 1.5, SL <= 2.5%); otherwise return HOLD.
3. Return ONLY valid JSON matching this schema:
{{
  "decision": "BUY" | "SELL" | "HOLD",
  "instrument": "{snap.display_instrument}",
  "timeframe": "{snap.timeframe}",
  "decision_timestamp_label": "{snap.decision_time_label}",
  "entry_price": number or null,
  "stop_loss": number or null,
  "take_profit": number or null,
  "risk_reward": number or null,
  "confidence": integer 0-100,
  "strategy_tag": "TREND_PULLBACK" | "VOLUME_BREAKOUT" | "MEAN_REVERSION" | "LIQUIDITY_REVERSAL" | "HOLD_NO_SETUP",
  "reason_code": "VALID_SETUP" | "NO_CLEAR_SETUP" | "RISK_TOO_HIGH",
  "reasoning": "Concise institutional rationale citing indicators, structure, and market regime.",
  "invalidation_condition": "Exact price/structural invalidation, or null for HOLD."
}}"""

    def _deterministic_baseline(self, snap: PointInTimeSnapshot) -> dict[str, Any]:
        ind = snap.indicators
        px = float(ind["last_close"])
        rsi = float(ind["rsi14"])
        macd_h = float(ind.get("macd_hist", 0.0))
        atr = max(0.01, float(ind["atr14"]))
        vol_ratio = float(ind["volume_ratio"])
        bb_pos = float(ind.get("bb_pos", 0.5))
        regime = str(ind.get("regime", "RANGE_CHOP"))
        pattern = str(ind.get("candle_pattern", "NEUTRAL"))
        dist_res = float(ind.get("dist_to_res_pct", 1.0))
        dist_sup = float(ind.get("dist_to_sup_pct", 1.0))

        # Clamp stop distance to stay safely within 2.2% max risk
        stop_dist = min(1.35 * atr, px * 0.022)
        target_dist = stop_dist * 2.0

        # 1. Trend Pullback / Breakout Long
        if (
            regime == "STRONG_UPTREND"
            and 42.0 <= rsi <= 68.0
            and macd_h > 0
            and vol_ratio >= 1.0
            and dist_res >= 0.25
        ):
            sl = round(px - stop_dist, 4)
            tp = round(px + target_dist, 4)
            return {
                "decision": "BUY",
                "instrument": snap.display_instrument,
                "timeframe": snap.timeframe,
                "decision_timestamp_label": snap.decision_time_label,
                "entry_price": px,
                "stop_loss": sl,
                "take_profit": tp,
                "risk_reward": 2.0,
                "confidence": 78,
                "strategy_tag": "TREND_PULLBACK",
                "reason_code": "VALID_SETUP",
                "reasoning": f"Uptrend (EMA20>EMA50), MACD+{macd_h:.3f}, RSI={rsi:.1f}, vol={vol_ratio:.2f}x.",
                "invalidation_condition": f"Close below {sl}.",
            }

        # 2. Trend Pullback / Breakdown Short
        if (
            regime == "STRONG_DOWNTREND"
            and 32.0 <= rsi <= 58.0
            and macd_h < 0
            and vol_ratio >= 1.0
            and dist_sup >= 0.25
        ):
            sl = round(px + stop_dist, 4)
            tp = round(px - target_dist, 4)
            return {
                "decision": "SELL",
                "instrument": snap.display_instrument,
                "timeframe": snap.timeframe,
                "decision_timestamp_label": snap.decision_time_label,
                "entry_price": px,
                "stop_loss": sl,
                "take_profit": tp,
                "risk_reward": 2.0,
                "confidence": 76,
                "strategy_tag": "TREND_PULLBACK",
                "reason_code": "VALID_SETUP",
                "reasoning": f"Downtrend (EMA20<EMA50), MACD{macd_h:.3f}, RSI={rsi:.1f}, vol={vol_ratio:.2f}x.",
                "invalidation_condition": f"Close above {sl}.",
            }

        # 3. Mean Reversion / Liquidity Reversal in Range
        bull_rev = rsi <= 34.0 or bb_pos <= 0.12 or pattern in ("BULLISH_PIN_BAR", "BULLISH_ENGULFING")
        if regime == "RANGE_CHOP" and bull_rev:
            sl = round(px - stop_dist, 4)
            tp = round(px + target_dist, 4)
            return {
                "decision": "BUY",
                "instrument": snap.display_instrument,
                "timeframe": snap.timeframe,
                "decision_timestamp_label": snap.decision_time_label,
                "entry_price": px,
                "stop_loss": sl,
                "take_profit": tp,
                "risk_reward": 2.0,
                "confidence": 72,
                "strategy_tag": "MEAN_REVERSION",
                "reason_code": "VALID_SETUP",
                "reasoning": f"Range oversold reversal (RSI={rsi:.1f}, BB_pos={bb_pos:.2f}, pattern={pattern}).",
                "invalidation_condition": f"Break below support {sl}.",
            }

        bear_rev = rsi >= 66.0 or bb_pos >= 0.88 or pattern in ("BEARISH_PIN_BAR", "BEARISH_ENGULFING")
        if regime == "RANGE_CHOP" and bear_rev:
            sl = round(px + stop_dist, 4)
            tp = round(px - target_dist, 4)
            return {
                "decision": "SELL",
                "instrument": snap.display_instrument,
                "timeframe": snap.timeframe,
                "decision_timestamp_label": snap.decision_time_label,
                "entry_price": px,
                "stop_loss": sl,
                "take_profit": tp,
                "risk_reward": 2.0,
                "confidence": 72,
                "strategy_tag": "MEAN_REVERSION",
                "reason_code": "VALID_SETUP",
                "reasoning": f"Range overbought fade (RSI={rsi:.1f}, BB_pos={bb_pos:.2f}, pattern={pattern}).",
                "invalidation_condition": f"Break above resistance {sl}.",
            }

        return {
            "decision": "HOLD",
            "instrument": snap.display_instrument,
            "timeframe": snap.timeframe,
            "decision_timestamp_label": snap.decision_time_label,
            "entry_price": None,
            "stop_loss": None,
            "take_profit": None,
            "risk_reward": None,
            "confidence": 50,
            "strategy_tag": "HOLD_NO_SETUP",
            "reason_code": "NO_CLEAR_SETUP",
            "reasoning": "No high-probability institutional confluence at cutoff bar.",
            "invalidation_condition": None,
        }

    def _call_llm_raw(self, prompt: str) -> tuple[str, str] | None:
        if self.gemini_key:
            try:
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.model_id}:generateContent?key={self.gemini_key}"
                )
                r = requests.post(
                    url,
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
                    },
                    timeout=self.timeout_seconds,
                )
                r.raise_for_status()
                return f"gemini:{self.model_id}", r.json()["candidates"][0]["content"]["parts"][0]["text"]
            except Exception:
                pass

        if self.cf_account and self.cf_token:
            try:
                url = f"https://api.cloudflare.com/client/v4/accounts/{self.cf_account}/ai/v1/chat/completions"
                r = requests.post(
                    url,
                    headers={"Authorization": f"Bearer {self.cf_token}", "Content-Type": "application/json"},
                    json={
                        "model": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
                        "temperature": 0.1,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                    timeout=self.timeout_seconds,
                )
                r.raise_for_status()
                return "cloudflare:llama-3.3-70b", r.json()["choices"][0]["message"]["content"]
            except Exception:
                pass

        if self.cohere_key:
            try:
                r = requests.post(
                    "https://api.cohere.ai/compatibility/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self.cohere_key}", "Content-Type": "application/json"},
                    json={
                        "model": "command-a-03-2025",
                        "temperature": 0.1,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                    timeout=self.timeout_seconds,
                )
                r.raise_for_status()
                return "cohere:command-a-03-2025", r.json()["choices"][0]["message"]["content"]
            except Exception:
                pass
        return None

    def get_decision(
        self,
        snap: PointInTimeSnapshot,
        *,
        use_llm: bool = True,
        learning_notes: list[str] | None = None,
    ) -> tuple[str, str, dict[str, Any]]:
        """Return (model_used, raw_response_str, parsed_dict)."""
        if use_llm and (self.gemini_key or (self.cf_account and self.cf_token) or self.cohere_key):
            prompt = self.build_prompt(snap, learning_notes=learning_notes)
            llm_res = self._call_llm_raw(prompt)
            if llm_res is not None:
                model_used, raw_text = llm_res
                m = re.search(r"\{.*\}", raw_text, re.DOTALL)
                if m:
                    try:
                        return model_used, raw_text, json.loads(m.group(0))
                    except Exception:
                        pass

        baseline = self._deterministic_baseline(snap)
        return "deterministic:institutional-v2", json.dumps(baseline, ensure_ascii=False), baseline

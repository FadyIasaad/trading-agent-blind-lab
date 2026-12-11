"""Isolated Blind AI Adapter: receives ONLY PointInTimeSnapshot, with zero DB or eval access."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import requests

from blind_lab.replay import PointInTimeSnapshot


class BlindAIAdapter:
    """Queries LLM (Gemini -> Cloudflare -> Cohere -> Deterministic) using ONLY the blind snapshot."""

    def __init__(
        self,
        model_id: str = "gemini-2.5-flash",
        prompt_version: str = "blind-prompt-v1.0",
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
        recent_bars = snap.candles[-12:]
        notes_txt = "\n".join(f"- {n}" for n in (learning_notes or [])) or "None"
        return f"""You are a quantitative trader participating in a STRICT BLIND historical test.
You receive ONLY point-in-time candles up to the decision bar. Return strict JSON only.

Test ID: {snap.test_id}
Instrument (anonymized): {snap.display_instrument}
Timeframe: {snap.timeframe}
Decision Bar Label: {snap.decision_time_label}
Indicators at cutoff: {json.dumps(snap.indicators)}
Last 12 closed bars: {json.dumps(recent_bars)}
Approved prior learning notes: {notes_txt}

Return ONLY valid JSON matching this schema:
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
  "strategy_tag": "TREND_PULLBACK" | "BREAKOUT" | "MEAN_REVERSION" | "HOLD_NO_SETUP",
  "reason_code": "VALID_SETUP" | "NO_CLEAR_SETUP" | "RISK_TOO_HIGH",
  "reasoning": "Concise explanation based ONLY on provided candles/indicators.",
  "invalidation_condition": "What invalidates this setup, or null for HOLD."
}}"""

    def _deterministic_baseline(self, snap: PointInTimeSnapshot) -> dict[str, Any]:
        ind = snap.indicators
        px = float(ind["last_close"])
        ema20 = float(ind["ema20"])
        ema50 = float(ind["ema50"])
        rsi = float(ind["rsi14"])
        atr = max(0.01, float(ind["atr14"]))
        vol_ratio = float(ind["volume_ratio"])

        if px > ema20 > ema50 and 45.0 <= rsi <= 68.0 and vol_ratio >= 1.05:
            sl = round(px - 1.2 * atr, 4)
            tp = round(px + 2.4 * atr, 4)
            return {
                "decision": "BUY",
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
                "reasoning": f"Price above rising EMA20/EMA50 with RSI={rsi:.1f} and volume {vol_ratio:.2f}x.",
                "invalidation_condition": f"Close below {sl}.",
            }
        if px < ema20 < ema50 and 32.0 <= rsi <= 55.0 and vol_ratio >= 1.05:
            sl = round(px + 1.2 * atr, 4)
            tp = round(px - 2.4 * atr, 4)
            return {
                "decision": "SELL",
                "instrument": snap.display_instrument,
                "timeframe": snap.timeframe,
                "decision_timestamp_label": snap.decision_time_label,
                "entry_price": px,
                "stop_loss": sl,
                "take_profit": tp,
                "risk_reward": 2.0,
                "confidence": 74,
                "strategy_tag": "TREND_PULLBACK",
                "reason_code": "VALID_SETUP",
                "reasoning": f"Bearish EMA alignment with RSI={rsi:.1f} and volume {vol_ratio:.2f}x.",
                "invalidation_condition": f"Close above {sl}.",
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
            "reasoning": "No clean trend/momentum alignment at cutoff bar.",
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
        return "deterministic:baseline-v1", json.dumps(baseline, ensure_ascii=False), baseline

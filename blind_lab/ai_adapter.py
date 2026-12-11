"""Isolated Blind AI Adapter with Circuit Breaker, Active Training Mode, and SL/TP/R:R Corrector."""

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
        prompt_version: str = "blind-institutional-v2.2",
        timeout_seconds: int = 10,
        min_rr: float = 1.5,
        max_risk_pct: float = 2.5,
        max_provider_failures: int = 2,
    ) -> None:
        self.model_id = model_id
        self.prompt_version = prompt_version
        self.timeout_seconds = timeout_seconds
        self.min_rr = float(min_rr)
        self.max_risk_pct = float(max_risk_pct)
        self.max_provider_failures = max(1, int(max_provider_failures))
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.cf_account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
        self.cf_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
        self.cohere_key = os.getenv("COHERE_API_KEY", "").strip()
        self._provider_failures: dict[str, int] = {"gemini": 0, "cloudflare": 0, "cohere": 0}
        self._provider_disabled: set[str] = set()

    def _record_provider_failure(self, provider: str, reason: str) -> None:
        self._provider_failures[provider] = self._provider_failures.get(provider, 0) + 1
        if self._provider_failures[provider] >= self.max_provider_failures:
            if provider not in self._provider_disabled:
                self._provider_disabled.add(provider)
                print(
                    f"[AI] Circuit breaker tripped for {provider} after "
                    f"{self._provider_failures[provider]} failures ({reason}). Skipping for rest of cycle.",
                    flush=True,
                )

    def _record_provider_success(self, provider: str) -> None:
        self._provider_failures[provider] = 0

    def build_prompt(self, snap: PointInTimeSnapshot, learning_notes: list[str] | None = None) -> str:
        recent_bars = snap.candles[-15:]
        playbook_txt = "\n".join(f"- {r}" for r in INSTITUTIONAL_BOOKS_AND_COURSES_PLAYBOOK)
        notes_txt = "\n".join(f"- {n}" for n in (learning_notes or [])) or "No prior closed-trade notes yet."
        last_close = snap.indicators.get("last_close")
        max_sl_pct = round(self.max_risk_pct * 0.85, 2)
        target_rr = round(max(self.min_rr + 0.1, 1.8), 2)
        return f"""You are an institutional financial markets analyst in a STRICT BLIND historical training test.
You receive ONLY point-in-time candles and causal indicators up to the cutoff bar. Never guess the real ticker or date.

=== ACTIVE TRAINING MODE ===
- This bar ALREADY passed the causal technical pre-filter (trend, momentum extreme, volume, or reversal candle).
- Actively take disciplined BUY or SELL trades whenever a plausible technical edge exists to build experience data.
- Return HOLD ONLY when signals are genuinely deadlocked or contradictory with zero directional edge.
- Use entry_price={last_close}, SL within 0.4%-{max_sl_pct}% of entry, and TP >= {target_rr}x risk distance.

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
2. Execute BUY or SELL with clean invalidation (R:R >= {self.min_rr}, SL <= {self.max_risk_pct}%); else HOLD.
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

    def _sanitize_decision_payload(
        self,
        payload: dict[str, Any],
        snap: PointInTimeSnapshot,
    ) -> dict[str, Any]:
        """Normalize LLM JSON fields and fix SL/TP/R:R rounding or boundary drift causally."""
        clean = dict(payload)
        decision = str(clean.get("decision", "HOLD")).upper().strip()
        if decision not in {"BUY", "SELL", "HOLD"}:
            decision = "HOLD"

        clean["decision"] = decision
        clean["instrument"] = snap.display_instrument
        clean["timeframe"] = snap.timeframe
        clean["decision_timestamp_label"] = snap.decision_time_label

        try:
            conf = float(clean.get("confidence", 70))
        except (TypeError, ValueError):
            conf = 70.0
        clean["confidence"] = round(min(100.0, max(0.0, conf)), 2)

        reasoning = str(clean.get("reasoning", "")).strip()
        if not reasoning:
            reasoning = f"Causal {decision} decision based on point-in-time structure and indicators."
        clean["reasoning"] = reasoning

        strategy_tag = str(clean.get("strategy_tag", "")).strip()
        if not strategy_tag:
            strategy_tag = "HOLD_NO_SETUP" if decision == "HOLD" else "TREND_PULLBACK"
        clean["strategy_tag"] = strategy_tag

        if decision == "HOLD":
            clean["entry_price"] = None
            clean["stop_loss"] = None
            clean["take_profit"] = None
            clean["risk_reward"] = None
            clean["invalidation_condition"] = None
            return clean

        ind = snap.indicators
        last_close = max(0.01, float(ind["last_close"]))
        atr = max(0.01, float(ind.get("atr14", last_close * 0.008)))

        def _to_pos_float(val: Any) -> float | None:
            try:
                f = float(val)
                return f if f > 0 else None
            except (TypeError, ValueError):
                return None

        entry = _to_pos_float(clean.get("entry_price"))
        if entry is None or abs(entry - last_close) / last_close > 0.05:
            entry = last_close
        entry = round(entry, 4)

        max_risk_dist = entry * (self.max_risk_pct * 0.90 / 100.0)
        min_risk_dist = max(0.0005, entry * 0.0025)
        default_risk_dist = min(max(1.35 * atr, min_risk_dist), max_risk_dist)
        target_rr_floor = max(self.min_rr + 0.05, 1.6)

        sl = _to_pos_float(clean.get("stop_loss"))
        tp = _to_pos_float(clean.get("take_profit"))

        if decision == "BUY":
            if sl is None or sl >= entry:
                risk = default_risk_dist
            else:
                risk = min(max(entry - sl, min_risk_dist), max_risk_dist)
            sl = round(entry - risk, 4)
            risk = max(1e-6, entry - sl)

            if tp is None or tp <= entry or (tp - entry) / risk < self.min_rr:
                tp = round(entry + risk * max(target_rr_floor, 1.8), 4)
            else:
                tp = round(tp, 4)
            reward = tp - entry
        else:
            if sl is None or sl <= entry:
                risk = default_risk_dist
            else:
                risk = min(max(sl - entry, min_risk_dist), max_risk_dist)
            sl = round(entry + risk, 4)
            risk = max(1e-6, sl - entry)

            if tp is None or tp >= entry or (entry - tp) / risk < self.min_rr:
                tp = round(max(0.01, entry - risk * max(target_rr_floor, 1.8)), 4)
            else:
                tp = round(tp, 4)
            reward = entry - tp

        clean["entry_price"] = entry
        clean["stop_loss"] = sl
        clean["take_profit"] = tp
        clean["risk_reward"] = round(reward / risk, 4)
        if not clean.get("invalidation_condition"):
            clean["invalidation_condition"] = f"Close {'below' if decision == 'BUY' else 'above'} {sl}."
        return clean

    def _deterministic_baseline(self, snap: PointInTimeSnapshot) -> dict[str, Any]:
        ind = snap.indicators
        px = float(ind["last_close"])
        ema9 = float(ind.get("ema9", px))
        ema20 = float(ind.get("ema20", px))
        rsi = float(ind["rsi14"])
        macd_h = float(ind.get("macd_hist", 0.0))
        roc10 = float(ind.get("roc10_pct", 0.0))
        atr = max(0.01, float(ind["atr14"]))
        vol_ratio = float(ind["volume_ratio"])
        bb_pos = float(ind.get("bb_pos", 0.5))
        regime = str(ind.get("regime", "RANGE_CHOP"))
        pattern = str(ind.get("candle_pattern", "NEUTRAL"))
        obv_trend = str(ind.get("obv_trend", "ACCUMULATION"))
        dist_res = float(ind.get("dist_to_res_pct", 1.0))
        dist_sup = float(ind.get("dist_to_sup_pct", 1.0))

        stop_dist = min(max(1.35 * atr, px * 0.003), px * (self.max_risk_pct * 0.85 / 100.0))
        rr_mult = max(2.0, self.min_rr + 0.3)
        target_dist = stop_dist * rr_mult

        def _make_trade(side: str, conf: int, tag: str, reason: str) -> dict[str, Any]:
            if side == "BUY":
                sl = round(px - stop_dist, 4)
                tp = round(px + target_dist, 4)
                inv = f"Close below {sl}."
            else:
                sl = round(px + stop_dist, 4)
                tp = round(max(0.01, px - target_dist), 4)
                inv = f"Close above {sl}."
            return self._sanitize_decision_payload(
                {
                    "decision": side,
                    "instrument": snap.display_instrument,
                    "timeframe": snap.timeframe,
                    "decision_timestamp_label": snap.decision_time_label,
                    "entry_price": px,
                    "stop_loss": sl,
                    "take_profit": tp,
                    "risk_reward": round(rr_mult, 2),
                    "confidence": conf,
                    "strategy_tag": tag,
                    "reason_code": "VALID_SETUP",
                    "reasoning": reason,
                    "invalidation_condition": inv,
                },
                snap,
            )

        # 1. Trend Pullback / Continuation Long
        if regime == "STRONG_UPTREND" and 38.0 <= rsi <= 72.0 and macd_h >= 0 and dist_res >= 0.15:
            return _make_trade(
                "BUY",
                78,
                "TREND_PULLBACK",
                f"Uptrend (EMA20>EMA50), MACD+{macd_h:.3f}, RSI={rsi:.1f}, vol={vol_ratio:.2f}x.",
            )

        # 2. Trend Pullback / Continuation Short
        if regime == "STRONG_DOWNTREND" and 28.0 <= rsi <= 62.0 and macd_h <= 0 and dist_sup >= 0.15:
            return _make_trade(
                "SELL",
                76,
                "TREND_PULLBACK",
                f"Downtrend (EMA20<EMA50), MACD{macd_h:.3f}, RSI={rsi:.1f}, vol={vol_ratio:.2f}x.",
            )

        # 3. Volume Breakout / Momentum Impulse
        if vol_ratio >= 1.25 and roc10 > 0.6 and px > ema9 and obv_trend == "ACCUMULATION":
            return _make_trade(
                "BUY",
                74,
                "VOLUME_BREAKOUT",
                f"Bullish volume expansion ({vol_ratio:.2f}x) with ROC10=+{roc10:.2f}% and OBV accumulation.",
            )
        if vol_ratio >= 1.25 and roc10 < -0.6 and px < ema9 and obv_trend == "DISTRIBUTION":
            return _make_trade(
                "SELL",
                74,
                "VOLUME_BREAKOUT",
                f"Bearish volume expansion ({vol_ratio:.2f}x) with ROC10={roc10:.2f}% and OBV distribution.",
            )

        # 4. Mean Reversion / Liquidity Reversal
        bull_rev = rsi <= 36.0 or bb_pos <= 0.15 or pattern in (
            "BULLISH_PIN_BAR",
            "BULLISH_ENGULFING",
            "BULLISH_MARUBOZU",
        )
        if bull_rev and macd_h > -abs(atr):
            return _make_trade(
                "BUY",
                72,
                "MEAN_REVERSION" if rsi <= 36.0 or bb_pos <= 0.15 else "LIQUIDITY_REVERSAL",
                f"Bullish reversal setup (RSI={rsi:.1f}, BB_pos={bb_pos:.2f}, pattern={pattern}).",
            )

        bear_rev = rsi >= 64.0 or bb_pos >= 0.85 or pattern in (
            "BEARISH_PIN_BAR",
            "BEARISH_ENGULFING",
            "BEARISH_MARUBOZU",
        )
        if bear_rev:
            return _make_trade(
                "SELL",
                72,
                "MEAN_REVERSION" if rsi >= 64.0 or bb_pos >= 0.85 else "LIQUIDITY_REVERSAL",
                f"Bearish fade/reversal setup (RSI={rsi:.1f}, BB_pos={bb_pos:.2f}, pattern={pattern}).",
            )

        # 5. EMA9/EMA20 momentum tie-breaker on active bars
        if px > ema9 > ema20 and macd_h > 0:
            return _make_trade(
                "BUY",
                68,
                "TREND_PULLBACK",
                f"Short-term bullish alignment (Close>EMA9>EMA20, MACD+{macd_h:.3f}, RSI={rsi:.1f}).",
            )
        if px < ema9 < ema20 and macd_h < 0:
            return _make_trade(
                "SELL",
                68,
                "TREND_PULLBACK",
                f"Short-term bearish alignment (Close<EMA9<EMA20, MACD{macd_h:.3f}, RSI={rsi:.1f}).",
            )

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
        if self.gemini_key and "gemini" not in self._provider_disabled:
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
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                self._record_provider_success("gemini")
                return f"gemini:{self.model_id}", text
            except Exception as exc:
                self._record_provider_failure("gemini", type(exc).__name__)

        if self.cf_account and self.cf_token and "cloudflare" not in self._provider_disabled:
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
                text = r.json()["choices"][0]["message"]["content"]
                self._record_provider_success("cloudflare")
                return "cloudflare:llama-3.3-70b", text
            except Exception as exc:
                self._record_provider_failure("cloudflare", type(exc).__name__)

        if self.cohere_key and "cohere" not in self._provider_disabled:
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
                text = r.json()["choices"][0]["message"]["content"]
                self._record_provider_success("cohere")
                return "cohere:command-a-03-2025", text
            except Exception as exc:
                self._record_provider_failure("cohere", type(exc).__name__)

        return None

    def get_decision(
        self,
        snap: PointInTimeSnapshot,
        *,
        use_llm: bool = True,
        learning_notes: list[str] | None = None,
    ) -> tuple[str, str, dict[str, Any]]:
        """Return (model_used, raw_response_str, sanitized_parsed_dict)."""
        has_active_provider = (
            (self.gemini_key and "gemini" not in self._provider_disabled)
            or (self.cf_account and self.cf_token and "cloudflare" not in self._provider_disabled)
            or (self.cohere_key and "cohere" not in self._provider_disabled)
        )
        if use_llm and has_active_provider:
            prompt = self.build_prompt(snap, learning_notes=learning_notes)
            llm_res = self._call_llm_raw(prompt)
            if llm_res is not None:
                model_used, raw_text = llm_res
                m = re.search(r"\{.*\}", raw_text, re.DOTALL)
                if m:
                    try:
                        parsed = json.loads(m.group(0))
                        sanitized = self._sanitize_decision_payload(parsed, snap)
                        return model_used, raw_text, sanitized
                    except Exception:
                        pass

        baseline = self._deterministic_baseline(snap)
        return "deterministic:institutional-v2.2", json.dumps(baseline, ensure_ascii=False), baseline

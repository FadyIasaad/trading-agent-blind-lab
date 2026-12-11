"""Strict Decision Contract Validator & Immutable Hash-Chained Commit."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from blind_lab.db import BlindLabDB, canonical_json, sha256_obj
from blind_lab.replay import PointInTimeSnapshot


class DecisionValidationError(ValueError):
    """Raised when an AI response violates the strict decision contract."""


class DecisionValidator:
    """Validates AI JSON contract, recalculates R:R independently, and commits before evaluation."""

    def __init__(self, db: BlindLabDB, *, min_rr: float = 1.2, max_risk_pct: float = 3.0) -> None:
        self.db = db
        self.min_rr = min_rr
        self.max_risk_pct = max_risk_pct

    def validate_and_commit(
        self,
        *,
        snap: PointInTimeSnapshot,
        model_id: str,
        model_version: str,
        prompt_version: str,
        raw_response: str,
        payload: dict[str, Any],
        config_hash: str,
    ) -> str:
        """Validate payload and durably commit to `decision_records`. Returns `decision_id`."""
        server_received = datetime.now(timezone.utc).isoformat()
        decision = str(payload.get("decision", "")).upper().strip()
        if decision not in {"BUY", "SELL", "HOLD"}:
            raise DecisionValidationError(f"Invalid decision enum: {decision}")

        if str(payload.get("instrument", "")) != snap.display_instrument:
            raise DecisionValidationError("Instrument mismatch in AI response.")
        if str(payload.get("timeframe", "")) != snap.timeframe:
            raise DecisionValidationError("Timeframe mismatch in AI response.")

        conf = float(payload.get("confidence", -1))
        if not (0.0 <= conf <= 100.0):
            raise DecisionValidationError(f"Confidence out of range [0, 100]: {conf}")

        reasoning = str(payload.get("reasoning", "")).strip()
        if not reasoning:
            raise DecisionValidationError("Reasoning cannot be empty.")

        strategy_tag = str(payload.get("strategy_tag", "UNSPECIFIED")).strip() or "UNSPECIFIED"

        entry = payload.get("entry_price")
        sl = payload.get("stop_loss")
        tp = payload.get("take_profit")
        rr_sub = payload.get("risk_reward")
        rr_verified: float | None = None

        if decision == "HOLD":
            if any(v is not None for v in (entry, sl, tp, rr_sub)):
                raise DecisionValidationError("HOLD decision must have null entry/stop_loss/take_profit/risk_reward.")
        else:
            if any(v is None for v in (entry, sl, tp)):
                raise DecisionValidationError(f"{decision} requires numeric entry_price, stop_loss, and take_profit.")
            entry_f, sl_f, tp_f = float(entry), float(sl), float(tp)
            if entry_f <= 0 or sl_f <= 0 or tp_f <= 0:
                raise DecisionValidationError("Prices must be strictly positive.")

            if decision == "BUY":
                if not (sl_f < entry_f < tp_f):
                    raise DecisionValidationError("BUY requires stop_loss < entry_price < take_profit.")
                risk = entry_f - sl_f
                reward = tp_f - entry_f
            else:
                if not (tp_f < entry_f < sl_f):
                    raise DecisionValidationError("SELL requires take_profit < entry_price < stop_loss.")
                risk = sl_f - entry_f
                reward = entry_f - tp_f

            risk_pct = (risk / entry_f) * 100.0
            if risk_pct > self.max_risk_pct:
                raise DecisionValidationError(f"Risk {risk_pct:.2f}% exceeds max_risk_pct {self.max_risk_pct:.2f}%.")

            rr_verified = round(reward / risk, 4)
            if rr_verified < self.min_rr:
                raise DecisionValidationError(f"Verified R:R {rr_verified:.2f} below min_rr {self.min_rr:.2f}.")

            if rr_sub is not None and abs(float(rr_sub) - rr_verified) > 0.25:
                raise DecisionValidationError(
                    f"Submitted R:R {rr_sub} disagrees with verified R:R {rr_verified}."
                )
            entry, sl, tp = entry_f, sl_f, tp_f

        decision_id = f"dec_{uuid.uuid4().hex[:12]}"
        committed_at = datetime.now(timezone.utc).isoformat()
        prev_hash = self.db.get_last_decision_hash()

        normalized = canonical_json(
            {
                "decision": decision,
                "entry_price": entry,
                "stop_loss": sl,
                "take_profit": tp,
                "risk_reward_verified": rr_verified,
                "confidence": conf,
                "strategy_tag": strategy_tag,
                "reasoning": reasoning,
            }
        )
        decision_hash = sha256_obj(
            {
                "decision_id": decision_id,
                "test_id": snap.test_id,
                "snapshot_hash": snap.snapshot_hash,
                "config_hash": config_hash,
                "model_id": model_id,
                "model_version": model_version,
                "prompt_version": prompt_version,
                "normalized": normalized,
                "committed_at_utc": committed_at,
                "previous_record_hash": prev_hash,
            }
        )

        self.db.conn.execute(
            """
            INSERT INTO decision_records (
                decision_id, test_id, model_id, model_version, prompt_version,
                decision_schema_version, raw_response, normalized_decision,
                entry_price, stop_loss, take_profit, risk_reward_submitted,
                risk_reward_verified, confidence, strategy_tag, reasoning,
                server_received_at_utc, committed_at_utc, decision_hash,
                previous_record_hash, validation_status, validation_report
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision_id,
                snap.test_id,
                model_id,
                model_version,
                prompt_version,
                "1.0",
                raw_response,
                normalized,
                entry,
                sl,
                tp,
                float(rr_sub) if rr_sub is not None else None,
                rr_verified,
                conf,
                strategy_tag,
                reasoning,
                server_received,
                committed_at,
                decision_hash,
                prev_hash,
                "COMMITTED",
                canonical_json({"valid": True}),
            ),
        )
        self.db.conn.commit()
        return decision_id

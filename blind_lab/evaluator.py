"""Independent Deterministic Evaluator: Commit-before-Reveal gate + realistic fills & costs."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from blind_lab.db import BlindLabDB, sha256_obj


class CommitBeforeRevealError(RuntimeError):
    """Raised if evaluation is attempted before a valid, hashed decision commit exists."""


class IndependentEvaluator:
    """Evaluates committed decisions on post-decision bars using frozen rules."""

    EVALUATOR_VERSION = "eval-v1.0"
    RULE_SET_VERSION = "rules-nextbar-slfirst-v1.0"

    def __init__(
        self,
        db: BlindLabDB,
        *,
        max_hold_bars: int = 12,
        fee_bps_per_side: float = 1.0,
        slippage_bps_per_side: float = 3.0,
        spread_bps: float = 2.0,
        capital_usd: float = 10000.0,
        risk_per_trade_pct: float = 1.0,
    ) -> None:
        self.db = db
        self.max_hold_bars = max_hold_bars
        self.fee_bps_per_side = fee_bps_per_side
        self.slippage_bps_per_side = slippage_bps_per_side
        self.spread_bps = spread_bps
        self.capital_usd = capital_usd
        self.risk_per_trade_pct = risk_per_trade_pct

    def evaluate_committed_decision(
        self,
        *,
        decision_id: str,
        full_df: pd.DataFrame,
        supersedes_evaluation_id: str | None = None,
    ) -> str:
        """Verify durable commit first, then inspect bars strictly > decision_time_utc."""
        row = self.db.conn.execute(
            """
            SELECT d.*, t.decision_time_utc, t.instrument
            FROM decision_records d
            JOIN test_cases t ON t.test_id = d.test_id
            WHERE d.decision_id = ?
            """,
            (decision_id,),
        ).fetchone()
        if not row:
            raise CommitBeforeRevealError(f"Decision {decision_id} does not exist.")
        if row["validation_status"] != "COMMITTED" or not row["decision_hash"] or not row["committed_at_utc"]:
            raise CommitBeforeRevealError(f"Decision {decision_id} is not durably COMMITTED.")

        norm = json.loads(row["normalized_decision"])
        side = norm["decision"]
        cutoff_ts = pd.Timestamp(row["decision_time_utc"])
        future_bars = full_df[full_df["timestamp"] > cutoff_ts].reset_index(drop=True)

        if future_bars.empty:
            return self._persist_evaluation(
                decision_id=decision_id,
                supersedes_evaluation_id=supersedes_evaluation_id,
                status="DATA_INVALID",
                entry_fill=None,
                exit_px=None,
                exit_ts=None,
                exit_reason="DATA_INVALID",
                gross_pnl=0.0,
                net_pnl=0.0,
                r_mult=0.0,
                fees=0.0,
                spread_cost=0.0,
                slippage_cost=0.0,
                ambiguity_flag=0,
                evidence={"reason": "no_future_bars"},
                feedback_text="Insufficient future bars available to evaluate this decision.",
            )

        # Evaluate HOLD decisions separately (opportunity tracking, not counted as winning trade)
        if side == "HOLD":
            horizon = future_bars.head(self.max_hold_bars)
            start_px = float(horizon.iloc[0]["open"])
            end_px = float(horizon.iloc[-1]["close"])
            move_pct = round(((end_px - start_px) / max(1e-6, start_px)) * 100.0, 3)
            return self._persist_evaluation(
                decision_id=decision_id,
                supersedes_evaluation_id=supersedes_evaluation_id,
                status="EVALUATED",
                entry_fill=None,
                exit_px=end_px,
                exit_ts=horizon.iloc[-1]["timestamp"].isoformat(),
                exit_reason="HOLD_OBSERVED",
                gross_pnl=0.0,
                net_pnl=0.0,
                r_mult=0.0,
                fees=0.0,
                spread_cost=0.0,
                slippage_cost=0.0,
                ambiguity_flag=0,
                evidence={"hold_horizon_move_pct": move_pct, "bars_observed": len(horizon)},
                feedback_text=f"HOLD observed: price moved {move_pct:+.2f}% over evaluation horizon.",
            )

        sl = float(norm["stop_loss"])
        tp = float(norm["take_profit"])
        next_bar = future_bars.iloc[0]
        raw_entry = float(next_bar["open"])

        # Apply half-spread + entry slippage against trader
        entry_slip_mult = (self.slippage_bps_per_side + 0.5 * self.spread_bps) / 10000.0
        entry_fill = raw_entry * (1.0 + entry_slip_mult) if side == "BUY" else raw_entry * (1.0 - entry_slip_mult)
        entry_fill = round(entry_fill, 4)

        # Check if entry already gapped past SL -> immediate stop out at entry_fill
        risk_per_share = abs(entry_fill - sl)
        if (side == "BUY" and entry_fill <= sl) or (side == "SELL" and entry_fill >= sl):
            risk_per_share = max(1e-4, abs(float(norm["entry_price"]) - sl))

        risk_usd = self.capital_usd * (self.risk_per_trade_pct / 100.0)
        qty = risk_usd / max(1e-4, risk_per_share)

        horizon = future_bars.head(self.max_hold_bars)
        exit_px = float(horizon.iloc[-1]["close"])
        exit_ts = horizon.iloc[-1]["timestamp"].isoformat()
        exit_reason = "EXPIRED"
        ambiguity_flag = 0
        bars_inspected = 0

        for _, bar in horizon.iterrows():
            bars_inspected += 1
            b_open = float(bar["open"])
            b_high = float(bar["high"])
            b_low = float(bar["low"])
            b_ts = bar["timestamp"].isoformat()

            if side == "BUY":
                hit_sl = b_low <= sl
                hit_tp = b_high >= tp
                if hit_sl and hit_tp:
                    exit_px = min(b_open, sl) if b_open < sl else sl
                    exit_ts = b_ts
                    exit_reason = "STOP_LOSS"
                    ambiguity_flag = 1
                    break
                if hit_sl:
                    exit_px = min(b_open, sl) if b_open < sl else sl
                    exit_ts = b_ts
                    exit_reason = "STOP_LOSS"
                    break
                if hit_tp:
                    exit_px = max(b_open, tp) if b_open > tp else tp
                    exit_ts = b_ts
                    exit_reason = "TAKE_PROFIT"
                    break
            else:  # SELL
                hit_sl = b_high >= sl
                hit_tp = b_low <= tp
                if hit_sl and hit_tp:
                    exit_px = max(b_open, sl) if b_open > sl else sl
                    exit_ts = b_ts
                    exit_reason = "STOP_LOSS"
                    ambiguity_flag = 1
                    break
                if hit_sl:
                    exit_px = max(b_open, sl) if b_open > sl else sl
                    exit_ts = b_ts
                    exit_reason = "STOP_LOSS"
                    break
                if hit_tp:
                    exit_px = min(b_open, tp) if b_open < tp else tp
                    exit_ts = b_ts
                    exit_reason = "TAKE_PROFIT"
                    break

        notional = (entry_fill + exit_px) * qty * 0.5
        fees = round(notional * (2.0 * self.fee_bps_per_side / 10000.0), 4)
        spread_cost = round(notional * (self.spread_bps / 10000.0), 4)
        slippage_cost = round(notional * (2.0 * self.slippage_bps_per_side / 10000.0), 4)

        gross_pnl = (exit_px - entry_fill) * qty if side == "BUY" else (entry_fill - exit_px) * qty
        gross_pnl = round(gross_pnl, 4)
        net_pnl = round(gross_pnl - fees - slippage_cost - spread_cost, 4)
        r_mult = round(net_pnl / max(1e-4, risk_usd), 4)

        feedback = (
            f"Exit {exit_reason} with net {r_mult:+.2f}R (${net_pnl:+.2f})."
            + (" [Ambiguous bar: SL-first policy applied]" if ambiguity_flag else "")
        )
        return self._persist_evaluation(
            decision_id=decision_id,
            supersedes_evaluation_id=supersedes_evaluation_id,
            status="AMBIGUOUS" if ambiguity_flag else "EVALUATED",
            entry_fill=entry_fill,
            exit_px=round(exit_px, 4),
            exit_ts=exit_ts,
            exit_reason=exit_reason,
            gross_pnl=gross_pnl,
            net_pnl=net_pnl,
            r_mult=r_mult,
            fees=fees,
            spread_cost=spread_cost,
            slippage_cost=slippage_cost,
            ambiguity_flag=ambiguity_flag,
            evidence={
                "bars_inspected": bars_inspected,
                "entry_fill": entry_fill,
                "exit_px": round(exit_px, 4),
                "exit_reason": exit_reason,
                "ambiguity_flag": ambiguity_flag,
            },
            feedback_text=feedback,
        )

    def _persist_evaluation(
        self,
        *,
        decision_id: str,
        supersedes_evaluation_id: str | None,
        status: str,
        entry_fill: float | None,
        exit_px: float | None,
        exit_ts: str | None,
        exit_reason: str,
        gross_pnl: float,
        net_pnl: float,
        r_mult: float,
        fees: float,
        spread_cost: float,
        slippage_cost: float,
        ambiguity_flag: int,
        evidence: dict[str, Any],
        feedback_text: str,
    ) -> str:
        evaluation_id = f"eval_{uuid.uuid4().hex[:12]}"
        now_utc = datetime.now(timezone.utc).isoformat()
        evidence_hash = sha256_obj(evidence)

        self.db.conn.execute(
            """
            INSERT INTO evaluation_records (
                evaluation_id, decision_id, supersedes_evaluation_id,
                evaluator_version, rule_set_version, evaluation_status,
                entry_fill_price, exit_price, exit_time_utc, exit_reason,
                gross_pnl, net_pnl, realized_r_multiple, fees, spread_cost,
                slippage_cost, funding_cost, ambiguity_flag, evidence_hash, evaluated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evaluation_id,
                decision_id,
                supersedes_evaluation_id,
                self.EVALUATOR_VERSION,
                self.RULE_SET_VERSION,
                status,
                entry_fill,
                exit_px,
                exit_ts,
                exit_reason,
                gross_pnl,
                net_pnl,
                r_mult,
                fees,
                spread_cost,
                slippage_cost,
                0.0,
                ambiguity_flag,
                evidence_hash,
                now_utc,
            ),
        )
        self.db.conn.execute(
            """
            INSERT INTO feedback_records (
                feedback_id, decision_id, evaluation_id, feedback_version,
                feedback_text, missed_factors, strengths, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"fb_{uuid.uuid4().hex[:12]}",
                decision_id,
                evaluation_id,
                "v1.0",
                feedback_text,
                "[]",
                "[]",
                now_utc,
            ),
        )
        self.db.conn.commit()
        return evaluation_id

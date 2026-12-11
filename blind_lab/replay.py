"""Blind Replay Controller: strict point-in-time snapshot builder with symbol/date anonymization."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from blind_lab.db import BlindLabDB, sha256_obj


@dataclass(frozen=True)
class PointInTimeSnapshot:
    test_id: str
    display_instrument: str
    timeframe: str
    decision_time_label: str
    session_hour_utc: int
    candles: list[dict[str, float | int]]
    indicators: dict[str, float]
    snapshot_hash: str
    schema_version: str = "1.0"


def compute_point_in_time_indicators(prefix_df: pd.DataFrame) -> dict[str, float]:
    """Compute causal indicators strictly from prefix_df (never centered or future-looking)."""
    close = prefix_df["close"]
    high = prefix_df["high"]
    low = prefix_df["low"]
    vol = prefix_df["volume"]

    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])

    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean()
    rs = gain / loss.replace(0.0, float("nan"))
    rsi_series = 100.0 - (100.0 / (1.0 + rs))
    rsi14 = float(rsi_series.iloc[-1]) if pd.notna(rsi_series.iloc[-1]) else 50.0

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = float(tr.rolling(14).mean().iloc[-1]) if len(tr) >= 14 else float(tr.mean())
    last_close = float(close.iloc[-1])
    vol_avg20 = float(vol.rolling(20).mean().iloc[-1]) if len(vol) >= 20 else float(vol.mean())
    vol_ratio = float(vol.iloc[-1]) / max(1.0, vol_avg20)

    return {
        "last_close": round(last_close, 4),
        "ema20": round(ema20, 4),
        "ema50": round(ema50, 4),
        "rsi14": round(rsi14, 2),
        "atr14": round(atr14, 4),
        "atr_pct": round((atr14 / max(1e-6, last_close)) * 100.0, 3),
        "volume_ratio": round(vol_ratio, 2),
    }


def classify_partition(ts_utc: pd.Timestamp, dev_end_utc: str, val_end_utc: str) -> str:
    dev_dt = pd.Timestamp(dev_end_utc)
    val_dt = pd.Timestamp(val_end_utc)
    if ts_utc <= dev_dt:
        return "DEV"
    if ts_utc <= val_dt:
        return "VAL"
    return "HOLDOUT"


class BlindReplayController:
    """Enforces strict temporal cutoff (<= T) and prevents symbol/date pretraining leakage."""

    def __init__(
        self,
        db: BlindLabDB,
        *,
        anonymize: bool = True,
        dev_end_utc: str = "2025-12-31T23:59:59Z",
        val_end_utc: str = "2026-06-30T23:59:59Z",
    ) -> None:
        self.db = db
        self.anonymize = anonymize
        self.dev_end_utc = dev_end_utc
        self.val_end_utc = val_end_utc

    def build_snapshot(
        self,
        *,
        experiment_id: str,
        dataset_id: str,
        real_instrument: str,
        timeframe: str,
        full_df: pd.DataFrame,
        cutoff_ts: pd.Timestamp,
        lookback_bars: int = 60,
        asset_alias: str = "ASSET_01",
    ) -> PointInTimeSnapshot:
        """Slice strictly <= cutoff_ts, compute causal indicators, hash, and persist test_case."""
        eligible = full_df[full_df["timestamp"] <= cutoff_ts].copy()
        if len(eligible) < 30:
            raise ValueError("Insufficient historical bars before cutoff timestamp.")

        window = eligible.tail(lookback_bars).reset_index(drop=True)
        indicators = compute_point_in_time_indicators(eligible)

        # Opaque random test ID unrelated to date, ticker, or outcome
        test_id = f"TST_{uuid.uuid4().hex[:10].upper()}"
        display_inst = asset_alias if self.anonymize else real_instrument
        time_label = (
            f"BAR_{len(eligible):04d}_H{int(cutoff_ts.hour):02d}UTC" if self.anonymize else cutoff_ts.isoformat()
        )

        candles: list[dict[str, float | int]] = []
        for idx, row in window.iterrows():
            candles.append(
                {
                    "bar_idx": int(idx + 1),
                    "open": round(float(row["open"]), 4),
                    "high": round(float(row["high"]), 4),
                    "low": round(float(row["low"]), 4),
                    "close": round(float(row["close"]), 4),
                    "volume": round(float(row["volume"]), 2),
                }
            )

        payload_for_hash: dict[str, Any] = {
            "display_instrument": display_inst,
            "timeframe": timeframe,
            "decision_time_label": time_label,
            "candles": candles,
            "indicators": indicators,
            "schema_version": "1.0",
        }
        snapshot_hash = sha256_obj(payload_for_hash)
        partition_name = classify_partition(cutoff_ts, self.dev_end_utc, self.val_end_utc)

        self.db.conn.execute(
            """
            INSERT INTO test_cases (
                test_id, experiment_id, dataset_id, instrument, timeframe,
                decision_time_utc, partition_name, snapshot_hash,
                snapshot_schema_version, eligibility_status, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                test_id,
                experiment_id,
                dataset_id,
                real_instrument,
                timeframe,
                cutoff_ts.isoformat(),
                partition_name,
                snapshot_hash,
                "1.0",
                "ELIGIBLE",
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self.db.conn.commit()

        return PointInTimeSnapshot(
            test_id=test_id,
            display_instrument=display_inst,
            timeframe=timeframe,
            decision_time_label=time_label,
            session_hour_utc=int(cutoff_ts.hour),
            candles=candles,
            indicators=indicators,
            snapshot_hash=snapshot_hash,
        )

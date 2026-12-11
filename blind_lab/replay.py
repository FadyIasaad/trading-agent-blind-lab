"""Blind Replay Controller: strict <= T causal feature toolkit, market context, and anonymization."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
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
    indicators: dict[str, Any]
    snapshot_hash: str
    schema_version: str = "2.0"


def _detect_candle_pattern(df: pd.DataFrame) -> str:
    if len(df) < 2:
        return "NEUTRAL"
    c = df.iloc[-1]
    p = df.iloc[-2]
    o, h, l_px, cl = float(c["open"]), float(c["high"]), float(c["low"]), float(c["close"])
    po, ph, pl, pcl = float(p["open"]), float(p["high"]), float(p["low"]), float(p["close"])
    body = abs(cl - o)
    rng = max(1e-6, h - l_px)
    upper_wick = h - max(o, cl)
    lower_wick = min(o, cl) - l_px

    if cl > o and pcl < po and cl >= po and o <= pcl:
        return "BULLISH_ENGULFING"
    if cl < o and pcl > po and cl <= po and o >= pcl:
        return "BEARISH_ENGULFING"
    if lower_wick >= 2.0 * max(body, rng * 0.1) and upper_wick <= rng * 0.25:
        return "BULLISH_PIN_BAR"
    if upper_wick >= 2.0 * max(body, rng * 0.1) and lower_wick <= rng * 0.25:
        return "BEARISH_PIN_BAR"
    if h <= ph and l_px >= pl:
        return "INSIDE_BAR"
    if body / rng >= 0.78:
        return "BULLISH_MARUBOZU" if cl > o else "BEARISH_MARUBOZU"
    return "NEUTRAL"


def compute_point_in_time_indicators(
    prefix_df: pd.DataFrame,
    benchmark_prefix_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute rich institutional causal indicators strictly from prefix_df (<= T)."""
    close = prefix_df["close"]
    high = prefix_df["high"]
    low = prefix_df["low"]
    vol = prefix_df["volume"]

    last_close = float(close.iloc[-1])
    ema9 = float(close.ewm(span=9, adjust=False).mean().iloc[-1])
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    ema200 = float(close.ewm(span=200, adjust=False).mean().iloc[-1])

    # RSI 14
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean()
    rs = gain / loss.replace(0.0, float("nan"))
    rsi_series = 100.0 - (100.0 / (1.0 + rs))
    rsi14 = float(rsi_series.iloc[-1]) if pd.notna(rsi_series.iloc[-1]) else 50.0

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_sig

    # ATR 14
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = float(tr.rolling(14).mean().iloc[-1]) if len(tr) >= 14 else float(tr.mean())
    atr_pct = (atr14 / max(1e-6, last_close)) * 100.0

    # Bollinger Bands (20, 2)
    sma20 = float(close.rolling(20).mean().iloc[-1])
    std20 = float(close.rolling(20).std().iloc[-1]) if len(close) >= 20 else 0.0
    bb_upper = sma20 + 2.0 * std20
    bb_lower = sma20 - 2.0 * std20
    bb_width_pct = ((bb_upper - bb_lower) / max(1e-6, sma20)) * 100.0
    bb_pos = (last_close - bb_lower) / max(1e-6, bb_upper - bb_lower)

    # Swing Structure (20-bar Support/Resistance)
    swing_high_20 = float(high.tail(20).max())
    swing_low_20 = float(low.tail(20).min())
    dist_to_res_pct = ((swing_high_20 - last_close) / max(1e-6, last_close)) * 100.0
    dist_to_sup_pct = ((last_close - swing_low_20) / max(1e-6, last_close)) * 100.0

    # Volume & OBV slope
    vol_avg20 = float(vol.rolling(20).mean().iloc[-1]) if len(vol) >= 20 else float(vol.mean())
    vol_ratio = float(vol.iloc[-1]) / max(1.0, vol_avg20)
    obv = (np.sign(close.diff().fillna(0.0)) * vol).cumsum()
    obv_slope_5 = float(obv.iloc[-1] - obv.iloc[-6]) if len(obv) >= 6 else 0.0

    # ROC 10
    roc10_pct = (
        ((last_close - float(close.iloc[-11])) / max(1e-6, float(close.iloc[-11]))) * 100.0
        if len(close) >= 11
        else 0.0
    )

    # Regime classification
    if last_close > ema20 > ema50 and float(macd_hist.iloc[-1]) > 0:
        regime = "STRONG_UPTREND"
    elif last_close < ema20 < ema50 and float(macd_hist.iloc[-1]) < 0:
        regime = "STRONG_DOWNTREND"
    else:
        regime = "RANGE_CHOP"

    # Broader market benchmark context (strictly <= T)
    mkt_regime = "NEUTRAL"
    mkt_roc5_pct = 0.0
    if benchmark_prefix_df is not None and len(benchmark_prefix_df) >= 25:
        b_close = benchmark_prefix_df["close"]
        b_last = float(b_close.iloc[-1])
        b_ema20 = float(b_close.ewm(span=20, adjust=False).mean().iloc[-1])
        mkt_regime = "RISK_ON_BULLISH" if b_last > b_ema20 else "RISK_OFF_BEARISH"
        mkt_roc5_pct = round(((b_last - float(b_close.iloc[-6])) / max(1e-6, float(b_close.iloc[-6]))) * 100.0, 2)

    return {
        "last_close": round(last_close, 4),
        "ema9": round(ema9, 4),
        "ema20": round(ema20, 4),
        "ema50": round(ema50, 4),
        "ema200": round(ema200, 4),
        "rsi14": round(rsi14, 2),
        "macd_hist": round(float(macd_hist.iloc[-1]), 4),
        "roc10_pct": round(roc10_pct, 2),
        "atr14": round(atr14, 4),
        "atr_pct": round(atr_pct, 3),
        "bb_pos": round(float(bb_pos), 3),
        "bb_width_pct": round(bb_width_pct, 2),
        "swing_high_20": round(swing_high_20, 4),
        "swing_low_20": round(swing_low_20, 4),
        "dist_to_res_pct": round(dist_to_res_pct, 2),
        "dist_to_sup_pct": round(dist_to_sup_pct, 2),
        "volume_ratio": round(vol_ratio, 2),
        "obv_trend": "ACCUMULATION" if obv_slope_5 > 0 else "DISTRIBUTION",
        "candle_pattern": _detect_candle_pattern(prefix_df),
        "regime": regime,
        "market_benchmark_regime": mkt_regime,
        "market_benchmark_roc5_pct": mkt_roc5_pct,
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
        benchmark_df: pd.DataFrame | None = None,
    ) -> PointInTimeSnapshot:
        """Slice strictly <= cutoff_ts, compute causal indicators, hash, and persist test_case."""
        eligible = full_df[full_df["timestamp"] <= cutoff_ts].copy()
        if len(eligible) < 30:
            raise ValueError("Insufficient historical bars before cutoff timestamp.")

        bench_eligible = (
            benchmark_df[benchmark_df["timestamp"] <= cutoff_ts].copy()
            if benchmark_df is not None
            else None
        )

        window = eligible.tail(lookback_bars).reset_index(drop=True)
        indicators = compute_point_in_time_indicators(eligible, benchmark_prefix_df=bench_eligible)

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
            "schema_version": "2.0",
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
                "2.0",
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

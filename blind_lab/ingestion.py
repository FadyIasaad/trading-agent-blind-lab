"""Historical market data ingestion, validation, and checksummed storage."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests

from blind_lab.db import BlindLabDB, canonical_json, sha256_obj

USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"


def validate_and_normalize_bars(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verify ordering, remove duplicates, flag missing/malformed OHLCV bars."""
    if df is None or df.empty:
        return pd.DataFrame(), {"status": "INVALID", "reason": "empty_dataframe", "rows": 0}

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    dup_count = int(work["timestamp"].duplicated().sum())
    work = work.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    nan_count = int(work[["open", "high", "low", "close", "volume"]].isna().sum().sum())
    work = work.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    work["volume"] = work["volume"].fillna(0.0).astype(float)
    for col in ("open", "high", "low", "close"):
        work[col] = work[col].astype(float)

    bad_ohlc = int(((work["high"] < work["low"]) | (work["close"] <= 0)).sum())
    quality_status = "VALID" if (nan_count == 0 and bad_ohlc == 0) else "WARN_CLEANED"
    report = {
        "status": quality_status,
        "rows": len(work),
        "duplicates_removed": dup_count,
        "nan_cells": nan_count,
        "bad_ohlc_rows": bad_ohlc,
    }
    return work, report


def fetch_yahoo_history(symbol: str, interval: str = "1h", range_period: str = "2y") -> pd.DataFrame | None:
    """Fetch historical bars from Yahoo Finance for blind replay."""
    try:
        resp = requests.get(
            YAHOO_CHART_URL.format(symbol=symbol),
            params={"range": range_period, "interval": interval, "includePrePost": "false"},
            headers={"User-Agent": USER_AGENT},
            timeout=15,
        )
        resp.raise_for_status()
        res = ((resp.json().get("chart") or {}).get("result") or [None])[0]
        if not res:
            return None
        ts = res.get("timestamp") or []
        q = (res.get("indicators") or {}).get("quote", [{}])[0]
        if not ts or not q:
            return None
        return pd.DataFrame(
            {
                "timestamp": pd.to_datetime(ts, unit="s", utc=True),
                "open": q.get("open", []),
                "high": q.get("high", []),
                "low": q.get("low", []),
                "close": q.get("close", []),
                "volume": q.get("volume", []),
            }
        )
    except Exception:
        return None


def make_synthetic_bars(symbol: str = "SYNTH", bars: int = 220, seed: int = 42) -> pd.DataFrame:
    """Deterministic synthetic OHLCV bars for offline reproducible testing."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-02 14:30:00", periods=bars, freq="1h", tz="UTC")
    returns = rng.normal(0.0008, 0.006, size=bars)
    closes = 100.0 * np.cumprod(1.0 + returns)
    opens = np.roll(closes, 1)
    opens[0] = 100.0
    spread = np.abs(rng.normal(0.003, 0.002, size=bars))
    highs = np.maximum(opens, closes) * (1.0 + spread)
    lows = np.minimum(opens, closes) * (1.0 - spread)
    volumes = rng.uniform(150_000, 650_000, size=bars)
    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": np.round(opens, 4),
            "high": np.round(highs, 4),
            "low": np.round(lows, 4),
            "close": np.round(closes, 4),
            "volume": np.round(volumes, 2),
        }
    )


def register_dataset(
    db: BlindLabDB,
    *,
    provider: str,
    venue: str,
    instrument: str,
    timeframe: str,
    raw_df: pd.DataFrame,
) -> tuple[str, pd.DataFrame]:
    """Validate, hash, and persist dataset provenance in `market_datasets`."""
    norm_df, report = validate_and_normalize_bars(raw_df)
    if norm_df.empty:
        raise ValueError(f"Dataset for {instrument} is empty or invalid.")

    raw_hash = sha256_obj(raw_df.astype(str).to_dict(orient="list"))
    norm_hash = sha256_obj(norm_df.astype(str).to_dict(orient="list"))
    dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
    now_utc = datetime.now(timezone.utc).isoformat()

    db.conn.execute(
        """
        INSERT INTO market_datasets (
            dataset_id, provider, venue, instrument, timeframe,
            start_time_utc, end_time_utc, retrieved_at_utc, source_version,
            raw_data_hash, normalized_data_hash, quality_status, quality_report
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            dataset_id,
            provider,
            venue,
            instrument,
            timeframe,
            norm_df.iloc[0]["timestamp"].isoformat(),
            norm_df.iloc[-1]["timestamp"].isoformat(),
            now_utc,
            "v1",
            raw_hash,
            norm_hash,
            report["status"],
            canonical_json(report),
        ),
    )
    db.conn.commit()
    return dataset_id, norm_df

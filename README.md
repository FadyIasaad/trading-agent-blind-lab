# Blind Historical Trading Training & Performance Evaluation System

**Completely isolated** from the live/paper `trading-agent` repository.
Zero production credentials, zero order execution paths, zero shared mutable files.

## Architecture Highlights
- **Strict Blindness & Anonymization:** `BlindReplayController` builds a `PointInTimeSnapshot` containing only candles `<= decision_time_utc`, point-in-time indicators, and anonymized asset labels (`ASSET_01`) so LLMs cannot leak future data or rely on pretraining memory.
- **Commit Before Reveal:** `DecisionValidator` validates JSON schema, R:R math, and risk bounds, then writes an immutable, SHA-256 hash-chained record into `decision_records` **before** `IndependentEvaluator` is allowed to read future bars.
- **Append-Only SQLite DB:** Enforced via SQLite `BEFORE UPDATE` and `BEFORE DELETE` triggers on `decision_records`, `evaluation_records`, and `audit_events`.
- **Independent Evaluator:** Deterministic `next_bar_open` fills with realistic fees, spread, and slippage, `SL_FIRST_AMBIGUOUS` tie-breaking, `EXPIRED` handling, and `HOLD` opportunity tracking.
- **Three-Channel Telegram Isolation:**
  1. `Live Trading` (untouched production repo)
  2. `AI Training` (`TRAINING_TELEGRAM_BOT_TOKEN` -> `AI_TRAINING_CHAT_ID`)
  3. `Performance Evaluation` (`TRAINING_TELEGRAM_BOT_TOKEN` -> `PERF_EVAL_CHAT_ID`)

## Quick Start
```bash
pip install -r requirements.txt
pytest -v
python -m blind_lab.runner --synthetic-demo
```

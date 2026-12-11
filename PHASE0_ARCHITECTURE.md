# Phase 0 & Phase 1 Architecture and Isolation Approval

## Production Isolation Boundary
- **Repository:** Standalone `trading-agent-blind-lab` (never shares `state/`, `config/`, or `.github/` with `trading-agent`).
- **Credentials:** Uses only `TRAINING_TELEGRAM_BOT_TOKEN`, `AI_TRAINING_CHAT_ID`, `PERF_EVAL_CHAT_ID`, and LLM API keys. Never reads `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `ALLOW_LIVE_TRADING`, or production `TELEGRAM_BOT_TOKEN`.
- **Order Execution:** No broker adapter, no `/buy` or `/sell` Telegram commands, no execution endpoints.

## Section 16 Frozen Decisions (v1.0)
1. **Markets:** US liquid equities/ETFs (`SPY`, `QQQ`, `NVDA`, `AAPL`, `MSFT`).
2. **Data Source:** Yahoo Finance historical OHLCV + checksummed local ingestion in `market_datasets`.
3. **Timeframes:** `1h` (default) and `1d`.
4. **AI Interface:** Pinned prompt (`blind-prompt-v1.0`) with Gemini / Cloudflare / Cohere / deterministic fallback; symbol & date anonymized (`ASSET_XX`).
5. **Decision Timing:** Strictly at candle close `T`.
6. **Execution Model:** Next-bar open (`T+1` open) with spread, slippage, and fees.
7. **Risk Model:** Fixed 1.0% risk per trade on $10,000 hypothetical capital.
8. **Costs:** 1 bps fee/side + 3 bps slippage/side + 2 bps spread.
9. **Expiry:** `max_hold_bars: 12` (`12h` on `1h` timeframe).
10. **Partitions:** Chronological `DEV` (`<= 2025-12-31`), `VAL` (`2026-01-01` to `2026-06-30`), `HOLDOUT` (`> 2026-06-30`).

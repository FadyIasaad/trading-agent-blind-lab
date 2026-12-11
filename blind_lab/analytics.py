"""Performance Analytics & Metrics: Win Rate, Profit Factor, Expectancy, Max Drawdown, & Version Comparison."""

from __future__ import annotations

import json
from typing import Any

from blind_lab.db import BlindLabDB


def compute_metrics_from_rows(rows: list[dict[str, Any]], initial_capital: float = 10000.0) -> dict[str, Any]:
    """Compute rigorous trading & activity metrics without hiding HOLD, ambiguous, or invalid cases."""
    total_cases = len(rows)
    buy_count = sum(1 for r in rows if r["decision"] == "BUY")
    sell_count = sum(1 for r in rows if r["decision"] == "SELL")
    hold_count = sum(1 for r in rows if r["decision"] == "HOLD")
    ambiguous_count = sum(1 for r in rows if int(r.get("ambiguity_flag", 0)) == 1)

    actionable = [r for r in rows if r["decision"] in ("BUY", "SELL") and r.get("exit_reason") != "DATA_INVALID"]
    wins = [r for r in actionable if float(r["net_pnl"]) > 0]
    losses = [r for r in actionable if float(r["net_pnl"]) < 0]
    breakeven = [r for r in actionable if float(r["net_pnl"]) == 0]

    denom_wl = len(wins) + len(losses)
    win_rate_pct = round((len(wins) / denom_wl) * 100.0, 2) if denom_wl > 0 else 0.0

    gross_profit = sum(float(r["net_pnl"]) for r in wins)
    gross_loss = abs(sum(float(r["net_pnl"]) for r in losses))
    if gross_loss > 0:
        profit_factor: float | None = round(gross_profit / gross_loss, 3)
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = None

    avg_win_r = sum(float(r["realized_r_multiple"]) for r in wins) / len(wins) if wins else 0.0
    avg_loss_r = abs(sum(float(r["realized_r_multiple"]) for r in losses) / len(losses)) if losses else 0.0
    p_win = (len(wins) / denom_wl) if denom_wl > 0 else 0.0
    p_loss = 1.0 - p_win if denom_wl > 0 else 0.0
    expectancy_r = round((p_win * avg_win_r) - (p_loss * avg_loss_r), 4) if denom_wl > 0 else 0.0

    net_pnl_total = round(sum(float(r["net_pnl"]) for r in actionable), 2)
    expectancy_usd = round(net_pnl_total / len(actionable), 2) if actionable else 0.0

    # Cumulative equity curve for Maximum Drawdown
    equity = initial_capital
    peak = initial_capital
    max_dd_usd = 0.0
    max_dd_pct = 0.0
    for r in actionable:
        equity += float(r["net_pnl"])
        peak = max(peak, equity)
        dd_usd = peak - equity
        dd_pct = (dd_usd / peak) * 100.0 if peak > 0 else 0.0
        max_dd_usd = max(max_dd_usd, dd_usd)
        max_dd_pct = max(max_dd_pct, dd_pct)

    return {
        "total_cases": total_cases,
        "actionable_trades": len(actionable),
        "buy_decisions": buy_count,
        "sell_decisions": sell_count,
        "hold_decisions": hold_count,
        "ambiguous_cases": ambiguous_count,
        "wins": len(wins),
        "losses": len(losses),
        "breakeven": len(breakeven),
        "win_rate_excl_breakeven_pct": win_rate_pct,
        "profit_factor": profit_factor,
        "expectancy_r": expectancy_r,
        "expectancy_usd": expectancy_usd,
        "net_pnl_usd": net_pnl_total,
        "max_drawdown_usd": round(max_dd_usd, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
    }


def fetch_joined_results(
    db: BlindLabDB,
    *,
    experiment_id: str | None = None,
    partition_name: str | None = None,
    model_id: str | None = None,
) -> list[dict[str, Any]]:
    """Query latest evaluation per decision_id with full audit metadata."""
    query = """
    SELECT
        t.test_id, t.experiment_id, t.instrument, t.timeframe,
        t.decision_time_utc, t.partition_name,
        d.decision_id, d.model_id, d.model_version, d.prompt_version,
        d.normalized_decision, d.strategy_tag, d.confidence,
        e.evaluation_id, e.evaluation_status, e.exit_reason,
        e.entry_fill_price, e.evaluated_at_utc,
        e.gross_pnl, e.net_pnl, e.realized_r_multiple, e.ambiguity_flag
    FROM decision_records d
    JOIN test_cases t ON t.test_id = d.test_id
    JOIN evaluation_records e ON e.decision_id = d.decision_id
    WHERE e.evaluation_id IN (
        SELECT e2.evaluation_id FROM evaluation_records e2
        WHERE e2.decision_id = d.decision_id
        ORDER BY e2.rowid DESC LIMIT 1
    )
    """
    params: list[Any] = []
    if experiment_id:
        query += " AND t.experiment_id = ?"
        params.append(experiment_id)
    if partition_name:
        query += " AND t.partition_name = ?"
        params.append(partition_name)
    if model_id:
        query += " AND d.model_id = ?"
        params.append(model_id)
    query += " ORDER BY t.decision_time_utc ASC"

    rows: list[dict[str, Any]] = []
    for r in db.conn.execute(query, params).fetchall():
        d = dict(r)
        d["decision"] = json.loads(d["normalized_decision"])["decision"]
        rows.append(d)
    return rows


def generate_full_report(db: BlindLabDB, experiment_id: str | None = None) -> dict[str, Any]:
    """Produce overall, partition-segmented (DEV/VAL/HOLDOUT), and strategy-segmented analytics."""
    all_rows = fetch_joined_results(db, experiment_id=experiment_id)
    partitions: dict[str, Any] = {}
    for part in ("DEV", "VAL", "HOLDOUT"):
        part_rows = [r for r in all_rows if r["partition_name"] == part]
        if part_rows:
            partitions[part] = compute_metrics_from_rows(part_rows)

    strategies: dict[str, Any] = {}
    for tag in sorted({r["strategy_tag"] for r in all_rows}):
        tag_rows = [r for r in all_rows if r["strategy_tag"] == tag]
        strategies[tag] = compute_metrics_from_rows(tag_rows)

    models: dict[str, Any] = {}
    for mid in sorted({r["model_id"] for r in all_rows}):
        m_rows = [r for r in all_rows if r["model_id"] == mid]
        models[mid] = compute_metrics_from_rows(m_rows)

    return {
        "overall": compute_metrics_from_rows(all_rows),
        "by_partition": partitions,
        "by_strategy": strategies,
        "by_model": models,
    }


def _summarize_six_columns(rows: list[dict[str, Any]], risk_per_trade_usd: float = 100.0) -> dict[str, Any]:
    actionable = [r for r in rows if r["decision"] in ("BUY", "SELL") and r.get("exit_reason") != "DATA_INVALID"]
    wins = [r for r in actionable if float(r["net_pnl"]) > 0]
    losses = [r for r in actionable if float(r["net_pnl"]) < 0]
    total_trades = len(actionable)
    total_amount_usd = round(total_trades * risk_per_trade_usd, 2)
    net_pnl = round(sum(float(r["net_pnl"]) for r in actionable), 2)
    denom = len(wins) + len(losses)
    win_rate_pct = round((len(wins) / denom) * 100.0, 1) if denom > 0 else 0.0
    gross_win = sum(float(r["net_pnl"]) for r in wins)
    gross_loss = abs(sum(float(r["net_pnl"]) for r in losses))
    if gross_loss > 0:
        pf_str = f"{gross_win / gross_loss:.2f}"
    elif gross_win > 0:
        pf_str = "INF"
    else:
        pf_str = "0.00"
    return {
        "total_amount_usd": total_amount_usd,
        "net_pnl_usd": net_pnl,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": win_rate_pct,
        "profit_loss_ratio": pf_str,
        "total_cases": len(rows),
        "hold_cases": sum(1 for r in rows if r["decision"] == "HOLD"),
    }


def compute_daily_and_alltime_table(
    db: BlindLabDB,
    *,
    date_prefix_utc: str,
    risk_per_trade_usd: float = 100.0,
) -> dict[str, dict[str, Any]]:
    """Compute Today vs All-Time 6-column summary matching the user's Arabic table layout."""
    all_rows = fetch_joined_results(db)
    today_rows = [r for r in all_rows if str(r.get("evaluated_at_utc", "")).startswith(date_prefix_utc)]
    return {
        "today": _summarize_six_columns(today_rows, risk_per_trade_usd=risk_per_trade_usd),
        "all_time": _summarize_six_columns(all_rows, risk_per_trade_usd=risk_per_trade_usd),
    }

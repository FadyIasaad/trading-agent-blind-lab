"""Daily Performance Sheet Exporter (CSV + Styled Excel .xlsx saved in repo data/)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from blind_lab.analytics import _summarize_six_columns, fetch_joined_results
from blind_lab.db import BlindLabDB


def export_daily_performance_sheets(
    db: BlindLabDB,
    *,
    csv_path: str | Path = "data/daily_performance_log.csv",
    xlsx_path: str | Path = "data/daily_performance_log.xlsx",
    risk_per_trade_usd: float = 100.0,
) -> tuple[Path, Path]:
    """Aggregate all evaluated trades by UTC date and save CSV + formatted Excel workbook."""
    all_rows = fetch_joined_results(db)

    by_date: dict[str, list[dict[str, Any]]] = {}
    for r in all_rows:
        day_str = str(r.get("evaluated_at_utc", ""))[:10] or "UNKNOWN"
        by_date.setdefault(day_str, []).append(r)

    daily_records: list[dict[str, Any]] = []
    cum_pnl = 0.0
    for day_str in sorted(by_date.keys()):
        s = _summarize_six_columns(by_date[day_str], risk_per_trade_usd=risk_per_trade_usd)
        cum_pnl = round(cum_pnl + s["net_pnl_usd"], 2)
        actionable = s["wins"] + s["losses"]
        avg_r = round(s["net_pnl_usd"] / (actionable * risk_per_trade_usd), 3) if actionable > 0 else 0.0
        daily_records.append(
            {
                "Date_UTC": day_str,
                "Total_Risked_USD": s["total_amount_usd"],
                "Net_PnL_USD": s["net_pnl_usd"],
                "Winning_Trades": s["wins"],
                "Losing_Trades": s["losses"],
                "Win_Rate_Pct": s["win_rate_pct"],
                "Profit_Loss_Ratio": s["profit_loss_ratio"],
                "Avg_R": avg_r,
                "HOLD_Cases": s["hold_cases"],
                "Cumulative_PnL_USD": cum_pnl,
            }
        )

    c_path = Path(csv_path)
    c_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "Date_UTC",
        "Total_Risked_USD",
        "Net_PnL_USD",
        "Winning_Trades",
        "Losing_Trades",
        "Win_Rate_Pct",
        "Profit_Loss_Ratio",
        "Avg_R",
        "HOLD_Cases",
        "Cumulative_PnL_USD",
    ]
    with c_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in daily_records:
            writer.writerow(rec)

    x_path = Path(xlsx_path)
    x_path.parent.mkdir(parents=True, exist_ok=True)
    _write_styled_excel(x_path, fieldnames, daily_records, all_rows)
    return c_path, x_path


def _write_styled_excel(
    xlsx_path: Path,
    daily_headers: list[str],
    daily_records: list[dict[str, Any]],
    all_rows: list[dict[str, Any]],
) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "Daily_Summary"

    header_fill = PatternFill(start_color="C84B00", end_color="C84B00", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")
    ws.append(daily_headers)
    for col_idx in range(1, len(daily_headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    for rec in daily_records:
        ws.append([rec[h] for h in daily_headers])

    for col in ws.columns:
        max_len = max(len(str(c.value or "")) for c in col)
        ws.column_dimensions[col[0].column_letter].width = max(14, max_len + 3)

    # Second sheet: Individual Actionable Trade Journal
    ws2 = wb.create_sheet("Trade_Journal")
    j_headers = [
        "Evaluated_UTC",
        "Test_ID",
        "Instrument",
        "Partition",
        "Decision",
        "Strategy",
        "Model",
        "Exit_Reason",
        "Net_PnL_USD",
        "Realized_R",
        "Ambiguous",
    ]
    ws2.append(j_headers)
    for col_idx in range(1, len(j_headers) + 1):
        cell = ws2.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    for r in all_rows:
        if r["decision"] not in ("BUY", "SELL"):
            continue
        ws2.append(
            [
                str(r.get("evaluated_at_utc", ""))[:19],
                r["test_id"],
                r["instrument"],
                r["partition_name"],
                r["decision"],
                r["strategy_tag"],
                r["model_id"],
                r["exit_reason"],
                r["net_pnl"],
                r["realized_r_multiple"],
                r["ambiguity_flag"],
            ]
        )

    for col in ws2.columns:
        max_len = max(len(str(c.value or "")) for c in col)
        ws2.column_dimensions[col[0].column_letter].width = max(14, max_len + 3)

    wb.save(xlsx_path)

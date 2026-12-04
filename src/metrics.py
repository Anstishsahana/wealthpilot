"""Performance and compliance metrics calculator for WealthPilot.

All metrics are dynamically computed from actual simulation outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from src.client_agent import ASSET_CLASSES


@dataclass(frozen=True)
class PortfolioMetricsSummary:
    """Aggregate performance, risk, and compliance KPIs across all clients."""

    total_clients: int
    total_initial_investment: float
    current_total_value: float
    overall_portfolio_return: float
    average_client_return: float
    maximum_portfolio_drawdown: float
    portfolio_volatility: float
    asset_allocation_distribution: dict[str, dict[str, float]]
    total_trades_reviewed: int
    approved_trades: int
    rejected_trades: int
    compliance_violation_count: int


def compute_max_drawdown(values: list[float] | pd.Series) -> float:
    """Compute maximum peak-to-trough drawdown as a non-negative fraction in [0, 1]."""
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return 0.0
    running_peaks = np.maximum.accumulate(arr)
    valid = running_peaks > 0.0
    drawdowns = np.zeros_like(arr, dtype=float)
    drawdowns[valid] = (arr[valid] - running_peaks[valid]) / running_peaks[valid]
    worst = float(np.min(drawdowns))
    return abs(min(0.0, worst))


def compute_annualized_volatility(monthly_returns: list[float] | pd.Series) -> float:
    """Compute annualized return volatility from monthly return observations."""
    arr = np.asarray(monthly_returns, dtype=float)
    if arr.size < 2:
        return 0.0
    return float(np.std(arr, ddof=1) * math.sqrt(12.0))


def compute_portfolio_metrics(
    monthly_history: pd.DataFrame,
    audit_log: pd.DataFrame,
    compliance_violation_count: int,
) -> PortfolioMetricsSummary:
    """Compute aggregate dashboard and performance metrics from simulation data."""
    if monthly_history.empty:
        raise ValueError("monthly_history cannot be empty when computing metrics.")

    min_month = int(monthly_history["month"].min())
    max_month = int(monthly_history["month"].max())

    initial_df = monthly_history[monthly_history["month"] == min_month]
    final_df = monthly_history[monthly_history["month"] == max_month]

    total_clients = int(final_df["client_id"].nunique())
    total_initial = float(initial_df["total_value"].sum())
    current_total = float(final_df["total_value"].sum())
    overall_return = (
        (current_total - total_initial) / total_initial if total_initial > 0.0 else 0.0
    )
    average_client_return = float(final_df["cumulative_return"].mean())

    # Aggregate AUM series across all simulated months (0..24)
    aum_by_month = (
        monthly_history.groupby("month", as_index=False)["total_value"]
        .sum()
        .sort_values("month")
    )
    aum_values = aum_by_month["total_value"].to_numpy(dtype=float)
    max_drawdown = compute_max_drawdown(aum_values)

    if len(aum_values) >= 3:
        agg_monthly_returns = np.diff(aum_values) / aum_values[:-1]
        portfolio_volatility = compute_annualized_volatility(agg_monthly_returns)
    else:
        portfolio_volatility = 0.0

    # Asset allocation distribution at final month
    allocation_dist: dict[str, dict[str, float]] = {}
    for asset in ASSET_CLASSES:
        col = f"{asset}_value"
        asset_dollars = float(final_df[col].sum())
        weight = asset_dollars / current_total if current_total > 0.0 else 0.0
        allocation_dist[asset] = {
            "value": round(asset_dollars, 2),
            "weight": float(weight),
        }

    # Trade & compliance counters from audit log
    if audit_log.empty:
        total_reviewed = 0
        approved_trades = 0
        rejected_trades = 0
    else:
        total_reviewed = int(len(audit_log))
        approved_trades = int((audit_log["status"] == "APPROVED").sum())
        rejected_trades = int((audit_log["status"] == "REJECTED").sum())

    return PortfolioMetricsSummary(
        total_clients=total_clients,
        total_initial_investment=round(total_initial, 2),
        current_total_value=round(current_total, 2),
        overall_portfolio_return=float(overall_return),
        average_client_return=float(average_client_return),
        maximum_portfolio_drawdown=float(max_drawdown),
        portfolio_volatility=float(portfolio_volatility),
        asset_allocation_distribution=allocation_dist,
        total_trades_reviewed=total_reviewed,
        approved_trades=approved_trades,
        rejected_trades=rejected_trades,
        compliance_violation_count=int(compliance_violation_count),
    )


def compute_client_summary(
    monthly_history: pd.DataFrame,
    transactions: pd.DataFrame,
    clients_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build per-client performance summary DataFrame for analytics and inspection."""
    if monthly_history.empty:
        return pd.DataFrame()

    max_month = int(monthly_history["month"].max())
    final_df = monthly_history[monthly_history["month"] == max_month].copy()

    trade_counts = (
        transactions.groupby("client_id").size().to_dict()
        if not transactions.empty
        else {}
    )

    records: list[dict[str, object]] = []
    client_meta = clients_df.set_index("client_id").to_dict(orient="index")

    for row in final_df.sort_values("client_id").to_dict(orient="records"):
        cid = str(row["client_id"])
        client_hist = monthly_history[monthly_history["client_id"] == cid].sort_values("month")
        values = client_hist["total_value"].to_numpy(dtype=float)
        rets = client_hist[client_hist["month"] > 0]["monthly_return"].to_numpy(dtype=float)
        meta = client_meta.get(cid, {})

        records.append(
            {
                "client_id": cid,
                "client_name": meta.get("client_name", cid),
                "risk_profile": meta.get("risk_profile", ""),
                "investment_objective": meta.get("investment_objective", ""),
                "max_permitted_risk": float(meta.get("max_permitted_risk", 0.0)),
                "investment_restrictions": meta.get("investment_restrictions", "none"),
                "initial_investment": float(meta.get("initial_investment", values[0])),
                "final_value": round(float(row["total_value"]), 2),
                "cumulative_return": float(row["cumulative_return"]),
                "max_drawdown": compute_max_drawdown(values),
                "realized_volatility": compute_annualized_volatility(rets),
                "equities_weight": float(row["equities_weight"]),
                "bonds_weight": float(row["bonds_weight"]),
                "cash_weight": float(row["cash_weight"]),
                "ex_ante_risk": float(row["ex_ante_risk"]),
                "executed_trades": int(trade_counts.get(cid, 0)),
            }
        )

    return pd.DataFrame(records)

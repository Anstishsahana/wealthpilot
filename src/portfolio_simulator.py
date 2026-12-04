"""Portfolio Simulator orchestrating WealthPilot's five agents over 24 months."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Mapping

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.allocation_agent import PortfolioAllocationAgent, TargetAllocation
from src.client_agent import (
    ASSET_CLASSES,
    ClientConstraints,
    ClientProfile,
    ClientProfilingAgent,
)
from src.compliance_agent import ComplianceAgent, ProposedTrade
from src.metrics import PortfolioMetricsSummary, compute_client_summary, compute_portfolio_metrics
from src.rebalancing_agent import RebalancingAgent
from src.risk_agent import (
    ASSET_ANNUAL_VOLATILITY,
    PortfolioState,
    RiskMonitoringAgent,
    compute_ex_ante_risk,
)

DEFAULT_CLIENTS_PATH = _PROJECT_ROOT / "data" / "clients.csv"
DEFAULT_MARKET_PATH = _PROJECT_ROOT / "data" / "market_returns.csv"


@dataclass
class SimulationResult:
    """Complete output artifacts and metrics from a WealthPilot simulation run."""

    profiles: dict[str, ClientProfile]
    constraints: dict[str, ClientConstraints]
    target_allocations: dict[str, TargetAllocation]
    portfolios: dict[str, PortfolioState]
    clients_df: pd.DataFrame
    market_returns_df: pd.DataFrame
    monthly_history: pd.DataFrame
    transactions: pd.DataFrame
    audit_log: pd.DataFrame
    client_summary: pd.DataFrame
    metrics: PortfolioMetricsSummary
    compliance_violations: list[str]
    compliance_agent: ComplianceAgent


def generate_synthetic_market_returns(
    months: int = 24,
    seed: int = 42,
    stress_multiplier: float = 1.0,
) -> pd.DataFrame:
    """Deterministically generate synthetic monthly asset returns for equities, bonds, and cash."""
    if months <= 0:
        raise ValueError(f"months must be positive, got {months}.")
    if stress_multiplier <= 0.0:
        raise ValueError(f"stress_multiplier must be positive, got {stress_multiplier}.")

    rng = np.random.default_rng(seed)
    means = np.array([0.0080, 0.0040, 0.0020], dtype=float)
    monthly_stds = np.array(
        [
            (ASSET_ANNUAL_VOLATILITY["equities"] / np.sqrt(12.0)) * stress_multiplier,
            (ASSET_ANNUAL_VOLATILITY["bonds"] / np.sqrt(12.0)) * stress_multiplier,
            ASSET_ANNUAL_VOLATILITY["cash"] / np.sqrt(12.0),
        ],
        dtype=float,
    )
    corr = np.array(
        [
            [1.00, 0.15, 0.00],
            [0.15, 1.00, 0.05],
            [0.00, 0.05, 1.00],
        ],
        dtype=float,
    )
    cov = np.outer(monthly_stds, monthly_stds) * corr
    draws = rng.multivariate_normal(mean=means, cov=cov, size=months)

    rows: list[dict[str, object]] = []
    start_year, start_month = 2025, 1
    for idx in range(months):
        month_num = idx + 1
        year = start_year + (start_month - 1 + idx) // 12
        cal_month = (start_month - 1 + idx) % 12 + 1
        eq_ret = max(-0.35, min(0.35, float(draws[idx, 0])))
        bd_ret = max(-0.15, min(0.15, float(draws[idx, 1])))
        cash_ret = max(0.0005, min(0.01, float(draws[idx, 2])))
        rows.append(
            {
                "month": month_num,
                "period": f"{year:04d}-{cal_month:02d}",
                "equities": round(eq_ret, 6),
                "bonds": round(bd_ret, 6),
                "cash": round(cash_ret, 6),
            }
        )
    return pd.DataFrame(rows)


def load_market_returns(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate monthly market return dataset from CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Market returns dataset not found: {path}")

    df = pd.read_csv(path)
    required = ("month", "equities", "bonds", "cash")
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Market returns CSV missing required columns: {missing}")

    df = df.sort_values("month").reset_index(drop=True)
    for asset in ASSET_CLASSES:
        if df[asset].isna().any():
            raise ValueError(f"Market returns contain NaN values in '{asset}'.")
        if (df[asset] <= -1.0).any():
            raise ValueError(
                f"Invalid monthly return <= -100% detected in '{asset}', which would yield non-positive values."
            )
    return df


class PortfolioSimulator:
    """Coordinates all five agents across Month 0 allocation and 24 monthly cycles."""

    def __init__(
        self,
        profiling_agent: ClientProfilingAgent | None = None,
        allocation_agent: PortfolioAllocationAgent | None = None,
        risk_agent: RiskMonitoringAgent | None = None,
        rebalancing_agent: RebalancingAgent | None = None,
        compliance_agent: ComplianceAgent | None = None,
    ) -> None:
        self.profiling_agent = profiling_agent or ClientProfilingAgent()
        self.allocation_agent = allocation_agent or PortfolioAllocationAgent()
        self.risk_agent = risk_agent or RiskMonitoringAgent()
        self.rebalancing_agent = rebalancing_agent or RebalancingAgent()
        self.compliance_agent = compliance_agent or ComplianceAgent()

    def run_simulation(
        self,
        clients_csv: str | Path = DEFAULT_CLIENTS_PATH,
        market_csv: str | Path | None = DEFAULT_MARKET_PATH,
        months: int = 24,
        seed: int = 42,
        stress_multiplier: float = 1.0,
    ) -> SimulationResult:
        """Run full multi-agent portfolio simulation over `months` months."""
        # Reset compliance agent per simulation run so audit logs stay scoped cleanly.
        self.compliance_agent = ComplianceAgent()

        profiles_list = self.profiling_agent.load_clients(clients_csv)
        clients_df = pd.read_csv(clients_csv, dtype={"investment_restrictions": str})
        clients_df["investment_restrictions"] = (
            clients_df["investment_restrictions"].fillna("none").replace("", "none")
        )

        if market_csv is not None and stress_multiplier == 1.0 and seed == 42 and months == 24:
            market_df = load_market_returns(market_csv)
        else:
            market_df = generate_synthetic_market_returns(
                months=months, seed=seed, stress_multiplier=stress_multiplier
            )

        if len(market_df) < months:
            raise ValueError(
                f"Market dataset has {len(market_df)} months, expected at least {months}."
            )
        market_df = market_df.iloc[:months].copy()

        profiles = {p.client_id: p for p in profiles_list}
        constraints = self.profiling_agent.profile_clients(profiles_list)
        targets: dict[str, TargetAllocation] = {}
        portfolios: dict[str, PortfolioState] = {}

        history_rows: list[dict[str, object]] = []
        transaction_rows: list[dict[str, object]] = []
        compliance_violations: list[str] = []

        # Month 0: Initial allocation routed strictly through ComplianceAgent.
        for profile in profiles_list:
            cid = profile.client_id
            c_constraints = constraints[cid]
            target = self.allocation_agent.allocate(profile, c_constraints)
            targets[cid] = target

            portfolio = PortfolioState(
                client_id=cid,
                holdings={"equities": 0.0, "bonds": 0.0, "cash": float(profile.initial_investment)},
                initial_investment=float(profile.initial_investment),
                monthly_returns=[],
                value_history=[float(profile.initial_investment)],
            )

            for asset in ("equities", "bonds"):
                target_dollars = round(float(profile.initial_investment) * target.weights[asset], 2)
                if target_dollars <= 0.0:
                    continue
                trade = ProposedTrade(
                    client_id=cid,
                    action="BUY",
                    asset=asset,
                    amount=target_dollars,
                    month=0,
                    reason="Initial portfolio allocation",
                )
                decision, executed = self.compliance_agent.execute_trade(
                    portfolio, trade, c_constraints
                )
                if executed:
                    transaction_rows.append(
                        {
                            "audit_id": decision.audit_id,
                            "client_id": cid,
                            "month": 0,
                            "action": trade.action,
                            "asset": trade.asset,
                            "amount": trade.amount,
                            "reason": trade.reason,
                        }
                    )
                else:
                    compliance_violations.append(
                        f"Month 0 initial trade rejected for {cid}: {decision.reason}"
                    )

            portfolios[cid] = portfolio
            self._verify_invariants(
                portfolio=portfolio,
                constraints=c_constraints,
                month=0,
                violations=compliance_violations,
            )
            history_rows.append(
                self._snapshot_row(
                    portfolio=portfolio,
                    month=0,
                    monthly_return=0.0,
                    rebalanced=False,
                    ex_ante_risk=compute_ex_ante_risk(portfolio.weights),
                )
            )

        # Months 1..N: Market returns -> Risk monitoring -> Rebalancing -> Compliance execution.
        for m_row in market_df.to_dict(orient="records"):
            month = int(m_row["month"])
            returns = {asset: float(m_row[asset]) for asset in ASSET_CLASSES}
            self._validate_month_returns(returns, month)

            for cid, portfolio in portfolios.items():
                c_constraints = constraints[cid]
                target = targets[cid]

                pre_value = portfolio.total_value
                for asset in ASSET_CLASSES:
                    portfolio.holdings[asset] = max(
                        0.0, portfolio.holdings[asset] * (1.0 + returns[asset])
                    )

                post_return_value = portfolio.total_value
                if post_return_value <= 0.0:
                    raise ValueError(
                        f"Portfolio value became non-positive for {cid} in month {month}."
                    )

                monthly_ret = (post_return_value - pre_value) / pre_value
                portfolio.monthly_returns.append(monthly_ret)
                portfolio.value_history.append(post_return_value)

                assessment = self.risk_agent.assess_portfolio(
                    portfolio=portfolio,
                    target_weights=target.weights,
                    constraints=c_constraints,
                    month=month,
                    monthly_return=monthly_ret,
                )

                rebalanced = False
                if assessment.needs_rebalance:
                    proposed_trades = self.rebalancing_agent.propose_trades(
                        portfolio=portfolio,
                        target=target,
                        constraints=c_constraints,
                        assessment=assessment,
                        month=month,
                    )
                    for trade in proposed_trades:
                        decision, executed = self.compliance_agent.execute_trade(
                            portfolio, trade, c_constraints
                        )
                        if executed:
                            rebalanced = True
                            transaction_rows.append(
                                {
                                    "audit_id": decision.audit_id,
                                    "client_id": cid,
                                    "month": month,
                                    "action": trade.action,
                                    "asset": trade.asset,
                                    "amount": trade.amount,
                                    "reason": trade.reason,
                                }
                            )

                self._verify_invariants(
                    portfolio=portfolio,
                    constraints=c_constraints,
                    month=month,
                    violations=compliance_violations,
                )
                history_rows.append(
                    self._snapshot_row(
                        portfolio=portfolio,
                        month=month,
                        monthly_return=monthly_ret,
                        rebalanced=rebalanced,
                        ex_ante_risk=compute_ex_ante_risk(portfolio.weights),
                    )
                )

        monthly_history_df = pd.DataFrame(history_rows)
        transactions_df = (
            pd.DataFrame(transaction_rows)
            if transaction_rows
            else pd.DataFrame(
                columns=["audit_id", "client_id", "month", "action", "asset", "amount", "reason"]
            )
        )
        audit_df = self.compliance_agent.audit_log_dataframe()

        # Verify every executed transaction has a matching APPROVED audit log record.
        if not transactions_df.empty:
            approved_ids = set(
                audit_df[audit_df["status"] == "APPROVED"]["audit_id"].astype(str)
            )
            for audit_id in transactions_df["audit_id"].astype(str):
                if audit_id not in approved_ids:
                    compliance_violations.append(
                        f"Executed transaction {audit_id} lacks APPROVED compliance audit entry."
                    )

        summary_metrics = compute_portfolio_metrics(
            monthly_history=monthly_history_df,
            audit_log=audit_df,
            compliance_violation_count=len(compliance_violations),
        )
        client_summary_df = compute_client_summary(
            monthly_history=monthly_history_df,
            transactions=transactions_df,
            clients_df=clients_df,
        )

        return SimulationResult(
            profiles=profiles,
            constraints=constraints,
            target_allocations=targets,
            portfolios=portfolios,
            clients_df=clients_df,
            market_returns_df=market_df,
            monthly_history=monthly_history_df,
            transactions=transactions_df,
            audit_log=audit_df,
            client_summary=client_summary_df,
            metrics=summary_metrics,
            compliance_violations=compliance_violations,
            compliance_agent=self.compliance_agent,
        )

    @staticmethod
    def _validate_month_returns(returns: Mapping[str, float], month: int) -> None:
        for asset in ASSET_CLASSES:
            r = float(returns[asset])
            if not np.isfinite(r) or r <= -1.0:
                raise ValueError(
                    f"Invalid market return for '{asset}' in month {month}: {r}."
                )

    @staticmethod
    def _verify_invariants(
        portfolio: PortfolioState,
        constraints: ClientConstraints,
        month: int,
        violations: list[str],
    ) -> None:
        cid = portfolio.client_id
        for asset in ASSET_CLASSES:
            if portfolio.holdings[asset] < -1e-6:
                violations.append(
                    f"Month {month} {cid}: negative holding in {asset} ({portfolio.holdings[asset]:.4f})."
                )
        total = portfolio.total_value
        if total <= 0.0:
            violations.append(f"Month {month} {cid}: non-positive total value ({total:.4f}).")
            return

        weights = portfolio.weights
        if abs(sum(weights.values()) - 1.0) > 1e-5:
            violations.append(
                f"Month {month} {cid}: weights sum to {sum(weights.values()):.6f} != 1.0."
            )
        for prohibited in constraints.prohibited_assets:
            if portfolio.holdings.get(prohibited, 0.0) > 1e-5:
                violations.append(
                    f"Month {month} {cid}: prohibited asset '{prohibited}' held."
                )
        if weights["equities"] > constraints.max_equity + 1e-4:
            violations.append(
                f"Month {month} {cid}: equities weight {weights['equities']:.2%} > max {constraints.max_equity:.2%}."
            )
        if weights["bonds"] > constraints.max_bonds + 1e-4:
            violations.append(
                f"Month {month} {cid}: bonds weight {weights['bonds']:.2%} > max {constraints.max_bonds:.2%}."
            )
        if weights["cash"] < constraints.min_cash - 1e-4:
            violations.append(
                f"Month {month} {cid}: cash weight {weights['cash']:.2%} < min {constraints.min_cash:.2%}."
            )
        risk = compute_ex_ante_risk(weights)
        if risk > constraints.max_permitted_risk + 1e-4:
            violations.append(
                f"Month {month} {cid}: ex-ante risk {risk:.2%} > max {constraints.max_permitted_risk:.2%}."
            )

    @staticmethod
    def _snapshot_row(
        portfolio: PortfolioState,
        month: int,
        monthly_return: float,
        rebalanced: bool,
        ex_ante_risk: float,
    ) -> dict[str, object]:
        total = portfolio.total_value
        weights = portfolio.weights
        cum_ret = (total - portfolio.initial_investment) / portfolio.initial_investment
        return {
            "month": month,
            "client_id": portfolio.client_id,
            "equities_value": round(portfolio.holdings["equities"], 2),
            "bonds_value": round(portfolio.holdings["bonds"], 2),
            "cash_value": round(portfolio.holdings["cash"], 2),
            "total_value": round(total, 2),
            "monthly_return": float(monthly_return),
            "cumulative_return": float(cum_ret),
            "equities_weight": float(weights["equities"]),
            "bonds_weight": float(weights["bonds"]),
            "cash_weight": float(weights["cash"]),
            "ex_ante_risk": float(ex_ante_risk),
            "rebalanced": bool(rebalanced),
        }


if __name__ == "__main__":
    sim = PortfolioSimulator()
    result = sim.run_simulation()
    print(f"Clients simulated: {result.metrics.total_clients}")
    print(f"Initial AUM: ${result.metrics.total_initial_investment:,.2f}")
    print(f"Final AUM:   ${result.metrics.current_total_value:,.2f}")
    print(f"Return:      {result.metrics.overall_portfolio_return:.2%}")
    print(f"Approved:    {result.metrics.approved_trades}")
    print(f"Rejected:    {result.metrics.rejected_trades}")
    print(f"Violations:  {result.metrics.compliance_violation_count}")

"""Rebalancing Agent for WealthPilot.

Generates monthly rebalancing trades when RiskMonitoringAgent detects drift or
limit pressure, suppresses unnecessary small trades, and respects compliance rules.
"""

from __future__ import annotations

from src.allocation_agent import TargetAllocation
from src.client_agent import ClientConstraints
from src.compliance_agent import ProposedTrade
from src.risk_agent import PortfolioState, RiskAssessment


class RebalancingAgent:
    """Computes minimal, compliant monthly rebalancing trades."""

    def __init__(self, min_trade_amount: float = 50.0) -> None:
        if min_trade_amount < 0.0:
            raise ValueError("min_trade_amount cannot be negative.")
        self.min_trade_amount = float(min_trade_amount)

    def propose_trades(
        self,
        portfolio: PortfolioState,
        target: TargetAllocation,
        constraints: ClientConstraints,
        assessment: RiskAssessment,
        month: int,
    ) -> list[ProposedTrade]:
        """Propose sell-first, buy-second trades to restore target allocation."""
        if not assessment.needs_rebalance:
            return []

        total_value = portfolio.total_value
        if total_value <= 0.0:
            return []

        sells: list[ProposedTrade] = []
        buys: list[ProposedTrade] = []
        urgent = assessment.risk_limit_exceeded or assessment.bounds_exceeded

        projected_cash = float(portfolio.holdings["cash"])

        # 1. Generate SELL trades first to trim overweight/prohibited holdings and raise cash.
        for asset in ("equities", "bonds"):
            current_val = float(portfolio.holdings[asset])
            target_val = (
                0.0
                if asset in constraints.prohibited_assets
                else total_value * target.weights[asset]
            )
            excess = current_val - target_val
            if excess > 0.0 and (excess >= self.min_trade_amount or urgent):
                sell_amt = round(min(excess, current_val), 2)
                if sell_amt >= 0.01:
                    sells.append(
                        ProposedTrade(
                            client_id=portfolio.client_id,
                            action="SELL",
                            asset=asset,
                            amount=sell_amt,
                            month=month,
                            reason="; ".join(assessment.reasons),
                        )
                    )
                    projected_cash += sell_amt

        # Respect minimum cash requirement when funding subsequent BUY trades.
        min_cash_dollars = total_value * constraints.min_cash
        deployable_cash = max(0.0, projected_cash - min_cash_dollars)

        # 2. Generate BUY trades second for underweight allowed assets using deployable cash.
        for asset in ("equities", "bonds"):
            if asset in constraints.prohibited_assets:
                continue
            current_val = float(portfolio.holdings[asset])
            target_val = total_value * target.weights[asset]
            deficit = target_val - current_val
            if deficit > 0.0 and (deficit >= self.min_trade_amount or urgent):
                buy_amt = round(min(deficit, deployable_cash), 2)
                if buy_amt >= 0.01:
                    buys.append(
                        ProposedTrade(
                            client_id=portfolio.client_id,
                            action="BUY",
                            asset=asset,
                            amount=buy_amt,
                            month=month,
                            reason="; ".join(assessment.reasons),
                        )
                    )
                    deployable_cash = max(0.0, deployable_cash - buy_amt)

        return sells + buys

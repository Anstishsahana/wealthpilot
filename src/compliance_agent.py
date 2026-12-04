"""Compliance Agent for WealthPilot.

Centralized pre-trade compliance gatekeeper with final authority to approve or
reject every proposed trade and maintain an immutable audit log.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math

import pandas as pd

from src.client_agent import ASSET_CLASSES, ClientConstraints
from src.risk_agent import PortfolioState, compute_ex_ante_risk


@dataclass(frozen=True)
class ProposedTrade:
    """Trade request submitted to ComplianceAgent prior to execution."""

    client_id: str
    action: str
    asset: str
    amount: float
    month: int
    reason: str = ""


@dataclass(frozen=True)
class ComplianceDecision:
    """Pre-trade compliance review outcome returned by validate_trade()."""

    audit_id: str
    client_id: str
    approved: bool
    reason: str
    post_trade_risk: float | None = None
    post_trade_weights: dict[str, float] | None = None


@dataclass(frozen=True)
class ComplianceAuditEntry:
    """Structured compliance audit trail record."""

    audit_id: str
    client_id: str
    month: int
    timestamp: str
    action: str
    asset: str
    amount: float
    proposed_trade: str
    status: str
    reason: str
    post_trade_risk: float
    violation_prevented: bool


class ComplianceAgent:
    """Enforces all pre-trade compliance invariants and authorizes executions."""

    def __init__(self) -> None:
        self._audit_log: list[ComplianceAuditEntry] = []
        self._approved_tokens: set[str] = set()
        self._counter: int = 0

    @property
    def audit_log(self) -> list[ComplianceAuditEntry]:
        """Return a copy of all logged compliance review entries."""
        return list(self._audit_log)

    def audit_log_dataframe(self) -> pd.DataFrame:
        """Return the compliance audit log as a Pandas DataFrame."""
        columns = [
            "audit_id",
            "client_id",
            "month",
            "timestamp",
            "action",
            "asset",
            "amount",
            "proposed_trade",
            "status",
            "reason",
            "post_trade_risk",
            "violation_prevented",
        ]
        if not self._audit_log:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame([entry.__dict__ for entry in self._audit_log], columns=columns)

    def validate_trade(
        self,
        portfolio: PortfolioState,
        trade: ProposedTrade,
        constraints: ClientConstraints,
    ) -> ComplianceDecision:
        """Centralized pre-trade validation function. Does NOT mutate portfolio."""
        self._counter += 1
        audit_id = f"AUD-{self._counter:05d}"
        action = str(trade.action).strip().upper()
        asset = str(trade.asset).strip().lower()

        def reject(reason: str, post_risk: float | None = None) -> ComplianceDecision:
            current_risk = (
                post_risk
                if post_risk is not None
                else self._safe_current_risk(portfolio)
            )
            self._record_entry(
                audit_id=audit_id,
                trade=trade,
                action=action,
                asset=asset,
                status="REJECTED",
                reason=reason,
                post_trade_risk=current_risk,
                violation_prevented=True,
            )
            return ComplianceDecision(
                audit_id=audit_id,
                client_id=trade.client_id,
                approved=False,
                reason=reason,
                post_trade_risk=current_risk,
                post_trade_weights=None,
            )

        # 1. Identity consistency checks
        if trade.client_id != portfolio.client_id or trade.client_id != constraints.client_id:
            return reject(
                f"Client ID mismatch: trade={trade.client_id}, portfolio={portfolio.client_id}, constraints={constraints.client_id}"
            )

        # 2. Trade action & finite positive amount validation
        if action not in ("BUY", "SELL"):
            return reject(f"Invalid trade action '{trade.action}'; expected BUY or SELL.")

        try:
            amount = float(trade.amount)
        except (TypeError, ValueError):
            return reject(f"Invalid trade amount '{trade.amount}'.")

        if not math.isfinite(amount) or amount <= 0.0:
            return reject(f"Trade amount must be a positive finite number, got {trade.amount}.")

        # 3. Asset class & prohibited asset validation
        if asset not in ASSET_CLASSES:
            return reject(f"Prohibited or unsupported asset class '{trade.asset}'.")

        if asset in constraints.prohibited_assets:
            return reject(
                f"Prohibited asset '{asset}' cannot be traded under client restrictions."
            )

        if asset == "cash":
            return reject(
                "Cash is the settlement asset; buy or sell equities/bonds instead."
            )

        # 4. Simulate post-trade holdings on a copy (prevents negative balances/shorting)
        post_holdings = {k: float(portfolio.holdings.get(k, 0.0)) for k in ASSET_CLASSES}
        if action == "BUY":
            if post_holdings["cash"] + 1e-6 < amount:
                return reject(
                    f"Insufficient cash balance (${post_holdings['cash']:,.2f}) for BUY of ${amount:,.2f}."
                )
            post_holdings["cash"] = max(0.0, post_holdings["cash"] - amount)
            post_holdings[asset] += amount
        else:  # SELL
            if post_holdings[asset] + 1e-6 < amount:
                return reject(
                    f"Insufficient {asset} holding (${post_holdings[asset]:,.2f}) for SELL of ${amount:,.2f}."
                )
            post_holdings[asset] = max(0.0, post_holdings[asset] - amount)
            post_holdings["cash"] += amount

        # 5. Non-negative portfolio value invariant
        if any(val < -1e-9 for val in post_holdings.values()):
            return reject("Post-trade holdings cannot contain negative asset balances.")

        post_total = sum(post_holdings.values())
        if post_total <= 0.0:
            return reject("Post-trade total portfolio value must remain strictly positive.")

        # 6. Allocation sums to 100% and prohibited holdings stay 0
        post_weights = {k: post_holdings[k] / post_total for k in ASSET_CLASSES}
        if abs(sum(post_weights.values()) - 1.0) > 1e-6:
            return reject("Post-trade asset allocation fails 100% summation invariant.")

        for prohibited in constraints.prohibited_assets:
            if post_holdings.get(prohibited, 0.0) > 1e-6:
                return reject(f"Post-trade holding violates prohibition on '{prohibited}'.")

        # 7. Asset allocation limits enforcement
        if post_weights["equities"] > constraints.max_equity + 1e-6:
            return reject(
                f"Post-trade equities weight {post_weights['equities']:.2%} exceeds max limit {constraints.max_equity:.2%}."
            )
        if post_weights["bonds"] > constraints.max_bonds + 1e-6:
            return reject(
                f"Post-trade bonds weight {post_weights['bonds']:.2%} exceeds max limit {constraints.max_bonds:.2%}."
            )
        if post_weights["cash"] < constraints.min_cash - 1e-6:
            return reject(
                f"Post-trade cash weight {post_weights['cash']:.2%} falls below min limit {constraints.min_cash:.2%}."
            )

        # 8. Risk limit enforcement
        post_risk = compute_ex_ante_risk(post_weights)
        if post_risk > constraints.max_permitted_risk + 1e-6:
            return reject(
                f"Post-trade ex-ante risk {post_risk:.2%} exceeds max permitted risk {constraints.max_permitted_risk:.2%}.",
                post_risk=post_risk,
            )

        # Approved!
        self._approved_tokens.add(audit_id)
        approval_reason = (
            f"Approved ({trade.reason})" if trade.reason else "Approved: satisfies all compliance rules"
        )
        self._record_entry(
            audit_id=audit_id,
            trade=trade,
            action=action,
            asset=asset,
            status="APPROVED",
            reason=approval_reason,
            post_trade_risk=post_risk,
            violation_prevented=False,
        )
        return ComplianceDecision(
            audit_id=audit_id,
            client_id=trade.client_id,
            approved=True,
            reason=approval_reason,
            post_trade_risk=post_risk,
            post_trade_weights=post_weights,
        )

    def execute_trade(
        self,
        portfolio: PortfolioState,
        trade: ProposedTrade,
        constraints: ClientConstraints,
    ) -> tuple[ComplianceDecision, bool]:
        """Validate trade via compliance and mutate portfolio ONLY if approved."""
        decision = self.validate_trade(portfolio, trade, constraints)
        if not decision.approved or decision.audit_id not in self._approved_tokens:
            return decision, False

        # Consume single-use authorization token and apply validated mutation.
        self._approved_tokens.remove(decision.audit_id)
        action = trade.action.strip().upper()
        asset = trade.asset.strip().lower()
        amount = float(trade.amount)

        if action == "BUY":
            portfolio.holdings["cash"] = max(0.0, portfolio.holdings["cash"] - amount)
            portfolio.holdings[asset] += amount
        else:
            portfolio.holdings[asset] = max(0.0, portfolio.holdings[asset] - amount)
            portfolio.holdings["cash"] += amount

        return decision, True

    @staticmethod
    def _safe_current_risk(portfolio: PortfolioState) -> float:
        try:
            return compute_ex_ante_risk(portfolio.weights)
        except ValueError:
            return 0.0

    def _record_entry(
        self,
        audit_id: str,
        trade: ProposedTrade,
        action: str,
        asset: str,
        status: str,
        reason: str,
        post_trade_risk: float,
        violation_prevented: bool,
    ) -> None:
        safe_amount = float(trade.amount) if isinstance(trade.amount, (int, float)) and math.isfinite(trade.amount) else 0.0
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        proposed_str = f"{action} {asset} ${safe_amount:,.2f}"
        self._audit_log.append(
            ComplianceAuditEntry(
                audit_id=audit_id,
                client_id=trade.client_id,
                month=int(trade.month),
                timestamp=timestamp,
                action=action,
                asset=asset,
                amount=round(safe_amount, 2),
                proposed_trade=proposed_str,
                status=status,
                reason=reason,
                post_trade_risk=round(float(post_trade_risk), 6),
                violation_prevented=violation_prevented,
            )
        )

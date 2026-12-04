"""Risk Monitoring Agent for WealthPilot.

Computes ex-ante portfolio volatility, tracks realized returns and drawdowns,
checks risk and allocation limits, and flags portfolios needing rebalancing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping

import numpy as np

from src.client_agent import ASSET_CLASSES, ClientConstraints

# Annualized asset volatility assumptions for synthetic portfolio risk modeling.
ASSET_ANNUAL_VOLATILITY: dict[str, float] = {
    "equities": 0.16,
    "bonds": 0.055,
    "cash": 0.005,
}

# Symmetric correlation matrix aligned with ASSET_CLASSES = ("equities", "bonds", "cash").
_CORRELATION_MATRIX = np.array(
    [
        [1.00, 0.15, 0.00],
        [0.15, 1.00, 0.05],
        [0.00, 0.05, 1.00],
    ],
    dtype=float,
)

_VOL_VECTOR = np.array(
    [ASSET_ANNUAL_VOLATILITY[asset] for asset in ASSET_CLASSES],
    dtype=float,
)
ANNUAL_COVARIANCE_MATRIX: np.ndarray = np.outer(_VOL_VECTOR, _VOL_VECTOR) * _CORRELATION_MATRIX


def compute_ex_ante_risk(weights: Mapping[str, float]) -> float:
    """Compute annualized ex-ante portfolio volatility sqrt(w^T * Sigma * w)."""
    w = np.array([float(weights.get(asset, 0.0)) for asset in ASSET_CLASSES], dtype=float)
    if np.any(~np.isfinite(w)) or np.any(w < -1e-9):
        raise ValueError(f"Portfolio weights must be finite and non-negative, got {dict(weights)}.")
    variance = float(w @ ANNUAL_COVARIANCE_MATRIX @ w)
    return math.sqrt(max(0.0, variance))


@dataclass
class PortfolioState:
    """Mutable live portfolio holdings and return tracking for one client."""

    client_id: str
    holdings: dict[str, float]
    initial_investment: float
    monthly_returns: list[float] = field(default_factory=list)
    value_history: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        for asset in ASSET_CLASSES:
            self.holdings.setdefault(asset, 0.0)
        if not self.value_history:
            self.value_history = [self.total_value]

    @property
    def total_value(self) -> float:
        """Total dollar value across all held asset classes."""
        return float(sum(self.holdings[asset] for asset in ASSET_CLASSES))

    @property
    def weights(self) -> dict[str, float]:
        """Current asset weights summing to 1.0."""
        total = self.total_value
        if total <= 0.0:
            raise ValueError(
                f"Portfolio total value must be positive for {self.client_id}, got {total}."
            )
        return {asset: float(self.holdings[asset]) / total for asset in ASSET_CLASSES}

    def copy(self) -> PortfolioState:
        """Return a deep copy of portfolio state without mutating the original."""
        return PortfolioState(
            client_id=self.client_id,
            holdings={asset: float(self.holdings[asset]) for asset in ASSET_CLASSES},
            initial_investment=float(self.initial_investment),
            monthly_returns=list(self.monthly_returns),
            value_history=list(self.value_history),
        )


@dataclass(frozen=True)
class RiskAssessment:
    """Monthly risk and drift diagnostic emitted by RiskMonitoringAgent."""

    client_id: str
    month: int
    monthly_return: float
    cumulative_return: float
    current_weights: dict[str, float]
    drift_by_asset: dict[str, float]
    max_abs_drift: float
    ex_ante_risk: float
    realized_volatility: float
    current_drawdown: float
    risk_limit_exceeded: bool
    bounds_exceeded: bool
    needs_rebalance: bool
    reasons: tuple[str, ...]


class RiskMonitoringAgent:
    """Evaluates monthly portfolio performance, drift, and constraint compliance."""

    BOUND_BUFFER: float = 0.005

    def assess_portfolio(
        self,
        portfolio: PortfolioState,
        target_weights: Mapping[str, float],
        constraints: ClientConstraints,
        month: int,
        monthly_return: float,
    ) -> RiskAssessment:
        """Analyze portfolio risk metrics and decide whether rebalancing is required."""
        current_weights = portfolio.weights
        drift_by_asset = {
            asset: current_weights[asset] - float(target_weights.get(asset, 0.0))
            for asset in ASSET_CLASSES
        }
        max_abs_drift = max(abs(val) for val in drift_by_asset.values())
        ex_ante_risk = compute_ex_ante_risk(current_weights)

        if len(portfolio.monthly_returns) >= 2:
            realized_volatility = float(np.std(portfolio.monthly_returns, ddof=1) * math.sqrt(12.0))
        else:
            realized_volatility = 0.0

        peak = max(portfolio.value_history) if portfolio.value_history else portfolio.total_value
        current_drawdown = (
            (portfolio.total_value - peak) / peak if peak > 0.0 else 0.0
        )
        cumulative_return = (
            (portfolio.total_value - portfolio.initial_investment) / portfolio.initial_investment
        )

        reasons: list[str] = []
        risk_limit_exceeded = ex_ante_risk > constraints.max_permitted_risk + 1e-9
        if risk_limit_exceeded:
            reasons.append(
                f"Ex-ante risk {ex_ante_risk:.2%} exceeds limit {constraints.max_permitted_risk:.2%}"
            )

        bounds_exceeded = False
        near_bounds = False

        if current_weights["equities"] > constraints.max_equity + 1e-9:
            bounds_exceeded = True
            reasons.append(
                f"Equities weight {current_weights['equities']:.2%} exceeds max {constraints.max_equity:.2%}"
            )
        elif (
            "equities" not in constraints.prohibited_assets
            and constraints.max_equity > 0.0
            and current_weights["equities"] > constraints.max_equity - self.BOUND_BUFFER
        ):
            near_bounds = True
            reasons.append("Equities approaching upper allocation limit")

        if current_weights["bonds"] > constraints.max_bonds + 1e-9:
            bounds_exceeded = True
            reasons.append(
                f"Bonds weight {current_weights['bonds']:.2%} exceeds max {constraints.max_bonds:.2%}"
            )
        elif (
            "bonds" not in constraints.prohibited_assets
            and constraints.max_bonds > 0.0
            and current_weights["bonds"] > constraints.max_bonds - self.BOUND_BUFFER
        ):
            near_bounds = True
            reasons.append("Bonds approaching upper allocation limit")

        if current_weights["cash"] < constraints.min_cash - 1e-9:
            bounds_exceeded = True
            reasons.append(
                f"Cash weight {current_weights['cash']:.2%} below min {constraints.min_cash:.2%}"
            )
        elif current_weights["cash"] < constraints.min_cash + self.BOUND_BUFFER:
            near_bounds = True
            reasons.append("Cash approaching minimum allocation floor")

        for prohibited in constraints.prohibited_assets:
            if portfolio.holdings.get(prohibited, 0.0) > 1e-6:
                bounds_exceeded = True
                reasons.append(f"Prohibited asset '{prohibited}' has non-zero holding")

        drift_exceeded = max_abs_drift > constraints.drift_tolerance + 1e-9
        if drift_exceeded:
            reasons.append(
                f"Max weight drift {max_abs_drift:.2%} exceeds tolerance {constraints.drift_tolerance:.2%}"
            )

        needs_rebalance = risk_limit_exceeded or bounds_exceeded or near_bounds or drift_exceeded
        if not reasons:
            reasons.append("Within target drift tolerance and risk bounds")

        return RiskAssessment(
            client_id=portfolio.client_id,
            month=month,
            monthly_return=float(monthly_return),
            cumulative_return=float(cumulative_return),
            current_weights=current_weights,
            drift_by_asset=drift_by_asset,
            max_abs_drift=float(max_abs_drift),
            ex_ante_risk=float(ex_ante_risk),
            realized_volatility=float(realized_volatility),
            current_drawdown=float(current_drawdown),
            risk_limit_exceeded=risk_limit_exceeded,
            bounds_exceeded=bounds_exceeded,
            needs_rebalance=needs_rebalance,
            reasons=tuple(reasons),
        )

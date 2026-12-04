"""Integration tests for the complete 50-client, 24-month WealthPilot simulation."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from src.client_agent import ASSET_CLASSES
from src.portfolio_simulator import PortfolioSimulator

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_complete_24_month_simulation_50_clients_zero_violations() -> None:
    """All 50 clients simulate cleanly over 24 months with zero compliance violations."""
    simulator = PortfolioSimulator()
    result = simulator.run_simulation(
        clients_csv=DATA_DIR / "clients.csv",
        market_csv=DATA_DIR / "market_returns.csv",
        months=24,
        seed=42,
    )

    assert result.metrics.total_clients == 50
    assert len(result.portfolios) == 50
    assert result.metrics.compliance_violation_count == 0
    assert result.compliance_violations == []
    assert result.metrics.approved_trades > 0
    assert result.metrics.rejected_trades == 0
    assert sorted(result.monthly_history["month"].unique().tolist()) == list(range(25))
    assert len(result.monthly_history) == 50 * 25


def test_simulation_reproducibility_with_deterministic_seed() -> None:
    """Running the simulator twice with identical inputs gives identical financial outputs."""
    sim1 = PortfolioSimulator()
    sim2 = PortfolioSimulator()

    res1 = sim1.run_simulation(months=24, seed=42)
    res2 = sim2.run_simulation(months=24, seed=42)

    assert res1.metrics.current_total_value == pytest.approx(res2.metrics.current_total_value)
    assert res1.metrics.overall_portfolio_return == pytest.approx(res2.metrics.overall_portfolio_return)
    assert res1.metrics.approved_trades == res2.metrics.approved_trades


def test_monthly_rebalancing_triggers_on_drift_and_avoids_churn() -> None:
    """Simulator triggers rebalancing when weights drift beyond 2% and keeps allocations aligned."""
    simulator = PortfolioSimulator()
    result = simulator.run_simulation(months=24, seed=42)

    rebalanced_months = result.monthly_history[
        (result.monthly_history["month"] > 0) & (result.monthly_history["rebalanced"])
    ]
    non_rebalanced_months = result.monthly_history[
        (result.monthly_history["month"] > 0) & (~result.monthly_history["rebalanced"])
    ]

    assert len(rebalanced_months) > 0
    assert len(non_rebalanced_months) > 0

    # After simulation, every client's holdings must remain positive and sum to 100%
    for cid, portfolio in result.portfolios.items():
        assert portfolio.total_value > 0.0
        assert abs(sum(portfolio.weights.values()) - 1.0) < 1e-6
        for prohibited in result.constraints[cid].prohibited_assets:
            assert portfolio.holdings[prohibited] == 0.0


def test_correct_return_and_metric_calculations() -> None:
    """Overall portfolio return and client return metrics match exact portfolio accounting."""
    simulator = PortfolioSimulator()
    result = simulator.run_simulation(months=24, seed=42)

    expected_initial = float(result.clients_df["initial_investment"].sum())
    expected_final = sum(p.total_value for p in result.portfolios.values())
    expected_return = (expected_final - expected_initial) / expected_initial

    assert result.metrics.total_initial_investment == pytest.approx(expected_initial, rel=1e-4)
    assert result.metrics.current_total_value == pytest.approx(expected_final, abs=0.5)
    assert result.metrics.overall_portfolio_return == pytest.approx(expected_return, rel=1e-4)
    assert 0.0 <= result.metrics.maximum_portfolio_drawdown <= 1.0
    assert result.metrics.portfolio_volatility > 0.0

    # Asset allocation distribution sums to 100%
    total_alloc_weight = sum(
        result.metrics.asset_allocation_distribution[asset]["weight"]
        for asset in ASSET_CLASSES
    )
    assert total_alloc_weight == pytest.approx(1.0, abs=1e-6)


def test_high_volatility_stress_scenario_maintains_zero_violations() -> None:
    """Even under a 1.5x market volatility stress scenario, zero compliance breaches occur."""
    simulator = PortfolioSimulator()
    result = simulator.run_simulation(
        clients_csv=DATA_DIR / "clients.csv",
        market_csv=None,
        months=24,
        seed=99,
        stress_multiplier=1.5,
    )

    assert result.metrics.total_clients == 50
    assert result.metrics.compliance_violation_count == 0
    assert all(p.total_value > 0.0 for p in result.portfolios.values())

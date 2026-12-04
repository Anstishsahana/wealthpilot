"""Edge-case and invalid-input tests across WealthPilot modules."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytest

from src.client_agent import ClientProfile, ClientProfilingAgent
from src.compliance_agent import ComplianceAgent, ProposedTrade
from src.portfolio_simulator import PortfolioSimulator, load_market_returns
from src.risk_agent import PortfolioState, compute_ex_ante_risk


def test_invalid_client_profile_inputs_raise_value_error() -> None:
    """Negative investment, unknown risk profile, or invalid risk ceiling raises ValueError."""
    with pytest.raises(ValueError):
        ClientProfile("C1", "Bad Amount", -5000.0, "Moderate", "Growth", 0.12)

    with pytest.raises(ValueError):
        ClientProfile("C2", "Bad Profile", 50000.0, "UltraRisky", "Growth", 0.12)

    with pytest.raises(ValueError):
        ClientProfile("C3", "Bad Risk", 50000.0, "Conservative", "Income", 0.0)


def test_unsupported_restriction_raises_value_error() -> None:
    """Unknown restriction token or prohibited cash raises ValueError in ClientProfilingAgent."""
    profiler = ClientProfilingAgent()

    p_unknown = ClientProfile("C4", "Unknown Tag", 100000.0, "Moderate", "Growth", 0.12, "only_crypto")
    with pytest.raises(ValueError):
        profiler.create_constraints(p_unknown)

    p_nocash = ClientProfile("C5", "No Cash", 100000.0, "Moderate", "Growth", 0.12, "no_cash")
    with pytest.raises(ValueError):
        profiler.create_constraints(p_nocash)


def test_duplicate_client_ids_in_csv_rejected(tmp_path: Path) -> None:
    """Duplicate client_id rows in client CSV trigger an explicit validation error."""
    csv_path = tmp_path / "dup_clients.csv"
    df = pd.DataFrame(
        [
            ["CLI-001", "Alice", 100000, "Conservative", "Income", 0.07, "none"],
            ["CLI-001", "Bob", 150000, "Moderate", "Growth", 0.12, "none"],
        ],
        columns=[
            "client_id",
            "client_name",
            "initial_investment",
            "risk_profile",
            "investment_objective",
            "max_permitted_risk",
            "investment_restrictions",
        ],
    )
    df.to_csv(csv_path, index=False)

    profiler = ClientProfilingAgent()
    with pytest.raises(ValueError, match="Duplicate client_id"):
        profiler.load_clients(csv_path)


def test_catastrophic_negative_market_return_rejected(tmp_path: Path) -> None:
    """Market returns <= -100% are rejected to prevent negative portfolio values."""
    market_csv = tmp_path / "bad_market.csv"
    pd.DataFrame(
        [{"month": 1, "period": "2025-01", "equities": -1.05, "bonds": 0.01, "cash": 0.002}]
    ).to_csv(market_csv, index=False)

    with pytest.raises(ValueError, match="-100%"):
        load_market_returns(market_csv)


def test_compliance_rejects_malformed_trades() -> None:
    """Non-positive, NaN, infinite, invalid-action, cash, or mismatched-client trades are rejected."""
    profiler = ClientProfilingAgent()
    profile = ClientProfile("C-EDGE", "Edge User", 100000.0, "Moderate", "Growth", 0.12, "none")
    constraints = profiler.create_constraints(profile)
    portfolio = PortfolioState(
        client_id="C-EDGE",
        holdings={"equities": 45000.0, "bonds": 35000.0, "cash": 20000.0},
        initial_investment=100000.0,
    )
    compliance = ComplianceAgent()

    malformed = [
        ProposedTrade("C-EDGE", "BUY", "equities", 0.0, month=1),
        ProposedTrade("C-EDGE", "BUY", "equities", -1000.0, month=1),
        ProposedTrade("C-EDGE", "BUY", "equities", float("nan"), month=1),
        ProposedTrade("C-EDGE", "BUY", "equities", float("inf"), month=1),
        ProposedTrade("C-EDGE", "HOLD", "equities", 1000.0, month=1),
        ProposedTrade("C-EDGE", "BUY", "cash", 1000.0, month=1),
        ProposedTrade("OTHER-ID", "BUY", "equities", 1000.0, month=1),
    ]
    for trade in malformed:
        decision, executed = compliance.execute_trade(portfolio, trade, constraints)
        assert decision.approved is False
        assert executed is False

    assert portfolio.holdings == {"equities": 45000.0, "bonds": 35000.0, "cash": 20000.0}


def test_ex_ante_risk_rejects_negative_weights() -> None:
    """Risk calculation refuses negative or non-finite weights."""
    with pytest.raises(ValueError):
        compute_ex_ante_risk({"equities": -0.1, "bonds": 0.6, "cash": 0.5})


def test_simulator_fails_on_insufficient_market_months(tmp_path: Path) -> None:
    """Requesting more simulation months than present in custom market CSV raises ValueError."""
    clients_csv = Path(__file__).resolve().parent.parent / "data" / "clients.csv"
    short_market = tmp_path / "short_market.csv"
    pd.DataFrame(
        [
            {"month": 1, "period": "2025-01", "equities": 0.01, "bonds": 0.005, "cash": 0.002},
            {"month": 2, "period": "2025-02", "equities": -0.01, "bonds": 0.004, "cash": 0.002},
        ]
    ).to_csv(short_market, index=False)

    sim = PortfolioSimulator()
    with pytest.raises(ValueError, match="expected at least 24"):
        sim.run_simulation(clients_csv=clients_csv, market_csv=short_market, months=24)

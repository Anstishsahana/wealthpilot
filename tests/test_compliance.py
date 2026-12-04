"""Tests for ComplianceAgent pre-trade validation, rejections, and invariants."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client_agent import ClientProfile, ClientProfilingAgent
from src.compliance_agent import ComplianceAgent, ProposedTrade
from src.risk_agent import PortfolioState


def _build_conservative_setup(restrictions: str = "none") -> tuple[PortfolioState, object]:
    profiler = ClientProfilingAgent()
    profile = ClientProfile(
        client_id="CLI-TEST",
        client_name="Test Client",
        initial_investment=100000.0,
        risk_profile="Conservative",
        investment_objective="Capital Preservation",
        max_permitted_risk=0.08,
        investment_restrictions=restrictions,
    )
    constraints = profiler.create_constraints(profile)
    portfolio = PortfolioState(
        client_id="CLI-TEST",
        holdings={"equities": 20000.0, "bonds": 55000.0, "cash": 25000.0},
        initial_investment=100000.0,
    )
    return portfolio, constraints


def test_valid_trade_is_approved_and_executed() -> None:
    """Compliant BUY trade passes validation, updates holdings, and logs APPROVED."""
    portfolio, constraints = _build_conservative_setup()
    compliance = ComplianceAgent()

    trade = ProposedTrade(
        client_id="CLI-TEST",
        action="BUY",
        asset="bonds",
        amount=5000.0,
        month=1,
        reason="Rebalance bonds",
    )
    decision, executed = compliance.execute_trade(portfolio, trade, constraints)

    assert decision.approved is True
    assert executed is True
    assert portfolio.holdings["bonds"] == 60000.0
    assert portfolio.holdings["cash"] == 20000.0
    assert compliance.audit_log[-1].status == "APPROVED"


def test_prohibited_asset_trade_is_rejected() -> None:
    """Trade in a restricted or unsupported asset is rejected without changing holdings."""
    profiler = ClientProfilingAgent()
    profile = ClientProfile(
        client_id="CLI-NOEQ",
        client_name="No Equities Client",
        initial_investment=100000.0,
        risk_profile="Conservative",
        investment_objective="Capital Preservation",
        max_permitted_risk=0.08,
        investment_restrictions="no_equities",
    )
    constraints = profiler.create_constraints(profile)
    portfolio = PortfolioState(
        client_id="CLI-NOEQ",
        holdings={"equities": 0.0, "bonds": 70000.0, "cash": 30000.0},
        initial_investment=100000.0,
    )
    compliance = ComplianceAgent()

    trade_eq = ProposedTrade("CLI-NOEQ", "BUY", "equities", 5000.0, month=1)
    decision_eq, executed_eq = compliance.execute_trade(portfolio, trade_eq, constraints)

    assert decision_eq.approved is False
    assert executed_eq is False
    assert "prohibited" in decision_eq.reason.lower()
    assert portfolio.holdings == {"equities": 0.0, "bonds": 70000.0, "cash": 30000.0}

    trade_crypto = ProposedTrade("CLI-NOEQ", "BUY", "crypto", 5000.0, month=1)
    decision_crypto, executed_crypto = compliance.execute_trade(portfolio, trade_crypto, constraints)
    assert decision_crypto.approved is False
    assert executed_crypto is False


def test_risk_limit_enforcement_rejects_excessive_risk_trade() -> None:
    """Trade pushing ex-ante risk above client's max_permitted_risk is rejected."""
    profiler = ClientProfilingAgent()
    profile = ClientProfile(
        client_id="CLI-RISK",
        client_name="Tight Risk Client",
        initial_investment=100000.0,
        risk_profile="Moderate",
        investment_objective="Income and Growth",
        max_permitted_risk=0.06,
        investment_restrictions="none",
    )
    constraints = profiler.create_constraints(profile)
    portfolio = PortfolioState(
        client_id="CLI-RISK",
        holdings={"equities": 20000.0, "bonds": 50000.0, "cash": 30000.0},
        initial_investment=100000.0,
    )
    compliance = ComplianceAgent()

    # Buying $20k more equities moves weight to 40% (~7.0% volatility > 6.0% limit)
    trade = ProposedTrade("CLI-RISK", "BUY", "equities", 20000.0, month=2)
    decision, executed = compliance.execute_trade(portfolio, trade, constraints)

    assert decision.approved is False
    assert executed is False
    assert "risk" in decision.reason.lower()
    assert portfolio.holdings == {"equities": 20000.0, "bonds": 50000.0, "cash": 30000.0}


def test_allocation_limit_and_min_cash_rejection() -> None:
    """Trades exceeding max_equity or breaching min_cash are rejected."""
    portfolio, constraints = _build_conservative_setup()
    compliance = ComplianceAgent()

    # Buying $15k equities from cash violates max_equity (35% > 30%) AND min_cash (10% < 15%)
    trade = ProposedTrade("CLI-TEST", "BUY", "equities", 15000.0, month=3)
    decision, executed = compliance.execute_trade(portfolio, trade, constraints)

    assert decision.approved is False
    assert executed is False
    assert portfolio.holdings == {"equities": 20000.0, "bonds": 55000.0, "cash": 25000.0}


def test_rejected_trade_never_modifies_holdings() -> None:
    """Portfolio holdings remain bitwise identical across multiple rejected trades."""
    portfolio, constraints = _build_conservative_setup()
    snapshot_before = dict(portfolio.holdings)
    compliance = ComplianceAgent()

    bad_trades = [
        ProposedTrade("CLI-TEST", "BUY", "equities", 12000.0, month=1),  # > 30% max_equity
        ProposedTrade("CLI-TEST", "SELL", "equities", 50000.0, month=1),  # > holding
        ProposedTrade("CLI-TEST", "BUY", "bonds", 30000.0, month=1),  # > cash balance
    ]
    for trade in bad_trades:
        decision, executed = compliance.execute_trade(portfolio, trade, constraints)
        assert decision.approved is False
        assert executed is False
        assert portfolio.holdings == snapshot_before


def test_negative_balances_and_short_sales_are_prevented() -> None:
    """Oversized SELL or BUY orders that would cause negative holdings are rejected."""
    portfolio, constraints = _build_conservative_setup()
    compliance = ComplianceAgent()

    oversell = ProposedTrade("CLI-TEST", "SELL", "equities", 25000.0, month=1)
    d1, e1 = compliance.execute_trade(portfolio, oversell, constraints)
    assert not d1.approved and not e1

    overbuy = ProposedTrade("CLI-TEST", "BUY", "bonds", 30000.0, month=1)
    d2, e2 = compliance.execute_trade(portfolio, overbuy, constraints)
    assert not d2.approved and not e2

    assert all(val >= 0.0 for val in portfolio.holdings.values())


def test_audit_log_records_all_decisions() -> None:
    """Audit log captures client ID, trade summary, status, reason, and month."""
    portfolio, constraints = _build_conservative_setup()
    compliance = ComplianceAgent()

    compliance.execute_trade(portfolio, ProposedTrade("CLI-TEST", "BUY", "bonds", 2000.0, month=4), constraints)
    compliance.execute_trade(portfolio, ProposedTrade("CLI-TEST", "BUY", "equities", 20000.0, month=4), constraints)

    df = compliance.audit_log_dataframe()
    assert len(df) == 2
    assert list(df["status"]) == ["APPROVED", "REJECTED"]
    assert all(df["client_id"] == "CLI-TEST")
    assert all(df["month"] == 4)
    assert df["reason"].str.len().gt(0).all()

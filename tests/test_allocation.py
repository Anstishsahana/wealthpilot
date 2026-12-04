"""Tests for ClientProfilingAgent and PortfolioAllocationAgent."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.allocation_agent import PortfolioAllocationAgent
from src.client_agent import ASSET_CLASSES, ClientProfile, ClientProfilingAgent
from src.risk_agent import compute_ex_ante_risk

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_all_50_clients_allocation_totals_100_percent() -> None:
    """Every one of the 50 clients receives a target allocation totaling exactly 100%."""
    profiler = ClientProfilingAgent()
    allocator = PortfolioAllocationAgent()
    profiles = profiler.load_clients(DATA_DIR / "clients.csv")

    assert len(profiles) == 50
    for profile in profiles:
        constraints = profiler.create_constraints(profile)
        target = allocator.allocate(profile, constraints)
        total_weight = sum(target.weights[asset] for asset in ASSET_CLASSES)
        assert abs(total_weight - 1.0) < 1e-6
        assert target.ex_ante_risk <= constraints.max_permitted_risk + 1e-6


def test_correct_initial_portfolio_allocation_by_profile() -> None:
    """Default profiles produce expected risk-ordered equity weights."""
    profiler = ClientProfilingAgent()
    allocator = PortfolioAllocationAgent()

    cons = ClientProfile("T-C", "Cons Client", 100000, "Conservative", "Capital Preservation", 0.08, "none")
    mod = ClientProfile("T-M", "Mod Client", 100000, "Moderate", "Balanced Growth", 0.13, "none")
    agg = ClientProfile("T-A", "Agg Client", 100000, "Aggressive", "Aggressive Growth", 0.17, "none")

    t_cons = allocator.allocate(cons, profiler.create_constraints(cons))
    t_mod = allocator.allocate(mod, profiler.create_constraints(mod))
    t_agg = allocator.allocate(agg, profiler.create_constraints(agg))

    assert t_cons.weights["equities"] < t_mod.weights["equities"] < t_agg.weights["equities"]
    assert t_cons.weights["cash"] >= 0.15
    assert t_mod.weights["cash"] >= 0.10
    assert t_agg.weights["cash"] >= 0.05


def test_conservative_client_restrictions() -> None:
    """Conservative client with no_equities and min_cash_25 respects every restriction."""
    profiler = ClientProfilingAgent()
    allocator = PortfolioAllocationAgent()

    profile = ClientProfile(
        client_id="T-CONS-1",
        client_name="Conservative Restricted",
        initial_investment=200000.0,
        risk_profile="Conservative",
        investment_objective="Capital Preservation",
        max_permitted_risk=0.075,
        investment_restrictions="no_equities;min_cash_25",
    )
    constraints = profiler.create_constraints(profile)
    target = allocator.allocate(profile, constraints)

    assert "equities" in constraints.prohibited_assets
    assert target.weights["equities"] == 0.0
    assert target.weights["cash"] >= 0.25
    assert target.weights["bonds"] <= constraints.max_bonds
    assert abs(sum(target.weights.values()) - 1.0) < 1e-6


def test_moderate_client_restrictions() -> None:
    """Moderate client with max_equity_40 and min_cash_20 stays strictly within bounds."""
    profiler = ClientProfilingAgent()
    allocator = PortfolioAllocationAgent()

    profile = ClientProfile(
        client_id="T-MOD-1",
        client_name="Moderate Restricted",
        initial_investment=300000.0,
        risk_profile="Moderate",
        investment_objective="Balanced Growth",
        max_permitted_risk=0.12,
        investment_restrictions="max_equity_40;min_cash_20",
    )
    constraints = profiler.create_constraints(profile)
    target = allocator.allocate(profile, constraints)

    assert target.weights["equities"] <= 0.40
    assert target.weights["cash"] >= 0.20
    assert target.weights["bonds"] <= 0.60
    assert abs(sum(target.weights.values()) - 1.0) < 1e-6


def test_aggressive_client_restrictions() -> None:
    """Aggressive client with no_bonds allocates zero to bonds while respecting equity/cash limits."""
    profiler = ClientProfilingAgent()
    allocator = PortfolioAllocationAgent()

    profile = ClientProfile(
        client_id="T-AGG-1",
        client_name="Aggressive Restricted",
        initial_investment=500000.0,
        risk_profile="Aggressive",
        investment_objective="Aggressive Growth",
        max_permitted_risk=0.175,
        investment_restrictions="no_bonds",
    )
    constraints = profiler.create_constraints(profile)
    target = allocator.allocate(profile, constraints)

    assert "bonds" in constraints.prohibited_assets
    assert target.weights["bonds"] == 0.0
    assert target.weights["equities"] <= constraints.max_equity
    assert target.weights["cash"] >= constraints.min_cash
    assert abs(sum(target.weights.values()) - 1.0) < 1e-6


def test_tight_risk_limit_scales_down_equity_allocation() -> None:
    """Allocator scales down equity weight when client max_permitted_risk is tight."""
    profiler = ClientProfilingAgent()
    allocator = PortfolioAllocationAgent()

    profile = ClientProfile(
        client_id="T-TIGHT-RISK",
        client_name="Low Risk Moderate",
        initial_investment=250000.0,
        risk_profile="Moderate",
        investment_objective="Income and Growth",
        max_permitted_risk=0.055,
        investment_restrictions="none",
    )
    constraints = profiler.create_constraints(profile)
    target = allocator.allocate(profile, constraints)

    assert compute_ex_ante_risk(target.weights) <= 0.055 + 1e-6
    assert abs(sum(target.weights.values()) - 1.0) < 1e-6

"""Portfolio Allocation Agent for WealthPilot.

Computes compliant target weights across equities, bonds, and cash totaling
exactly 100%, while honoring risk profile and client-specific restrictions.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.client_agent import ASSET_CLASSES, ClientConstraints, ClientProfile
from src.risk_agent import compute_ex_ante_risk

BASE_WEIGHTS_BY_PROFILE: dict[str, dict[str, float]] = {
    "Conservative": {"equities": 0.20, "bonds": 0.55, "cash": 0.25},
    "Moderate": {"equities": 0.50, "bonds": 0.35, "cash": 0.15},
    "Aggressive": {"equities": 0.75, "bonds": 0.15, "cash": 0.10},
}

ALLOCATION_PRIORITY_BY_PROFILE: dict[str, tuple[str, ...]] = {
    "Conservative": ("bonds", "cash", "equities"),
    "Moderate": ("bonds", "equities", "cash"),
    "Aggressive": ("equities", "bonds", "cash"),
}


@dataclass(frozen=True)
class TargetAllocation:
    """Validated target asset allocation weights summing to 1.0 (100%)."""

    client_id: str
    weights: dict[str, float]
    ex_ante_risk: float

    def __post_init__(self) -> None:
        total = sum(self.weights.get(asset, 0.0) for asset in ASSET_CLASSES)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Target allocation must total 100%, got {total:.6f}.")


class PortfolioAllocationAgent:
    """Generates compliant 100%-normalized asset allocations for each client."""

    HEADROOM_BUFFER: float = 0.05

    def allocate(
        self,
        profile: ClientProfile,
        constraints: ClientConstraints,
    ) -> TargetAllocation:
        """Compute target asset allocation weights respecting all constraints."""
        weights = dict(BASE_WEIGHTS_BY_PROFILE[profile.risk_profile])

        safe_max_eq = self._safe_upper_cap(constraints.max_equity, "equities", constraints)
        safe_max_bd = self._safe_upper_cap(constraints.max_bonds, "bonds", constraints)
        safe_min_cash = (
            min(1.0, constraints.min_cash + self.HEADROOM_BUFFER)
            if constraints.min_cash <= 0.90
            else constraints.min_cash
        )

        # Ensure safe_min_cash leaves feasible room if needed, while never dropping below hard min_cash.
        safe_min_cash = max(constraints.min_cash, min(safe_min_cash, 1.0))

        # Apply prohibitions and buffered caps.
        if "equities" in constraints.prohibited_assets:
            weights["equities"] = 0.0
        else:
            weights["equities"] = min(weights["equities"], safe_max_eq)

        if "bonds" in constraints.prohibited_assets:
            weights["bonds"] = 0.0
        else:
            weights["bonds"] = min(weights["bonds"], safe_max_bd)

        weights["cash"] = max(weights["cash"], safe_min_cash)

        # If total exceeds 1.0 (e.g., high min_cash), trim equities then bonds first.
        excess = sum(weights.values()) - 1.0
        if excess > 1e-9:
            for asset in ("equities", "bonds"):
                if excess <= 1e-9:
                    break
                reducible = weights[asset]
                delta = min(reducible, excess)
                weights[asset] -= delta
                excess -= delta
            if excess > 1e-9:
                weights["cash"] = max(constraints.min_cash, weights["cash"] - excess)

        # If total is under 1.0, distribute shortfall by risk-profile priority up to safe caps.
        caps = {"equities": safe_max_eq, "bonds": safe_max_bd, "cash": 1.0}
        deficit = 1.0 - sum(weights.values())
        if deficit > 1e-9:
            for asset in ALLOCATION_PRIORITY_BY_PROFILE[profile.risk_profile]:
                if deficit <= 1e-9:
                    break
                if asset in constraints.prohibited_assets:
                    continue
                room = max(0.0, caps[asset] - weights[asset])
                delta = min(room, deficit)
                weights[asset] += delta
                deficit -= delta

        # If safe caps still left deficit, use hard limits up to 1.0 (cash always has room).
        hard_caps = {
            "equities": 0.0 if "equities" in constraints.prohibited_assets else constraints.max_equity,
            "bonds": 0.0 if "bonds" in constraints.prohibited_assets else constraints.max_bonds,
            "cash": 1.0,
        }
        deficit = 1.0 - sum(weights.values())
        if deficit > 1e-9:
            for asset in ("bonds", "cash", "equities"):
                if deficit <= 1e-9:
                    break
                if asset in constraints.prohibited_assets:
                    continue
                room = max(0.0, hard_caps[asset] - weights[asset])
                delta = min(room, deficit)
                weights[asset] += delta
                deficit -= delta

        # Reduce equity risk incrementally if ex-ante risk approaches max_permitted_risk.
        risk_target = constraints.max_permitted_risk * 0.92
        while compute_ex_ante_risk(weights) > risk_target and weights["equities"] > 0.0:
            step = min(0.01, weights["equities"])
            weights["equities"] -= step
            if (
                "bonds" not in constraints.prohibited_assets
                and weights["bonds"] + step <= hard_caps["bonds"] + 1e-9
            ):
                weights["bonds"] += step
            else:
                weights["cash"] += step

        # Normalize to exact 10,000 basis points so rounded weights sum exactly to 1.0.
        normalized = self._normalize_to_100_percent(weights, constraints)
        ex_ante_risk = compute_ex_ante_risk(normalized)

        if ex_ante_risk > constraints.max_permitted_risk + 1e-9:
            raise ValueError(
                f"Unable to construct compliant allocation within risk limit {constraints.max_permitted_risk:.2%} "
                f"for client {profile.client_id} (best achieved {ex_ante_risk:.2%})."
            )

        return TargetAllocation(
            client_id=profile.client_id,
            weights=normalized,
            ex_ante_risk=ex_ante_risk,
        )

    @classmethod
    def _safe_upper_cap(
        cls, hard_cap: float, asset: str, constraints: ClientConstraints
    ) -> float:
        if asset in constraints.prohibited_assets or hard_cap <= 0.0:
            return 0.0
        if hard_cap >= 0.10:
            return max(0.0, hard_cap - cls.HEADROOM_BUFFER)
        return hard_cap

    @staticmethod
    def _normalize_to_100_percent(
        weights: dict[str, float], constraints: ClientConstraints
    ) -> dict[str, float]:
        bps_eq = 0 if "equities" in constraints.prohibited_assets else int(round(weights["equities"] * 10000))
        bps_bd = 0 if "bonds" in constraints.prohibited_assets else int(round(weights["bonds"] * 10000))

        bps_eq = min(bps_eq, int(round(constraints.max_equity * 10000)))
        bps_bd = min(bps_bd, int(round(constraints.max_bonds * 10000)))
        bps_cash = 10000 - bps_eq - bps_bd

        min_cash_bps = int(round(constraints.min_cash * 10000))
        if bps_cash < min_cash_bps:
            shortfall = min_cash_bps - bps_cash
            trim_eq = min(bps_eq, shortfall)
            bps_eq -= trim_eq
            shortfall -= trim_eq
            trim_bd = min(bps_bd, shortfall)
            bps_bd -= trim_bd
            bps_cash = 10000 - bps_eq - bps_bd

        w_eq = bps_eq / 10000.0
        w_bd = bps_bd / 10000.0
        w_cash = round(1.0 - w_eq - w_bd, 6)
        return {"equities": w_eq, "bonds": w_bd, "cash": w_cash}

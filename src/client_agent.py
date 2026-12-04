"""Client Profiling Agent for WealthPilot.

Reads and validates synthetic client profiles, identifies risk tolerance,
parses investment restrictions, and builds structured ClientConstraints.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import pandas as pd

ASSET_CLASSES: tuple[str, ...] = ("equities", "bonds", "cash")
RISK_PROFILES: tuple[str, ...] = ("Conservative", "Moderate", "Aggressive")

PROFILE_DEFAULTS: dict[str, dict[str, float]] = {
    "Conservative": {
        "max_equity": 0.30,
        "max_bonds": 0.80,
        "min_cash": 0.15,
        "max_risk": 0.08,
    },
    "Moderate": {
        "max_equity": 0.60,
        "max_bonds": 0.60,
        "min_cash": 0.10,
        "max_risk": 0.14,
    },
    "Aggressive": {
        "max_equity": 0.85,
        "max_bonds": 0.50,
        "min_cash": 0.05,
        "max_risk": 0.22,
    },
}

_MIN_CASH_RE = re.compile(r"^min_cash_(\d+(?:\.\d+)?)$")
_MAX_EQUITY_RE = re.compile(r"^max_equity_(\d+(?:\.\d+)?)$")
_MAX_BONDS_RE = re.compile(r"^max_bonds_(\d+(?:\.\d+)?)$")


@dataclass(frozen=True)
class ClientProfile:
    """Validated client profile loaded from CSV or constructed in tests."""

    client_id: str
    client_name: str
    initial_investment: float
    risk_profile: str
    investment_objective: str
    max_permitted_risk: float
    investment_restrictions: str = "none"

    def __post_init__(self) -> None:
        if not self.client_id or not str(self.client_id).strip():
            raise ValueError("client_id must be a non-empty string.")
        if not self.client_name or not str(self.client_name).strip():
            raise ValueError(f"client_name must be non-empty for {self.client_id}.")
        if self.initial_investment <= 0 or pd.isna(self.initial_investment):
            raise ValueError(
                f"initial_investment must be positive for {self.client_id}, got {self.initial_investment}."
            )
        if self.risk_profile not in RISK_PROFILES:
            raise ValueError(
                f"Invalid risk_profile '{self.risk_profile}' for {self.client_id}. "
                f"Expected one of {RISK_PROFILES}."
            )
        if not self.investment_objective or not str(self.investment_objective).strip():
            raise ValueError(f"investment_objective must be non-empty for {self.client_id}.")
        if not (0.0 < self.max_permitted_risk <= 1.0) or pd.isna(self.max_permitted_risk):
            raise ValueError(
                f"max_permitted_risk must be in (0, 1] for {self.client_id}, got {self.max_permitted_risk}."
            )


@dataclass(frozen=True)
class ClientConstraints:
    """Derived investment constraints enforced across allocation, rebalancing, and compliance."""

    client_id: str
    risk_profile: str
    prohibited_assets: frozenset[str]
    max_equity: float
    max_bonds: float
    min_cash: float
    max_permitted_risk: float
    drift_tolerance: float = 0.02

    def __post_init__(self) -> None:
        if not (0.0 <= self.max_equity <= 1.0):
            raise ValueError(f"max_equity must be in [0, 1], got {self.max_equity}.")
        if not (0.0 <= self.max_bonds <= 1.0):
            raise ValueError(f"max_bonds must be in [0, 1], got {self.max_bonds}.")
        if not (0.0 <= self.min_cash <= 1.0):
            raise ValueError(f"min_cash must be in [0, 1], got {self.min_cash}.")
        if not (0.0 < self.max_permitted_risk <= 1.0):
            raise ValueError(
                f"max_permitted_risk must be in (0, 1], got {self.max_permitted_risk}."
            )
        if "cash" in self.prohibited_assets:
            raise ValueError("Cash serves as settlement currency and cannot be prohibited.")
        if self.max_equity + self.max_bonds + 1.0 < 1.0 - 1e-9:
            raise ValueError("Infeasible asset caps.")
        if self.min_cash > 1.0 - 1e-9 and (self.max_equity > 0 or self.max_bonds > 0):
            pass  # valid as long as min_cash <= 1.0


class ClientProfilingAgent:
    """Reads client datasets and derives structured investment constraints."""

    REQUIRED_COLUMNS = (
        "client_id",
        "client_name",
        "initial_investment",
        "risk_profile",
        "investment_objective",
        "max_permitted_risk",
        "investment_restrictions",
    )

    def load_clients(self, csv_path: str | Path) -> list[ClientProfile]:
        """Load and validate client profiles from a CSV file."""
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Client dataset not found: {path}")

        df = pd.read_csv(path, dtype={"investment_restrictions": str})
        missing = [col for col in self.REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Client CSV missing required columns: {missing}")

        if df["client_id"].duplicated().any():
            dupes = df[df["client_id"].duplicated()]["client_id"].tolist()
            raise ValueError(f"Duplicate client_id entries detected: {dupes}")

        profiles: list[ClientProfile] = []
        for row in df.to_dict(orient="records"):
            raw_restrictions = row.get("investment_restrictions", "none")
            restrictions = (
                "none"
                if raw_restrictions is None or pd.isna(raw_restrictions) or not str(raw_restrictions).strip()
                else str(raw_restrictions).strip()
            )
            profile = ClientProfile(
                client_id=str(row["client_id"]).strip(),
                client_name=str(row["client_name"]).strip(),
                initial_investment=float(row["initial_investment"]),
                risk_profile=str(row["risk_profile"]).strip(),
                investment_objective=str(row["investment_objective"]).strip(),
                max_permitted_risk=float(row["max_permitted_risk"]),
                investment_restrictions=restrictions,
            )
            profiles.append(profile)
        return profiles

    def create_constraints(self, profile: ClientProfile) -> ClientConstraints:
        """Convert a ClientProfile into enforceable ClientConstraints."""
        defaults = PROFILE_DEFAULTS[profile.risk_profile]
        prohibited: set[str] = set()
        max_equity = defaults["max_equity"]
        max_bonds = defaults["max_bonds"]
        min_cash = defaults["min_cash"]
        max_risk = min(float(profile.max_permitted_risk), defaults["max_risk"])

        for token in self._parse_restriction_tokens(profile.investment_restrictions):
            if token == "none":
                continue
            if token == "no_equities":
                prohibited.add("equities")
                max_equity = 0.0
                continue
            if token == "no_bonds":
                prohibited.add("bonds")
                max_bonds = 0.0
                continue
            if token == "no_cash":
                raise ValueError(
                    f"Client {profile.client_id}: 'no_cash' is unsupported because cash is the settlement asset."
                )

            if match := _MIN_CASH_RE.match(token):
                pct = float(match.group(1)) / 100.0
                if not (0.0 <= pct <= 1.0):
                    raise ValueError(f"Invalid min_cash percentage in '{token}'.")
                min_cash = max(min_cash, pct)
                continue

            if match := _MAX_EQUITY_RE.match(token):
                pct = float(match.group(1)) / 100.0
                if not (0.0 <= pct <= 1.0):
                    raise ValueError(f"Invalid max_equity percentage in '{token}'.")
                max_equity = min(max_equity, pct)
                if max_equity == 0.0:
                    prohibited.add("equities")
                continue

            if match := _MAX_BONDS_RE.match(token):
                pct = float(match.group(1)) / 100.0
                if not (0.0 <= pct <= 1.0):
                    raise ValueError(f"Invalid max_bonds percentage in '{token}'.")
                max_bonds = min(max_bonds, pct)
                if max_bonds == 0.0:
                    prohibited.add("bonds")
                continue

            raise ValueError(
                f"Unsupported investment restriction '{token}' for client {profile.client_id}."
            )

        # Ensure non-cash caps leave room for min_cash and vice versa
        if "equities" not in prohibited:
            max_equity = min(max_equity, round(1.0 - min_cash, 6))
        if "bonds" not in prohibited:
            max_bonds = min(max_bonds, round(1.0 - min_cash, 6))

        if max_equity < -1e-9 or max_bonds < -1e-9:
            raise ValueError(f"Infeasible constraints derived for client {profile.client_id}.")

        return ClientConstraints(
            client_id=profile.client_id,
            risk_profile=profile.risk_profile,
            prohibited_assets=frozenset(prohibited),
            max_equity=max(0.0, round(max_equity, 6)),
            max_bonds=max(0.0, round(max_bonds, 6)),
            min_cash=round(min_cash, 6),
            max_permitted_risk=round(max_risk, 6),
        )

    def profile_clients(self, profiles: Iterable[ClientProfile]) -> dict[str, ClientConstraints]:
        """Build a mapping of client_id -> ClientConstraints for a sequence of profiles."""
        return {profile.client_id: self.create_constraints(profile) for profile in profiles}

    @staticmethod
    def _parse_restriction_tokens(raw_restrictions: str) -> list[str]:
        if not raw_restrictions:
            return []
        return [
            tok.strip().lower()
            for tok in str(raw_restrictions).split(";")
            if tok.strip()
        ]

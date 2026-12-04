# WealthPilot — Autonomous Multi-Agent Portfolio Management System

WealthPilot is a deterministic, local-first multi-agent portfolio management simulator built for **Yubi Engineering Campus Challenge – Problem Statement 5**. It manages **50 distinct synthetic client accounts** across a **24-month (two-year) market horizon**, automating asset allocation, risk monitoring, monthly drift-based rebalancing, and centralized pre-trade compliance enforcement with **zero compliance violations** under all implemented rules and test scenarios.

> **Disclaimer:** WealthPilot is an educational engineering prototype using synthetic client and market datasets. It does not execute real trades, connect to brokerage APIs, or claim absolute financial safety beyond the explicitly implemented rules and test cases.

---

## Problem Statement

**PS5 – Autonomous Portfolio Management System**

Design and implement an autonomous portfolio management simulator capable of managing 50 client accounts over 24 simulated months while maintaining:
- **100% asset allocation integrity** across equities, bonds, and cash.
- **Strict enforcement of client-specific investment restrictions** (e.g., `no_equities`, `no_bonds`, minimum cash floors, custom equity caps).
- **Zero compliance breaches and zero unsuitable trades**, backed by a centralized pre-trade validation gatekeeper and immutable compliance audit log.

---

## Key Features

- **50 Synthetic Client Accounts (`data/clients.csv`)**: Diverse Conservative, Moderate, and Aggressive profiles with tailored initial capital (`$85,000`–`$920,000`), objectives, volatility limits, and client-specific restriction rules.
- **5-Agent Modular Architecture (`src/`)**: Clean separation of concerns across Profiling, Allocation, Risk Monitoring, Rebalancing, and Compliance Gatekeeping.
- **Deterministic 24-Month Simulation (`data/market_returns.csv`)**: Reproducible monthly simulation (`seed=42`) plus configurable stress-volatility scenarios.
- **Centralized Pre-Trade Compliance & Audit Trail**: Every initial and rebalancing order must pass `ComplianceAgent.validate_trade()` before execution; rejected trades leave holdings bitwise unchanged.
- **Interactive Streamlit Dashboard (`src/app.py`)**: Executive KPIs, 24-month Plotly analytics, per-client inspector, live compliance gatekeeper tester, and downloadable audit CSV.
- **Automated Verification (`tests/`)**: 25 Pytest unit, integration, and edge-case tests.

---

## Technology Stack

- **Language:** Python 3.11
- **Dashboard:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Visualization:** Plotly
- **Testing:** Pytest
- **Data Storage:** CSV (`data/clients.csv`, `data/market_returns.csv`)
- **Containerization:** Docker (`Dockerfile`)

---

## System Architecture

```mermaid
flowchart LR
    CSV["Client & Market CSVs"] --> CPA["1. Client Profiling Agent"]
    CPA -->|"ClientConstraints"| PAA["2. Portfolio Allocation Agent"]
    PAA -->|"TargetAllocation (100%)"| SIM["Portfolio Simulator (Months 0–24)"]
    CSV -->|"Monthly Returns"| SIM
    SIM -->|"PortfolioState"| RMA["3. Risk Monitoring Agent"]
    RMA -->|"RiskAssessment (Drift / Bounds / Risk)"| RBA["4. Rebalancing Agent"]
    PAA -->|"Initial Orders"| COMP["5. Compliance Agent (Pre-Trade Gatekeeper)"]
    RBA -->|"Proposed Sell-First / Buy-Second Trades"| COMP
    COMP -->|"APPROVED: Execute Trade"| PORT["Updated Portfolio Holdings"]
    COMP -->|"REJECTED: Block Trade (Holdings Unchanged)"| AUDIT["Compliance Audit Log"]
    COMP -->|"APPROVED Record"| AUDIT
    PORT --> MET["Metrics & Streamlit Dashboard"]
    AUDIT --> MET
```

---

## The Five Logical Agents

1. **Client Profiling Agent (`src/client_agent.py`)**: Loads and validates client CSV rows, identifies risk tolerance (`Conservative`, `Moderate`, `Aggressive`), parses restriction tokens (`no_equities`, `no_bonds`, `min_cash_XX`, `max_equity_XX`, `max_bonds_XX`), and builds immutable `ClientConstraints`.
2. **Portfolio Allocation Agent (`src/allocation_agent.py`)**: Computes target weights across `equities`, `bonds`, and `cash` tailored to each client's risk profile and restrictions with headroom buffers, normalizing in basis points so weights always sum to **100.00%**.
3. **Risk Monitoring Agent (`src/risk_agent.py`)**: Tracks monthly returns, drawdowns, weight drift, and ex-ante annualized portfolio volatility ($\sqrt{w^T \Sigma w}$), flagging portfolios for rebalancing only when drift exceeds `2%` or risk/allocation limits are approached.
4. **Rebalancing Agent (`src/rebalancing_agent.py`)**: Generates minimal sell-first, buy-second rebalancing trades when triggered, suppressing micro-trades below `$50` to avoid churn while respecting cash floors and asset prohibitions.
5. **Compliance Agent (`src/compliance_agent.py`)**: Holds final authority over all trades via centralized `validate_trade()` and `execute_trade()`. Enforces prohibited assets, allocation caps, cash minimums, risk limits, and positive finite holdings, logging every `APPROVED` and `REJECTED` decision.

---

## Installation & Execution

### Prerequisites
- Python **3.11**

### Setup
```bash
git clone https://github.com/Anstishsahana/wealthpilot.git
cd wealthpilot
pip install -r requirements.txt
```

### One-Command Execution (Streamlit Dashboard)
```bash
streamlit run src/app.py
```
Then open `http://localhost:8501` in your browser and click **Run Complete 24-Month Simulation** (or switch between Baseline and 1.5x Stress scenarios in the sidebar).

### CLI Simulation Check
```bash
python src/portfolio_simulator.py
```

### Docker Execution
```bash
docker build -t wealthpilot .
docker run -p 8501:8501 wealthpilot
```

---

## Testing Instructions

Run the complete automated Pytest suite from the repository root:

```bash
pytest -v
```

Test coverage spans:
- `tests/test_allocation.py`: Initial allocation ordering, 100% summation across all 50 clients, Conservative/Moderate/Aggressive restrictions, and risk-limit scaling.
- `tests/test_compliance.py`: Trade approvals, prohibited asset rejections, risk-limit rejections, unchanged holdings on rejection, short-sale/negative-balance prevention, and audit logging.
- `tests/test_simulation.py`: Complete 50-client 24-month simulation, deterministic reproducibility, drift-based rebalancing efficiency, dynamic return/drawdown/volatility calculations, and 1.5x volatility stress testing.
- `tests/test_edge_cases.py`: Invalid client profiles, unsupported restrictions, duplicate IDs, `-100%` market crash guards, malformed trades (`NaN`, `inf`, zero/negative, cash trades), and truncated CSV checks.

---

## Assumptions & Limitations

- **Synthetic Data:** Client accounts (`50`) and monthly asset returns (`24` months) are synthetic; covariance risk uses fixed static asset volatilities (`16%` Equities, `5.5%` Bonds, `0.5%` Cash) rather than time-varying GARCH or factor models.
- **Zero Transaction Costs:** Monthly rebalancing trades assume zero brokerage commissions, bid-ask spreads, or capital-gains taxes.
- **Scope of Compliance Guarantee:** Zero breaches are demonstrated strictly against the explicitly modeled asset classes, restriction grammar, and risk limits within this simulator, not arbitrary real-world regulatory regimes.

---

## Future Enhancements

- Transaction cost, slippage, and tax-lot optimization inside `RebalancingAgent`.
- Custom scenario stress-testing uploader (CSV upload for user-defined market shocks).
- Multi-currency and additional asset classes (e.g., REITs, inflation-linked bonds) with dynamic covariance estimation.

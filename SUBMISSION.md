# WealthPilot — Technical Submission Report

- **Candidate Name:** Anstish Sahana
- **Roll Number:** 2023503056
- **Institution:** Madras Institute of Technology, Anna University
- **Problem:** PS5 – Autonomous Portfolio Management System.
- **GitHub Repository URL:** https://github.com/Anstishsahana/wealthpilot
- **Commit Hash:** `220ae5053193d7646a4e8c1c1280461848256c7e` (core codebase)

---

## 1. Problem Definition

Autonomous portfolio management systems must adapt client portfolios across changing market regimes without violating client mandates. WealthPilot addresses **Problem Statement 5** by simulating **50 distinct client accounts** over **24 months** across Equities, Bonds, and Cash. The primary objective is **zero compliance breaches and zero unsuitable trades** under explicitly defined risk profiles, restriction rules, and allocation limits, using a lightweight local-first architecture.

---

## 2. Solution Approach with Use Case

WealthPilot implements a five-agent pipeline over deterministic CSV datasets (`data/clients.csv` and `data/market_returns.csv`). **Use Case:** A wealth advisor manages 50 clients spanning Conservative (`17`), Moderate (`19`), and Aggressive (`14`) profiles with tailored restrictions (`no_equities`, `no_bonds`, `min_cash_25`, `max_equity_40`). At Month 0, each client receives a compliant 100% target allocation. Across Months 1–24, monthly market returns drift weights; rebalancing occurs only when drift exceeds `2%` or risk/bound thresholds are approached, eliminating unnecessary trades while enforcing centralized compliance validation.

---

## 3. User Interface Design

Built with **Streamlit** (`src/app.py`) and **Plotly**, the dashboard organizes workflows into three views:
1. **Main Dashboard & Analytics:** KPIs (50 clients, initial/final AUM, overall and average client returns, max drawdown, annualized volatility, approved/rejected trades, compliance violations) plus Plotly charts for 24-month AUM trajectory, monthly returns, aggregate allocation, risk distribution, and 50-client comparison.
2. **Client Details:** Account selector (`CLI-001`–`CLI-050`) displaying profile restrictions, risk utilization, asset allocation, monthly performance, and transaction history.
3. **Compliance Monitoring:** Summary metrics, rejection reason charts, filterable audit logs with CSV export, and a **Pre-Trade Compliance Gatekeeper Tester**.

---

## 4. System Architecture & Technical Approach

Five decoupled Python modules execute in sequence:
- **Client Profiling Agent (`client_agent.py`):** Validates CSV data and parses restriction tags into immutable `ClientConstraints`.
- **Portfolio Allocation Agent (`allocation_agent.py`):** Assigns target weights with a 5% boundary buffer and basis-point normalization totaling exactly `100.00%`.
- **Risk Monitoring Agent (`risk_agent.py`):** Computes ex-ante volatility ($\sqrt{w^T \Sigma w}$), realized volatility, drawdowns, and drift triggers.
- **Rebalancing Agent (`rebalancing_agent.py`):** Proposes minimal sell-first, buy-second trades (`>= $50` unless urgent).
- **Compliance Agent (`compliance_agent.py`):** Centralized pre-trade gatekeeper issuing single-use approval tokens via `validate_trade()` and recording every decision.

---

## 5. Invariants, Concurrency & Edge Conditions

Every order routes through `ComplianceAgent.validate_trade()` before `execute_trade()` mutates holdings:
1. Weights always total `100%`.
2. Prohibited or unknown assets (`no_equities`, `crypto`) are rejected.
3. Post-trade ex-ante risk stays below `max_permitted_risk`.
4. No trade executes without an `APPROVED` compliance token.
5. Rejected trades leave holdings bitwise identical.
6. Non-negative balances and finite positive trade amounts are enforced; market returns `<= -100%` are rejected.

Simulation executes deterministically in a single process without shared mutable state, avoiding concurrency hazards. Duplicate IDs, invalid restrictions, NaN/infinite inputs, oversells, and insufficient cash are guarded and unit-tested.

---

## 6. Empirical Benchmarks & Performance Metrics

Measured locally on Python 3.11.9 (`seed=42`, 50 clients, 24 months):

| Metric | Baseline Market | 1.5x Volatility Stress |
|---|---:|---:|
| Initial AUM | `$19,485,000.00` | `$19,485,000.00` |
| Final AUM (Month 24) | `$21,386,565.57` | `$20,821,378.01` |
| Overall / Avg Client Return | `+9.76%` / `+10.17%` | `+6.86%` / `+8.31%` |
| Max Drawdown / Volatility | `5.37%` / `7.31%` | `9.00%` / `10.96%` |
| Rebalance Triggers | `61 / 1,200` (`5.08%`) | `238 / 1,200` (`19.83%`) |
| Approved / Rejected Trades | `215` / `0` | `566` / `0` |
| Compliance Violations | **`0`** | **`0`** |
| End-to-End Runtime | `~254 ms` | `~274 ms` |

All **25 Pytest cases** pass (`2.89s`).

---

## 7. Trade-Off Analysis & Scalability Limits

- **Static Covariance vs. Dynamic Risk:** Fixed asset volatilities keep pre-trade checks O(1) and explainable, trading away regime-adaptive correlation estimation.
- **Drift-Band Rebalancing vs. Optimization:** A `2%` tolerance and `$50` threshold avoided `94.92%` of potential monthly trades in baseline without solver complexity.
- **In-Memory Pandas vs. Database:** Managing `1,250` monthly snapshots completes in ~254 ms locally; scaling beyond ~10,000 clients would warrant vectorized arrays and persistent storage.

---

## 8. AI Assistance Audit Log

AI coding assistance accelerated scaffolding, Streamlit layout, and Pytest authoring, with all formulas and benchmark outputs verified locally.

**Identified & Corrected AI Error:** Initial constraint code capped Aggressive `max_permitted_risk` at `0.18` in `PROFILE_DEFAULTS` despite client profiles permitting up to `0.22`, and unguarded 2-decimal rounding on `BUY` orders could overshoot `min_cash` by `$0.01`. Both defects were caught during review and corrected by updating `PROFILE_DEFAULTS` (`0.22`) and capping `BUY` trades against `deployable_cash = projected_cash - min_cash_dollars`.

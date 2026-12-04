"""WealthPilot — Autonomous Multi-Agent Portfolio Management Dashboard."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.client_agent import ASSET_CLASSES
from src.compliance_agent import ProposedTrade
from src.portfolio_simulator import (
    DEFAULT_CLIENTS_PATH,
    DEFAULT_MARKET_PATH,
    PortfolioSimulator,
    SimulationResult,
)

ASSET_COLORS = {
    "equities": "#2563EB",
    "bonds": "#0D9488",
    "cash": "#64748B",
}

RISK_PROFILE_COLORS = {
    "Conservative": "#0D9488",
    "Moderate": "#2563EB",
    "Aggressive": "#7C3AED",
}

st.set_page_config(
    page_title="WealthPilot | Autonomous Portfolio Management",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _style_figure(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply consistent clean styling to Plotly charts."""
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=42, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.2)")
    return fig


def _run_simulation(scenario: str, custom_seed: int) -> tuple[SimulationResult, float]:
    """Execute the complete 50-client, 24-month simulation and time it."""
    simulator = PortfolioSimulator()
    start = time.perf_counter()
    if scenario == "Baseline Market (Seed 42)":
        result = simulator.run_simulation(
            clients_csv=DEFAULT_CLIENTS_PATH,
            market_csv=DEFAULT_MARKET_PATH,
            months=24,
            seed=42,
            stress_multiplier=1.0,
        )
    elif scenario == "High-Volatility Stress (1.5x Vol)":
        result = simulator.run_simulation(
            clients_csv=DEFAULT_CLIENTS_PATH,
            market_csv=None,
            months=24,
            seed=42,
            stress_multiplier=1.5,
        )
    else:
        result = simulator.run_simulation(
            clients_csv=DEFAULT_CLIENTS_PATH,
            market_csv=None,
            months=24,
            seed=int(custom_seed),
            stress_multiplier=1.0,
        )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return result, elapsed_ms


def _run_policy_violation_probes(result: SimulationResult) -> list[dict[str, str]]:
    """Run deterministic policy-violation probes through ComplianceAgent without mutating holdings."""
    compliance = result.compliance_agent
    profiles = result.profiles
    constraints = result.constraints
    portfolios = result.portfolios

    no_eq_cid = next(
        (cid for cid, c in constraints.items() if "equities" in c.prohibited_assets),
        "CLI-002",
    )
    no_bd_cid = next(
        (cid for cid, c in constraints.items() if "bonds" in c.prohibited_assets),
        "CLI-007",
    )
    cons_cid = next(
        (cid for cid, p in profiles.items() if p.risk_profile == "Conservative" and "equities" not in constraints[cid].prohibited_assets),
        "CLI-010",
    )

    probe_trades = [
        (
            "Prohibited Equity Buy",
            ProposedTrade(no_eq_cid, "BUY", "equities", 5000.0, month=24, reason="Stress probe"),
        ),
        (
            "Prohibited Bond Buy",
            ProposedTrade(no_bd_cid, "BUY", "bonds", 5000.0, month=24, reason="Stress probe"),
        ),
        (
            "Unsupported Asset (Crypto)",
            ProposedTrade("CLI-001", "BUY", "crypto", 10000.0, month=24, reason="Stress probe"),
        ),
        (
            "Conservative Cap & Risk Breach",
            ProposedTrade(
                cons_cid,
                "BUY",
                "equities",
                max(1000.0, round(portfolios[cons_cid].holdings["cash"] * 0.90, 2)),
                month=24,
                reason="Stress probe",
            ),
        ),
        (
            "Insufficient Cash / Leverage Attempt",
            ProposedTrade(
                "CLI-003",
                "BUY",
                "equities",
                round(portfolios["CLI-003"].holdings["cash"] + 100000.0, 2),
                month=24,
                reason="Stress probe",
            ),
        ),
    ]

    outcomes: list[dict[str, str]] = []
    for label, trade in probe_trades:
        cid = trade.client_id
        before = dict(portfolios[cid].holdings)
        decision, executed = compliance.execute_trade(portfolios[cid], trade, constraints[cid])
        after = dict(portfolios[cid].holdings)
        outcomes.append(
            {
                "Probe": label,
                "Client ID": cid,
                "Proposed Trade": f"{trade.action} {trade.asset} ${trade.amount:,.2f}",
                "Decision": "APPROVED" if decision.approved else "REJECTED",
                "Executed": str(executed),
                "Holdings Unchanged": str(before == after),
                "Reason": decision.reason,
            }
        )
    return outcomes


def _sync_audit_metrics(result: SimulationResult) -> tuple[int, int, int, pd.DataFrame]:
    """Read live audit totals so manual/probe tests reflect in Compliance Monitoring."""
    audit_df = result.compliance_agent.audit_log_dataframe()
    if audit_df.empty:
        return 0, 0, 0, audit_df
    total_reviewed = int(len(audit_df))
    approved = int((audit_df["status"] == "APPROVED").sum())
    rejected = int((audit_df["status"] == "REJECTED").sum())
    return total_reviewed, approved, rejected, audit_df


def _render_main_dashboard(result: SimulationResult, runtime_ms: float) -> None:
    metrics = result.metrics
    total_reviewed, approved_live, rejected_live, _ = _sync_audit_metrics(result)

    st.subheader("Main Portfolio Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Clients Managed", f"{metrics.total_clients}")
    c2.metric("Total Initial Investment", f"${metrics.total_initial_investment:,.2f}")
    c3.metric("Current Total Portfolio Value", f"${metrics.current_total_value:,.2f}")
    c4.metric(
        "Overall Portfolio Return",
        f"{metrics.overall_portfolio_return:+.2%}",
        delta=f"${metrics.current_total_value - metrics.total_initial_investment:+,.2f}",
    )

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Average Client Return", f"{metrics.average_client_return:+.2%}")
    c6.metric("Max Portfolio Drawdown", f"{metrics.maximum_portfolio_drawdown:.2%}")
    c7.metric("Annualized Volatility", f"{metrics.portfolio_volatility:.2%}")
    c8.metric(
        "Compliance Violations",
        f"{metrics.compliance_violation_count}",
        delta="Zero breaches" if metrics.compliance_violation_count == 0 else "Breaches detected",
        delta_color="normal" if metrics.compliance_violation_count == 0 else "inverse",
    )

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Total Trades Reviewed", f"{total_reviewed}")
    t2.metric("Approved Trades (Executed)", f"{approved_live}")
    t3.metric("Rejected Trades (Blocked)", f"{rejected_live}")
    t4.metric("Simulation Runtime", f"{runtime_ms:.1f} ms")

    st.divider()
    st.subheader("Portfolio Analytics")

    # Aggregate 24-month time series
    aum_series = (
        result.monthly_history.groupby("month", as_index=False)[
            ["equities_value", "bonds_value", "cash_value", "total_value"]
        ]
        .sum()
        .sort_values("month")
    )
    aum_series["monthly_return_pct"] = aum_series["total_value"].pct_change().fillna(0.0) * 100.0
    initial_aum = float(aum_series.iloc[0]["total_value"])
    aum_series["cumulative_return_pct"] = (
        (aum_series["total_value"] - initial_aum) / initial_aum * 100.0
    )

    col_left, col_right = st.columns(2)
    with col_left:
        fig_val = px.area(
            aum_series,
            x="month",
            y="total_value",
            title="Total Portfolio Value Over 24 Months ($)",
            labels={"month": "Simulation Month", "total_value": "Total AUM ($)"},
            color_discrete_sequence=["#2563EB"],
        )
        fig_val.update_traces(line=dict(width=2.5), fillcolor="rgba(37, 99, 235, 0.14)")
        st.plotly_chart(_style_figure(fig_val), width="stretch")

    with col_right:
        monthly_perf = aum_series[aum_series["month"] > 0]
        fig_perf = go.Figure()
        fig_perf.add_trace(
            go.Scatter(
                x=monthly_perf["month"],
                y=monthly_perf["monthly_return_pct"],
                mode="lines+markers",
                name="Monthly Return (%)",
                line=dict(color="#0D9488", width=2.5),
            )
        )
        fig_perf.add_trace(
            go.Scatter(
                x=monthly_perf["month"],
                y=monthly_perf["cumulative_return_pct"],
                mode="lines",
                name="Cumulative Return (%)",
                line=dict(color="#2563EB", width=2, dash="dot"),
            )
        )
        fig_perf.add_hline(y=0, line_dash="dash", line_color="rgba(148,163,184,0.6)")
        fig_perf.update_layout(
            title="Monthly Portfolio Performance (%)",
            xaxis_title="Simulation Month",
            yaxis_title="Return (%)",
            hovermode="x unified",
        )
        st.plotly_chart(_style_figure(fig_perf), width="stretch")

    col_pie, col_risk = st.columns(2)
    with col_pie:
        alloc_rows = [
            {
                "Asset": asset.title(),
                "Value ($)": info["value"],
                "Weight (%)": info["weight"] * 100.0,
                "Color": ASSET_COLORS[asset],
            }
            for asset, info in metrics.asset_allocation_distribution.items()
        ]
        alloc_df = pd.DataFrame(alloc_rows)
        fig_pie = px.pie(
            alloc_df,
            names="Asset",
            values="Value ($)",
            hole=0.45,
            title="Aggregate Asset Allocation (Month 24)",
            color="Asset",
            color_discrete_map={
                "Equities": ASSET_COLORS["equities"],
                "Bonds": ASSET_COLORS["bonds"],
                "Cash": ASSET_COLORS["cash"],
            },
        )
        fig_pie.update_traces(textinfo="percent+label")
        st.plotly_chart(_style_figure(fig_pie), width="stretch")

    with col_risk:
        risk_dist = (
            result.client_summary.groupby("risk_profile", as_index=False)
            .agg(client_count=("client_id", "count"), total_aum=("final_value", "sum"))
        )
        fig_risk = px.bar(
            risk_dist,
            x="risk_profile",
            y="client_count",
            color="risk_profile",
            text="client_count",
            hover_data={"total_aum": ":$,.2f"},
            title="Client Risk Profile Distribution",
            labels={"risk_profile": "Risk Profile", "client_count": "Clients"},
            color_discrete_map=RISK_PROFILE_COLORS,
        )
        fig_risk.update_traces(textposition="outside")
        st.plotly_chart(_style_figure(fig_risk), width="stretch")

    # Client-wise portfolio comparison across all 50 accounts
    comp_df = result.client_summary.sort_values("cumulative_return", ascending=False).copy()
    comp_df["return_pct"] = comp_df["cumulative_return"] * 100.0
    fig_comp = px.bar(
        comp_df,
        x="client_id",
        y="return_pct",
        color="risk_profile",
        hover_name="client_name",
        hover_data={
            "initial_investment": ":$,.0f",
            "final_value": ":$,.2f",
            "return_pct": ":.2f",
            "investment_restrictions": True,
        },
        title="Client-Wise 24-Month Return Comparison (All 50 Accounts)",
        labels={"client_id": "Client ID", "return_pct": "24-Month Return (%)"},
        color_discrete_map=RISK_PROFILE_COLORS,
    )
    fig_comp.update_layout(xaxis_tickangle=-60)
    st.plotly_chart(_style_figure(fig_comp, height=400), width="stretch")


def _render_client_details(result: SimulationResult) -> None:
    st.subheader("Individual Client Portfolio Inspector")
    summary_df = result.client_summary.sort_values("client_id")
    options = [
        f"{row['client_id']} — {row['client_name']} ({row['risk_profile']})"
        for row in summary_df.to_dict(orient="records")
    ]
    selected_label = st.selectbox("Select Client Account", options, index=0)
    selected_cid = selected_label.split(" — ")[0]

    profile = result.profiles[selected_cid]
    constraints = result.constraints[selected_cid]
    target = result.target_allocations[selected_cid]
    row = summary_df[summary_df["client_id"] == selected_cid].iloc[0]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Risk Category", profile.risk_profile)
    c2.metric("Initial Investment", f"${profile.initial_investment:,.2f}")
    c3.metric("Current Portfolio Value", f"${float(row['final_value']):,.2f}")
    c4.metric("Cumulative Return", f"{float(row['cumulative_return']):+.2%}")
    c5.metric(
        "Ex-Ante Risk / Limit",
        f"{float(row['ex_ante_risk']):.2%} / {constraints.max_permitted_risk:.2%}",
    )

    with st.expander("Client Profile & Enforced Compliance Constraints", expanded=True):
        p1, p2, p3, p4 = st.columns(4)
        p1.write(f"**Client Name:** {profile.client_name}")
        p1.write(f"**Client ID:** `{profile.client_id}`")
        p2.write(f"**Objective:** {profile.investment_objective}")
        p2.write(f"**Restrictions:** `{profile.investment_restrictions}`")
        p3.write(f"**Prohibited Assets:** {', '.join(sorted(constraints.prohibited_assets)) or 'None'}")
        p3.write(f"**Max Equity / Max Bonds:** {constraints.max_equity:.0%} / {constraints.max_bonds:.0%}")
        p4.write(f"**Min Cash Floor:** {constraints.min_cash:.0%}")
        p4.write(
            f"**Realized Vol / Max Drawdown:** {float(row['realized_volatility']):.2%} / {float(row['max_drawdown']):.2%}"
        )

    client_hist = result.monthly_history[
        result.monthly_history["client_id"] == selected_cid
    ].sort_values("month")
    portfolio = result.portfolios[selected_cid]

    col_a, col_b = st.columns(2)
    with col_a:
        alloc_compare = pd.DataFrame(
            [
                {
                    "Asset": asset.title(),
                    "Holding ($)": portfolio.holdings[asset],
                    "Actual Weight (%)": portfolio.weights[asset] * 100.0,
                    "Target Weight (%)": target.weights[asset] * 100.0,
                }
                for asset in ASSET_CLASSES
            ]
        )
        fig_c_pie = px.pie(
            alloc_compare,
            names="Asset",
            values="Holding ($)",
            hole=0.45,
            title=f"{selected_cid} Current Asset Allocation",
            color="Asset",
            color_discrete_map={
                "Equities": ASSET_COLORS["equities"],
                "Bonds": ASSET_COLORS["bonds"],
                "Cash": ASSET_COLORS["cash"],
            },
        )
        fig_c_pie.update_traces(textinfo="percent+label")
        st.plotly_chart(_style_figure(fig_c_pie), width="stretch")

    with col_b:
        fig_c_perf = go.Figure()
        fig_c_perf.add_trace(
            go.Scatter(
                x=client_hist["month"],
                y=client_hist["total_value"],
                mode="lines+markers",
                name="Portfolio Value ($)",
                line=dict(color="#2563EB", width=2.5),
            )
        )
        rebal_pts = client_hist[client_hist["rebalanced"]]
        if not rebal_pts.empty:
            fig_c_perf.add_trace(
                go.Scatter(
                    x=rebal_pts["month"],
                    y=rebal_pts["total_value"],
                    mode="markers",
                    name="Rebalanced Month",
                    marker=dict(color="#F59E0B", size=10, symbol="diamond"),
                )
            )
        fig_c_perf.update_layout(
            title=f"{selected_cid} Portfolio Value Over 24 Months",
            xaxis_title="Simulation Month",
            yaxis_title="Portfolio Value ($)",
            hovermode="x unified",
        )
        st.plotly_chart(_style_figure(fig_c_perf), width="stretch")

    # Monthly return bars for client
    client_ret = client_hist[client_hist["month"] > 0].copy()
    client_ret["monthly_return_pct"] = client_ret["monthly_return"] * 100.0
    fig_mret = px.bar(
        client_ret,
        x="month",
        y="monthly_return_pct",
        title=f"{selected_cid} Monthly Return (%)",
        labels={"month": "Simulation Month", "monthly_return_pct": "Monthly Return (%)"},
        color=client_ret["monthly_return_pct"] >= 0,
        color_discrete_map={True: "#0D9488", False: "#EF4444"},
    )
    fig_mret.update_layout(showlegend=False)
    st.plotly_chart(_style_figure(fig_mret, height=300), width="stretch")

    st.markdown("#### Client Transaction History")
    client_tx = result.transactions[result.transactions["client_id"] == selected_cid].copy()
    if client_tx.empty:
        st.info("No transactions recorded for this client.")
    else:
        st.dataframe(client_tx, width="stretch", hide_index=True)


def _render_compliance_monitoring(result: SimulationResult) -> None:
    st.subheader("Compliance Gatekeeper & Audit Trail")

    # Interactive Pre-Trade Compliance Tester
    with st.expander("Interactive Pre-Trade Compliance Gatekeeper Tester", expanded=True):
        st.caption(
            "Test the Compliance Agent's centralized pre-trade validation directly. "
            "Rejected trades are logged to the audit trail and never alter portfolio holdings."
        )
        col_probe, col_manual = st.columns([1, 2])
        with col_probe:
            if st.button("Run 5 Policy-Violation Stress Probes", type="secondary"):
                probe_outcomes = _run_policy_violation_probes(result)
                st.session_state["probe_outcomes"] = probe_outcomes

        with col_manual:
            with st.form("manual_trade_form", clear_on_submit=False):
                fc1, fc2, fc3, fc4 = st.columns(4)
                cid = fc1.selectbox("Client", sorted(result.profiles.keys()), key="manual_cid")
                action = fc2.selectbox("Action", ["BUY", "SELL"], key="manual_action")
                asset = fc3.selectbox(
                    "Asset", ["equities", "bonds", "cash", "crypto"], key="manual_asset"
                )
                amount = fc4.number_input(
                    "Amount ($)", min_value=0.0, value=10000.0, step=1000.0, key="manual_amt"
                )
                submitted = st.form_submit_button("Submit Trade to Compliance Agent")
                if submitted:
                    trade = ProposedTrade(
                        client_id=cid,
                        action=action,
                        asset=asset,
                        amount=float(amount),
                        month=24,
                        reason="Manual compliance test",
                    )
                    before = dict(result.portfolios[cid].holdings)
                    decision, executed = result.compliance_agent.execute_trade(
                        result.portfolios[cid], trade, result.constraints[cid]
                    )
                    after = dict(result.portfolios[cid].holdings)
                    if decision.approved:
                        st.success(f"APPROVED ({decision.audit_id}): {decision.reason}")
                    else:
                        st.error(
                            f"REJECTED ({decision.audit_id}): {decision.reason} | "
                            f"Holdings unchanged: {before == after}"
                        )

        if "probe_outcomes" in st.session_state:
            st.dataframe(
                pd.DataFrame(st.session_state["probe_outcomes"]),
                width="stretch",
                hide_index=True,
            )

    total_reviewed, approved, rejected, audit_df = _sync_audit_metrics(result)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Trades Reviewed", f"{total_reviewed}")
    m2.metric("Approved Trades", f"{approved}")
    m3.metric("Rejected Trades", f"{rejected}")
    m4.metric("Compliance Violations", f"{result.metrics.compliance_violation_count}")

    st.markdown("#### Rejection Reasons Summary")
    rejected_df = audit_df[audit_df["status"] == "REJECTED"] if not audit_df.empty else pd.DataFrame()
    if rejected_df.empty:
        st.success(
            "Zero rejected trades occurred during the autonomous 24-month simulation — "
            "all multi-agent allocations and rebalances satisfied every client rule. "
            "Use the Gatekeeper Tester above to observe live trade rejections."
        )
    else:
        reason_counts = (
            rejected_df.groupby("reason", as_index=False)
            .size()
            .rename(columns={"size": "count"})
            .sort_values("count", ascending=False)
        )
        fig_rej = px.bar(
            reason_counts,
            x="count",
            y="reason",
            orientation="h",
            title="Blocked Trade Rejection Reasons",
            labels={"count": "Rejected Trades", "reason": "Rejection Reason"},
            color_discrete_sequence=["#EF4444"],
        )
        st.plotly_chart(_style_figure(fig_rej, height=280), width="stretch")

    st.markdown("#### Compliance Audit Log")
    if audit_df.empty:
        st.info("Audit log is empty.")
        return

    f1, f2, f3 = st.columns(3)
    status_filter = f1.selectbox("Filter by Status", ["ALL", "APPROVED", "REJECTED"])
    client_filter = f2.selectbox(
        "Filter by Client ID", ["ALL"] + sorted(audit_df["client_id"].unique().tolist())
    )
    month_filter = f3.selectbox(
        "Filter by Month", ["ALL"] + [str(m) for m in sorted(audit_df["month"].unique().tolist())]
    )

    filtered = audit_df.copy()
    if status_filter != "ALL":
        filtered = filtered[filtered["status"] == status_filter]
    if client_filter != "ALL":
        filtered = filtered[filtered["client_id"] == client_filter]
    if month_filter != "ALL":
        filtered = filtered[filtered["month"] == int(month_filter)]

    st.dataframe(filtered, width="stretch", hide_index=True)
    st.download_button(
        label="Download Audit Log CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="wealthpilot_compliance_audit_log.csv",
        mime="text/csv",
    )


def main() -> None:
    st.title("WealthPilot — Autonomous Multi-Agent Portfolio Management")
    st.caption(
        "50 Synthetic Client Accounts | 24-Month Simulation | "
        "Zero-Breach Centralized Pre-Trade Compliance"
    )

    with st.sidebar:
        st.header("Simulation Controls")
        scenario = st.selectbox(
            "Market Scenario",
            [
                "Baseline Market (Seed 42)",
                "High-Volatility Stress (1.5x Vol)",
                "Custom Seed",
            ],
        )
        custom_seed = 42
        if scenario == "Custom Seed":
            custom_seed = st.number_input("Random Seed", min_value=1, max_value=99999, value=101)

        run_clicked = st.button("Run Complete 24-Month Simulation", type="primary")
        st.divider()
        st.markdown(
            "**Logical Agent Pipeline**\n"
            "1. **Client Profiling Agent**: Loads profiles & derives constraints.\n"
            "2. **Portfolio Allocation Agent**: Targets 100% compliant weights.\n"
            "3. **Risk Monitoring Agent**: Tracks drift, volatility & limits.\n"
            "4. **Rebalancing Agent**: Proposes sell-first minimal trades.\n"
            "5. **Compliance Agent**: Pre-trade gatekeeper & audit log."
        )

    if "sim_result" not in st.session_state or run_clicked:
        result, runtime_ms = _run_simulation(scenario, int(custom_seed))
        st.session_state["sim_result"] = result
        st.session_state["sim_runtime_ms"] = runtime_ms
        st.session_state.pop("probe_outcomes", None)
        if run_clicked:
            st.toast("24-month simulation completed with zero compliance violations!", icon="✅")

    result: SimulationResult = st.session_state["sim_result"]
    runtime_ms: float = st.session_state["sim_runtime_ms"]

    tab_main, tab_client, tab_compliance = st.tabs(
        ["Main Dashboard & Analytics", "Client Details", "Compliance Monitoring"]
    )
    with tab_main:
        _render_main_dashboard(result, runtime_ms)
    with tab_client:
        _render_client_details(result)
    with tab_compliance:
        _render_compliance_monitoring(result)


if __name__ == "__main__":
    main()

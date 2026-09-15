"""
FraudGuarder — Real-Time Transaction Risk Monitor
Streamlit dashboard for the Simulated Real-Time Evaluation Phase.
"""
import sys
import time
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.simulation import SimulationEngine, PaySimScorer

st.set_page_config(
    page_title="FraudGuarder",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Colour palette ─────────────────────────────────────────────────────────────
BG      = "#eef2f7"
CARD    = "#ffffff"
SIDEBAR = "#1e293b"
PRIMARY = "#4f46e5"
LOW     = "#16a34a";  LOW_BG  = "#dcfce7"
MEDIUM  = "#d97706";  MED_BG  = "#fef3c7"
HIGH    = "#dc2626";  HIGH_BG = "#fee2e2"
MUTED   = "#64748b"
BORDER  = "#e2e8f0"

# ── Load styles from external file ─────────────────────────────────────────────
_css_path = Path(__file__).parent / "style.css"
st.markdown(f"<style>{_css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
def _init():
    defaults = {
        "engine":        SimulationEngine(),
        "scorer":        PaySimScorer(),
        "running":       False,
        "loaded":        False,
        "dataset":       "PaySim",
        "classifier":    "XGBoost",
        "scorer_result": None,
        "auto_loaded":   False,
        "selected_txn":  None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()
st.session_state.dataset = "PaySim"
st.session_state.classifier = "XGBoost"
engine: SimulationEngine = st.session_state.engine
scorer: PaySimScorer     = st.session_state.scorer

# ── Auto-load PaySim with XGBoost on first run ───────────────────────────────────
if not st.session_state.auto_loaded and not st.session_state.loaded:
    st.session_state.auto_loaded = True
    try:
        engine.load("PaySim", "XGBoost")
        st.session_state.loaded   = True
        st.session_state.dataset  = "PaySim"
        st.session_state.classifier = "XGBoost"
        try:
            scorer.load()
        except Exception:
            pass
    except Exception:
        pass

# ── Constants ──────────────────────────────────────────────────────────────────
DATASETS    = ["PaySim"]
CLASSIFIERS = ["XGBoost"]
SPEEDS      = {"Slow  (500 ms)": 500, "Normal (150 ms)": 150, "Fast  (30 ms)": 30}

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ FraudGuarder")
    st.markdown("*Simulated Real-Time Transaction Monitor*")
    st.markdown("---")
    st.markdown("#### SIMULATION CONFIG")

    ds_choice  = st.selectbox("Dataset", DATASETS, index=0, disabled=True)
    clf_choice = st.selectbox("Classifier", CLASSIFIERS, index=0, disabled=True)
    speed_lbl  = st.select_slider("Speed", options=list(SPEEDS.keys()), value="Normal (150 ms)")
    speed_ms   = SPEEDS[speed_lbl]

    st.markdown("---")
    st.markdown("#### CONTROLS")

    if not st.session_state.loaded:
        if st.button("⚡ Load Models & Data", type="primary", use_container_width=True):
            with st.spinner("Loading..."):
                try:
                    engine.load(ds_choice, clf_choice)
                    st.session_state.loaded = True
                    st.session_state.running = False
                    if ds_choice == "PaySim" and not scorer.loaded:
                        try:
                            scorer.load()
                        except Exception:
                            pass
                    st.success("Models loaded.")
                except FileNotFoundError as exc:
                    st.error(str(exc))
    else:
        c1, c2 = st.columns(2)
        with c1:
            if not st.session_state.running:
                if st.button("▶ Start", type="primary", use_container_width=True):
                    if engine.is_done():
                        engine.reset()
                    st.session_state.running = True
                    st.rerun()
            else:
                if st.button("⏸ Pause", use_container_width=True):
                    st.session_state.running = False
                    st.rerun()
        with c2:
            if st.button("↺ Reset", use_container_width=True):
                engine.reset()
                st.session_state.running = False
                st.rerun()

        if engine.n_total() > 0:
            st.progress(engine.position / engine.n_total())
            st.caption(f"{engine.position:,} / {engine.n_total():,} transactions")

# ── Pull current stats ─────────────────────────────────────────────────────────
summary  = engine.get_summary()
all_txns = list(reversed(engine.results))   # newest first
alerts   = engine.get_high_risk_alerts()
latency  = engine.get_latency_series()

# ── Status pill ────────────────────────────────────────────────────────────────
if engine.is_done() and summary["total"] > 0:
    sh = '<span class="sb-done">✓ Complete</span>'
elif st.session_state.running:
    sh = '<span class="sb-live">● Live</span>'
elif st.session_state.loaded:
    sh = '<span class="sb-paused">⏸ Paused</span>'
else:
    sh = '<span class="sb-idle">— Idle</span>'

# ── Page header ────────────────────────────────────────────────────────────────
st.markdown(
    f'<div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:18px">'
    f'<div>'
    f'<div style="font-size:1.75rem;font-weight:800;color:#0f172a">Simulated Real-Time Transaction Risk Monitor</div>'
    f'<div style="font-size:.88rem;color:{MUTED};margin-top:3px">'
    f'{ds_choice} · {clf_choice} · {engine.n_total():,} transactions</div>'
    f'</div>'
    f'<div style="padding-top:6px">{sh}</div>'
    f'</div>',
    unsafe_allow_html=True,
)

# ── KPI row ────────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)

accuracy  = summary["accuracy"]
acc_color = LOW if accuracy >= 90 else MEDIUM if accuracy >= 75 else HIGH
flagged_pct = summary["high_risk_detected"] / max(summary["total"], 1) * 100

with k1:
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-value">{summary["total"]:,}</div>'
        f'<div class="kpi-label">Transactions Scored</div>'
        f'<div class="kpi-delta">of {engine.n_total():,} total</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

with k2:
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-value" style="color:{HIGH}">{summary["high_risk_detected"]:,}</div>'
        f'<div class="kpi-label">High Risk Flagged</div>'
        f'<div class="kpi-delta">{flagged_pct:.1f}% of scored</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

with k3:
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-value" style="color:{acc_color}">'
        f'{accuracy:.1f}<small style="font-size:1.1rem;font-weight:600">%</small></div>'
        f'<div class="kpi-label">Model Accuracy</div>'
        f'<div class="kpi-delta">on scored transactions</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

with k4:
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-value" style="color:{PRIMARY}">'
        f'{summary["avg_latency_ms"]:.2f}'
        f'<small style="font-size:1rem;font-weight:500">ms</small></div>'
        f'<div class="kpi-label">Avg Prediction Latency</div>'
        f'<div class="kpi-delta">per transaction</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

st.markdown("---")

# ── Row 1: Live Feed  +  Right panels ─────────────────────────────────────────
cf, cd = st.columns([3, 2], gap="medium")

with cf:
    # ── Live transaction feed (original coloured card style + scrollable) ──
    with st.container(border=True):
        st.markdown('<div class="panel-title">Live Transaction Feed</div>', unsafe_allow_html=True)
        if not all_txns:
            st.markdown(
                f'<div style="color:#94a3b8;padding:30px;text-align:center">'
                f'Load models and press ▶ Start.</div>',
                unsafe_allow_html=True,
            )
        else:
            # Build all cards as a single HTML block (no per-row st.markdown = fast)
            # Show up to last 200 in the scrollable div
            display_txns = all_txns[:200]
            cards_html = ""
            for r in display_txns:
                rk = r["predicted_label"].split()[0].lower()
                cards_html += (
                    f'<div class="txn-card txn-{rk}">'
                    f'<div>'
                    f'<span style="font-weight:700;color:#0f172a">TXN #{r["txn_id"]:,}</span>'
                    f'<span style="color:{MUTED};margin-left:10px">${r["amount"]:,.2f}</span>'
                    f'</div>'
                    f'<div style="display:flex;gap:8px;align-items:center">'
                    f'<span class="badge badge-{rk}">{r["predicted_label"]}</span>'
                    f'<span style="font-size:.72rem;color:{MUTED}">{r["confidence"]}%</span>'
                    f'</div>'
                    f'</div>'
                )
            st.markdown(
                f'<div style="max-height:370px;overflow-y:auto;padding-right:4px;'
                f'scrollbar-width:thin;scrollbar-color:{BORDER} transparent">'
                f'{cards_html}</div>',
                unsafe_allow_html=True,
            )

    # ── Transaction detail (shown when user clicks a number input) ──
    if all_txns:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Transaction Detail</div>', unsafe_allow_html=True)
            max_id = max(r["txn_id"] for r in all_txns)
            txn_id = st.number_input(
                "Enter TXN # to inspect", min_value=1, max_value=max_id,
                value=max_id, step=1, key="txn_detail_input",
            )
            detail = next((r for r in engine.results if r["txn_id"] == txn_id), None)
            if detail:
                d1, d2, d3 = st.columns(3)
                with d1:
                    st.metric("Risk Level", detail["predicted_label"])
                    st.metric("Confidence", f"{detail['confidence']}%")
                with d2:
                    st.metric("Amount", f"${detail['amount']:,.2f}")
                    st.metric("Latency", f"{detail['latency_ms']:.3f} ms")
                with d3:
                    prob_fig = go.Figure(go.Bar(
                        x=["Low", "Med", "High"],
                        y=[p * 100 for p in detail["probabilities"]],
                        marker_color=[LOW, MEDIUM, HIGH],
                        text=[f"{p*100:.0f}%" for p in detail["probabilities"]],
                        textposition="auto",
                        textfont=dict(size=9),
                    ))
                    prob_fig.update_layout(
                        margin=dict(t=2, b=2, l=2, r=2), height=100,
                        showlegend=False,
                        yaxis=dict(visible=False),
                        xaxis=dict(tickfont=dict(size=9)),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(prob_fig, key="detail_prob",
                                    use_container_width=True,
                                    config={"displayModeBar": False})

    # ── Prediction latency ──
    with st.container(border=True):
        st.markdown('<div class="panel-title">Prediction Latency (ms)</div>', unsafe_allow_html=True)
        if not latency:
            st.markdown(
                f'<div style="color:#94a3b8;padding:20px;text-align:center">'
                f'Latency data will appear once scoring begins.</div>',
                unsafe_allow_html=True,
            )
        else:
            series = latency[-300:]   # last 300 for performance
            avg    = float(np.mean(latency))
            fig_l  = go.Figure()
            fig_l.add_trace(go.Scatter(
                y=series, mode="lines", fill="tozeroy",
                line=dict(color=PRIMARY, width=1.5),
                fillcolor="rgba(79,70,229,0.08)",
                hovertemplate="TXN %{x}: %{y:.3f}ms<extra></extra>",
            ))
            fig_l.add_hline(
                y=avg, line_dash="dot", line_color="#94a3b8",
                annotation_text=f"avg {avg:.3f}ms",
                annotation_font=dict(color=MUTED, size=10),
            )
            fig_l.update_layout(
                margin=dict(t=8, b=8, l=8, r=8),
                height=180,
                xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
                yaxis=dict(showgrid=True, gridcolor="#f1f5f9", zeroline=False,
                           tickfont=dict(size=9, color=MUTED)),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
            )
            st.plotly_chart(fig_l, key="latency_chart",
                            use_container_width=True,
                            config={"displayModeBar": False})

with cd:
    # ── Alert log ──
    with st.container(border=True):
        st.markdown(
            '<div class="panel-title">'
            '<span class="material-symbols-outlined" style="font-size:1.15rem; vertical-align:middle; margin-right:6px; color:#dc2626;">warning</span>'
            'High-Risk Alert Log'
            '</div>', 
            unsafe_allow_html=True
        )
        if not alerts:
            st.markdown(
                f'<div style="color:#94a3b8;padding:16px;text-align:center;font-size:.82rem">'
                f'No high-risk transactions yet.</div>',
                unsafe_allow_html=True,
            )
        else:
            alert_html = ""
            for a in reversed(alerts):
                alert_html += (
                    f'<div class="alert-row">'
                    f'<div>'
                    f'<span style="font-weight:700;color:#0f172a">#{a["txn_id"]:,}</span>'
                    f'<span style="color:{HIGH};margin-left:8px;font-weight:600;font-size:.78rem">HIGH RISK</span>'
                    f'</div>'
                    f'<span style="color:{MUTED};font-size:.80rem">${a["amount"]:,.0f}</span>'
                    f'</div>'
                )
            st.markdown(
                f'<div style="max-height:180px;overflow-y:auto;scrollbar-width:thin;'
                f'scrollbar-color:{BORDER} transparent">{alert_html}</div>',
                unsafe_allow_html=True,
            )

    # ── Risk distribution ──
    with st.container(border=True):
        st.markdown('<div class="panel-title">Risk Distribution</div>', unsafe_allow_html=True)
        rc  = summary["risk_counts"]
        tot = sum(rc.values())
        if tot == 0:
            st.markdown(
                f'<div style="color:#94a3b8;padding:40px;text-align:center;font-size:.85rem">'
                f'Distribution will appear once scoring begins.</div>',
                unsafe_allow_html=True,
            )
        else:
            fig_d = go.Figure(go.Pie(
                labels=["Low Risk", "Medium Risk", "High Risk"],
                values=[rc[0], rc[1], rc[2]],
                hole=0.62,
                marker=dict(colors=[LOW, MEDIUM, HIGH], line=dict(color="#fff", width=2)),
                textinfo="percent",
                textfont=dict(size=11, family="Inter"),
                hovertemplate="%{label}: %{value:,}<extra></extra>",
            ))
            fig_d.add_annotation(
                text=f"<b>{tot:,}</b><br>scored",
                x=0.5, y=0.5,
                font=dict(size=15, family="Inter", color="#0f172a"),
                showarrow=False,
            )
            fig_d.update_layout(
                margin=dict(t=10, b=40, l=10, r=10),
                height=280,
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.15,
                            x=0.5, xanchor="center", font=dict(size=11, family="Inter")),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_d, key="risk_donut", use_container_width=True,
                            config={"displayModeBar": False})

# ── Manual scorer — PaySim only ────────────────────────────────────────────────
if st.session_state.loaded and scorer.loaded:
    st.markdown("---")
    st.markdown("### Score a Custom Transaction")
    with st.form("manual_scorer", clear_on_submit=False):
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            m_amt  = st.number_input("Transaction Amount ($)", min_value=0.0, value=5000.0,  step=100.0)
            m_type = st.selectbox("Transaction Type", ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"])
        with fc2:
            m_ob_o = st.number_input("Old Balance — Origin ($)",      min_value=0.0, value=10000.0, step=500.0)
            m_nb_o = st.number_input("New Balance — Origin ($)",      min_value=0.0, value=5000.0,  step=500.0)
        with fc3:
            m_ob_d = st.number_input("Old Balance — Destination ($)", min_value=0.0, value=0.0,     step=500.0)
            m_nb_d = st.number_input("New Balance — Destination ($)", min_value=0.0, value=5000.0,  step=500.0)

        submitted = st.form_submit_button("Score Transaction", type="primary", use_container_width=True)
        if submitted:
            with st.spinner("Scoring transaction..."):
                try:
                    st.session_state.scorer_result = scorer.score(
                        m_amt, m_type, m_ob_o, m_nb_o, m_ob_d, m_nb_d)
                except Exception as exc:
                    st.error(f"Scoring error: {exc}")

    r = st.session_state.scorer_result
    if r:
        RC = {0: LOW,    1: MEDIUM, 2: HIGH}
        RB = {0: LOW_BG, 1: MED_BG, 2: HIGH_BG}
        col = RC[r["predicted_risk"]]
        bg  = RB[r["predicted_risk"]]

        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown(
                f'<div class="kpi-card" style="border-top:4px solid {col}">'
                f'<div class="kpi-value" style="color:{col}">{r["predicted_label"]}</div>'
                f'<div class="kpi-label">Risk Prediction</div>'
                f'<div class="kpi-delta">{r["confidence"]}% confidence</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-value">{r["latency_ms"]:.3f}'
                f'<small style="font-size:1rem;font-weight:500">ms</small></div>'
                f'<div class="kpi-label">Prediction Latency</div>'
                f'<div class="kpi-delta">end-to-end pipeline time</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with s3:
            fb = go.Figure(go.Bar(
                x=["Low", "Medium", "High"],
                y=[p * 100 for p in r["probabilities"]],
                marker_color=[LOW, MEDIUM, HIGH],
                text=[f"{p * 100:.1f}%" for p in r["probabilities"]],
                textposition="auto",
                textfont=dict(size=10, family="Inter"),
            ))
            fb.update_layout(
                margin=dict(t=4, b=4, l=4, r=4), height=140,
                showlegend=False,
                yaxis=dict(visible=False),
                xaxis=dict(tickfont=dict(size=10, family="Inter")),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fb, use_container_width=True, config={"displayModeBar": False})

# ── Simulation loop ────────────────────────────────────────────────────────────
if st.session_state.running and not engine.is_done():
    result = engine.score_next()
    if result and result["predicted_risk"] == 2:
        st.toast(
            f" HIGH RISK — TXN #{result['txn_id']:,}  |  ${result['amount']:,.0f}",
            icon=":material/warning:"
        )


    time.sleep(speed_ms / 1000)
    st.rerun()
elif engine.is_done() and st.session_state.running:
    st.session_state.running = False
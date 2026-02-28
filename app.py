"""
app.py — Streamlit Dashboard for Financial Impulse Behaviour Detection
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json

from utils import (
    load_data, get_user_transactions, get_user_risk,
    generate_behavioural_explanation, get_top_trigger, get_overview_stats
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ImpulseIQ — Financial Behaviour Analytics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #16213e 100%);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid #0f3460;
    }
    .metric-value {
        font-size: 2.4rem;
        font-weight: 800;
        color: #e94560;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #a0aec0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .risk-high { color: #e94560; font-weight: bold; }
    .risk-medium { color: #f6ad55; font-weight: bold; }
    .risk-low { color: #68d391; font-weight: bold; }
    .section-header {
        border-left: 4px solid #e94560;
        padding-left: 12px;
        margin: 1.5rem 0 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Load Data ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_all():
    txn, risk = load_data()
    with open("metrics.json") as f:
        metrics = json.load(f)
    return txn, risk, metrics

txn_df, risk_df, model_metrics = load_all()
stats = get_overview_stats(risk_df)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/brain.png", width=64)
    st.title("ImpulseIQ")
    st.caption("Detecting Financial Impulse Behaviour in Young Adults")
    st.divider()

    page = st.radio(
        "Navigate",
        ["📊 Overview Dashboard", "🔍 User Behaviour Explorer", "🧠 Impulse Risk Explanation"],
        label_visibility="collapsed"
    )
    st.divider()
    st.caption("Model: Random Forest (class-balanced)")
    st.caption(f"Accuracy: {model_metrics['accuracy']*100:.1f}%  |  Recall: {model_metrics['recall']*100:.1f}%")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview Dashboard":
    st.title("📊 Impulse Behaviour — Overview Dashboard")
    st.caption("Population-level summary of impulsive spending risk across 100 synthetic users.")

    # KPI Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{stats['total_users']}</div>
            <div class="metric-label">Total Users</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:#e94560">{stats['high_risk']}</div>
            <div class="metric-label">High Risk Users</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:#f6ad55">{stats['pct_high']}%</div>
            <div class="metric-label">% High Risk</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:#68d391">{stats['avg_risk_percentile']}</div>
            <div class="metric-label">Avg Risk Percentile</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.markdown('<div class="section-header"><b>Risk Score Distribution</b></div>', unsafe_allow_html=True)
        fig_hist = px.histogram(
            risk_df, x='risk_score_pct', nbins=25,
            color='risk_tier',
            color_discrete_map={'Low': '#68d391', 'Medium': '#f6ad55', 'High': '#e94560'},
            labels={'risk_score_pct': 'Impulse Risk Percentile', 'count': 'Users'},
            template='plotly_dark'
        )
        fig_hist.update_layout(
            bargap=0.05, legend_title='Risk Tier',
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_right:
        st.markdown('<div class="section-header"><b>Risk Tier Breakdown</b></div>', unsafe_allow_html=True)
        tier_counts = risk_df['risk_tier'].value_counts().reset_index()
        tier_counts.columns = ['Tier', 'Count']
        fig_pie = px.pie(
            tier_counts, names='Tier', values='Count',
            color='Tier',
            color_discrete_map={'Low': '#68d391', 'Medium': '#f6ad55', 'High': '#e94560'},
            hole=0.5, template='plotly_dark'
        )
        fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_pie, use_container_width=True)

    # Feature Importance
    st.markdown('<div class="section-header"><b>Model — Top Behavioural Predictors</b></div>', unsafe_allow_html=True)
    fi = model_metrics['feature_importance']
    fi_df = pd.DataFrame(list(fi.items()), columns=['Feature', 'Importance']).sort_values('Importance', ascending=True).tail(10)
    feature_labels = {
        'spend_spike': 'Spend Spike', 'pressure_spend': 'Month-End Spend Pressure',
        'normalized_amount': 'Normalised Transaction Amount', 'spend_deviation': 'Deviation from Baseline',
        'end_of_month': 'End of Month Flag', 'hour': 'Hour of Day', 'txn_gap_hours': 'Transaction Gap (hrs)',
        'late_night': 'Late Night (10PM+)', 'time_risk': 'Compound Time Risk',
        'category_enc': 'Spending Category', 'is_weekend': 'Weekend',
        'morning': 'Morning Hours', 'high_risk_category': 'High-Risk Category', 'evening': 'Evening Hours'
    }
    fi_df['Feature'] = fi_df['Feature'].map(lambda x: feature_labels.get(x, x))
    fig_fi = px.bar(
        fi_df, x='Importance', y='Feature', orientation='h',
        color='Importance', color_continuous_scale='RdYlGn_r',
        template='plotly_dark', labels={'Importance': 'Feature Importance Score'}
    )
    fig_fi.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', showlegend=False)
    st.plotly_chart(fig_fi, use_container_width=True)

    # Leaderboard
    st.markdown('<div class="section-header"><b>Highest Risk Users</b></div>', unsafe_allow_html=True)
    top_users = risk_df.nlargest(10, 'risk_score_pct')[
        ['user_id', 'risk_score_pct', 'risk_tier', 'impulse_count', 'avg_spend', 'late_night_pct', 'spend_spike_pct']
    ].copy()
    top_users.columns = ['User ID', 'Risk Percentile', 'Tier', 'Impulse Txns', 'Avg Spend (₹)',
                         'Late Night %', 'Spend Spike %']
    top_users['Late Night %'] = (top_users['Late Night %'] * 100).round(1)
    top_users['Spend Spike %'] = (top_users['Spend Spike %'] * 100).round(1)
    top_users['Avg Spend (₹)'] = top_users['Avg Spend (₹)'].round(0)
    st.dataframe(top_users, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: USER BEHAVIOUR EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 User Behaviour Explorer":
    st.title("🔍 User Behaviour Explorer")
    st.caption("Drill down into individual spending behaviour and temporal patterns.")

    col_sel, col_info = st.columns([1, 3])
    with col_sel:
        # Sort users by risk for easier navigation
        sorted_users = risk_df.sort_values('risk_score_pct', ascending=False)['user_id'].tolist()
        selected_user = st.selectbox("Select User ID", sorted_users,
                                     format_func=lambda uid: f"User {uid} — {risk_df[risk_df['user_id']==uid]['risk_tier'].values[0]} Risk")

    user_txn = get_user_transactions(txn_df, selected_user)
    user_risk = get_user_risk(risk_df, selected_user)

    with col_info:
        tier = user_risk['risk_tier']
        color = '#e94560' if tier == 'High' else '#f6ad55' if tier == 'Medium' else '#68d391'
        st.markdown(f"""
        **User {selected_user}** &nbsp;|&nbsp;
        Risk Tier: <span style="color:{color};font-weight:bold">{tier}</span> &nbsp;|&nbsp;
        Risk Percentile: **{user_risk['risk_score_pct']:.0f} / 100** &nbsp;|&nbsp;
        Total Transactions: **{user_risk['total_transactions']:.0f}** &nbsp;|&nbsp;
        Confirmed Impulse Events: **{int(user_risk['impulse_count'])}**
        """, unsafe_allow_html=True)

    st.divider()

    # Row 1: Spending timeline + category breakdown
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown('<div class="section-header"><b>Spending Timeline</b></div>', unsafe_allow_html=True)
        timeline = user_txn.copy()
        timeline['txn_index'] = range(1, len(timeline)+1)
        timeline['color'] = timeline['impulse_label'].map({0: 'Normal', 1: 'Impulse'})
        fig_tl = px.scatter(
            timeline, x='txn_index', y='transaction_amount',
            color='color', size='transaction_amount',
            color_discrete_map={'Normal': '#4299e1', 'Impulse': '#e94560'},
            hover_data=['category', 'hour', 'spend_spike'],
            template='plotly_dark',
            labels={'txn_index': 'Transaction #', 'transaction_amount': 'Amount (₹)', 'color': 'Type'}
        )
        # Add user baseline
        fig_tl.add_hline(y=user_txn['user_avg_spend'].iloc[0], line_dash='dash',
                         line_color='#f6ad55', annotation_text='Personal Baseline')
        fig_tl.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_tl, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header"><b>Category Spending</b></div>', unsafe_allow_html=True)
        cat_data = user_txn.groupby('category')['transaction_amount'].sum().reset_index()
        fig_cat = px.pie(
            cat_data, names='category', values='transaction_amount',
            hole=0.4, template='plotly_dark',
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        fig_cat.update_layout(paper_bgcolor='rgba(0,0,0,0)', legend_title='Category')
        st.plotly_chart(fig_cat, use_container_width=True)

    # Row 2: Time-of-day activity + Day of month heatmap
    col3, col4 = st.columns(2)

    with col3:
        st.markdown('<div class="section-header"><b>Time-of-Day Activity</b></div>', unsafe_allow_html=True)
        hour_data = user_txn.groupby('hour').agg(
            total_spend=('transaction_amount', 'sum'),
            count=('transaction_amount', 'count')
        ).reindex(range(24), fill_value=0).reset_index()
        hour_data.columns = ['hour', 'total_spend', 'count']

        fig_hour = go.Figure()
        fig_hour.add_trace(go.Bar(
            x=hour_data['hour'], y=hour_data['count'],
            name='# Transactions',
            marker_color=['#e94560' if h >= 22 else '#4299e1' for h in hour_data['hour']]
        ))
        fig_hour.update_layout(
            xaxis_title='Hour of Day', yaxis_title='Transaction Count',
            template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            annotations=[dict(x=22.5, y=max(hour_data['count'])*0.8, text='⚠ Risk Zone',
                              showarrow=False, font=dict(color='#e94560'))]
        )
        st.plotly_chart(fig_hour, use_container_width=True)

    with col4:
        st.markdown('<div class="section-header"><b>Spending by Day of Month</b></div>', unsafe_allow_html=True)
        dom_data = user_txn.groupby('day_of_month')['transaction_amount'].mean().reset_index()
        dom_data.columns = ['day', 'avg_spend']
        fig_dom = px.bar(
            dom_data, x='day', y='avg_spend',
            color='avg_spend', color_continuous_scale='RdYlGn_r',
            template='plotly_dark',
            labels={'day': 'Day of Month', 'avg_spend': 'Avg Spend (₹)'}
        )
        fig_dom.add_vrect(x0=24.5, x1=30.5, fillcolor='red', opacity=0.1,
                          annotation_text='Month-End', annotation_position='top left')
        fig_dom.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_dom, use_container_width=True)

    # Summary stats
    st.markdown('<div class="section-header"><b>Behavioural Signal Summary</b></div>', unsafe_allow_html=True)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Avg Spend (₹)", f"{user_txn['transaction_amount'].mean():.0f}")
    m2.metric("Late-Night Txns", f"{user_txn['late_night'].sum()} ({user_risk['late_night_pct']*100:.0f}%)")
    m3.metric("Spend Spikes", f"{user_txn['spend_spike'].sum()} ({user_risk['spend_spike_pct']*100:.0f}%)")
    m4.metric("Month-End Txns", f"{user_txn['end_of_month'].sum()}")
    m5.metric("High-Risk Cat %", f"{user_risk['high_risk_cat_pct']*100:.0f}%")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: IMPULSE RISK EXPLANATION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🧠 Impulse Risk Explanation":
    st.title("🧠 Impulse Risk Explanation")
    st.caption("AI-driven behavioural interpretation — not just a score, but a story.")

    sorted_users = risk_df.sort_values('risk_score_pct', ascending=False)['user_id'].tolist()
    selected_user = st.selectbox(
        "Select User",
        sorted_users,
        format_func=lambda uid: f"User {uid} — {risk_df[risk_df['user_id']==uid]['risk_tier'].values[0]} Risk (Pct: {risk_df[risk_df['user_id']==uid]['risk_score_pct'].values[0]:.0f})"
    )

    user_risk = get_user_risk(risk_df, selected_user)
    user_txn = get_user_transactions(txn_df, selected_user)

    col_gauge, col_signals = st.columns([1, 1.5])

    with col_gauge:
        st.markdown('<div class="section-header"><b>Impulse Risk Score</b></div>', unsafe_allow_html=True)
        score = user_risk['risk_score_pct']
        tier = user_risk['risk_tier']

        gauge_color = '#e94560' if tier == 'High' else '#f6ad55' if tier == 'Medium' else '#68d391'

        fig_gauge = go.Figure(go.Indicator(
            mode='gauge+number+delta',
            value=score,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': f'Risk Percentile<br><span style="font-size:1.2em;color:{gauge_color}">{tier} Risk</span>',
                   'font': {'size': 16}},
            delta={'reference': 50, 'increasing': {'color': '#e94560'}, 'decreasing': {'color': '#68d391'}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1},
                'bar': {'color': gauge_color},
                'bgcolor': 'white',
                'borderwidth': 2,
                'steps': [
                    {'range': [0, 33], 'color': 'rgba(104,211,145,0.2)'},
                    {'range': [33, 66], 'color': 'rgba(246,173,85,0.2)'},
                    {'range': [66, 100], 'color': 'rgba(233,69,96,0.2)'},
                ],
                'threshold': {'line': {'color': 'white', 'width': 4}, 'thickness': 0.75, 'value': score}
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', font={'color': 'white'},
            height=280, margin=dict(l=10, r=10, t=20, b=10)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_signals:
        st.markdown('<div class="section-header"><b>Trigger Signal Strength</b></div>', unsafe_allow_html=True)
        signals = {
            'Late-Night Spending': min(user_risk['late_night_pct'] * 10, 1.0),
            'Spend Spikes': min(user_risk['spend_spike_pct'] * 6, 1.0),
            'High-Risk Categories': min(user_risk['high_risk_cat_pct'] * 2, 1.0),
            'Month-End Pressure': min(user_risk['end_of_month_pct'] * 3, 1.0),
            'Compound Risk Events': min(user_risk['time_risk_pct'] * 20, 1.0),
        }
        sig_df = pd.DataFrame(list(signals.items()), columns=['Trigger', 'Strength'])
        sig_df['Strength_pct'] = (sig_df['Strength'] * 100).round(1)
        fig_signals = px.bar(
            sig_df, x='Strength_pct', y='Trigger', orientation='h',
            color='Strength_pct', color_continuous_scale='RdYlGn_r',
            template='plotly_dark', range_x=[0, 100],
            labels={'Strength_pct': 'Signal Strength (%)', 'Trigger': ''}
        )
        fig_signals.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            showlegend=False, height=280
        )
        st.plotly_chart(fig_signals, use_container_width=True)

    # Behavioural Explanation
    st.markdown('<div class="section-header"><b>Behavioural Analysis</b></div>', unsafe_allow_html=True)
    explanation = generate_behavioural_explanation(user_risk)
    st.markdown(explanation)

    # Comparable Users
    st.markdown('<div class="section-header"><b>Peer Comparison</b></div>', unsafe_allow_html=True)
    peer_band = 10
    peers = risk_df[
        (risk_df['risk_score_pct'] >= score - peer_band) &
        (risk_df['risk_score_pct'] <= score + peer_band) &
        (risk_df['user_id'] != selected_user)
    ]

    if len(peers) > 0:
        fig_peer = px.scatter(
            risk_df, x='risk_score_pct', y='avg_spend',
            color='risk_tier',
            color_discrete_map={'Low': '#68d391', 'Medium': '#f6ad55', 'High': '#e94560'},
            template='plotly_dark',
            labels={'risk_score_pct': 'Risk Percentile', 'avg_spend': 'Avg Spend (₹)'},
            opacity=0.6, size_max=8
        )
        # Highlight selected user
        fig_peer.add_trace(go.Scatter(
            x=[score], y=[user_risk['avg_spend']],
            mode='markers', marker=dict(size=16, color='white', symbol='star'),
            name=f'User {selected_user} (You)'
        ))
        fig_peer.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_peer, use_container_width=True)
    else:
        st.info("No peer data available in this range.")

    # Impulse Transactions Table
    impulse_txns = user_txn[user_txn['impulse_label'] == 1]
    if len(impulse_txns) > 0:
        st.markdown('<div class="section-header"><b>Confirmed Impulse Transactions</b></div>', unsafe_allow_html=True)
        display_cols = ['transaction_amount', 'category', 'hour', 'day_of_month', 'is_weekend',
                        'end_of_month', 'spend_spike', 'spend_deviation']
        st.dataframe(impulse_txns[display_cols].round(2), use_container_width=True, hide_index=True)
    else:
        st.info("No confirmed impulse transactions for this user — but behavioural risk signals may still be elevated.")

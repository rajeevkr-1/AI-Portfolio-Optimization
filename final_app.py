import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from pypfopt.expected_returns import mean_historical_return
from pypfopt.risk_models import CovarianceShrinkage
from pypfopt.efficient_frontier import EfficientFrontier
from pypfopt import plotting

from news_pipeline import fetch_portfolio_news
from embeddings_pipeline import generate_news_embeddings
from faiss_pipeline import (
    build_faiss_index,
    search_news,
)

from gemini_pipeline import (
    generate_portfolio_insight
)

from stress_testing import (
    run_stress_test
)

from recommendation_engine import (
    generate_recommendation
)


# ===========================
# PAGE CONFIGURATION (must be the first Streamlit command, called once)
# ===========================
st.set_page_config(
    page_title="MARKETMIND AI",
    page_icon="📈",
    layout="wide",
)

# ===========================
# CHART THEME (matplotlib) - colours only, so charts match the dark UI
# ===========================
plt.rcParams.update({
    "figure.facecolor": "#0f1a2e",
    "axes.facecolor": "#0f1a2e",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#cbd5e1",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#1e293b",
    "legend.facecolor": "#111c33",
    "legend.edgecolor": "#334155",
})

# ===========================
# PREMIUM DARK FINTECH THEME (CSS)
# ===========================
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --card: #111c33;
            --border: #1f2d4a;
            --text: #e2e8f0;
            --muted: #94a3b8;
            --heading: #f8fafc;
            --accent: #2dd4bf;
            --accent-2: #6366f1;
        }

        /* ---------- Canvas ---------- */
        .stApp {
            background:
                radial-gradient(900px 420px at 8% -5%, rgba(45, 212, 191, 0.10), transparent 60%),
                radial-gradient(800px 420px at 96% 0%, rgba(99, 102, 241, 0.15), transparent 60%),
                linear-gradient(180deg, #0b1220 0%, #0d1526 100%) !important;
            color: var(--text);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
        }
        .stDeployButton, [data-testid="stAppDeployButton"] {
            display: none !important;
        }
        footer {
            visibility: hidden;
        }
        .block-container {
            padding-top: 2.5rem !important;
            padding-bottom: 4rem !important;
        }

        /* ---------- Typography ---------- */
        h1 {
            color: var(--heading) !important;
            font-weight: 800 !important;
            letter-spacing: -0.02em !important;
        }
        h2, h3, h4 {
            color: var(--heading) !important;
            font-weight: 700 !important;
            letter-spacing: -0.01em !important;
        }
        [data-testid="stCaptionContainer"] {
            color: var(--muted) !important;
        }
        hr {
            border-color: var(--border) !important;
            margin: 1.6rem 0 !important;
        }

        /* ---------- Widget labels (were invisible before) ---------- */
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label {
            color: #cbd5e1 !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
            letter-spacing: 0.02em;
        }

        /* ---------- Inputs, dropdowns, multiselect ---------- */
        div[data-baseweb="input"],
        div[data-baseweb="select"] > div {
            background-color: #0f1a2e !important;
            border: 1px solid #263554 !important;
            border-radius: 12px !important;
        }
        div[data-baseweb="base-input"] {
            background: transparent !important;
        }
        div[data-baseweb="input"]:focus-within,
        div[data-baseweb="select"] > div:focus-within {
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 3px rgba(45, 212, 191, 0.18) !important;
        }
        input, textarea {
            color: var(--text) !important;
            -webkit-text-fill-color: var(--text) !important;
        }
        div[data-baseweb="select"] * {
            color: var(--text);
        }
        span[data-baseweb="tag"] {
            background: linear-gradient(135deg, #6366f1 0%, #06b6d4 100%) !important;
            border-radius: 999px !important;
            font-weight: 600 !important;
        }
        span[data-baseweb="tag"],
        span[data-baseweb="tag"] * {
            color: #ffffff !important;
        }
        div[data-baseweb="popover"] > div,
        ul[role="listbox"] {
            background-color: #0f1a2e !important;
            border: 1px solid #263554 !important;
            border-radius: 12px !important;
        }
        li[role="option"] {
            color: var(--text) !important;
        }
        li[role="option"]:hover,
        li[aria-selected="true"] {
            background-color: #1b2a4a !important;
        }

        /* ---------- Buttons ---------- */
        .stButton > button,
        div[data-testid="stFormSubmitButton"] > button {
            border-radius: 12px !important;
            font-weight: 600 !important;
            padding: 0.65rem 2rem !important;
            border: 1px solid transparent !important;
            background: linear-gradient(135deg, #6366f1 0%, #06b6d4 100%) !important;
            color: #ffffff !important;
            box-shadow: 0 8px 20px rgba(99, 102, 241, 0.30);
            transition: all 0.2s ease !important;
        }
        .stButton > button p,
        div[data-testid="stFormSubmitButton"] > button p {
            color: #ffffff !important;
        }
        .stButton > button:hover,
        div[data-testid="stFormSubmitButton"] > button:hover {
            transform: translateY(-1px);
            filter: brightness(1.08);
            box-shadow: 0 12px 26px rgba(6, 182, 212, 0.30);
            border-color: transparent !important;
        }

        /* ---------- Metric cards ---------- */
        div[data-testid="stMetric"] {
            background: linear-gradient(145deg, #131f38 0%, #0f1a2e 100%);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 18px 22px;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }
        div[data-testid="stMetric"]:hover {
            border-color: #2b3f6b;
            transform: translateY(-2px);
        }
        [data-testid="stMetricLabel"] p {
            color: var(--muted) !important;
            font-size: 0.8rem !important;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            font-weight: 600 !important;
        }
        [data-testid="stMetricValue"] {
            color: var(--heading) !important;
            font-weight: 700 !important;
        }

        /* ---------- Tabs ---------- */
        div[data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 1px solid var(--border);
        }
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            font-size: 16px !important;
            padding: 10px 18px !important;
            background: transparent !important;
            border-radius: 10px 10px 0 0 !important;
        }
        button[data-baseweb="tab"] p {
            color: var(--muted) !important;
            font-weight: 600 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] p {
            color: var(--heading) !important;
        }
        div[data-baseweb="tab-highlight"] {
            background: linear-gradient(90deg, #6366f1, #06b6d4) !important;
            height: 3px !important;
            border-radius: 3px;
        }

        /* ---------- Alerts, forms, charts, tables ---------- */
        div[data-testid="stAlert"] {
            border-radius: 14px !important;
            border: 1px solid var(--border) !important;
        }
        div[data-testid="stForm"] {
            background: var(--card);
            border: 1px solid var(--border) !important;
            border-radius: 16px !important;
            padding: 18px !important;
        }
        div[data-testid="stImage"] img {
            border-radius: 14px;
            border: 1px solid var(--border);
        }
        div[data-testid="stPlotlyChart"] {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 8px;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--border);
            border-radius: 14px;
            overflow: hidden;
        }
    </style>
""", unsafe_allow_html=True)


st.title("📈 MARKETMIND AI")
st.subheader("Intelligent Indian Portfolio Optimization Platform")

# ===========================
# TOP CONTROLS
# ===========================
st.markdown("### 🛠️ Portfolio Configuration")
controls_col1, controls_col2, controls_col3 = st.columns([1, 1, 2])

with controls_col1:
    investment_amount = st.number_input(
        "Investment Amount (₹)",
        min_value=1000,
        value=100000,
        step=1000,
    )

with controls_col2:
    risk_profile = st.selectbox(
        "Risk Profile",
        ["Conservative", "Moderate", "Aggressive"],
    )

with controls_col3:
    default_assets = [
        "RELIANCE.NS",
        "HDFCBANK.NS",
        "ICICIBANK.NS",
        "INFY.NS",
        "TCS.NS",
        "LT.NS",
        "NIFTYBEES.NS",
        "BANKBEES.NS",
        "GOLDBEES.NS",
        "SILVERBEES.NS",
    ]
    selected_assets = st.multiselect(
        "Select Stocks and ETFs",
        options=default_assets,
        default=default_assets,
    )

# Initialization & Trigger
if "portfolio_generated" not in st.session_state:
    st.session_state.portfolio_generated = False

btn_col1, _ = st.columns([1, 3])
with btn_col1:
    if st.button("Generate Portfolio", use_container_width=True, type="primary"):
        st.session_state.portfolio_generated = True

generate = st.session_state.portfolio_generated

# ===========================
# MAIN CORE LOGIC
# ===========================
if generate:
    if len(selected_assets) < 2:
        st.error("Please select at least 2 assets.")
    else:
        try:
            with st.spinner("Optimizing portfolio metrics..."):
                data = yf.download(
                    selected_assets,
                    start="2020-01-01",
                    auto_adjust=True,
                    progress=False,
                )["Close"]

                data = data.ffill().dropna()

                mu = mean_historical_return(data)
                S = CovarianceShrinkage(data).ledoit_wolf()

                ef = EfficientFrontier(mu, S)

                if risk_profile == "Conservative":
                    ef.min_volatility()
                elif risk_profile == "Moderate":
                    ef.max_sharpe()
                else:
                    ef.max_quadratic_utility()

                weights = ef.clean_weights()
                expected_return, volatility, sharpe = ef.portfolio_performance()

            st.divider()

            # ===========================
            # 1. SUMMARY CARDS
            # ===========================
            st.markdown("### 📊 Portfolio Summary")
            summary_col1, summary_col2, summary_col3 = st.columns(3)

            summary_col1.metric("Investment Amount", f"₹{investment_amount:,.0f}")
            summary_col2.metric("Risk Profile", risk_profile)
            summary_col3.metric("Assets Selected", len(selected_assets))
            
            st.info("💡 **Selected Assets:** " + " • ".join(selected_assets))
            st.divider()

            # ===========================
            # TABBED CONTAINER VIEW
            # ===========================
            tab1, tab2, tab3, tab4 = st.tabs(
                [
                    "📈 Portfolio",
                    "🎯 Recommendation",
                    "📉 Stress Test",
                    "📰 AI Insights & News"
                ]
            )

            # ---------------------------
            # TAB 1: PORTFOLIO
            # ---------------------------
            with tab1:
                st.markdown("### Portfolio Performance")
                perf_col1, perf_col2, perf_col3 = st.columns(3)
                perf_col1.metric("Expected Return", f"{expected_return:.2%}")
                perf_col2.metric("Volatility", f"{volatility:.2%}")
                perf_col3.metric("Sharpe Ratio", f"{sharpe:.2f}")

                allocation_df = pd.DataFrame(
                    {
                        "Asset": list(weights.keys()),
                        "Weight": list(weights.values()),
                    }
                )
                allocation_df = allocation_df[allocation_df["Weight"] > 0].copy()

                if allocation_df.empty:
                    st.warning("No valid allocation generated.")
                else:
                    allocation_df["Weight (%)"] = allocation_df["Weight"] * 100
                    allocation_df["Clean Asset"] = allocation_df["Asset"].str.replace(".NS", "", regex=False)
                    allocation_df["Amount (₹)"] = allocation_df["Weight"] * investment_amount

                    st.divider()
                    st.markdown("### Portfolio Composition")
                    
                    donut_col, table_col = st.columns([1, 1])
                    
                    with donut_col:
                        fig_donut, ax_donut = plt.subplots(figsize=(6, 4))
                        wedges, texts, autotexts = ax_donut.pie(
                            allocation_df["Weight (%)"],
                            labels=None,
                            autopct="%1.1f%%",
                            startangle=90,
                            pctdistance=0.75,
                            wedgeprops=dict(width=0.35),
                        )
                        ax_donut.axis("equal")
                        ax_donut.legend(
                            wedges,
                            allocation_df["Clean Asset"],
                            title="Assets",
                            loc="center left",
                            bbox_to_anchor=(0.9, 0.5),
                        )
                        st.pyplot(fig_donut)

                    with table_col:
                        st.markdown("**Optimal & Investment Allocation**")
                        st.dataframe(
                            allocation_df[["Clean Asset", "Weight (%)", "Amount (₹)"]].rename(
                                columns={"Clean Asset": "Asset"}
                            ),
                            use_container_width=True,
                            hide_index=True
                        )

                    st.divider()
                    st.markdown("### Efficient Frontier Visualization")
                    ef_plot = EfficientFrontier(mu, S)
                    fig_ef, ax_ef = plt.subplots(figsize=(10, 5))
                    
                    plotting.plot_efficient_frontier(ef_plot, ax=ax_ef, show_assets=True)
                    asset_volatility = data.pct_change().dropna().std() * (252 ** 0.5)

                    for asset in mu.index:
                        clean_name = asset.replace(".NS", "")
                        ax_ef.annotate(
                            clean_name,
                            (asset_volatility[asset], mu[asset]),
                            xytext=(5, 5),
                            textcoords="offset points",
                            fontsize=8,
                        )

                    portfolio_point = ax_ef.scatter(
                        volatility, expected_return, marker="*", s=300, color="red", label="Your Portfolio", zorder=10
                    )
                    frontier_handle = plt.Line2D([], [], color="C0", linewidth=2, label="Efficient Frontier")
                    assets_handle = plt.Line2D([], [], marker="o", linestyle="", color="C1", markersize=8, label="Assets")
                    
                    ax_ef.legend(handles=[frontier_handle, assets_handle, portfolio_point])
                    ax_ef.set_xlabel("Annual Volatility")
                    ax_ef.set_ylabel("Expected Annual Return")
                    st.pyplot(fig_ef)

            # ---------------------------
            # TAB 2: RECOMMENDATION
            # ---------------------------
            with tab2:
                temp_stress_results = run_stress_test(weights, "RBI Rate Hike")
                
                recommendation = generate_recommendation(
                    expected_return=expected_return,
                    volatility=volatility,
                    sharpe=sharpe,
                    stress_impact=temp_stress_results["impact"],
                    risk_profile=risk_profile
                )

                recommendation_text = {
                    "STRONG BUY": "Portfolio fundamentals and risk-adjusted returns are very strong.",
                    "BUY": "Portfolio appears healthy with favorable risk-return characteristics.",
                    "HOLD": "Portfolio is balanced but has limited upside based on current metrics.",
                    "REDUCE": "Portfolio shows elevated risk relative to expected returns."
                }

                st.markdown("### Portfolio Diagnostics")
                rec_col1, rec_col2 = st.columns([1, 1])

                with rec_col1:
                    # PERFECT ALIGNMENT: Uses domain to center both the graphic ring and value readout box
                    fig_gauge = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=recommendation["score"],
                            title={"text": "Portfolio Health Score", "font": {"size": 18}},
                            number={"font": {"size": 52}},
                            gauge={
                                "axis": {"range": [0, 100], "tickwidth": 1},
                                "bar": {"color": "#2dd4bf"},
                                "bgcolor": "rgba(0,0,0,0)",
                                "borderwidth": 0,
                                "steps": [
                                    {"range": [0, 50], "color": "rgba(248,113,113,0.25)"},
                                    {"range": [50, 65], "color": "rgba(251,191,36,0.25)"},
                                    {"range": [65, 100], "color": "rgba(52,211,153,0.25)"},
                                ],
                            },
                            domain={"x": [0, 1], "y": [0, 1]}
                        )
                    )
                    fig_gauge.update_layout(
                        height=280, 
                        margin=dict(l=50, r=50, t=50, b=20),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e2e8f0")
                    )
                    st.plotly_chart(fig_gauge, use_container_width=True)

                with rec_col2:
                    st.metric("System Recommendation", recommendation["recommendation"])
                    st.info(recommendation_text.get(recommendation["recommendation"], ""))

                st.divider()
                st.markdown("### Analysis Breakdown")
                breakdown_col1, breakdown_col2 = st.columns(2)

                with breakdown_col1:
                    st.markdown("#### 💪 Strengths")
                    if recommendation["strengths"]:
                        for item in recommendation["strengths"]:
                            st.success(item)
                    else:
                        st.info("No major strengths identified.")

                with breakdown_col2:
                    st.markdown("#### ⚠️ Risks")
                    if recommendation["risks"]:
                        for item in recommendation["risks"]:
                            st.warning(item)
                    else:
                        st.success("No significant risks detected.")

            # ---------------------------
            # TAB 3: STRESS TESTING
            # ---------------------------
            with tab3:
                st.markdown("### Macroeconomic Stress Testing")
                
                scenario = st.selectbox(
                    "Select Stress Scenario",
                    [
                        "RBI Rate Hike", "IT Slowdown", "Market Correction", 
                        "Bull Market", "Recession", "Oil Price Shock", 
                        "Banking Crisis", "AI Boom", "China Slowdown"
                    ]
                )

                stress_results = run_stress_test(weights, scenario)
                impact = stress_results["impact"]

                if abs(impact) < 0.02:
                    risk_label = "Low Impact"
                elif abs(impact) < 0.05:
                    risk_label = "Moderate Impact"
                else:
                    risk_label = "High Impact"

                stress_col1, stress_col2 = st.columns(2)
                stress_col1.metric("Projected Portfolio Impact", f"{impact:.2%}")
                stress_col2.metric("Risk Assessment Profile", risk_label)

                scenario_explanations = {
                    "RBI Rate Hike": "Higher interest rates may pressure banking and rate-sensitive sectors.",
                    "IT Slowdown": "Technology companies may face lower earnings growth.",
                    "Market Correction": "Broad equity decline with defensive assets potentially outperforming.",
                    "Bull Market": "Strong market environment benefiting most equity holdings.",
                    "Recession": "Systemic down-cycle impacting overall market activity negatively.",
                    "Oil Price Shock": "Input costs surges might hit margins of manufacturing sectors.",
                    "Banking Crisis": "Liquidity bottlenecks hitting foundational financial infrastructure.",
                    "AI Boom": "Accelerated capital flow expanding technological capability valuations.",
                    "China Slowdown": "Global trade deceleration dampening external demand models."
                }
                st.info(scenario_explanations.get(scenario, "Custom economic scenario analysis model applied."))

                if "affected_assets" in stress_results and stress_results["affected_assets"]:
                    st.divider()
                    st.markdown("### Asset Impact Insights")
                    
                    asset_col1, asset_col2 = st.columns(2)
                    
                    # FORCED EXTRACTION AND SEPARATION LOGIC
                    sorted_losers = stress_results["top_losers"]
                    sorted_winners = stress_results["top_beneficiaries"]

                    with asset_col1:
                        st.markdown("#### 📉 Top Losers")

                        if sorted_losers:
                            for asset, imp in sorted_losers:
                                color = "#f87171" if imp < 0 else "#e2e8f0"
                                st.markdown(
                                    f"**{asset.replace('.NS', '')}**: "
                                    f"<span style='color:{color}'>{imp:.2%}</span>",
                                    unsafe_allow_html=True
                                )
                        else:
                            st.info("No negatively impacted assets.")

                    with asset_col2:
                        st.markdown("#### 📈 Top Beneficiaries")

                        if sorted_winners:
                            for asset, imp in sorted_winners:
                                color = "#34d399" if imp > 0 else "#e2e8f0"
                                st.markdown(
                                    f"**{asset.replace('.NS', '')}**: "
                                    f"<span style='color:{color}'>{imp:.2%}</span>",
                                    unsafe_allow_html=True
                                )
                        else:
                            st.success("No assets benefit from this scenario.")
            # ---------------------------
            # TAB 4: AI INSIGHTS & NEWS
            # ---------------------------
            with tab4:
                st.markdown("### Personalized Market News")
                try:
                    news_df = fetch_portfolio_news(selected_assets)
                    embedding_results = generate_news_embeddings(news_df)
                    faiss_index = build_faiss_index(embedding_results["embeddings"])

                    st.session_state.faiss_index = faiss_index
                    st.session_state.embedding_results = embedding_results

                    if news_df.empty:
                        st.info("No market news available at the moment.")
                    else:
                        st.markdown("#### 🔍 Contextual Search Engine")
                        with st.form("news_search_form"):
                            user_query = st.text_input("Ask about market events, specific sectors, or asset factors:")
                            search_clicked = st.form_submit_button("Query Engine")

                        if search_clicked:
                            retrieved_chunks = search_news(
                                user_query,
                                st.session_state.faiss_index,
                                st.session_state.embedding_results["chunks"],
                            )

                            if retrieved_chunks:
                                st.success(f"Retrieved {len(retrieved_chunks)} relevant contextual vectors.")
                                ai_response = generate_portfolio_insight(
                                    question=user_query,
                                    retrieved_chunks=retrieved_chunks,
                                    selected_assets=selected_assets,
                                    risk_profile=risk_profile
                                )
                                st.markdown("##### 🤖 AI Gen-Insight Response")
                                st.write(ai_response)
                            else:
                                st.warning("No highly relevant vectors matched the search text.")
                        
                        st.divider()
                        
                        st.markdown("#### Pipeline State Metrics")
                        status_col1, status_col2, status_col3 = st.columns(3)
                        status_col1.metric("Processed Articles", len(embedding_results["documents"]))
                        status_col2.metric("Extracted Context Chunks", len(embedding_results["chunks"]))
                        status_col3.metric("Vector Dimensionality", embedding_results["embedding_dimension"])
                        
                        st.divider()
                        st.markdown("#### Latest Bulletins")
                        for _, row in news_df.head(6).iterrows():
                            st.markdown(f"**{row['Headline']}**")
                            st.caption(f"{row['Source']} • {row['Published']} — [Source Link]({row['Link']})")
                            st.markdown("")

                except Exception as e:
                    st.warning(f"Unable to safely pull live vector data streams: {e}")

        except Exception as e:
            st.error(f"Execution dynamic error encountered: {str(e)}")
else:
    st.info("Configure your target financial metrics using the input controllers above and click 'Generate Portfolio'.")

st.caption("⚠️ Educational project, not financial advice. Results use historical data and illustrative scenario assumptions.")
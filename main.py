import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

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
# INPUTS (in the app these came from Streamlit widgets;
# here they are plain variables you can change)
# ===========================
investment_amount = 100000
risk_profile = "Moderate"      # "Conservative" / "Moderate" / "Aggressive"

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
selected_assets = default_assets


# ===========================
# MAIN CORE LOGIC
# ===========================
if len(selected_assets) < 2:
    print("Please select at least 2 assets.")
else:
    try:
        # ---------------------------
        # DATA + OPTIMIZATION
        # ---------------------------
        data = yf.download(
            selected_assets,
            start="2022-01-01",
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

        # ---------------------------
        # PORTFOLIO
        # ---------------------------
        print(f"Expected Return: {expected_return:.2%}")
        print(f"Volatility: {volatility:.2%}")
        print(f"Sharpe Ratio: {sharpe:.2f}")

        allocation_df = pd.DataFrame(
            {
                "Asset": list(weights.keys()),
                "Weight": list(weights.values()),
            }
        )
        allocation_df = allocation_df[allocation_df["Weight"] > 0].copy()

        if allocation_df.empty:
            print("No valid allocation generated.")
        else:
            allocation_df["Weight (%)"] = allocation_df["Weight"] * 100
            allocation_df["Clean Asset"] = allocation_df["Asset"].str.replace(".NS", "", regex=False)
            allocation_df["Amount (₹)"] = allocation_df["Weight"] * investment_amount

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

            print(
                allocation_df[["Clean Asset", "Weight (%)", "Amount (₹)"]].rename(
                    columns={"Clean Asset": "Asset"}
                )
            )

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

            plt.show()

        # ---------------------------
        # RECOMMENDATION
        # ---------------------------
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

        print("Health Score:", recommendation["score"])
        print("Recommendation:", recommendation["recommendation"])
        print(recommendation_text.get(recommendation["recommendation"], ""))

        if recommendation["strengths"]:
            for item in recommendation["strengths"]:
                print("Strength:", item)
        else:
            print("No major strengths identified.")

        if recommendation["risks"]:
            for item in recommendation["risks"]:
                print("Risk:", item)
        else:
            print("No significant risks detected.")

        # ---------------------------
        # STRESS TESTING
        # ---------------------------
        scenario = "RBI Rate Hike"   # in the app this was a dropdown of 9 scenarios

        stress_results = run_stress_test(weights, scenario)
        impact = stress_results["impact"]

        if abs(impact) < 0.02:
            risk_label = "Low Impact"
        elif abs(impact) < 0.05:
            risk_label = "Moderate Impact"
        else:
            risk_label = "High Impact"

        print(f"Projected Portfolio Impact: {impact:.2%}")
        print("Risk Assessment Profile:", risk_label)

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
        print(scenario_explanations.get(scenario, "Custom economic scenario analysis model applied."))

        if "affected_assets" in stress_results and stress_results["affected_assets"]:
            sorted_losers = stress_results["top_losers"]
            sorted_winners = stress_results["top_beneficiaries"]

            print("Top Losers:")
            if sorted_losers:
                for asset, imp in sorted_losers:
                    print(f"  {asset.replace('.NS', '')}: {imp:.2%}")
            else:
                print("  No negatively impacted assets.")

            print("Top Beneficiaries:")
            if sorted_winners:
                for asset, imp in sorted_winners:
                    print(f"  {asset.replace('.NS', '')}: {imp:.2%}")
            else:
                print("  No assets benefit from this scenario.")

        # ---------------------------
        # AI INSIGHTS & NEWS (RAG pipeline)
        # ---------------------------
        try:
            news_df = fetch_portfolio_news(selected_assets)
            embedding_results = generate_news_embeddings(news_df)
            faiss_index = build_faiss_index(embedding_results["embeddings"])

            if news_df.empty:
                print("No market news available at the moment.")
            else:
                user_query = "How is the banking sector doing?"   # in the app this was a text box

                retrieved_chunks = search_news(
                    user_query,
                    faiss_index,
                    embedding_results["chunks"],
                )

                if retrieved_chunks:
                    print(f"Retrieved {len(retrieved_chunks)} relevant contextual vectors.")
                    ai_response = generate_portfolio_insight(
                        question=user_query,
                        retrieved_chunks=retrieved_chunks,
                        selected_assets=selected_assets,
                        risk_profile=risk_profile
                    )
                    print("AI Gen-Insight Response:")
                    print(ai_response)
                else:
                    print("No highly relevant vectors matched the search text.")

                print("Processed Articles:", len(embedding_results["documents"]))
                print("Extracted Context Chunks:", len(embedding_results["chunks"]))
                print("Vector Dimensionality:", embedding_results["embedding_dimension"])

                for _, row in news_df.head(6).iterrows():
                    print(row['Headline'])
                    print(f"{row['Source']} • {row['Published']} — {row['Link']}")

        except Exception as e:
            print(f"Unable to safely pull live vector data streams: {e}")

    except Exception as e:
        print(f"Execution dynamic error encountered: {str(e)}")
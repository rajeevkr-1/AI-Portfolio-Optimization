# 📈 MarketMind AI

**Intelligent Indian Portfolio Optimization Platform**

MarketMind AI is a Streamlit-based web app that builds an optimized portfolio from Indian stocks and ETFs, based on your investment amount and risk profile. It also runs macroeconomic stress tests and answers market questions using AI-powered news search.

---

## ✨ Features

- **Portfolio Optimization** – Optimal weights and ₹ allocation for selected NSE stocks & ETFs (RELIANCE, HDFCBANK, TCS, NIFTYBEES, GOLDBEES, etc.)
- **Risk Profiles** – Conservative, Moderate and Aggressive options
- **Performance Metrics** – Expected Return, Volatility and Sharpe Ratio
- **Portfolio Health Score** – Gauge-based score with a BUY / HOLD / SELL recommendation, plus strengths and risks
- **Macroeconomic Stress Testing** – Simulate scenarios like an RBI rate hike and see projected portfolio impact, top losers and beneficiaries
- **AI Insights & News** – Contextual search engine that retrieves relevant news (FAISS vector search) and generates insights with Gemini, tailored to your portfolio




## 🛠️ Tech Stack

Python · Streamlit · Plotly · yfinance · Pandas · NumPy · SciPy · FAISS · Sentence Embeddings · Gemini API

---

Run the app:

```bash
streamlit run final_app.py
```

---



## 📁 Project Structure

```
AI_PORTFOLIO_OPTIMIZATION/
├── final_app.py              # Main Streamlit dashboard (run this)
├── main.py                   # Core portfolio optimization logic
├── recommendation_engine.py  # Portfolio health score & BUY/HOLD/SELL
├── stress_testing.py         # Macroeconomic stress scenarios
├── news_pipeline.py          # Fetches market news
├── embeddings_pipeline.py    # Converts news into embeddings
├── faiss_pipeline.py         # FAISS vector search for relevant news
├── gemini_pipeline.py        # Gemini LLM for AI insights
├── test/                     # Test files
├── result_UI_png/            # Dashboard screenshots
├── requirements.txt          # Dependencies
├── .gitignore
└── README.md
```

---

## ⚠️ Disclaimer

This is an educational project and **not financial advice**. Results use historical data and illustrative scenario assumptions.

---


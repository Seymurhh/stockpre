# 📈 AI Stock Analysis & Prediction Agent

A Python/Streamlit dashboard for tracking stock prices, analyzing technical
indicators, gauging news sentiment, and producing forward-looking, AI-assisted
forecasts.

> ⚠️ **Disclaimer:** Research/educational tool only — **not financial advice.**
> Forward-looking estimates are inherently uncertain.

## Features

### 1. Deep Dive Analysis
- **Live data** via Yahoo Finance (yfinance).
- **Technical indicators:** RSI, MACD, SMA (50/200), EMA, **Bollinger Bands**,
  **OBV**, **ATR**, **Stochastic RSI**, **VWAP**.
- **News & Sentiment:** recent headlines scored with VADER, daily sentiment trend.
- **Insider Activity (SEC Form 4):** 6-month insider buy/sell summary and recent
  transactions (free via yfinance; insider *buying* is a mild bullish signal).
- **AI Forecast:** 30-day Prophet forecast augmented with a **news-sentiment
  regressor** and **earnings dates modeled as events**.

### 2. Market Scanner (Gem Finder)
Scores a curated list of stocks on technical buy/sell signals (RSI, golden cross,
trend) and ranks the opportunities.

### 3. 🛰️ Catalyst Radar (AI 7–10 Day)
Forward-looking watchlist scan that **fuses two independent signals**:
- **Grok (xAI)** via the Responses API + **Agent Tools** (`web_search` /
  `x_search`) — surfaces upcoming catalysts (earnings, launches, regulatory
  dates, analyst actions) and breaking news with a direction, confidence, and
  estimated move.
- **Prophet** — an independent quantitative technical forecast.
- **Insider activity (SEC Form 4)** — a modest tilt based on recent insider
  buying/selling.

These are blended into a single, confidence-weighted **Opportunity Score** and
the watchlist is ranked by it. A **Demo mode** lets you explore the UI without an
API key.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
streamlit run src/app.py
```

Pick a mode in the sidebar:
- **Deep Dive Analysis** — enter a ticker (e.g. `AAPL`, `NVDA`) and click *Analyze*.
- **Market Scanner** — click *Scan Market Now*.
- **Catalyst Radar** — set a horizon + watchlist and click *Scan for Catalysts*.

### Grok / xAI API key (for Catalyst Radar live mode)

The Catalyst Radar's live mode uses the xAI API. Get a key from
[console.x.ai](https://console.x.ai) (a developer account with credits — a
consumer Grok subscription does **not** grant API access). Provide it via any of:

- the password field in the app's sidebar,
- a `XAI_API_KEY` environment variable, or
- `.streamlit/secrets.toml` (`XAI_API_KEY = "xai-..."`).

Leave **Demo mode** on to try the interface with clearly-labeled sample data.

## Project layout

```
src/
  app.py             # Streamlit UI (3 modes)
  data_loader.py     # yfinance data fetching
  analysis.py        # technical indicators
  sentiment.py       # news fetching + VADER sentiment
  prediction.py      # Prophet forecast (sentiment regressor + earnings events)
  scanner.py         # technical gem-finder scanner
  grok_client.py     # xAI Grok client (Responses API + Agent Tools)
  catalyst_radar.py  # hybrid Grok + Prophet opportunity ranking
```

## ⚠️ Disclaimer

This project was created for **educational and research purposes only**. It is
**not financial, investment, trading, legal, or tax advice**, and nothing in it
constitutes a recommendation to buy, sell, or hold any security.

- Price forecasts, sentiment scores, technical signals, and AI-generated
  catalyst assessments are **estimates that are frequently wrong**.
- Real-time data and AI model outputs may be inaccurate, incomplete, or
  out of date.
- Markets are risky; you can lose money. Past performance does not predict
  future results.

**Do your own research and consult a licensed financial professional before
making any investment decision.** The authors accept no liability for any
losses or damages arising from use of this software.


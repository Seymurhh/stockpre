import pandas as pd
import yfinance as yf
import streamlit as st
from analysis import calculate_rsi, calculate_sma

# Curated list of popular growth, tech, and stable stocks
CANDIDATES = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "AMD", "META", "NFLX", # Tech Giants
    "PLTR", "SOFI", "COIN", "MARA", "DKNG", "UBER", "ABNB", "RIVN", # Growth / Volatile
    "JPM", "BAC", "KO", "PEP", "MCD", "DIS", # Stable / Blue Chip
    "SPY", "QQQ", "IWM" # ETFs
]

@st.cache_data(ttl=600)
def scan_market():
    """
    Scans the candidate list and calculates technical scores.
    Returns a DataFrame sorted by 'Growth Potential'.
    """
    results = []
    
    # Batch download might be faster, but yfinance batch structure is complex to parse per-ticker history 
    # for custom indicators efficiently in one go without potential data alignment issues.
    # We will loop for simplicity and reliability with this small list (approx 25 tickers).
    
    for ticker in CANDIDATES:
        try:
            # Fetch 6 months of data
            stock = yf.Ticker(ticker)
            df = stock.history(period="6mo")
            
            if df.empty or len(df) < 50:
                continue
                
            # Remove timezone
            df.index = df.index.tz_localize(None)
            
            # Calculate Indicators
            current_price = df['Close'].iloc[-1]
            prev_price = df['Close'].iloc[-2]
            pct_change = ((current_price - prev_price) / prev_price) * 100
            
            rsi_series = calculate_rsi(df)
            rsi = rsi_series.iloc[-1]
            
            sma_200_series = calculate_sma(df, window=200)
            sma_200 = sma_200_series.iloc[-1] if len(df) >= 200 else None
            
            sma_50_series = calculate_sma(df, window=50)
            sma_50 = sma_50_series.iloc[-1]
            
            # --- Scoring Logic (The "AI" Analyst) ---
            score = 0
            reasons = []
            
            # RSI Logic
            if rsi < 30:
                score += 3
                reasons.append("Oversold (RSI < 30)")
            elif rsi < 40:
                score += 1
                reasons.append("Approaching Support")
            elif rsi > 70:
                score -= 1
                reasons.append("Overbought")
            
            # Trend Logic
            if sma_50 > sma_200 if sma_200 else False:
                score += 2
                reasons.append("Golden Cross (Bullish)")
            
            if sma_200 and current_price > sma_200:
                score += 1
                reasons.append("Above 200 SMA (Long-term Uptrend)")
            
            # Recent Momentum (Positive Day)
            if pct_change > 0:
                score += 0.5
            
            results.append({
                "Ticker": ticker,
                "Price": f"${current_price:.2f}",
                "Change": f"{pct_change:.2f}%",
                "RSI": round(rsi, 2),
                "Score": score,
                "Signals": ", ".join(reasons) if reasons else "Neutral"
            })
            
        except Exception as e:
            print(f"Failed to scan {ticker}: {e}")
            continue

    df_results = pd.DataFrame(results)
    if not df_results.empty:
        # Sort by Score descending
        df_results = df_results.sort_values(by="Score", ascending=False)
    
    return df_results

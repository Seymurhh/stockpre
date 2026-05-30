import yfinance as yf
import pandas as pd
import streamlit as st

@st.cache_data(ttl=300)  # Cache data for 5 minutes
def load_stock_data(ticker: str, period: str = "2y") -> pd.DataFrame:
    """
    Fetches historical stock data from Yahoo Finance.
    
    Args:
        ticker (str): The stock ticker symbol (e.g., "AAPL").
        period (str): The history period to fetch (default "2y" for 2 years).
        
    Returns:
        pd.DataFrame: A DataFrame with Date, Open, High, Low, Close, Volume.
    """
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        if df.empty:
            return pd.DataFrame()
        
        # Ensure timezone is removed to prevent issues with some libraries
        df.index = df.index.tz_localize(None)
        return df
    except Exception as e:
        st.error(f"Error fetching data for {ticker}: {e}")
        return pd.DataFrame()

def get_stock_info(ticker: str) -> dict:
    """Fetches basic info for the stock."""
    try:
        stock = yf.Ticker(ticker)
        return stock.info
    except Exception:
        return {}

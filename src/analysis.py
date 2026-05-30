import pandas as pd
import numpy as np

def calculate_rsi(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Calculates Relative Strength Index (RSI)."""
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()

    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9):
    """Calculates MACD, MACD Signal, and Histogram."""
    exp1 = df['Close'].ewm(span=fast, adjust=False).mean()
    exp2 = df['Close'].ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    histogram = macd - signal_line
    return macd, signal_line, histogram

def calculate_sma(df: pd.DataFrame, window: int = 50) -> pd.Series:
    """Calculates Simple Moving Average (SMA)."""
    return df['Close'].rolling(window=window).mean()

def calculate_ema(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Calculates Exponential Moving Average (EMA)."""
    return df['Close'].ewm(span=window, adjust=False).mean()

def calculate_bollinger_bands(df: pd.DataFrame, window: int = 20, num_std: float = 2.0):
    """
    Calculates Bollinger Bands.

    Returns (middle, upper, lower, pct_b) where pct_b is where price sits inside
    the bands: 0 = at lower band (potential mean-reversion buy), 1 = at upper band.
    """
    middle = df['Close'].rolling(window=window).mean()
    std = df['Close'].rolling(window=window).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    pct_b = (df['Close'] - lower) / (upper - lower)
    return middle, upper, lower, pct_b

def calculate_obv(df: pd.DataFrame) -> pd.Series:
    """
    Calculates On-Balance Volume (OBV). Confirms whether volume supports a price
    move: rising OBV on a rising price is bullish confirmation.
    """
    direction = np.sign(df['Close'].diff()).fillna(0)
    obv = (direction * df['Volume']).cumsum()
    return obv

def calculate_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    Calculates Average True Range (ATR) — a volatility measure used for
    position sizing and stop-loss placement.
    """
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = true_range.rolling(window=window).mean()
    return atr

def calculate_stoch_rsi(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    Calculates Stochastic RSI — more sensitive than plain RSI, scaled 0-100.
    """
    rsi = calculate_rsi(df, window=window)
    min_rsi = rsi.rolling(window=window).min()
    max_rsi = rsi.rolling(window=window).max()
    stoch_rsi = 100 * (rsi - min_rsi) / (max_rsi - min_rsi)
    return stoch_rsi

def calculate_vwap(df: pd.DataFrame) -> pd.Series:
    """
    Calculates Volume-Weighted Average Price (VWAP) — the institutional benchmark.
    Price below VWAP is generally bearish; above is bullish.
    """
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3
    cumulative_tp_vol = (typical_price * df['Volume']).cumsum()
    cumulative_vol = df['Volume'].cumsum()
    vwap = cumulative_tp_vol / cumulative_vol
    return vwap

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Adds all technical indicators to the DataFrame."""
    df['SMA_50'] = calculate_sma(df, window=50)
    df['SMA_200'] = calculate_sma(df, window=200)
    df['EMA_20'] = calculate_ema(df, window=20)
    df['RSI'] = calculate_rsi(df)
    df['MACD'], df['MACD_Signal'], df['MACD_Hist'] = calculate_macd(df)

    df['BB_Mid'], df['BB_Upper'], df['BB_Lower'], df['BB_PctB'] = calculate_bollinger_bands(df)
    df['OBV'] = calculate_obv(df)
    df['ATR'] = calculate_atr(df)
    df['Stoch_RSI'] = calculate_stoch_rsi(df)
    df['VWAP'] = calculate_vwap(df)
    return df

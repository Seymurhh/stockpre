import pandas as pd
from prophet import Prophet
import streamlit as st
import yfinance as yf

from sentiment import get_daily_sentiment


def _build_earnings_holidays(ticker: str) -> pd.DataFrame:
    """
    Returns a Prophet-compatible 'holidays' DataFrame of past & upcoming earnings
    dates so the model can learn the volatility/jump those events introduce and
    project it onto future earnings. Empty DataFrame if unavailable.
    """
    try:
        ed = yf.Ticker(ticker).earnings_dates
    except Exception:
        return pd.DataFrame()

    if ed is None or ed.empty:
        return pd.DataFrame()

    dates = pd.to_datetime(ed.index).tz_localize(None).normalize().unique()
    return pd.DataFrame({
        "holiday": "earnings",
        "ds": dates,
        # an earnings move can bleed a day either side (pre-announcement drift /
        # next-day reaction), so give the window ±1 day.
        "lower_window": -1,
        "upper_window": 1,
    })


def _project_future_sentiment(daily_sentiment: pd.Series, future_dates: pd.Series) -> pd.Series:
    """
    News sentiment only exists for recent dates. For the forecast horizon we
    carry the most recent sentiment forward but decay it toward 0, reflecting
    that a headline's market impact fades over time.
    """
    if daily_sentiment.empty:
        return pd.Series(0.0, index=future_dates)

    last_score = daily_sentiment.iloc[-1]
    decay = 0.85  # ~per-day decay of residual news effect
    n = len(future_dates)
    decayed = [last_score * (decay ** (i + 1)) for i in range(n)]
    return pd.Series(decayed, index=future_dates)


def predict_stock_price(df: pd.DataFrame, periods: int = 30, ticker: str | None = None) -> pd.DataFrame:
    """
    Predicts future stock prices using Prophet, augmented with:
      - a daily news-sentiment external regressor (when a ticker is supplied)
      - earnings dates modeled as holidays

    Falls back to a plain price-only Prophet model if those signals are
    unavailable, so it always returns a forecast for valid data.
    """
    if df.empty:
        return pd.DataFrame()

    prophet_df = df.reset_index()[['Date', 'Close']].copy()
    prophet_df.columns = ['ds', 'y']
    prophet_df['ds'] = pd.to_datetime(prophet_df['ds']).dt.tz_localize(None)

    # --- News sentiment regressor ---
    daily_sentiment = pd.Series(dtype=float)
    use_sentiment = False
    if ticker:
        try:
            daily_sentiment = get_daily_sentiment(ticker)
        except Exception:
            daily_sentiment = pd.Series(dtype=float)
        use_sentiment = not daily_sentiment.empty

    if use_sentiment:
        prophet_df['sentiment'] = (
            prophet_df['ds'].map(daily_sentiment).fillna(0.0).astype(float)
        )

    # --- Earnings holidays ---
    holidays = _build_earnings_holidays(ticker) if ticker else pd.DataFrame()

    try:
        m = Prophet(
            daily_seasonality=True,
            holidays=holidays if not holidays.empty else None,
        )
        if use_sentiment:
            m.add_regressor('sentiment')

        m.fit(prophet_df)

        future = m.make_future_dataframe(periods=periods)

        if use_sentiment:
            hist_map = prophet_df.set_index('ds')['sentiment']
            future_mask = future['ds'] > prophet_df['ds'].max()
            future_dates = future.loc[future_mask, 'ds']
            projected = _project_future_sentiment(daily_sentiment, future_dates)

            future['sentiment'] = future['ds'].map(hist_map)
            future.loc[future_mask, 'sentiment'] = future_dates.map(projected).values
            future['sentiment'] = future['sentiment'].fillna(0.0).astype(float)

        forecast = m.predict(future)
        return forecast
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        return pd.DataFrame()

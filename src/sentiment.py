"""
News fetching and sentiment scoring.

Pulls recent headlines for a ticker from Yahoo Finance (free, no API key) and
scores each with VADER. The aggregated daily sentiment is fed into the Prophet
model as an external regressor so the forecast reacts to news, not just to the
historical price curve.
"""
import pandas as pd
import streamlit as st

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

import yfinance as yf


@st.cache_resource
def _get_analyzer() -> SentimentIntensityAnalyzer:
    """Loads the VADER analyzer, downloading the lexicon on first use."""
    try:
        return SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        return SentimentIntensityAnalyzer()


def _parse_news_item(item: dict) -> tuple:
    """
    Extracts (timestamp, title, publisher, link) from a yfinance news item,
    tolerating both the legacy flat schema and the newer nested 'content' schema.
    Returns (None, None, None, None) if it cannot be parsed.
    """
    # Newer yfinance (>= 0.2.40): {'content': {'title', 'pubDate', 'provider', ...}}
    content = item.get("content")
    if isinstance(content, dict):
        title = content.get("title")
        pub = content.get("pubDate") or content.get("displayTime")
        ts = pd.to_datetime(pub, errors="coerce", utc=True)
        provider = (content.get("provider") or {}).get("displayName", "Yahoo")
        link = (content.get("canonicalUrl") or {}).get("url", "")
        return ts, title, provider, link

    # Legacy schema: flat dict with 'title' and unix 'providerPublishTime'
    title = item.get("title")
    epoch = item.get("providerPublishTime")
    ts = pd.to_datetime(epoch, unit="s", errors="coerce", utc=True) if epoch else pd.NaT
    provider = item.get("publisher", "Yahoo")
    link = item.get("link", "")
    return ts, title, provider, link


@st.cache_data(ttl=900)  # cache headlines for 15 minutes
def get_news(ticker: str) -> pd.DataFrame:
    """
    Returns a DataFrame of recent headlines with columns:
    [date, datetime, title, publisher, link, sentiment].
    Empty DataFrame if no news is available.
    """
    cols = ["date", "datetime", "title", "publisher", "link", "sentiment"]
    try:
        raw = yf.Ticker(ticker).news or []
    except Exception:
        return pd.DataFrame(columns=cols)

    analyzer = _get_analyzer()
    rows = []
    for item in raw:
        ts, title, publisher, link = _parse_news_item(item)
        if not title or pd.isna(ts):
            continue
        score = analyzer.polarity_scores(title)["compound"]
        rows.append({
            "date": ts.tz_convert(None).normalize(),
            "datetime": ts.tz_convert(None),
            "title": title,
            "publisher": publisher,
            "link": link,
            "sentiment": score,
        })

    if not rows:
        return pd.DataFrame(columns=cols)

    return pd.DataFrame(rows).sort_values("datetime", ascending=False).reset_index(drop=True)


def get_daily_sentiment(ticker: str) -> pd.Series:
    """
    Returns a date-indexed Series of mean daily sentiment in [-1, 1].
    Empty Series if no news is available.
    """
    news = get_news(ticker)
    if news.empty:
        return pd.Series(dtype=float)
    daily = news.groupby("date")["sentiment"].mean()
    daily.index = pd.to_datetime(daily.index)
    return daily

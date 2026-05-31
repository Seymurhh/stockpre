"""
Insider activity signal (SEC Form 4, via yfinance — free, no API key).

Corporate insiders (officers, directors) must report their trades to the SEC on
Form 4. Insider *buying* is a mild bullish signal — executives buy mainly when
they believe shares are cheap — whereas insider *selling* is noisier (it happens
for diversification, taxes, scheduled 10b5-1 plans, etc.). We therefore weight
buying more heavily than selling.

Educational use only — not financial advice. Insider data is lagged and noisy.
"""
import pandas as pd
import streamlit as st
import yfinance as yf


def _classify(row) -> str:
    """Returns 'buy' / 'sell' / 'other' for an insider_transactions row."""
    text = f"{row.get('Transaction', '')} {row.get('Text', '')}".lower()
    if "purchase" in text or "buy" in text or "acquisition" in text:
        return "buy"
    if "sale" in text or "sell" in text or "disposition" in text:
        return "sell"
    return "other"


@st.cache_data(ttl=3600)  # insider data updates slowly; cache 1h
def get_insider_signal(ticker: str) -> dict:
    """
    Returns a dict summarizing recent insider activity:
      {
        score: int (-2..+3),  label: str, emoji: str,
        buy_count, sell_count, net_shares, pct_net,
        recent: [ {date, insider, position, type, shares, value, text}, ... ],
        ok: bool
      }
    Never raises — returns ok=False on failure.
    """
    base = {
        "score": 0, "label": "No data", "emoji": "⚪",
        "buy_count": 0, "sell_count": 0, "net_shares": None, "pct_net": None,
        "recent": [], "ok": False,
    }

    try:
        t = yf.Ticker(ticker)

        # --- 6-month summary ---
        buy_count = sell_count = 0
        net_shares = pct_net = None
        summary = t.insider_purchases
        if summary is not None and not summary.empty:
            label_col = summary.columns[0]
            s = summary.set_index(label_col)
            def _get(row_key, col):
                try:
                    return s.loc[row_key, col]
                except Exception:
                    return None
            buy_count = _get("Purchases", "Trans") or 0
            sell_count = _get("Sales", "Trans") or 0
            net_shares = _get("Net Shares Purchased (Sold)", "Shares")
            pct_net = _get("% Net Shares Purchased (Sold)", "Shares")

        # --- recent transactions ---
        recent = []
        tx = t.insider_transactions
        if tx is not None and not tx.empty:
            for _, row in tx.head(12).iterrows():
                kind = _classify(row)
                date = row.get("Start Date")
                recent.append({
                    "date": str(pd.to_datetime(date).date()) if pd.notna(date) else "—",
                    "insider": str(row.get("Insider", "")),
                    "position": str(row.get("Position", "")),
                    "type": kind,
                    "shares": row.get("Shares"),
                    "value": row.get("Value"),
                    "text": str(row.get("Text", "")),
                })

        # --- score (favor buying) ---
        score = 0
        try:
            bc, sc = float(buy_count or 0), float(sell_count or 0)
        except (TypeError, ValueError):
            bc = sc = 0
        net_positive = net_shares is not None and float(net_shares or 0) > 0

        if net_positive:
            score += 2
        if bc > sc:
            score += 1
        elif sc > bc * 2 and sc > 0:
            score -= 1
        try:
            if pct_net is not None and float(pct_net) >= 0.5:  # >=0.5% net buying
                score += 1
        except (TypeError, ValueError):
            pass
        score = max(-2, min(3, score))

        if score >= 2:
            label, emoji = "Net buying", "🟢"
        elif score <= -1:
            label, emoji = "Net selling", "🔴"
        else:
            label, emoji = "Mixed / flat", "⚪"

        base.update({
            "score": score, "label": label, "emoji": emoji,
            "buy_count": int(bc), "sell_count": int(sc),
            "net_shares": net_shares, "pct_net": pct_net,
            "recent": recent, "ok": True,
        })
    except Exception:
        return base

    return base

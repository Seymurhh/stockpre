"""
Catalyst Radar — hybrid forward-looking opportunity ranking.

For each ticker it fuses two independent signals over the chosen horizon:
  1. Grok (Live Search): upcoming catalysts, news direction, confidence, and an
     estimated % move.  -> the qualitative / event signal.
  2. Prophet: a purely technical statistical forecast of the % move.
     -> the quantitative / trend signal.

The two are blended into a single, interpretable Opportunity Score and the
watchlist is ranked by it. When the signals agree the score is boosted; when
they conflict it is dampened.

This is a research aid, not financial advice. Forward-looking estimates are
inherently uncertain.
"""
import hashlib
import datetime as dt

import pandas as pd

from data_loader import load_stock_data
from prediction import predict_stock_price
from grok_client import analyze_ticker
from insider import get_insider_signal

_DIR_SIGN = {"bullish": 1, "bearish": -1, "neutral": 0}


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def _prophet_move_pct(ticker: str, horizon_days: int) -> tuple:
    """
    Returns (expected_move_pct, last_close, ok). Pure technical Prophet forecast
    (no news regressor here — Grok already supplies the news view, so we keep
    this signal independent). ok=False if data/forecast unavailable.
    """
    try:
        df = load_stock_data(ticker, period="1y")
        if df.empty or len(df) < 30:
            return 0.0, None, False
        last_close = float(df["Close"].iloc[-1])
        forecast = predict_stock_price(df, periods=horizon_days)
        if forecast.empty:
            return 0.0, last_close, False
        yhat_end = float(forecast["yhat"].iloc[-1])
        move = (yhat_end - last_close) / last_close * 100.0
        return round(move, 2), last_close, True
    except Exception:
        return 0.0, None, False


def _opportunity_score(grok: dict, tech_move: float, tech_ok: bool) -> tuple:
    """
    Blends the Grok and Prophet signals into a single score and an agreement
    label. Returns (score, blended_move_pct, agreement).
    """
    ai_move = float(grok.get("expected_move_pct", 0.0))
    conf = float(grok.get("confidence", 0)) / 100.0

    if tech_ok:
        blended_move = 0.6 * ai_move + 0.4 * tech_move
    else:
        blended_move = ai_move

    agreement = "n/a"
    multiplier = 1.0
    if tech_ok and ai_move != 0 and tech_move != 0:
        if _sign(ai_move) == _sign(tech_move):
            agreement = "agree"
            multiplier = 1.15
        else:
            agreement = "conflict"
            multiplier = 0.85

    score = blended_move * conf * multiplier
    return round(score, 2), round(blended_move, 2), agreement


def _apply_insider(score: float, insider_score: int) -> float:
    """
    Nudges the opportunity score by the insider signal (-2..+3), weighted
    modestly so it tilts the ranking without dominating the move-based score.
    """
    return round(score + 0.4 * insider_score, 2)


def _mock_grok(ticker: str, horizon_days: int) -> dict:
    """
    Deterministic sample analysis (no API call) so the UI is fully usable in
    Demo mode. Clearly flagged as sample data in the output.
    """
    h = int(hashlib.md5(ticker.encode()).hexdigest(), 16)
    directions = ["bullish", "bearish", "neutral"]
    direction = directions[h % 3]
    confidence = 45 + (h % 45)
    base_move = ((h % 1200) / 100.0) - 4.0  # roughly -4%..+8%
    if direction == "bearish":
        base_move = -abs(base_move)
    elif direction == "bullish":
        base_move = abs(base_move)
    else:
        base_move = round(base_move / 3, 2)
    today = dt.date.today()
    return {
        "ticker": ticker,
        "direction": direction,
        "confidence": confidence,
        "expected_move_pct": round(base_move, 2),
        "catalysts": [
            {"event": f"[SAMPLE] Upcoming event for {ticker}",
             "date": (today + dt.timedelta(days=h % horizon_days)).isoformat(),
             "expected_impact": "positive" if base_move > 0 else "negative" if base_move < 0 else "uncertain"},
        ],
        "key_news": [f"[SAMPLE] Recent development relevant to {ticker}"],
        "rationale": "Sample/demo output — enter an xAI API key and turn off Demo mode for live Grok analysis.",
        "risks": "[SAMPLE] Placeholder risk note.",
        "citations": [],
        "error": None,
    }


def run_catalyst_radar(
    tickers: list,
    horizon_days: int,
    api_key: str = None,
    model: str = "grok-4",
    demo_mode: bool = False,
    progress_cb=None,
) -> tuple:
    """
    Runs the radar over a list of tickers.

    Returns (summary_df, details) where:
      - summary_df is ranked by Opportunity Score (desc)
      - details is a list of per-ticker dicts (grok payload + tech fields)

    progress_cb(i, total, ticker) is called before each ticker if provided.
    """
    rows = []
    details = []
    total = len(tickers)

    for i, ticker in enumerate(tickers):
        ticker = ticker.strip().upper()
        if not ticker:
            continue
        if progress_cb:
            progress_cb(i, total, ticker)

        grok = _mock_grok(ticker, horizon_days) if demo_mode else analyze_ticker(
            ticker, horizon_days, api_key=api_key, model=model
        )

        tech_move, last_close, tech_ok = _prophet_move_pct(ticker, horizon_days)
        score, blended_move, agreement = _opportunity_score(grok, tech_move, tech_ok)

        insider = get_insider_signal(ticker)
        score = _apply_insider(score, insider.get("score", 0))

        detail = dict(grok)
        detail.update({
            "tech_move_pct": tech_move,
            "tech_ok": tech_ok,
            "last_close": last_close,
            "opportunity_score": score,
            "blended_move_pct": blended_move,
            "agreement": agreement,
            "insider": insider,
        })
        details.append(detail)

        rows.append({
            "Ticker": ticker,
            "Direction": grok.get("direction", "neutral").capitalize(),
            "Opportunity": score,
            "Blended Move %": blended_move,
            "AI Move %": grok.get("expected_move_pct", 0.0),
            "Tech Move %": tech_move if tech_ok else None,
            "Confidence": grok.get("confidence", 0),
            "Signals": agreement,
            "Insider": f"{insider.get('emoji', '⚪')} {insider.get('label', '—')}",
            "Price": f"${last_close:.2f}" if last_close else "n/a",
            "Top Catalyst": (grok.get("catalysts") or [{}])[0].get("event", "—"),
            "Error": grok.get("error"),
        })

    summary_df = pd.DataFrame(rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(
            by="Opportunity", ascending=False, key=lambda s: s.abs()
        ).reset_index(drop=True)

    # Order details to match the ranked summary
    if not summary_df.empty:
        order = {t: i for i, t in enumerate(summary_df["Ticker"])}
        details.sort(key=lambda d: order.get(d["ticker"], 999))

    return summary_df, details

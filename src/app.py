import streamlit as st
import plotly.graph_objects as go
from datetime import datetime
import pandas as pd
from data_loader import load_stock_data, get_stock_info
from analysis import add_technical_indicators
from prediction import predict_stock_price
from sentiment import get_news, get_daily_sentiment
from insider import get_insider_signal

from scanner import scan_market, CANDIDATES
from catalyst_radar import run_catalyst_radar
from grok_client import (
    AVAILABLE_MODELS, DEFAULT_MODEL, resolve_api_key, looks_like_key, test_api_key,
)

st.set_page_config(page_title="Stock Analysis AI", layout="wide")

st.title("📈 AI Stock Analysis & Prediction Agent")
st.caption(
    "⚠️ **Educational / research tool only — NOT financial advice.** Nothing here "
    "is a recommendation to buy or sell any security. Forecasts and AI outputs are "
    "uncertain and may be wrong. Do your own research and consult a licensed "
    "financial advisor before making investment decisions."
)

# Sidebar for User Input
st.sidebar.header("Configuration")
mode = st.sidebar.radio("Mode", [
    "Deep Dive Analysis",
    "Market Scanner (Gem Finder)",
    "Catalyst Radar (AI 7–10 Day)",
])

# Persistent disclaimer in every mode
st.sidebar.caption(
    "⚠️ Educational tool only — not financial advice. Outputs may be inaccurate; "
    "verify independently before acting."
)

if mode == "Deep Dive Analysis":
    ticker = st.sidebar.text_input("Enter Stock Ticker", value="AAPL").upper()
    period = st.sidebar.selectbox("Period", options=["1mo", "3mo", "6mo", "1y", "2y", "5y", "max"], index=3)

    if st.sidebar.button("Analyze"):
        with st.spinner("Fetching data..."):
            df = load_stock_data(ticker, period=period)
        
        if not df.empty:
            info = get_stock_info(ticker)
            
            # --- Top Metrics ---
            col1, col2, col3, col4 = st.columns(4)
            current_price = df['Close'].iloc[-1]
            prev_price = df['Close'].iloc[-2]
            delta = current_price - prev_price
            
            col1.metric("Current Price", f"${current_price:.2f}", f"{delta:.2f}")
            col2.metric("High", f"${df['High'].iloc[-1]:.2f}")
            col3.metric("Low", f"${df['Low'].iloc[-1]:.2f}")
            col4.metric("Volume", f"{df['Volume'].iloc[-1]:,}")

            # --- Subheader Info ---
            if info:
                 st.markdown(f"**{info.get('longName', ticker)}** - {info.get('sector', 'Unknown Sector')}")

            # Compute indicators once, up front, so every tab can use them.
            df = add_technical_indicators(df)

            # --- Tabs ---
            tab1, tab2, tab3, tab4 = st.tabs(
                ["Overview", "Technical Analysis", "News & Sentiment", "AI Forecast"]
            )

            with tab1:
                st.subheader("Price History")
                fig = go.Figure(data=[go.Candlestick(x=df.index,
                                                     open=df['Open'],
                                                     high=df['High'],
                                                     low=df['Low'],
                                                     close=df['Close'],
                                                     name="Price")])
                # Overlay Bollinger Bands + VWAP for context
                fig.add_trace(go.Scatter(x=df.index, y=df['BB_Upper'], mode='lines',
                                         line=dict(width=1, color='rgba(150,150,150,0.4)'),
                                         name='BB Upper'))
                fig.add_trace(go.Scatter(x=df.index, y=df['BB_Lower'], mode='lines',
                                         line=dict(width=1, color='rgba(150,150,150,0.4)'),
                                         fill='tonexty', fillcolor='rgba(150,150,150,0.08)',
                                         name='BB Lower'))
                fig.add_trace(go.Scatter(x=df.index, y=df['VWAP'], mode='lines',
                                         line=dict(width=1.5, color='orange'), name='VWAP'))
                fig.update_layout(xaxis_rangeslider_visible=False)
                st.plotly_chart(fig, use_container_width=True)

            with tab2:
                st.subheader("Technical Indicators")

                # Snapshot of latest indicator values
                latest = df.iloc[-1]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("RSI", f"{latest['RSI']:.1f}")
                m2.metric("Stoch RSI", f"{latest['Stoch_RSI']:.1f}")
                m3.metric("ATR (Volatility)", f"${latest['ATR']:.2f}")
                bb_pct = latest['BB_PctB']
                m4.metric("Bollinger %B", f"{bb_pct:.2f}",
                          help="0 = at lower band (potential buy), 1 = at upper band")

                # RSI Chart
                st.write("### Relative Strength Index (RSI)")
                st.info("RSI > 70: Overbought (Sell Signal) | RSI < 30: Oversold (Buy Signal)")
                st.line_chart(df['RSI'])

                # MACD Chart
                st.write("### MACD")
                st.line_chart(df[['MACD', 'MACD_Signal']])

                # On-Balance Volume
                st.write("### On-Balance Volume (OBV)")
                st.caption("Rising OBV alongside rising price confirms the move is backed by volume.")
                st.line_chart(df['OBV'])

            with tab3:
                st.subheader("📰 News & Market Sentiment")
                with st.spinner("Fetching and scoring recent headlines..."):
                    news_df = get_news(ticker)
                    daily_sent = get_daily_sentiment(ticker)

                if news_df.empty:
                    st.warning("No recent news headlines available for this ticker.")
                else:
                    avg_sent = news_df['sentiment'].mean()
                    label = ("🟢 Bullish" if avg_sent > 0.05
                             else "🔴 Bearish" if avg_sent < -0.05
                             else "⚪ Neutral")
                    c1, c2 = st.columns(2)
                    c1.metric("Avg. News Sentiment", f"{avg_sent:+.3f}", label)
                    c2.metric("Headlines Analyzed", len(news_df))

                    if not daily_sent.empty:
                        st.write("### Daily Sentiment Trend")
                        st.bar_chart(daily_sent)

                    st.write("### Recent Headlines")
                    for _, row in news_df.head(15).iterrows():
                        s = row['sentiment']
                        emoji = "🟢" if s > 0.05 else "🔴" if s < -0.05 else "⚪"
                        date_str = row['datetime'].strftime("%Y-%m-%d %H:%M")
                        title = row['title']
                        if row['link']:
                            title = f"[{title}]({row['link']})"
                        st.markdown(f"{emoji} **{s:+.2f}** · _{row['publisher']}_ · {date_str}  \n{title}")

                # --- Insider activity (SEC Form 4) ---
                st.write("---")
                st.write("### 👤 Insider Activity (last 6 months)")
                st.caption("Insider *buying* is a mild bullish signal — executives buy mainly "
                           "when they think shares are cheap. Selling is noisier. Source: SEC Form 4.")
                with st.spinner("Fetching insider transactions..."):
                    ins = get_insider_signal(ticker)
                if ins.get("ok"):
                    ic1, ic2, ic3 = st.columns(3)
                    ic1.metric("Signal", f"{ins['emoji']} {ins['label']}")
                    ic2.metric("Buys (6m)", ins["buy_count"])
                    ic3.metric("Sells (6m)", ins["sell_count"])
                    if ins.get("recent"):
                        st.write("**Recent transactions:**")
                        for r in ins["recent"][:8]:
                            em = "🟢" if r["type"] == "buy" else "🔴" if r["type"] == "sell" else "⚪"
                            val = f"${r['value']:,.0f}" if isinstance(r.get("value"), (int, float)) else "—"
                            st.markdown(f"- {em} `{r['date']}` — **{r['insider']}** ({r['position']}) · "
                                        f"{r['shares']:,} sh · {val}" if isinstance(r.get("shares"), (int, float))
                                        else f"- {em} `{r['date']}` — **{r['insider']}** ({r['position']}) · {val}")
                else:
                    st.info("No insider transaction data available for this ticker.")

            with tab4:
                st.subheader("Prophet Price Prediction (Next 30 Days)")
                st.caption("Forecast augmented with news-sentiment regressor and earnings-date events.")
                with st.spinner("Training AI model..."):
                    forecast = predict_stock_price(df, ticker=ticker)
                
                if not forecast.empty:
                    # Plot Forecast
                    fig_forecast = go.Figure()
                    fig_forecast.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], mode='lines', name='Forecast'))
                    fig_forecast.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_lower'], mode='lines', line=dict(width=0), showlegend=False))
                    fig_forecast.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_upper'], mode='lines', fill='tonexty', line=dict(width=0), fillcolor='rgba(0,100,80,0.2)', name='Uncertainty Interval'))
                    
                    # Overlay actual data
                    fig_forecast.add_trace(go.Scatter(x=df.index, y=df['Close'], mode='lines', name='Actual Data', line=dict(color='black')))
                    
                    st.plotly_chart(fig_forecast, use_container_width=True)
                    
                    st.write("Forecast Data (Last 5 Days of Prediction)")
                    st.dataframe(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail())
                else:
                    st.warning("Not enough data to generate forecast.")

        else:
            st.error("No data found. Please check the ticker symbol.")
    else:
        st.info("Enter a ticker symbol and click 'Analyze' to start.")

elif mode == "Market Scanner (Gem Finder)":
    st.header("💎 Market Gem Finder")
    st.write("Automatically identifying high-potential opportunities based on Technical Indicators (RSI, Moving Averages).")
    
    if st.button("Scan Market Now"):
        with st.spinner("Scanning market for opportunities... (This may take a moment)"):
            df_gems = scan_market()
            
        if not df_gems.empty:
            st.success("Scan Complete!")
            
            # Style the dataframe
            st.dataframe(
                df_gems,
                column_config={
                    "Ticker": "Stock",
                    "Score": st.column_config.ProgressColumn(
                        "Growth Potential Score",
                        help="Higher score = More technical buy signals",
                        format="%d",
                        min_value=-2,
                        max_value=6,
                    ),
                    "Price": "Current Price",
                },
                use_container_width=True,
                hide_index=True
            )
            
            st.write("---")
            st.markdown("""
            **Score Explanation:**
            - **+3 Points**: RSI < 30 (Oversold/Cheap)
            - **+2 Points**: Golden Cross (SMA 50 > SMA 200)
            - **+1 Point**: Price > SMA 200 (Uptrend) or RSI < 40 (Dip)
            - **-1 Point**: RSI > 70 (Overbought)
            """)
        else:
            st.warning("No data returned from scan.")

elif mode == "Catalyst Radar (AI 7–10 Day)":
    st.header("🛰️ Catalyst Radar")
    st.write(
        "Forward-looking scan powered by **Grok** (real-time web + X search via the "
        "xAI Agent Tools API) fused with a **Prophet** technical forecast. It surfaces "
        "*upcoming catalysts* and ranks a watchlist by opportunity over your chosen horizon."
    )

    # --- Sidebar: Grok configuration (only relevant in this mode) ---
    st.sidebar.markdown("---")
    st.sidebar.subheader("Grok / xAI Settings")
    demo_mode = st.sidebar.toggle(
        "Demo mode (no API key)", value=True,
        help="Generates clearly-labeled SAMPLE results so you can explore the UI. "
             "Turn off and provide an xAI key for live Grok analysis."
    )
    ui_key = st.sidebar.text_input(
        "xAI API Key", type="password",
        help="Read from this field, else Streamlit secrets, else the XAI_API_KEY env var. "
             "Must start with 'xai-'."
    )
    model = st.sidebar.selectbox("Grok Model", AVAILABLE_MODELS,
                                 index=AVAILABLE_MODELS.index(DEFAULT_MODEL))
    horizon_days = st.sidebar.slider("Horizon (days)", min_value=5, max_value=14, value=10)

    # Resolve key + validate format / connectivity before a full scan
    resolved_key = None if demo_mode else resolve_api_key(ui_key)
    if not demo_mode:
        if resolved_key and not looks_like_key(resolved_key):
            st.sidebar.error("⚠️ Key doesn't start with 'xai-'. You may have pasted a "
                             "URL or a partial value — re-copy the full key.")
        if st.sidebar.button("🔌 Test API key"):
            with st.sidebar:
                with st.spinner("Testing..."):
                    ok, msg = test_api_key(resolved_key or "", model)
                (st.success if ok else st.error)(msg)

    # --- Watchlist (curated list + custom override) ---
    default_list = ", ".join(CANDIDATES)
    watch_raw = st.text_area(
        "Watchlist (comma-separated tickers)", value=default_list, height=80,
        help="Defaults to the curated list. Edit freely to scan your own tickers."
    )
    tickers = [t.strip().upper() for t in watch_raw.replace("\n", ",").split(",") if t.strip()]

    api_key = resolved_key

    cols = st.columns([1, 3])
    scan_clicked = cols[0].button("🔍 Scan for Catalysts", type="primary")
    cols[1].caption(f"{len(tickers)} tickers · {horizon_days}-day horizon · "
                    f"{'DEMO (sample data)' if demo_mode else f'live Grok ({model})'}")

    if scan_clicked:
        if not demo_mode and not api_key:
            st.error("No xAI API key found. Enter one in the sidebar, set XAI_API_KEY, "
                     "or enable Demo mode.")
        elif not tickers:
            st.warning("Please provide at least one ticker.")
        else:
            progress = st.progress(0.0, text="Starting scan...")

            def _cb(i, total, tk):
                progress.progress(i / max(total, 1), text=f"Analyzing {tk} ({i+1}/{total})...")

            summary_df, details = run_catalyst_radar(
                tickers, horizon_days, api_key=api_key, model=model,
                demo_mode=demo_mode, progress_cb=_cb,
            )
            progress.empty()

            if summary_df.empty:
                st.warning("No results returned.")
            else:
                errors = summary_df["Error"].dropna()
                if len(errors) and not demo_mode:
                    st.warning(f"{len(errors)} ticker(s) returned an error from the model "
                               "(see the Error column / details below).")

                st.success("Scan complete — ranked by Opportunity Score (largest expected, "
                           "confidence-weighted move first).")

                display_df = summary_df.drop(columns=["Error"])
                st.dataframe(
                    display_df,
                    column_config={
                        "Opportunity": st.column_config.NumberColumn(
                            "Opportunity", format="%.2f",
                            help="Confidence-weighted blend of AI & technical expected move. "
                                 "Sign = direction, magnitude = conviction."),
                        "Confidence": st.column_config.ProgressColumn(
                            "Confidence", format="%d", min_value=0, max_value=100),
                        "Blended Move %": st.column_config.NumberColumn(format="%.2f%%"),
                        "AI Move %": st.column_config.NumberColumn(format="%.2f%%"),
                        "Tech Move %": st.column_config.NumberColumn(format="%.2f%%"),
                    },
                    use_container_width=True, hide_index=True,
                )

                st.markdown("### 🔎 Details & Catalysts")
                for d in details:
                    if d.get("error"):
                        with st.expander(f"⚠️ {d['ticker']} — error"):
                            st.error(d["error"])
                        continue

                    arrow = ("🟢" if d["direction"] == "bullish"
                             else "🔴" if d["direction"] == "bearish" else "⚪")
                    title = (f"{arrow} {d['ticker']} · {d['direction'].capitalize()} · "
                             f"Opportunity {d['opportunity_score']:+.2f} · "
                             f"Conf {d['confidence']}%")
                    with st.expander(title):
                        mc = st.columns(4)
                        mc[0].metric("AI Move", f"{d['expected_move_pct']:+.2f}%")
                        mc[1].metric("Tech Move",
                                     f"{d['tech_move_pct']:+.2f}%" if d["tech_ok"] else "n/a")
                        mc[2].metric("Blended", f"{d['blended_move_pct']:+.2f}%")
                        mc[3].metric("Signals", d["agreement"])

                        sm = d.get("search_mode")
                        if sm:
                            mode_note = {
                                "agent_tools": "🌐 real-time web + X search",
                                "responses_plain": "⚠️ no live search (tools unavailable)",
                                "chat_plain": "⚠️ no live search (chat fallback)",
                            }.get(sm, sm)
                            st.caption(f"Research mode: {mode_note}")

                        if d.get("rationale"):
                            st.markdown(f"**Rationale:** {d['rationale']}")
                        if d.get("risks"):
                            st.markdown(f"**Key risk:** {d['risks']}")

                        ins = d.get("insider") or {}
                        if ins.get("ok"):
                            st.markdown(
                                f"**Insider activity (6m):** {ins['emoji']} {ins['label']} "
                                f"· {ins['buy_count']} buys / {ins['sell_count']} sells"
                            )
                            for r in ins.get("recent", [])[:5]:
                                em = "🟢" if r["type"] == "buy" else "🔴" if r["type"] == "sell" else "⚪"
                                val = f"${r['value']:,.0f}" if isinstance(r.get("value"), (int, float)) else "—"
                                st.markdown(
                                    f"- {em} `{r['date']}` — {r['insider']} ({r['position']}) · {val}"
                                )

                        cats = d.get("catalysts") or []
                        if cats:
                            st.markdown("**Upcoming catalysts:**")
                            for c in cats:
                                impact = c.get("expected_impact", "uncertain")
                                em = ("🟢" if impact == "positive"
                                      else "🔴" if impact == "negative" else "🟡")
                                st.markdown(f"- {em} `{c.get('date', '—')}` — {c.get('event', '')}")

                        news = d.get("key_news") or []
                        if news:
                            st.markdown("**Key recent news:**")
                            for n in news:
                                st.markdown(f"- {n}")

                        cites = d.get("citations") or []
                        if cites:
                            st.markdown("**Sources:**")
                            for c in cites[:8]:
                                url = c if isinstance(c, str) else c.get("url", "")
                                if url:
                                    st.markdown(f"- {url}")

    st.markdown("---")
    st.caption(
        "⚠️ **Disclaimer:** Research/educational tool only — not financial advice. "
        "Forward-looking estimates are uncertain; AI can misread or miss events. "
        "Always verify catalysts against primary sources before acting."
    )

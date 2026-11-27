
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="FakeBreakout Radar V2.0",
    page_icon="📡",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: #0b1220;
    color: #e5e7eb;
}
[data-testid="stMetric"] {
    background: #151f31;
    border: 1px solid #29364b;
    padding: 12px;
    border-radius: 12px;
}
h1, h2, h3 {
    color: #f8fafc;
}
</style>
""", unsafe_allow_html=True)

st.title("📡 FakeBreakout Radar V2.0")
st.caption(
    "Advanced Fake Breakout Scanner | EMA | Volume | Backtesting"
)

st.info(
    "Educational research tool. Yahoo Finance data may be delayed, "
    "incomplete or unavailable. No automatic trading."
)

# =========================================================
# 2. SIDEBAR SETTINGS
# =========================================================

st.sidebar.header("⚙️ Market Settings")

instruments = {
    "NIFTY 50": "^NSEI",
    "BANK NIFTY": "^NSEBANK",
    "FINNIFTY": "^CNXFINANCE"
}

symbol_name = st.sidebar.selectbox(
    "Select Index",
    list(instruments.keys())
)

timeframe = st.sidebar.selectbox(
    "Select Timeframe",
    ["Daily", "1 Hour", "15 Minutes"]
)

lookback = st.sidebar.slider(
    "Support / Resistance Lookback",
    10, 60, 20
)

chart_candles = st.sidebar.slider(
    "Candles to Display",
    100, 1000, 300, step=50
)

st.sidebar.divider()
st.sidebar.subheader("Signal Confirmation")

use_ema_filter = st.sidebar.checkbox(
    "Use EMA Trend Confirmation",
    value=False
)

use_volume_filter = st.sidebar.checkbox(
    "Use Volume Confirmation",
    value=False
)

volume_multiplier = st.sidebar.slider(
    "Minimum Volume Multiplier",
    1.0, 3.0, 1.2, 0.1
)

st.sidebar.divider()
st.sidebar.subheader("Backtest Settings")

risk_reward = st.sidebar.selectbox(
    "Risk : Reward",
    ["1:1", "1:1.5", "1:2", "1:3"],
    index=2
)

rr = float(risk_reward.split(":")[1])

cost_points = st.sidebar.number_input(
    "Round-trip Trading Cost (Index Points)",
    min_value=0.0,
    value=0.0,
    step=0.5,
    help="Enter estimated total costs in index points."
)

slippage_points = st.sidebar.number_input(
    "Slippage Per Side (Points)",
    min_value=0.0,
    value=0.0,
    step=0.5
)

ignore_latest = st.sidebar.checkbox(
    "Ignore Latest Candle (possibly incomplete)",
    value=True
)

# =========================================================
# 3. DATA DOWNLOAD
# =========================================================

interval_map = {
    "Daily": "1d",
    "1 Hour": "1h",
    "15 Minutes": "15m"
}

period_map = {
    "Daily": "2y",
    "1 Hour": "730d",
    "15 Minutes": "60d"
}


@st.cache_data(ttl=300, show_spinner=False)
def get_data(symbol, interval, period):

    try:
        data = yf.download(
            symbol,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if data is None or data.empty:
            return pd.DataFrame()

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        required = [
            "Open", "High", "Low", "Close", "Volume"
        ]

        if not all(col in data.columns for col in required):
            return pd.DataFrame()

        data = data[required].copy()

        for col in required:
            data[col] = pd.to_numeric(
                data[col], errors="coerce"
            )

        data = data.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        data = data[~data.index.duplicated(keep="last")]
        data = data.sort_index()

        return data

    except Exception:
        return pd.DataFrame()


st.subheader(f"📊 {symbol_name} Market Analysis")

with st.spinner("Historical market data loading..."):

    df = get_data(
        instruments[symbol_name],
        interval_map[timeframe],
        period_map[timeframe]
    )

if df.empty:
    st.error(
        "Yahoo Finance se data nahi mila. "
        "Please try another timeframe."
    )
    st.stop()

# Exclude the most recent candle when requested.
if ignore_latest and len(df) > 1:
    df = df.iloc[:-1].copy()

minimum_rows = max(210, lookback + 5)

if len(df) < minimum_rows:
    st.error(
        f"Insufficient historical candles: {len(df)}. "
        f"At least {minimum_rows} candles are required."
    )
    st.stop()

# =========================================================
# 4. TECHNICAL INDICATORS
# =========================================================

df["EMA20"] = df["Close"].ewm(
    span=20, adjust=False
).mean()

df["EMA50"] = df["Close"].ewm(
    span=50, adjust=False
).mean()

df["EMA200"] = df["Close"].ewm(
    span=200, adjust=False
).mean()

df["Resistance"] = (
    df["High"].rolling(lookback).max().shift(1)
)

df["Support"] = (
    df["Low"].rolling(lookback).min().shift(1)
)

df["Average_Volume"] = (
    df["Volume"].rolling(20).mean().shift(1)
)

df["Volume_Ratio"] = (
    df["Volume"] /
    df["Average_Volume"].replace(0, np.nan)
)

# =========================================================
# 5. FAKE BREAKOUT DETECTION
# =========================================================

df["Bullish_Fake"] = (
    (df["Low"] < df["Support"]) &
    (df["Close"] > df["Support"])
)

df["Bearish_Fake"] = (
    (df["High"] > df["Resistance"]) &
    (df["Close"] < df["Resistance"])
)

# Trend confirmation

df["Bull_Trend"] = (
    (df["EMA20"] > df["EMA50"]) &
    (df["Close"] > df["EMA20"])
)

df["Bear_Trend"] = (
    (df["EMA20"] < df["EMA50"]) &
    (df["Close"] < df["EMA20"])
)

# Volume confirmation

df["Volume_Confirmed"] = (
    df["Volume_Ratio"] >= volume_multiplier
)

# Final signals

df["BUY_Signal"] = df["Bullish_Fake"].copy()
df["SELL_Signal"] = df["Bearish_Fake"].copy()

if use_ema_filter:
    df["BUY_Signal"] &= df["Bull_Trend"]
    df["SELL_Signal"] &= df["Bear_Trend"]

if use_volume_filter:
    df["BUY_Signal"] &= df["Volume_Confirmed"]
    df["SELL_Signal"] &= df["Volume_Confirmed"]

df["Signal"] = "WAIT"

df.loc[df["BUY_Signal"], "Signal"] = "BUY"
df.loc[df["SELL_Signal"], "Signal"] = "SELL"

# =========================================================
# 6. MARKET TREND
# =========================================================

last = df.iloc[-1]

if last["EMA20"] > last["EMA50"] > last["EMA200"]:
    trend = "BULLISH"
    trend_color = "🟢"

elif last["EMA20"] < last["EMA50"] < last["EMA200"]:
    trend = "BEARISH"
    trend_color = "🔴"

else:
    trend = "SIDEWAYS / MIXED"
    trend_color = "🟡"

# =========================================================
# 7. MARKET DASHBOARD
# =========================================================

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Latest Close",
    f"{last['Close']:,.2f}"
)

c2.metric(
    "Market Trend",
    trend
)

c3.metric(
    "EMA 20",
    f"{last['EMA20']:,.2f}"
)

c4.metric(
    "EMA 200",
    f"{last['EMA200']:,.2f}"
)

st.divider()

# =========================================================
# 8. ADVANCED CHART
# =========================================================

st.subheader("📈 Interactive Candlestick Chart")

chart_df = df.tail(chart_candles).copy()

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.04,
    row_heights=[0.75, 0.25]
)

fig.add_trace(
    go.Candlestick(
        x=chart_df.index,
        open=chart_df["Open"],
        high=chart_df["High"],
        low=chart_df["Low"],
        close=chart_df["Close"],
        name="Price",
        increasing_line_color="#22c55e",
        decreasing_line_color="#ef4444"
    ),
    row=1, col=1
)

# EMAs

for column, name, color in [
    ("EMA20", "EMA 20", "#00d4ff"),
    ("EMA50", "EMA 50", "#ffb020"),
    ("EMA200", "EMA 200", "#c084fc")
]:

    fig.add_trace(
        go.Scatter(
            x=chart_df.index,
            y=chart_df[column],
            name=name,
            mode="lines",
            line=dict(color=color, width=1.5)
        ),
        row=1, col=1
    )

# Support and resistance

fig.add_trace(
    go.Scatter(
        x=chart_df.index,
        y=chart_df["Resistance"],
        name="Previous Resistance",
        line=dict(color="#ef4444", dash="dot", width=1)
    ),
    row=1, col=1
)

fig.add_trace(
    go.Scatter(
        x=chart_df.index,
        y=chart_df["Support"],
        name="Previous Support",
        line=dict(color="#22c55e", dash="dot", width=1)
    ),
    row=1, col=1
)

# BUY markers

bull = chart_df[chart_df["BUY_Signal"]]

fig.add_trace(
    go.Scatter(
        x=bull.index,
        y=bull["Low"],
        mode="markers",
        name="BUY",
        marker=dict(
            symbol="triangle-up",
            color="#22c55e",
            size=13
        )
    ),
    row=1, col=1
)

# SELL markers

bear = chart_df[chart_df["SELL_Signal"]]

fig.add_trace(
    go.Scatter(
        x=bear.index,
        y=bear["High"],
        mode="markers",
        name="SELL",
        marker=dict(
            symbol="triangle-down",
            color="#ef4444",
            size=13
        )
    ),
    row=1, col=1
)

# Volume

fig.add_trace(
    go.Bar(
        x=chart_df.index,
        y=chart_df["Volume"],
        name="Volume",
        marker_color="#64748b"
    ),
    row=2, col=1
)

fig.update_layout(
    template="plotly_dark",
    height=750,
    xaxis_rangeslider_visible=False,
    hovermode="x unified",
    dragmode="pan",
    legend=dict(
        orientation="h",
        y=1.03,
        x=0
    ),
    margin=dict(l=10, r=10, t=60, b=10)
)

fig.update_xaxes(
    showgrid=True,
    rangeslider_visible=False
)

fig.update_yaxes(
    fixedrange=False
)

fig.update_layout(
    xaxis=dict(fixedrange=False),
    yaxis=dict(fixedrange=False),
    xaxis2=dict(fixedrange=False),
    yaxis2=dict(fixedrange=False)
)

st.plotly_chart(
    fig,
    use_container_width=True,
    config={
        "scrollZoom": True,
        "displayModeBar": True,
        "displaylogo": False,
        "responsive": True,
        "modeBarButtonsToAdd": [
            "drawline",
            "drawrect",
            "eraseshape"
        ]
    }
)

st.caption(
    "Mobile tip: Chart par pinch karke zoom karein. "
    "Drag karke chart move karein. Toolbar se reset bhi kar sakte hain."
)

# =========================================================
# 9. LATEST SIGNAL
# =========================================================

st.divider()
st.subheader("🚦 Latest Strategy Reading")

latest_signal = last["Signal"]

if latest_signal == "BUY":

    st.success(
        "Potential bullish fake breakout detected. "
        "Price moved below previous support and closed above it."
    )

elif latest_signal == "SELL":

    st.error(
        "Potential bearish fake breakout detected. "
        "Price moved above previous resistance and closed below it."
    )

else:

    st.warning(
        "No confirmed strategy signal on the latest selected candle."
    )

signal_cols = st.columns(4)

signal_cols[0].metric(
    "Signal",
    latest_signal
)

signal_cols[1].metric(
    "Previous Resistance",
    f"{last['Resistance']:,.2f}"
    if pd.notna(last["Resistance"]) else "N/A"
)

signal_cols[2].metric(
    "Previous Support",
    f"{last['Support']:,.2f}"
    if pd.notna(last["Support"]) else "N/A"
)

signal_cols[3].metric(
    "Volume Ratio",
    f"{last['Volume_Ratio']:.2f}x"
    if pd.notna(last["Volume_Ratio"]) else "N/A"
)

st.write(f"**Market Trend:** {trend_color} {trend}")
st.write(f"**Last Candle Date:** {df.index[-1]}")

# =========================================================
# 10. BACKTEST ENGINE
# =========================================================

st.divider()
st.subheader("🧪 Advanced Historical Backtest")

st.write(
    "Entry is taken at the next candle's open after a signal. "
    "Stop loss is based on the signal candle's extreme. "
    "One trade at a time."
)


def run_backtest(data, reward_ratio, trading_cost, slippage):

    trades = []
    i = 0

    while i < len(data) - 1:

        row = data.iloc[i]

        if row["BUY_Signal"]:
            side = "BUY"
            sl = float(row["Low"])

        elif row["SELL_Signal"]:
            side = "SELL"
            sl = float(row["High"])

        else:
            i += 1
            continue

        entry_row = data.iloc[i + 1]

        raw_entry = float(entry_row["Open"])

        # Adverse entry slippage
        if side == "BUY":
            entry = raw_entry + slippage
            risk = entry - sl
            target = entry + risk * reward_ratio

        else:
            entry = raw_entry - slippage
            risk = sl - entry
            target = entry - risk * reward_ratio

        if risk <= 0 or not np.isfinite(risk):
            i += 1
            continue

        result = "OPEN"
        exit_price = float(data.iloc[-1]["Close"])
        exit_index = len(data) - 1

        # Check every candle starting from entry candle.
        for j in range(i + 1, len(data)):

            candle = data.iloc[j]

            if side == "BUY":

                hit_sl = candle["Low"] <= sl
                hit_target = candle["High"] >= target

            else:

                hit_sl = candle["High"] >= sl
                hit_target = candle["Low"] <= target

            # Conservative: SL first if both touched.
            if hit_sl:
                result = "LOSS"
                exit_price = sl
                exit_index = j
                break

            if hit_target:
                result = "WIN"
                exit_price = target
                exit_index = j
                break

        # Closed trades receive adverse exit slippage.
        if result != "OPEN":

            if side == "BUY":
                actual_exit = exit_price - slippage
                gross_pnl = actual_exit - entry

            else:
                actual_exit = exit_price + slippage
                gross_pnl = entry - actual_exit

            net_pnl = gross_pnl - trading_cost

        else:

            # Open position: mark-to-market only.
            mark_price = float(data.iloc[-1]["Close"])

            if side == "BUY":
                actual_exit = mark_price
                gross_pnl = actual_exit - entry

            else:
                actual_exit = mark_price
                gross_pnl = entry - actual_exit

            net_pnl = gross_pnl - trading_cost

        trades.append({
            "Signal Date": data.index[i],
            "Entry Date": data.index[i + 1],
            "Side": side,
            "Entry": round(entry, 2),
            "Stop Loss": round(sl, 2),
            "Target": round(target, 2),
            "Exit Date": data.index[exit_index],
            "Exit Price": round(actual_exit, 2),
            "Result": result,
            "Gross Points": round(gross_pnl, 2),
            "Net Points": round(net_pnl, 2)
        })

        # Never overlap positions.
        if result == "OPEN":
            break

        i = exit_index + 1

    return pd.DataFrame(trades)


results = run_backtest(
    df,
    rr,
    cost_points,
    slippage_points
)

# =========================================================
# 11. BACKTEST METRICS
# =========================================================

if not results.empty:

    closed = results[
        results["Result"].isin(["WIN", "LOSS"])
    ].copy()

    open_trades = results[
        results["Result"] == "OPEN"
    ].copy()

    total_trades = len(closed)
    wins = int((closed["Result"] == "WIN").sum())
    losses = int((closed["Result"] == "LOSS").sum())

    if total_trades > 0:

        win_rate = wins / total_trades * 100

        net_pnl = closed["Net Points"].sum()

        gross_profit = closed.loc[
            closed["Net Points"] > 0, "Net Points"
        ].sum()

        gross_loss = abs(
            closed.loc[
                closed["Net Points"] < 0, "Net Points"
            ].sum()
        )

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else np.inf if gross_profit > 0 else 0
        )

        expectancy = closed["Net Points"].mean()

        closed["Equity"] = closed["Net Points"].cumsum()

        closed["Peak"] = closed["Equity"].cummax()

        closed["Drawdown"] = (
            closed["Equity"] - closed["Peak"]
        )

        max_drawdown = abs(closed["Drawdown"].min())

        # Metrics
        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Closed Trades",
            total_trades
        )

        m2.metric(
            "Winning Trades",
            wins
        )

        m3.metric(
            "Losing Trades",
            losses
        )

        m4.metric(
            "Win Rate",
            f"{win_rate:.1f}%"
        )

        m5, m6, m7, m8 = st.columns(4)

        m5.metric(
            "Net P&L (Points)",
            f"{net_pnl:,.2f}"
        )

        m6.metric(
            "Profit Factor",
            f"{profit_factor:.2f}"
            if np.isfinite(profit_factor) else "∞"
        )

        m7.metric(
            "Max Drawdown (Points)",
            f"{max_drawdown:,.2f}"
        )

        m8.metric(
            "Expectancy / Trade",
            f"{expectancy:,.2f}"
        )

        # Equity curve
        st.subheader("📈 Backtest Equity Curve")

        equity_fig = go.Figure()

        equity_fig.add_trace(
            go.Scatter(
                x=closed["Exit Date"],
                y=closed["Equity"],
                mode="lines",
                name="Cumulative Net Points",
                line=dict(width=2, color="#22c55e")
            )
        )

        equity_fig.update_layout(
            template="plotly_dark",
            height=350,
            xaxis_title="Exit Date",
            yaxis_title="Cumulative Net Points",
            hovermode="x unified"
        )

        st.plotly_chart(
            equity_fig,
            use_container_width=True
        )

    else:

        st.info(
            "No closed trades available. "
            "An open position is not counted in win rate."
        )

    if not open_trades.empty:

        st.subheader("⏳ Currently Open Historical Position")

        st.dataframe(
            open_trades,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Open trade is marked to the latest available close. "
            "Its P&L is unrealized and excluded from closed-trade metrics."
        )

    st.subheader("📋 Complete Trade History")

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    csv_data = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Trade History CSV",
        data=csv_data,
        file_name="fakebreakout_v2_backtest.csv",
        mime="text/csv"
    )

else:

    st.warning(
        "Selected historical data mein koi qualifying trade nahi mila."
    )

st.caption(
    "Backtest assumptions: next candle open entry, signal candle "
    "extreme stop, conservative stop-first handling, one position "
    "at a time. Index points are not rupee P&L. Costs are user inputs. "
    "This is a simplified OHLC simulation, not exchange execution data."
)

# =========================================================
# 12. SIGNAL HISTORY
# =========================================================

st.divider()
st.subheader("🔎 Historical Signal Scanner")

signal_history = df[
    (df["BUY_Signal"]) | (df["SELL_Signal"])
].copy()

if not signal_history.empty:

    signal_history["Signal"] = np.where(
        signal_history["BUY_Signal"],
        "BUY",
        "SELL"
    )

    signal_history = signal_history[
        [
            "Signal",
            "Close",
            "EMA20",
            "EMA50",
            "EMA200",
            "Volume_Ratio",
            "Support",
            "Resistance"
        ]
    ].tail(100)

    st.dataframe(
        signal_history.sort_index(ascending=False),
        use_container_width=True
    )

else:

    st.info("No historical signals found.")

# =========================================================
# 13. LEARNING PANEL
# =========================================================

st.divider()
st.subheader("📘 Trading Learning Centre")

with st.expander("EMA 20 / 50 / 200"):

    st.write("""
    - EMA 20: Short-term trend.
    - EMA 50: Medium-term trend.
    - EMA 200: Long-term trend.
    - EMA 20 > EMA 50 > EMA 200: Bullish alignment.
    - EMA 20 < EMA 50 < EMA 200: Bearish alignment.

    EMA alignment is a trend filter, not a guarantee.
    """)

with st.expander("Fake Breakout Strategy"):

    st.write("""
    BULLISH FAKE BREAKOUT:
    Price moves below previous support but closes above support.

    BEARISH FAKE BREAKOUT:
    Price moves above previous resistance but closes below resistance.

    This may indicate rejection of a breakout.
    It does not prove that price will reverse.
    """)

with st.expander("Volume Confirmation"):

    st.write("""
    Volume Ratio = Current Volume / Previous 20-candle Average Volume.

    A ratio above the selected multiplier means volume is higher
    than the previous average.

    Index volume data may be unavailable or incomplete on Yahoo Finance.
    Check the displayed ratio before enabling this filter.
    """)

with st.expander("Backtest Metrics"):

    st.write("""
    - Win Rate: Percentage of closed winning trades.
    - Net Points: Total points after entered costs.
    - Profit Factor: Gross winning points / Gross losing points.
    - Max Drawdown: Largest peak-to-trough decline in cumulative
      closed-trade points.
    - Expectancy: Average net points per closed trade.
    - Open Position: Unrealized mark-to-market result, not a closed trade.

    Results exclude real options premiums, lot sizing, margin,
    exchange execution, and any costs not entered in the settings.
    """)

st.caption("FakeBreakout Radar | Version 2.0")

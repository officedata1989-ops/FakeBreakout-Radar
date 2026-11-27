import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="FakeBreakout Radar",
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
    padding: 14px;
    border-radius: 12px;
}
h1, h2, h3 {
    color: #f8fafc;
}
</style>
""", unsafe_allow_html=True)

st.title("📡 FakeBreakout Radar")
st.caption("A simple EMA + Fake Breakout Strategy Analyzer")

st.info(
    "Educational analysis only. Data is sourced from Yahoo Finance "
    "and may be delayed or unavailable. No automatic trading."
)

# ---------------- SIDEBAR ----------------

st.sidebar.header("⚙️ Chart Settings")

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
    "Breakout Lookback (candles)",
    min_value=10,
    max_value=60,
    value=20
)

risk_reward = st.sidebar.selectbox(
    "Backtest Target (Risk : Reward)",
    ["1:1", "1:1.5", "1:2", "1:3"],
    index=2
)

rr = float(risk_reward.split(":")[1])

# ---------------- DATA ----------------

@st.cache_data(ttl=300)
def get_data(symbol, interval):
    if interval == "1d":
        data = yf.download(
            symbol, period="2y", interval="1d",
            auto_adjust=True, progress=False
        )
    elif interval == "1h":
        data = yf.download(
            symbol, period="730d", interval="1h",
            auto_adjust=True, progress=False
        )
    else:
        data = yf.download(
            symbol, period="60d", interval="15m",
            auto_adjust=True, progress=False
        )

    if data.empty:
        return pd.DataFrame()

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]
    data = data[required].copy()
    data = data.dropna()

    return data


interval_map = {
    "Daily": "1d",
    "1 Hour": "1h",
    "15 Minutes": "15m"
}

with st.spinner("Market data load ho raha hai..."):
    df = get_data(
        instruments[symbol_name],
        interval_map[timeframe]
    )

if df.empty or len(df) < 210:
    st.error(
        "Is instrument ke liye sufficient historical data nahi mila. "
        "Daily timeframe try karein."
    )
    st.stop()

# ---------------- INDICATORS ----------------

df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()

# Previous candles' resistance and support.
# Current candle is excluded to avoid using its own high/low.
df["Resistance"] = (
    df["High"].rolling(lookback).max().shift(1)
)
df["Support"] = (
    df["Low"].rolling(lookback).min().shift(1)
)

# ---------------- FAKE BREAKOUT RULES ----------------

# Bearish fake breakout:
# Price goes above previous resistance but closes below it.
df["Bearish_Fake"] = (
    (df["High"] > df["Resistance"]) &
    (df["Close"] < df["Resistance"])
)

# Bullish fake breakout:
# Price goes below previous support but closes above it.
df["Bullish_Fake"] = (
    (df["Low"] < df["Support"]) &
    (df["Close"] > df["Support"])
)

df["Signal"] = "WAIT"
df.loc[df["Bearish_Fake"], "Signal"] = "SELL"
df.loc[df["Bullish_Fake"], "Signal"] = "BUY"

# ---------------- MARKET TREND ----------------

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

# ---------------- TOP SUMMARY ----------------

st.subheader(f"📊 {symbol_name} Market Dashboard")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Latest Close", f"{last['Close']:,.2f}")
c2.metric("Market Trend", trend)
c3.metric("EMA 20", f"{last['EMA20']:,.2f}")
c4.metric("EMA 200", f"{last['EMA200']:,.2f}")

st.divider()

# ---------------- CHART ----------------

st.subheader("📈 Price Chart & EMA")

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.04,
    row_heights=[0.75, 0.25]
)

fig.add_trace(
    go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Price"
    ),
    row=1, col=1
)

fig.add_trace(
    go.Scatter(
        x=df.index, y=df["EMA20"],
        name="EMA 20", line=dict(color="#00d4ff", width=1.5)
    ),
    row=1, col=1
)

fig.add_trace(
    go.Scatter(
        x=df.index, y=df["EMA50"],
        name="EMA 50", line=dict(color="#ffb020", width=1.5)
    ),
    row=1, col=1
)

fig.add_trace(
    go.Scatter(
        x=df.index, y=df["EMA200"],
        name="EMA 200", line=dict(color="#c084fc", width=2)
    ),
    row=1, col=1
)

bull = df[df["Bullish_Fake"]]
bear = df[df["Bearish_Fake"]]

fig.add_trace(
    go.Scatter(
        x=bull.index, y=bull["Low"],
        mode="markers", name="Bullish Fake Breakout",
        marker=dict(symbol="triangle-up", color="#22c55e", size=12)
    ),
    row=1, col=1
)

fig.add_trace(
    go.Scatter(
        x=bear.index, y=bear["High"],
        mode="markers", name="Bearish Fake Breakout",
        marker=dict(symbol="triangle-down", color="#ef4444", size=12)
    ),
    row=1, col=1
)

fig.add_trace(
    go.Bar(
        x=df.index, y=df["Volume"],
        name="Volume",
        marker_color="#64748b"
    ),
    row=2, col=1
)

fig.update_layout(
    template="plotly_dark",
    height=680,
    xaxis_rangeslider_visible=False,
    legend=dict(orientation="h", y=1.02),
    margin=dict(l=10, r=10, t=40, b=10)
)

st.plotly_chart(fig, use_container_width=True)

# ---------------- CURRENT SIGNAL ----------------

st.subheader("🚦 Latest Strategy Reading")

latest_signal = last["Signal"]

if latest_signal == "BUY":
    st.success(
        "Potential BULLISH fake breakout detected. "
        "Price moved below previous support but closed back above it."
    )
elif latest_signal == "SELL":
    st.error(
        "Potential BEARISH fake breakout detected. "
        "Price moved above previous resistance but closed back below it."
    )
else:
    st.warning(
        "No fake breakout detected on the latest completed candle. "
        "WAIT and observe."
    )

st.write(f"**Current Trend:** {trend_color} {trend}")
st.write(f"**Previous Resistance:** {last['Resistance']:,.2f}")
st.write(f"**Previous Support:** {last['Support']:,.2f}")

st.caption(
    "A signal is based on a candle closing back inside the previous "
    "support/resistance range. It is not a guaranteed reversal."
)

# ---------------- BACKTEST ----------------

st.divider()
st.subheader("🧪 Historical Backtest")

st.write(
    "This basic test enters at the next candle's open after a signal. "
    "Stop loss is placed beyond the signal candle. Target uses the "
    "selected risk-reward ratio. One trade at a time."
)

trades = []
i = 0

while i < len(df) - 1:
    row = df.iloc[i]

    if not (row["Bullish_Fake"] or row["Bearish_Fake"]):
        i += 1
        continue

    entry_row = df.iloc[i + 1]
    entry = float(entry_row["Open"])

    if row["Bullish_Fake"]:
        side = "BUY"
        sl = float(row["Low"])
        risk = entry - sl
        target = entry + risk * rr
    else:
        side = "SELL"
        sl = float(row["High"])
        risk = sl - entry
        target = entry - risk * rr

    if risk <= 0:
        i += 1
        continue

    result = "OPEN"
    exit_price = float(df.iloc[-1]["Close"])
    exit_index = len(df) - 1

    for j in range(i + 1, len(df)):
        candle = df.iloc[j]

        if side == "BUY":
            hit_sl = candle["Low"] <= sl
            hit_target = candle["High"] >= target
        else:
            hit_sl = candle["High"] >= sl
            hit_target = candle["Low"] <= target

        # Conservative assumption: if both hit in one candle,
        # assume stop loss happened first.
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

    if side == "BUY":
        pnl = exit_price - entry
    else:
        pnl = entry - exit_price

    trades.append({
        "Signal Date": df.index[i],
        "Side": side,
        "Entry": round(entry, 2),
        "Stop Loss": round(sl, 2),
        "Target": round(target, 2),
        "Exit Date": df.index[exit_index],
        "Exit Price": round(exit_price, 2),
        "Result": result,
        "Points": round(pnl, 2)
    })

    # Prevent overlapping trades.
    i = exit_index + 1

if trades:
    results = pd.DataFrame(trades)

    wins = (results["Result"] == "WIN").sum()
    losses = (results["Result"] == "LOSS").sum()
    total = len(results)
    win_rate = wins / total * 100

    a, b, c, d = st.columns(4)
    a.metric("Total Trades", total)
    b.metric("Winning Trades", int(wins))
    c.metric("Losing Trades", int(losses))
    d.metric("Win Rate", f"{win_rate:.1f}%")

    st.dataframe(results, use_container_width=True)

    st.caption(
        "Backtest is a simplified historical simulation. It excludes "
        "brokerage, taxes, slippage and execution delays. Open trades "
        "are marked using the last available close. Results are not "
        "live performance or a promise of future returns."
    )
else:
    st.info("Selected historical data mein koi qualifying signal nahi mila.")

# ---------------- LEARNING PANEL ----------------

st.divider()
st.subheader("📘 How to Read This Dashboard")

with st.expander("EMA 20, EMA 50 and EMA 200"):
    st.write("""
    - EMA 20: Shorter-term trend.
    - EMA 50: Medium-term trend.
    - EMA 200: Longer-term trend.
    - EMA 20 above EMA 50 above EMA 200: bullish alignment.
    - EMA 20 below EMA 50 below EMA 200: bearish alignment.
    """)

with st.expander("Fake Breakout ka matlab"):
    st.write("""
    - Bearish fake breakout: Price previous resistance ke upar gaya,
      lekin candle uske neeche close hui.
    - Bullish fake breakout: Price previous support ke neeche gaya,
      lekin candle uske upar close hui.
    - Yeh sirf ek possible rejection signal hai. Confirmation ke liye
      next candles, trend aur volume bhi check karna chahiye.
    """)

with st.expander("Backtest ko kaise samjhein"):
    st.write("""
    - Total Trades: Kitne historical setups mile.
    - Winning Trades: Kitne targets hit hue.
    - Losing Trades: Kitne stop losses hit hue.
    - Win Rate: Winning trades ka percentage.
    - Points: Har simulated trade ka price difference.
    - Brokerage, taxes aur slippage abhi include nahi hain.
    """)

st.caption("FakeBreakout Radar | Basic Version 1.0")


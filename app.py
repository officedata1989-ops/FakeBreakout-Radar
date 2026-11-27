import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="NIFTY EMA Backtest", layout="wide")

st.title("📊 NIFTY 50 — EMA 9 / EMA 21 Backtest")
st.caption("Historical backtest | 10 Lots | No live trading")

st.warning(
    "Data Yahoo Finance से लिया जाता है। "
    "यह backtest है, live trading signal नहीं। "
    "Index-point P&L, actual futures execution P&L नहीं है।"
)

# Settings
lots = 10
lot_size = 65
quantity = lots * lot_size

period = st.selectbox(
    "Historical Period",
    ["6mo", "1y", "2y", "5y", "10y"],
    index=2
)

charges_per_trade = st.number_input(
    "Estimated charges per completed trade (₹)",
    min_value=0.0,
    value=100.0,
    step=50.0
)

@st.cache_data(ttl=3600)
def get_data(period):
    df = yf.download(
        "^NSEI",
        period=period,
        interval="1d",
        auto_adjust=False
    )

    if df.empty:
        return df

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df.dropna()

df = get_data(period)

if df.empty:
    st.error("Historical data नहीं मिला। बाद में फिर कोशिश करें।")
    st.stop()

# Indicators
df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()

# Crossover signals
df["Signal"] = 0

df.loc[
    (df["EMA9"] > df["EMA21"]) &
    (df["EMA9"].shift(1) <= df["EMA21"].shift(1)),
    "Signal"
] = 1

df.loc[
    (df["EMA9"] < df["EMA21"]) &
    (df["EMA9"].shift(1) >= df["EMA21"].shift(1)),
    "Signal"
] = -1

# Trade direction, signal लागू अगले candle से
df["Position"] = df["Signal"].replace(0, np.nan).ffill().shift(1).fillna(0)

# Close-to-close index points
df["Points"] = df["Close"].diff()

df["StrategyPoints"] = df["Position"] * df["Points"]

df["GrossPnL"] = df["StrategyPoints"] * quantity

# Completed crossover trades
trade_signals = df[df["Signal"] != 0].copy()

trades = []
current_direction = 0
entry_date = None
entry_price = None

for date, row in trade_signals.iterrows():

    new_direction = int(row["Signal"])

    if current_direction != 0:
        exit_price = float(row["Close"])
        points = (exit_price - entry_price) * current_direction

        trades.append({
            "Entry Date": entry_date,
            "Exit Date": date,
            "Direction": "BUY" if current_direction == 1 else "SELL",
            "Entry": entry_price,
            "Exit": exit_price,
            "Points": points,
            "Gross P&L ₹": points * quantity,
            "Charges ₹": charges_per_trade,
            "Net P&L ₹": points * quantity - charges_per_trade
        })

    current_direction = new_direction
    entry_date = date
    entry_price = float(row["Close"])

trades_df = pd.DataFrame(trades)

# Metrics
df["Equity"] = df["GrossPnL"].cumsum()

df["Peak"] = df["Equity"].cummax()
df["Drawdown"] = df["Equity"] - df["Peak"]

max_dd = df["Drawdown"].min()

if not trades_df.empty:
    net_profit = trades_df["Net P&L ₹"].sum()
    winners = trades_df[trades_df["Net P&L ₹"] > 0]
    losers = trades_df[trades_df["Net P&L ₹"] < 0]

    win_rate = len(winners) / len(trades_df) * 100

    profit_factor = (
        winners["Net P&L ₹"].sum() /
        abs(losers["Net P&L ₹"].sum())
        if len(losers) > 0 else np.inf
    )
else:
    net_profit = 0
    win_rate = 0
    profit_factor = 0

# Dashboard metrics
c1, c2, c3, c4 = st.columns(4)

c1.metric("Lots", lots)
c2.metric("Quantity", quantity)
c3.metric("Total Trades", len(trades_df))
c4.metric("Win Rate", f"{win_rate:.2f}%")

c5, c6, c7 = st.columns(3)

c5.metric("Net P&L (₹)", f"{net_profit:,.2f}")
c6.metric("Profit Factor", f"{profit_factor:.2f}")
c7.metric("Max Drawdown (₹)", f"{max_dd:,.2f}")

# Chart
st.subheader("NIFTY 50 Chart + EMA")

fig = go.Figure()

fig.add_trace(go.Candlestick(
    x=df.index,
    open=df["Open"],
    high=df["High"],
    low=df["Low"],
    close=df["Close"],
    name="NIFTY"
))

fig.add_trace(go.Scatter(
    x=df.index,
    y=df["EMA9"],
    name="EMA 9",
    line=dict(width=2)
))

fig.add_trace(go.Scatter(
    x=df.index,
    y=df["EMA21"],
    name="EMA 21",
    line=dict(width=2)
))

buy_points = df[df["Signal"] == 1]
sell_points = df[df["Signal"] == -1]

fig.add_trace(go.Scatter(
    x=buy_points.index,
    y=buy_points["Close"],
    mode="markers",
    name="BUY Crossover",
    marker=dict(symbol="triangle-up", size=12)
))

fig.add_trace(go.Scatter(
    x=sell_points.index,
    y=sell_points["Close"],
    mode="markers",
    name="SELL Crossover",
    marker=dict(symbol="triangle-down", size=12)
))

fig.update_layout(
    height=650,
    xaxis_rangeslider_visible=True,
    template="plotly_dark"
)

st.plotly_chart(fig, use_container_width=True)

# Equity curve
st.subheader("Equity Curve")

equity_fig = go.Figure()
equity_fig.add_trace(go.Scatter(
    x=df.index,
    y=df["Equity"],
    mode="lines",
    name="Equity"
))

equity_fig.update_layout(
    height=350,
    template="plotly_dark"
)

st.plotly_chart(equity_fig, use_container_width=True)

# Trade history
st.subheader("Trade History")

if not trades_df.empty:
    st.dataframe(
        trades_df,
        use_container_width=True,
        hide_index=True
    )

    csv = trades_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Trades CSV",
        data=csv,
        file_name="nifty_ema_backtest.csv",
        mime="text/csv"
    )
else:
    st.info("इस period में कोई completed crossover trade नहीं मिला।")

st.caption(
    "Method: EMA 9/21 crossover. "
    "Signal next candle से लागू होता है. "
    "P&L index points × 650 units का proxy है; "
    "futures premium, actual fills, slippage, taxes और margin इसमें शामिल नहीं हैं।"
)

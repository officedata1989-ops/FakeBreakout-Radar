import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

st.set_page_config(page_title="NIFTY EMA 1:2 Backtest", layout="wide")
st.title("NIFTY 50 | EMA 9/21 | 1:2 Backtest")

st.caption("Historical backtest only — no live trading")

period = st.selectbox("Historical Period", ["6mo", "1y", "2y", "5y", "10y"], index=2)
lots = st.number_input("Number of lots", min_value=1, value=10)
lot_size = 65
qty = int(lots * lot_size)
charges = st.number_input("Estimated charges per completed trade (₹)", min_value=0.0, value=100.0)

@st.cache_data(ttl=3600)
def load_data(period):
    data = yf.download("^NSEI", period=period, interval="1d", auto_adjust=False)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data.dropna()

df = load_data(period)

if df.empty or len(df) < 30:
    st.error("Sufficient historical data नहीं मिला।")
    st.stop()

df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()

df["Signal"] = 0
df.loc[
    (df["EMA9"] > df["EMA21"]) &
    (df["EMA9"].shift(1) <= df["EMA21"].shift(1)), "Signal"
] = 1
df.loc[
    (df["EMA9"] < df["EMA21"]) &
    (df["EMA9"].shift(1) >= df["EMA21"].shift(1)), "Signal"
] = -1

trades = []
position = None
pending = None

for i in range(1, len(df)):
    row = df.iloc[i]
    date = df.index[i]

    # Enter on next candle open
    if pending is not None and position is None:
        direction = pending["direction"]
        entry = float(row["Open"])
        sl = pending["sl"]

        risk = abs(entry - sl)

        if risk > 0:
            target = entry + (5/5 * risk * direction)

            position = {
                "direction": direction,
                "entry_date": date,
                "entry": entry,
                "sl": sl,
                "target": target
            }
        pending = None

    # Check SL/Target using candle high and low
    if position is not None:
        direction = position["direction"]
        hit_sl = (
            row["Low"] <= position["sl"] if direction == 1
            else row["High"] >= position["sl"]
        )
        hit_target = (
            row["High"] >= position["target"] if direction == 1
            else row["Low"] <= position["target"]
        )

        # Conservative assumption if both hit in same candle
        if hit_sl:
            exit_price = position["sl"]
            outcome = "SL"
        elif hit_target:
            exit_price = position["target"]
            outcome = "TARGET"
        else:
            exit_price = None
            outcome = None

        if outcome:
            points = (exit_price - position["entry"]) * direction
            gross = points * qty

            trades.append({
                "Entry Date": position["entry_date"],
                "Exit Date": date,
                "Side": "BUY" if direction == 1 else "SELL",
                "Entry": position["entry"],
                "SL": position["sl"],
                "Target": position["target"],
                "Exit": exit_price,
                "Points": points,
                "Result": outcome,
                "Gross P&L": gross,
                "Net P&L": gross - charges
            })
            position = None

    # Prepare next crossover entry only when flat
    if position is None and pending is None and row["Signal"] != 0:
        signal_candle = df.iloc[i]
        signal = int(row["Signal"])
        sl = float(signal_candle["Low"] if signal == 1 else signal_candle["High"])

        pending = {"direction": signal, "sl": sl}

results = pd.DataFrame(trades)

if not results.empty:
    wins = results[results["Result"] == "TARGET"]
    losses = results[results["Result"] == "SL"]

    total = len(results)
    win_rate = len(wins) / total * 100
    net_profit = results["Net P&L"].sum()
    gross_profit = results.loc[results["Net P&L"] > 0, "Net P&L"].sum()
    gross_loss = abs(results.loc[results["Net P&L"] < 0, "Net P&L"].sum())
    pf = gross_profit / gross_loss if gross_loss else np.inf

    equity = results["Net P&L"].cumsum()
    drawdown = equity - equity.cummax()
    max_dd = drawdown.min()

    st.subheader("Backtest Results")
    a, b, c = st.columns(3)
    a.metric("Total Trades", total)
    b.metric("Target Hits", len(wins))
    c.metric("Stop Loss Hits", len(losses))

    d, e, f = st.columns(3)
    d.metric("Win Rate", f"{win_rate:.2f}%")
    e.metric("Net P&L", f"₹{net_profit:,.2f}")
    f.metric("Profit Factor", f"{pf:.2f}")

    st.metric("Maximum Drawdown", f"₹{max_dd:,.2f}")
    st.subheader("Trade Results")
    st.dataframe(results, use_container_width=True, hide_index=True)

    st.download_button(
        "Download Backtest CSV",
        results.to_csv(index=False).encode("utf-8"),
        "nifty_ema_1to2_backtest.csv",
        "text/csv"
    )
else:
    st.warning("इस अवधि में कोई completed trade नहीं मिला।")

st.caption(
    "Data: Yahoo Finance NIFTY 50 daily index candles. "
    "10 lots का P&L केवल 650-unit index-point proxy है, "
    "वास्तविक futures contract P&L नहीं। Daily candle में SL और target "
    "दोनों छूने पर conservative रूप से SL माना गया है।"
)

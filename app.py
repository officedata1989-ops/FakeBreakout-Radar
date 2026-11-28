import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf

st.set_page_config(
    page_title="NIFTY EMA 9/21 Backtest",
    page_icon="📊",
    layout="wide"
)

st.title("NIFTY 50 EMA 9/21 Crossover Backtest")
st.caption("Historical strategy testing | No live signals | No chart")

st.warning(
    "यह backtest NIFTY 50 Spot historical data पर आधारित है। "
    "यह actual futures contract backtest नहीं है। "
    "Lot size 65 और 10 lots केवल calculation assumption हैं।"
)

# ---------------- SETTINGS ----------------

FAST_EMA = 9
SLOW_EMA = 21

st.sidebar.header("Backtest Settings")

period = st.sidebar.selectbox(
    "Historical Period",
    ["1y", "3y", "5y"],
    index=0
)

lots = st.sidebar.number_input(
    "Number of Lots",
    min_value=1,
    max_value=100,
    value=10,
    step=1
)

lot_size = st.sidebar.number_input(
    "Lot Size",
    min_value=1,
    value=65,
    step=1
)

charges = st.sidebar.number_input(
    "Estimated Charges per Completed Trade (₹)",
    min_value=0.0,
    value=100.0,
    step=10.0
)

quantity = int(lots * lot_size)

# ---------------- DATA ----------------

@st.cache_data(ttl=3600)
def get_data(period):
    df = yf.download(
        "^NSEI",
        period=period,
        interval="1d",
        auto_adjust=False,
        progress=False
    )

    if df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close"]].dropna()

    df["EMA_9"] = df["Close"].ewm(
        span=9, adjust=False
    ).mean()

    df["EMA_21"] = df["Close"].ewm(
        span=21, adjust=False
    ).mean()

    # Bullish crossover
    df["BUY"] = (
        (df["EMA_9"] > df["EMA_21"]) &
        (df["EMA_9"].shift(1) <= df["EMA_21"].shift(1))
    )

    # Bearish crossover
    df["SELL"] = (
        (df["EMA_9"] < df["EMA_21"]) &
        (df["EMA_9"].shift(1) >= df["EMA_21"].shift(1))
    )

    return df


# ---------------- BACKTEST ----------------

def run_backtest(df, quantity, charges):

    trades = []
    position = None

    for i in range(1, len(df)):

        current = df.iloc[i]
        previous = df.iloc[i - 1]
        date = df.index[i]

        # ---------------- EXIT CHECK ----------------

        if position is not None:

            direction = position["direction"]
            entry = position["entry"]
            sl = position["sl"]
            target = position["target"]

            exit_price = None
            exit_reason = None

            if direction == "BUY":

                sl_hit = current["Low"] <= sl
                target_hit = current["High"] >= target

                # Conservative: SL first if both hit
                if sl_hit:
                    exit_price = sl
                    exit_reason = "SL"

                elif target_hit:
                    exit_price = target
                    exit_reason = "TARGET"

            else:

                sl_hit = current["High"] >= sl
                target_hit = current["Low"] <= target

                # Conservative: SL first if both hit
                if sl_hit:
                    exit_price = sl
                    exit_reason = "SL"

                elif target_hit:
                    exit_price = target
                    exit_reason = "TARGET"

            # Exit at stop loss or target
            if exit_price is not None:

                if direction == "BUY":
                    points = exit_price - entry
                else:
                    points = entry - exit_price

                gross_pnl = points * quantity
                net_pnl = gross_pnl - charges

                trades.append({
                    "Entry Date": position["entry_date"],
                    "Exit Date": date,
                    "Direction": direction,
                    "Entry": entry,
                    "Stop Loss": sl,
                    "Target": target,
                    "Exit": exit_price,
                    "Exit Reason": exit_reason,
                    "Points": points,
                    "Gross P&L ₹": gross_pnl,
                    "Charges ₹": charges,
                    "Net P&L ₹": net_pnl
                })

                position = None

        # ---------------- ENTRY CHECK ----------------

        if position is None:

            # Signal on previous candle,
            # entry at current candle OPEN

            if previous["BUY"]:

                entry = current["Open"]
                sl = previous["Low"]

                risk = entry - sl

                if risk > 0:

                    target = entry + (risk * 5 / 3)

                    position = {
                        "direction": "BUY",
                        "entry": entry,
                        "sl": sl,
                        "target": target,
                        "entry_date": date
                    }

            elif previous["SELL"]:

                entry = current["Open"]
                sl = previous["High"]

                risk = sl - entry

                if risk > 0:
                    

                    target = entry - (risk / 2)

                    position = {
                        "direction": "SELL",
                        "entry": entry,
                        "sl": sl,
                        "target": target,
                        "entry_date": date
                    }

    return pd.DataFrame(trades)


# ---------------- RUN ----------------

if st.sidebar.button("Run Backtest", type="primary"):

    with st.spinner("Downloading historical NIFTY data..."):

        df = get_data(period)

    if df.empty:

        st.error("Historical data download failed. Please try again.")

    else:

        trades = run_backtest(df, quantity, charges)

        if trades.empty:

            st.warning(
                "Selected period में कोई completed SL/Target trade नहीं मिला."
            )

        else:

            total_trades = len(trades)

            wins = (trades["Net P&L ₹"] > 0).sum()
            losses = (trades["Net P&L ₹"] <= 0).sum()

            win_rate = (wins / total_trades) * 100

            gross_profit = trades.loc[
                trades["Net P&L ₹"] > 0,
                "Net P&L ₹"
            ].sum()

            gross_loss = abs(
                trades.loc[
                    trades["Net P&L ₹"] < 0,
                    "Net P&L ₹"
                ].sum()
            )

            if gross_loss > 0:
                profit_factor = gross_profit / gross_loss
            else:
                profit_factor = np.inf

            net_pnl = trades["Net P&L ₹"].sum()

            # Equity curve and maximum drawdown
            trades["Equity ₹"] = trades["Net P&L ₹"].cumsum()

            trades["Peak ₹"] = trades["Equity ₹"].cummax()

            trades["Drawdown ₹"] = (
                trades["Peak ₹"] - trades["Equity ₹"]
            )

            max_drawdown = trades["Drawdown ₹"].max()

            # ---------------- RESULTS ----------------

            st.subheader("Backtest Results")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Trades", total_trades)
            col2.metric("Winning Trades", int(wins))
            col3.metric("Losing Trades", int(losses))

            col4, col5, col6 = st.columns(3)

            col4.metric("Win Rate", f"{win_rate:.2f}%")

            col5.metric(
                "Net P&L",
                f"₹{net_pnl:,.2f}"
            )

            col6.metric(
                "Profit Factor",
                f"{profit_factor:.2f}"
                if np.isfinite(profit_factor)
                else "∞"
            )

            col7, col8, col9 = st.columns(3)

            col7.metric(
                "Maximum Drawdown",
                f"₹{max_drawdown:,.2f}"
            )

            col8.metric(
                "Gross Profit (Winning Trades)",
                f"₹{gross_profit:,.2f}"
            )

            col9.metric(
                "Gross Loss (Losing Trades)",
                f"₹{gross_loss:,.2f}"
            )

            st.subheader("Trade Details")

            st.dataframe(
                trades,
                use_container_width=True,
                hide_index=True
            )

            csv = trades.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Trade Report CSV",
                csv,
                file_name="nifty_ema_9_21_backtest.csv",
                mime="text/csv"
            )

            st.subheader("Strategy Settings Used")

            st.write({
                "Instrument": "NIFTY 50 Spot",
                "Fast EMA": 9,
                "Slow EMA": 21,
                "Risk Reward": "3:5",
                "Lots": lots,
                "Lot Size Assumption": lot_size,
                "Quantity": quantity,
                "Entry": "Next Candle Open",
                "Stop Loss": "Signal Candle High/Low",
                "Target": "Risk × 5/3",
                "Charges per Trade": charges
            })

            st.caption(
                "Backtest में daily candles उपयोग हुई हैं। "
                "यदि एक candle में SL और Target दोनों touch होते हैं, "
                "तो conservative assumption के तहत SL पहले माना गया है. "
                "Open trade जो period के अंत तक SL/Target नहीं hit करता, "
                "वह इस रिपोर्ट में शामिल नहीं है."
            )

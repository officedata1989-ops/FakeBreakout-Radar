import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="EMA Trading Radar V4.0",
    page_icon="📈",
    layout="wide"
)

st.title("📈 EMA Trading Radar V4.0")
st.caption("EMA Crossover • Confirmed Signals • Multi-Timeframe Backtesting")

# ==========================================
# SIDEBAR SETTINGS
# ==========================================

st.sidebar.header("⚙️ Trading Settings")

instruments = {
    "NIFTY 50": "^NSEI",
    "BANK NIFTY": "^NSEBANK",
    "FIN NIFTY": "^CNXFINANCE"
}

symbol_name = st.sidebar.selectbox(
    "Select Instrument",
    list(instruments.keys())
)

timeframe_options = {
    "5 Minutes": "5m",
    "15 Minutes": "15m",
    "30 Minutes": "30m",
    "1 Hour": "1h",
    "4 Hours": "4h",
    "Daily": "1d"
}

timeframe = st.sidebar.selectbox(
    "Select Timeframe",
    list(timeframe_options.keys())
)

fast_period = st.sidebar.number_input(
    "Fast EMA",
    min_value=2,
    max_value=100,
    value=20
)

medium_period = st.sidebar.number_input(
    "Medium EMA",
    min_value=3,
    max_value=200,
    value=50
)

slow_period = st.sidebar.number_input(
    "Slow EMA",
    min_value=5,
    max_value=300,
    value=200
)

show_ema = st.sidebar.checkbox("Show EMA Lines", value=True)
show_volume = st.sidebar.checkbox("Show Volume", value=True)

st.sidebar.divider()
st.sidebar.subheader("Backtest Settings")

initial_capital = st.sidebar.number_input(
    "Initial Capital (₹)",
    min_value=1000,
    value=100000,
    step=10000
)

quantity = st.sidebar.number_input(
    "Quantity / Units",
    min_value=1,
    value=1
)

cost_per_trade = st.sidebar.number_input(
    "Estimated Cost per Trade (₹)",
    min_value=0.0,
    value=0.0,
    step=1.0,
    help="Round-trip cost per completed trade. Enter your own estimated charges."
)

# ==========================================
# DATA DOWNLOAD
# ==========================================

@st.cache_data(ttl=300)
def download_data(symbol, interval):
    if interval in ["5m", "15m", "30m"]:
        period = "60d"
        data = yf.download(
            symbol,
            period=period,
            interval=interval,
            auto_adjust=False,
            progress=False
        )

    elif interval == "1h":
        data = yf.download(
            symbol,
            period="730d",
            interval="1h",
            auto_adjust=False,
            progress=False
        )

    elif interval == "1d":
        data = yf.download(
            symbol,
            period="5y",
            interval="1d",
            auto_adjust=False,
            progress=False
        )

    else:
        data = yf.download(
            symbol,
            period="730d",
            interval="1h",
            auto_adjust=False,
            progress=False
        )

    if data is None or data.empty:
        return pd.DataFrame()

    # Handle Yahoo Finance MultiIndex columns
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]

    if not all(col in data.columns for col in required):
        return pd.DataFrame()

    data = data[required].copy()
    data = data.dropna(subset=["Open", "High", "Low", "Close"])

    # Convert hourly candles into approximate 4-hour candles
    if interval == "4h":
        data = data.resample(
            "4h",
            origin="start_day",
            offset="9h15min",
            closed="left",
            label="left"
        ).agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum"
        })

        data = data.dropna(subset=["Open", "High", "Low", "Close"])

    return data


# ==========================================
# EMA CALCULATION
# ==========================================

def calculate_ema(data):
    df = data.copy()

    df["EMA_Fast"] = df["Close"].ewm(
        span=fast_period,
        adjust=False
    ).mean()

    df["EMA_Medium"] = df["Close"].ewm(
        span=medium_period,
        adjust=False
    ).mean()

    df["EMA_Slow"] = df["Close"].ewm(
        span=slow_period,
        adjust=False
    ).mean()

    # EMA crossover
    df["Bull_Crossover"] = (
        (df["EMA_Fast"] > df["EMA_Medium"]) &
        (df["EMA_Fast"].shift(1) <= df["EMA_Medium"].shift(1))
    )

    df["Bear_Crossover"] = (
        (df["EMA_Fast"] < df["EMA_Medium"]) &
        (df["EMA_Fast"].shift(1) >= df["EMA_Medium"].shift(1))
    )

    # EMA alignment
    df["Bull_Alignment"] = (
        (df["EMA_Fast"] > df["EMA_Medium"]) &
        (df["EMA_Medium"] > df["EMA_Slow"]) &
        (df["Close"] > df["EMA_Fast"])
    )

    df["Bear_Alignment"] = (
        (df["EMA_Fast"] < df["EMA_Medium"]) &
        (df["EMA_Medium"] < df["EMA_Slow"]) &
        (df["Close"] < df["EMA_Fast"])
    )

    # Arm after crossover, confirm when alignment appears
    buy_confirmed = np.zeros(len(df), dtype=bool)
    sell_confirmed = np.zeros(len(df), dtype=bool)

    buy_armed = False
    sell_armed = False

    for i in range(len(df)):
        if bool(df["Bull_Crossover"].iloc[i]):
            buy_armed = True
            sell_armed = False

        if bool(df["Bear_Crossover"].iloc[i]):
            sell_armed = True
            buy_armed = False

        if buy_armed and bool(df["Bull_Alignment"].iloc[i]):
            buy_confirmed[i] = True
            buy_armed = False

        if sell_armed and bool(df["Bear_Alignment"].iloc[i]):
            sell_confirmed[i] = True
            sell_armed = False

    df["BUY_Confirmed"] = buy_confirmed
    df["SELL_Confirmed"] = sell_confirmed

    return df


# ==========================================
# BACKTEST ENGINE
# ==========================================

def run_backtest(df, capital, units, trade_cost):
    trades = []

    position = None
    equity = float(capital)
    equity_curve = []

    for i in range(len(df) - 1):

        current = df.iloc[i]
        next_candle = df.iloc[i + 1]

        # EXIT LONG
        if position == "LONG" and bool(current["SELL_Confirmed"]):

            exit_price = float(next_candle["Open"])
            points = exit_price - entry_price
            gross_pnl = points * units
            net_pnl = gross_pnl - trade_cost

            equity += net_pnl

            trades.append({
                "Entry Date": entry_date,
                "Exit Date": df.index[i + 1],
                "Side": "BUY",
                "Entry Price": entry_price,
                "Exit Price": exit_price,
                "Quantity": units,
                "Points": points,
                "Gross P&L": gross_pnl,
                "Costs": trade_cost,
                "Net P&L": net_pnl,
                "Result": "WIN" if net_pnl > 0 else "LOSS"
            })

            position = None

        # EXIT SHORT
        elif position == "SHORT" and bool(current["BUY_Confirmed"]):

            exit_price = float(next_candle["Open"])
            points = entry_price - exit_price
            gross_pnl = points * units
            net_pnl = gross_pnl - trade_cost

            equity += net_pnl

            trades.append({
                "Entry Date": entry_date,
                "Exit Date": df.index[i + 1],
                "Side": "SELL",
                "Entry Price": entry_price,
                "Exit Price": exit_price,
                "Quantity": units,
                "Points": points,
                "Gross P&L": gross_pnl,
                "Costs": trade_cost,
                "Net P&L": net_pnl,
                "Result": "WIN" if net_pnl > 0 else "LOSS"
            })

            position = None

        # ENTRY
        if position is None:

            if bool(current["BUY_Confirmed"]):
                position = "LONG"
                entry_price = float(next_candle["Open"])
                entry_date = df.index[i + 1]

            elif bool(current["SELL_Confirmed"]):
                position = "SHORT"
                entry_price = float(next_candle["Open"])
                entry_date = df.index[i + 1]

        equity_curve.append({
            "Date": df.index[i + 1],
            "Equity": equity
        })

    # Close any remaining open position at final candle close
    if position is not None and len(df) > 0:

        exit_price = float(df.iloc[-1]["Close"])

        if position == "LONG":
            points = exit_price - entry_price
            side = "BUY"
        else:
            points = entry_price - exit_price
            side = "SELL"

        gross_pnl = points * units
        net_pnl = gross_pnl - trade_cost
        equity += net_pnl

        trades.append({
            "Entry Date": entry_date,
            "Exit Date": df.index[-1],
            "Side": side,
            "Entry Price": entry_price,
            "Exit Price": exit_price,
            "Quantity": units,
            "Points": points,
            "Gross P&L": gross_pnl,
            "Costs": trade_cost,
            "Net P&L": net_pnl,
            "Result": "WIN" if net_pnl > 0 else "LOSS"
        })

    trades_df = pd.DataFrame(trades)

    if not trades_df.empty:
        trades_df["Cumulative P&L"] = trades_df["Net P&L"].cumsum()
        trades_df["Equity"] = capital + trades_df["Cumulative P&L"]

    return trades_df, equity


# ==========================================
# LOAD DATA
# ==========================================

interval = timeframe_options[timeframe]

with st.spinner("Downloading market data..."):
    raw_data = download_data(
        instruments[symbol_name],
        interval
    )

if raw_data.empty:
    st.error(
        "Data download nahi hua. Thodi der baad try karein. "
        "Yahoo Finance par selected interval ka data unavailable ho sakta hai."
    )
    st.stop()

df = calculate_ema(raw_data)

if len(df) <= slow_period:
    st.warning(
        f"EMA Slow {slow_period} ke liye sufficient candles nahi hain. "
        "Available candles: " + str(len(df))
    )

# ==========================================
# LATEST MARKET STATUS
# ==========================================

latest = df.iloc[-1]

st.subheader(f"{symbol_name} — {timeframe}")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Latest Close", f"{latest['Close']:,.2f}")
c2.metric("EMA Fast", f"{latest['EMA_Fast']:,.2f}")
c3.metric("EMA Medium", f"{latest['EMA_Medium']:,.2f}")
c4.metric("EMA Slow", f"{latest['EMA_Slow']:,.2f}")

if bool(latest["BUY_Confirmed"]):
    st.success("🟢 Latest Candle: BUY CONFIRMED")

elif bool(latest["SELL_Confirmed"]):
    st.error("🔴 Latest Candle: SELL CONFIRMED")

elif bool(latest["Bull_Alignment"]):
    st.info("Bullish EMA Alignment — Confirmation signal not newly triggered")

elif bool(latest["Bear_Alignment"]):
    st.info("Bearish EMA Alignment — Confirmation signal not newly triggered")

else:
    st.warning("No confirmed EMA signal on latest candle.")

# ==========================================
# CHART
# ==========================================

st.subheader("📊 Price Chart & EMA Analysis")

fig = make_subplots(
    rows=2 if show_volume else 1,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.04,
    row_heights=[0.78, 0.22] if show_volume else [1]
)

fig.add_trace(
    go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Candles"
    ),
    row=1,
    col=1
)

if show_ema:
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["EMA_Fast"],
            name=f"EMA {fast_period}",
            line=dict(width=1.5)
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["EMA_Medium"],
            name=f"EMA {medium_period}",
            line=dict(width=1.5)
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["EMA_Slow"],
            name=f"EMA {slow_period}",
            line=dict(width=1.5)
        ),
        row=1,
        col=1
    )

buy_points = df[df["BUY_Confirmed"]]
sell_points = df[df["SELL_Confirmed"]]

fig.add_trace(
    go.Scatter(
        x=buy_points.index,
        y=buy_points["Low"] * 0.999,
        mode="markers",
        name="BUY Confirmed",
        marker=dict(symbol="triangle-up", size=12, color="green")
    ),
    row=1,
    col=1
)

fig.add_trace(
    go.Scatter(
        x=sell_points.index,
        y=sell_points["High"] * 1.001,
        mode="markers",
        name="SELL Confirmed",
        marker=dict(symbol="triangle-down", size=12, color="red")
    ),
    row=1,
    col=1
)

if show_volume:
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["Volume"],
            name="Volume"
        ),
        row=2,
        col=1
    )

fig.update_layout(
    height=650,
    xaxis_rangeslider_visible=False,
    dragmode="pan",
    hovermode="x unified",
    margin=dict(l=10, r=10, t=30, b=10),
    legend=dict(orientation="h", y=1.02),
)

fig.update_xaxes(
    showgrid=True,
    rangeslider_visible=False
)

st.plotly_chart(
    fig,
    use_container_width=True,
    config={
        "scrollZoom": False,
        "displayModeBar": True,
        "displaylogo": False,
        "responsive": True
    }
)

st.caption(
    "Chart ko move karne ke liye drag karein. "
    "Zoom ke liye chart toolbar ka zoom tool use karein."
)

# ==========================================
# BACKTEST RESULTS
# ==========================================

st.divider()
st.header("🧪 BACKTEST RESULTS")

st.write(
    "Selected instrument, timeframe aur EMA settings ke available "
    "historical candles par backtest automatically run hota hai."
)

trades_df, final_equity = run_backtest(
    df,
    initial_capital,
    quantity,
    cost_per_trade
)

st.write("### Backtest Data Details")

d1, d2, d3 = st.columns(3)

d1.metric("Total Candles", f"{len(df):,}")
d2.metric("First Candle", str(df.index[0].date()))
d3.metric("Last Candle", str(df.index[-1].date()))

if trades_df.empty:

    st.warning(
        "Is historical data aur EMA settings par koi completed trade nahi mila. "
        "Timeframe ya EMA settings badalkar dobara dekhein."
    )

else:

    total_trades = len(trades_df)
    winning_trades = (trades_df["Net P&L"] > 0).sum()
    losing_trades = (trades_df["Net P&L"] <= 0).sum()

    win_rate = winning_trades / total_trades * 100

    net_profit = trades_df["Net P&L"].sum()
    gross_profit = trades_df.loc[
        trades_df["Net P&L"] > 0, "Net P&L"
    ].sum()

    gross_loss = abs(
        trades_df.loc[
            trades_df["Net P&L"] < 0, "Net P&L"
        ].sum()
    )

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0

    average_trade = trades_df["Net P&L"].mean()

    # Maximum drawdown from trade-by-trade equity
    equity_values = (
        initial_capital + trades_df["Net P&L"].cumsum()
    )

    running_peak = equity_values.cummax()
    drawdown = equity_values - running_peak
    max_drawdown = abs(drawdown.min())

    # ======================================
    # METRICS
    # ======================================

    st.write("### Performance Summary")

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Trades", total_trades)
    m2.metric("Winning Trades", winning_trades)
    m3.metric("Losing Trades", losing_trades)

    m4, m5, m6 = st.columns(3)
    m4.metric("Win Rate", f"{win_rate:.2f}%")
    m5.metric("Net P&L", f"₹{net_profit:,.2f}")
    m6.metric(
        "Final Capital",
        f"₹{initial_capital + net_profit:,.2f}"
    )

    m7, m8, m9 = st.columns(3)
    m7.metric(
        "Profit Factor",
        "∞" if np.isinf(profit_factor) else f"{profit_factor:.2f}"
    )
    m8.metric("Max Drawdown", f"₹{max_drawdown:,.2f}")
    m9.metric("Average P&L / Trade", f"₹{average_trade:,.2f}")

    # ======================================
    # EQUITY CURVE
    # ======================================

    st.write("### 📈 Equity Curve")

    equity_chart = go.Figure()

    equity_chart.add_trace(
        go.Scatter(
            x=trades_df["Exit Date"],
            y=initial_capital + trades_df["Net P&L"].cumsum(),
            mode="lines",
            name="Equity",
            line=dict(width=2)
        )
    )

    equity_chart.add_hline(
        y=initial_capital,
        line_dash="dash",
        annotation_text="Initial Capital"
    )

    equity_chart.update_layout(
        height=400,
        xaxis_title="Date",
        yaxis_title="Capital (₹)",
        hovermode="x unified"
    )

    st.plotly_chart(
        equity_chart,
        use_container_width=True,
        config={"scrollZoom": False, "displaylogo": False}
    )

    # ======================================
    # TRADE HISTORY
    # ======================================

    st.write("### 📋 Complete Trade History")

    display_trades = trades_df.copy()

    for col in ["Entry Date", "Exit Date"]:
        display_trades[col] = pd.to_datetime(
            display_trades[col]
        ).dt.strftime("%d-%m-%Y %H:%M")

    st.dataframe(
        display_trades,
        use_container_width=True,
        hide_index=True
    )

    csv_data = trades_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Backtest CSV",
        data=csv_data,
        file_name="ema_backtest_results.csv",
        mime="text/csv"
    )

# ==========================================
# SIGNAL HISTORY
# ==========================================

st.divider()
st.subheader("🔔 Recent Confirmed Signals")

signals = df[
    df["BUY_Confirmed"] | df["SELL_Confirmed"]
].copy()

if signals.empty:
    st.info("No confirmed signals in the available historical candles.")
else:
    signals["Signal"] = np.where(
        signals["BUY_Confirmed"],
        "BUY",
        "SELL"
    )

    signals = signals[
        ["Open", "High", "Low", "Close",
         "EMA_Fast", "EMA_Medium", "EMA_Slow", "Signal"]
    ]

    st.dataframe(
        signals.tail(20).sort_index(ascending=False),
        use_container_width=True
    )

# ==========================================
# DATA LIMITATIONS
# ==========================================

st.divider()
st.caption(
    "Data source: Yahoo Finance via yfinance. "
    "This is not a live NSE feed or historical options-premium database. "
    "Intraday history is limited by Yahoo Finance availability. "
    "4-hour candles are constructed from hourly data and may include a "
    "short final session candle. Backtest results are historical simulations, "
    "not guaranteed future performance."
)

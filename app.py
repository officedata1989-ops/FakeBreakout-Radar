import os
from dhanhq import dhanhq
import pandas as pd

# ── Setup ──────────────────────────────────────────────────────────────────
dhan = dhanhq(
    client_id=os.environ["DHAN_CLIENT_ID"],
    access_token=os.environ["DHAN_ACCESS_TOKEN"]
)

# ── Step 1: Fetch Historical Daily Data ────────────────────────────────────
def fetch_historical_data(security_id, exchange_segment, instrument_type,
                           from_date, to_date):
    """Fetch OHLC data from Dhan Historical Data API."""
    try:
        response = dhan.historical_daily_data(
            security_id=security_id,
            exchange_segment=exchange_segment,
            instrument_type=instrument_type,
            from_date=from_date,
            to_date=to_date
        )
        if response and "data" in response:
            df = pd.DataFrame(response["data"])
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df.set_index("timestamp", inplace=True)
            df = df[["open", "high", "low", "close", "volume"]].astype(float)
            return df
        else:
            print("No data returned:", response)
            return None
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None

# ── Step 2: Calculate EMA ──────────────────────────────────────────────────
def calculate_ema(df, short_period=20, long_period=50):
    """Add short and long EMA columns to the dataframe."""
    df[f"EMA_{short_period}"] = df["close"].ewm(span=short_period, adjust=False).mean()
    df[f"EMA_{long_period}"]  = df["close"].ewm(span=long_period,  adjust=False).mean()
    return df

# ── Step 3: Generate Signals ───────────────────────────────────────────────
def generate_signals(df, short_period=20, long_period=50):
    """Generate BUY/SELL signals based on EMA crossover."""
    df["signal"] = 0
    df.loc[df[f"EMA_{short_period}"] > df[f"EMA_{long_period}"], "signal"] = 1   # BUY
    df.loc[df[f"EMA_{short_period}"] < df[f"EMA_{long_period}"], "signal"] = -1  # SELL
    df["position"] = df["signal"].diff()  # Detect crossover
    return df

# ── Step 4: Simulate Trades & Calculate Metrics ────────────────────────────
def run_backtest(df, initial_capital=100000):
    """Simulate trades and compute performance metrics."""
    capital      = initial_capital
    position     = 0       # shares held
    entry_price  = 0.0
    trade_log    = []
    equity_curve = []

    for date, row in df.iterrows():
        # BUY signal — EMA crossover up
        if row["position"] == 2 and position == 0:
            shares      = int(capital // row["close"])
            entry_price = row["close"]
            position    = shares
            capital    -= shares * entry_price
            trade_log.append({
                "date": date, "type": "BUY",
                "price": entry_price, "shares": shares
            })

        # SELL signal — EMA crossover down
        elif row["position"] == -2 and position > 0:
            exit_price = row["close"]
            pnl        = (exit_price - entry_price) * position
            capital   += position * exit_price
            trade_log.append({
                "date": date, "type": "SELL",
                "price": exit_price, "shares": position,
                "pnl": round(pnl, 2)
            })
            position = 0

        # Track equity
        current_value = capital + (position * row["close"])
        equity_curve.append(current_value)

    # ── Performance Metrics ────────────────────────────────────────────────
    equity_series  = pd.Series(equity_curve, index=df.index)
    total_return   = ((equity_series.iloc[-1] - initial_capital) / initial_capital) * 100
    daily_returns  = equity_series.pct_change().dropna()
    sharpe_ratio   = (daily_returns.mean() / daily_returns.std()) * (252 ** 0.5) \
                     if daily_returns.std() != 0 else 0
    rolling_max    = equity_series.cummax()
    drawdown       = (equity_series - rolling_max) / rolling_max
    max_drawdown   = drawdown.min() * 100

    trades_df      = pd.DataFrame(trade_log)
    sell_trades    = trades_df[trades_df["type"] == "SELL"] if not trades_df.empty else pd.DataFrame()
    win_rate       = (
        len(sell_trades[sell_trades["pnl"] > 0]) / len(sell_trades) * 100
        if not sell_trades.empty else 0
    )

    print("\n════════════════════════════════════")
    print("        BACKTEST RESULTS            ")
    print("════════════════════════════════════")

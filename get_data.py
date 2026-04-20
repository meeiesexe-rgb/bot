"""
get_data.py
-----------
Download historical OHLCV data for any stock ticker using yfinance
and save it as a CSV compatible with the bot's backtester.

Usage
-----
    python get_data.py               # Downloads NVDA (default)
    python get_data.py TSLA          # Downloads Tesla
    python get_data.py AAPL 2y 1d   # Apple, 2 years, daily candles

Supported intervals: 1m 2m 5m 15m 30m 60m 90m 1h 1d 5d 1wk 1mo 3mo
Note: minute-level data is only available for the last 7-60 days.
"""

import sys
import yfinance as yf
import pandas as pd


def download_ohlcv(
    ticker: str = "NVDA",
    period: str = "1y",
    interval: str = "1h",
    output_file: str = None,
) -> str:
    """
    Download data and save to CSV.

    Args:
        ticker:      Stock symbol (e.g. 'NVDA', 'TSLA', 'BTC-USD').
        period:      How far back to fetch: '1mo', '3mo', '6mo', '1y', '2y'.
        interval:    Candle size: '1h', '1d', '15m', etc.
        output_file: CSV filename. Defaults to '<ticker>_data.csv'.

    Returns:
        Path to the saved CSV file.
    """
    if output_file is None:
        output_file = f"{ticker.lower().replace('-', '_')}_data.csv"

    print(f"Downloading {ticker} | period={period} | interval={interval} ...")

    data = yf.download(ticker, period=period, interval=interval, progress=False)

    if data.empty:
        raise ValueError(
            f"No data returned for '{ticker}'. "
            "Check the ticker symbol and try again."
        )

    # Flatten MultiIndex columns that yfinance sometimes returns
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [col[0].lower() for col in data.columns]
    else:
        data.columns = [col.lower() for col in data.columns]

    # Rename 'adj close' -> 'close' if present (use adjusted prices)
    if "adj close" in data.columns:
        data = data.drop(columns=["close"], errors="ignore")
        data = data.rename(columns={"adj close": "close"})

    # Ensure standard column order
    keep = [c for c in ["open", "high", "low", "close", "volume"] if c in data.columns]
    data = data[keep]

    # Reset index so timestamp becomes a regular column
    data.index.name = "timestamp"
    data = data.reset_index()

    data.to_csv(output_file, index=False)

    print(f"Saved {len(data)} rows to '{output_file}'")
    print(f"Date range: {data['timestamp'].iloc[0]}  -->  {data['timestamp'].iloc[-1]}")
    print(f"\nNext step:")
    print(f"  python main.py --mode backtest --csv {output_file}")

    return output_file


if __name__ == "__main__":
    # Allow simple CLI overrides: python get_data.py TSLA 2y 1d
    ticker_arg   = sys.argv[1] if len(sys.argv) > 1 else "NVDA"
    period_arg   = sys.argv[2] if len(sys.argv) > 2 else "1y"
    interval_arg = sys.argv[3] if len(sys.argv) > 3 else "1h"

    download_ohlcv(ticker_arg, period_arg, interval_arg)

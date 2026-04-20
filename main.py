"""
main.py
-------
Entry point for the crypto trading bot framework.

Usage
-----
  # Live auto-refreshing signal monitor (stays open, refreshes every N minutes):
  python main.py --mode live --exchange kraken --symbol BTC/USD

  # Backtest against a local CSV file:
  python main.py --mode backtest --csv nvda_data.csv

  # Generate synthetic data and run a demo backtest:
  python main.py --mode demo

Live mode notes
---------------
- No orders are placed. Signals are printed for manual review only.
- Press Ctrl+C to exit the live monitor.
- For US users: use Kraken (--exchange kraken), not Binance (geo-restricted).
- For stocks: run get_data.py to download a CSV, then use backtest mode.
"""

import argparse
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

from data_fetcher import create_exchange, fetch_ohlcv, load_ohlcv_from_csv
from signal_strategy import EMACrossoverStrategy
from risk_manager import RiskManager
from backtester import Backtester


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
# NOTE: format string uses ASCII dash (-) not Unicode em-dash to avoid
# UnicodeEncodeError on Windows cp1252/cp850 terminals.

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("bot.log", mode="a", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Demo data generator
# ---------------------------------------------------------------------------

def generate_demo_csv(filepath: str = "demo_ohlcv.csv", n_bars: int = 800) -> str:
    """
    Generate a synthetic BTC-like OHLCV CSV for demo/testing purposes.

    Uses geometric Brownian motion to simulate a price series with
    realistic volatility and a slight upward drift.
    """
    np.random.seed(42)
    dt    = 1 / (24 * 365)   # 1-hour step as fraction of a year
    mu    = 0.5               # Annual drift
    sigma = 0.8               # Annual volatility

    prices = [30_000.0]
    for _ in range(n_bars - 1):
        shock = np.exp(
            (mu - 0.5 * sigma**2) * dt
            + sigma * np.sqrt(dt) * np.random.randn()
        )
        prices.append(prices[-1] * shock)

    timestamps = pd.date_range(
        start="2023-01-01", periods=n_bars, freq="1h", tz="UTC"
    )

    opens, highs, lows, closes, volumes = [], [], [], [], []
    for i, close in enumerate(prices):
        open_ = prices[i - 1] if i > 0 else close
        noise = close * 0.005
        high  = max(open_, close) + abs(np.random.normal(0, noise))
        low   = min(open_, close) - abs(np.random.normal(0, noise))
        opens.append(round(open_, 2))
        highs.append(round(high, 2))
        lows.append(round(low, 2))
        closes.append(round(close, 2))
        volumes.append(round(np.random.uniform(100, 2000), 4))

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open":      opens,
            "high":      highs,
            "low":       lows,
            "close":     closes,
            "volume":    volumes,
        }
    )
    df.to_csv(filepath, index=False)
    logger.info("Demo CSV written to '%s' (%d bars).", filepath, n_bars)
    return filepath


# ---------------------------------------------------------------------------
# Mode: backtest
# ---------------------------------------------------------------------------

def run_backtest(csv_path: str, symbol: str = "ASSET") -> None:
    """Load a CSV, run the full strategy pipeline, print results."""
    logger.info("=== BACKTEST MODE ===")

    df = load_ohlcv_from_csv(csv_path)

    strategy = EMACrossoverStrategy(
        fast_period=20,
        slow_period=50,
        rsi_period=14,
        rsi_buy_threshold=50.0,
        rsi_sell_threshold=50.0,
    )

    risk_mgr = RiskManager(
        risk_per_trade=0.01,     # 1% risk per trade -- keep this conservative
        trail_pct=0.03,          # 3% trailing stop (more room for volatile assets)
        max_position_pct=0.20,   # 20% hard cap per position
        min_usd_value=10.0,      # Skip trades below $10 (exchange minimums)
    )

    bt = Backtester(
        strategy=strategy,
        risk_manager=risk_mgr,
        initial_equity=10_000.0,
        commission_pct=0.001,    # 0.1% round-trip commission
        symbol=symbol,
    )

    result = bt.run(df)
    print(result.summary())

    if not result.trade_log.empty:
        print("\n-- Trade Log (last 10) " + "-" * 30)
        print(
            result.trade_log[
                ["entry_price", "exit_price", "quantity", "pnl",
                 "return_pct", "exit_reason"]
            ]
            .tail(10)
            .to_string(index=False)
        )


# ---------------------------------------------------------------------------
# Mode: live monitor loop
# ---------------------------------------------------------------------------

def run_live(
    exchange_id: str,
    symbol: str,
    timeframe: str = "1h",
    refresh_minutes: int = 5,
) -> None:
    """
    Auto-refreshing live signal monitor. Runs until you press Ctrl+C.

    Fetches the latest candles, computes indicators, and prints a clear
    dashboard showing the current signal. ASCII-only output for Windows.

    Args:
        exchange_id:      'kraken' or 'binance'.
        symbol:           e.g. 'BTC/USD' (Kraken) or 'BTC/USDT' (Binance).
        timeframe:        Candle interval, e.g. '5m', '15m', '1h'.
        refresh_minutes:  How often to refresh the dashboard.
    """
    logger.info("=== LIVE MONITOR MODE ===")
    logger.warning(
        "No orders are placed. Signals are for manual review only."
    )

    exchange = create_exchange(exchange_id)
    strategy = EMACrossoverStrategy(fast_period=20, slow_period=50)

    refresh_seconds = refresh_minutes * 60

    print(f"Starting live monitor: {symbol} on {exchange_id.upper()}")
    print(f"Timeframe: {timeframe} | Refresh: every {refresh_minutes} min")
    print("Press Ctrl+C to exit.\n")

    try:
        while True:
            # Clear terminal (works on both Windows and Unix)
            os.system("cls" if os.name == "nt" else "clear")

            timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S")

            print("=" * 52)
            print(f"  LIVE SIGNAL DASHBOARD  [{timestamp_str}]")
            print("=" * 52)
            print(f"  Asset    : {symbol}")
            print(f"  Exchange : {exchange_id.upper()}")
            print(f"  Interval : {timeframe}")
            print("-" * 52)

            try:
                df = fetch_ohlcv(exchange, symbol, timeframe, limit=120)
                df = strategy.generate_signals(df)

                # Last 5 candles with indicators
                cols = ["close", "ema_fast", "ema_slow", "rsi", "signal"]
                display = df[cols].tail(5).copy()
                display.index = display.index.strftime("%m-%d %H:%M")
                print(display.to_string())

                print("-" * 52)

                last_signal = int(df["signal"].iloc[-1])
                last_rsi    = float(df["rsi"].iloc[-1])
                last_close  = float(df["close"].iloc[-1])

                # ASCII-safe signal labels (no emoji for Windows safety)
                signal_label = {
                    1:  "BUY  [trend turning UP, RSI confirms]",
                    -1: "SELL [trend turning DOWN, RSI confirms]",
                    0:  "HOLD [no confirmed signal]",
                }.get(last_signal, "UNKNOWN")

                print(f"  Price    : {last_close:.4f}")
                print(f"  RSI      : {last_rsi:.1f}")
                print(f"  SIGNAL   : {signal_label}")
                print("=" * 52)

                if last_signal == 1:
                    print("\n  >>> BUY signal. Review chart before acting. <<<")
                elif last_signal == -1:
                    print("\n  >>> SELL signal. Review chart before acting. <<<")

            except Exception as exc:
                # Don't crash the loop on a single failed fetch
                logger.error("Fetch error (will retry): %s", exc)
                print(f"  [Error fetching data: {exc}]")
                print("  Will retry on next refresh.")

            print(f"\n  Next refresh in {refresh_minutes} min. Press Ctrl+C to exit.")
            time.sleep(refresh_seconds)

    except KeyboardInterrupt:
        print("\n\nMonitor stopped by user.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crypto Trading Bot Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py --mode demo\n"
            "  python main.py --mode backtest --csv nvda_data.csv\n"
            "  python main.py --mode live --exchange kraken --symbol BTC/USD\n"
            "  python main.py --mode live --exchange kraken --symbol BTC/USD "
            "--timeframe 5m --refresh 1\n"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=["live", "backtest", "demo"],
        default="demo",
        help="Execution mode (default: demo)",
    )
    parser.add_argument(
        "--exchange",
        default="kraken",
        help="Exchange: 'kraken' (US-friendly) or 'binance' (default: kraken)",
    )
    parser.add_argument(
        "--symbol",
        default="BTC/USD",
        help="Trading pair, e.g. 'BTC/USD' for Kraken (default: BTC/USD)",
    )
    parser.add_argument(
        "--timeframe",
        default="1h",
        help="Candle interval: '5m', '15m', '1h', '4h' (default: 1h)",
    )
    parser.add_argument(
        "--refresh",
        type=int,
        default=5,
        help="Live mode: minutes between dashboard refreshes (default: 5)",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to OHLCV CSV for backtest mode",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "demo":
        csv_path = generate_demo_csv()
        run_backtest(csv_path, symbol="BTC/USDT")

    elif args.mode == "backtest":
        if not args.csv:
            logger.error("--csv is required in backtest mode.")
            sys.exit(1)
        # Use the symbol from --symbol flag as the label in the trade log
        run_backtest(args.csv, symbol=args.symbol)

    elif args.mode == "live":
        run_live(
            exchange_id=args.exchange,
            symbol=args.symbol,
            timeframe=args.timeframe,
            refresh_minutes=args.refresh,
        )


if __name__ == "__main__":
    main()

"""
data_fetcher.py
---------------
Handles all market data acquisition via the ccxt library.
Supports fetching live OHLCV data from Binance or Kraken,
with robust error handling and retry logic.
"""

import time
import logging
from typing import Optional

import ccxt
import pandas as pd

# Configure module-level logger
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exchange factory
# ---------------------------------------------------------------------------

SUPPORTED_EXCHANGES = {"binance", "kraken"}


def create_exchange(
    exchange_id: str,
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None,
    sandbox: bool = False,
) -> ccxt.Exchange:
    """
    Instantiate and return a ccxt exchange object.

    Args:
        exchange_id:  One of 'binance' or 'kraken'.
        api_key:      Optional API key (required for live trading).
        api_secret:   Optional API secret (required for live trading).
        sandbox:      If True, use the exchange's sandbox/testnet endpoint.

    Returns:
        Configured ccxt.Exchange instance.

    Raises:
        ValueError:  If exchange_id is not supported.
        ccxt.NetworkError: If the exchange cannot be reached.
    """
    exchange_id = exchange_id.lower()
    if exchange_id not in SUPPORTED_EXCHANGES:
        raise ValueError(
            f"Unsupported exchange '{exchange_id}'. "
            f"Choose from: {SUPPORTED_EXCHANGES}"
        )

    config = {
        "enableRateLimit": True,  # Respect exchange rate limits automatically
        "options": {"defaultType": "spot"},
    }
    if api_key and api_secret:
        config["apiKey"] = api_key
        config["secret"] = api_secret

    exchange: ccxt.Exchange = getattr(ccxt, exchange_id)(config)

    if sandbox:
        exchange.set_sandbox_mode(True)
        logger.info("Sandbox mode enabled for %s", exchange_id)

    logger.info("Exchange '%s' created (sandbox=%s)", exchange_id, sandbox)
    return exchange


# ---------------------------------------------------------------------------
# OHLCV fetcher
# ---------------------------------------------------------------------------

def fetch_ohlcv(
    exchange: ccxt.Exchange,
    symbol: str,
    timeframe: str = "1h",
    limit: int = 500,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> pd.DataFrame:
    """
    Fetch OHLCV (candlestick) data from the exchange and return a DataFrame.

    Args:
        exchange:     Initialised ccxt exchange object.
        symbol:       Market symbol, e.g. 'BTC/USDT'.
        timeframe:    Candle interval, e.g. '1m', '15m', '1h', '1d'.
        limit:        Number of candles to fetch (max varies by exchange).
        max_retries:  How many times to retry on transient network errors.
        retry_delay:  Seconds to wait between retries.

    Returns:
        DataFrame with columns: timestamp, open, high, low, close, volume.
        Timestamp is a timezone-aware UTC DatetimeIndex.

    Raises:
        ccxt.BadSymbol:      If the symbol does not exist on the exchange.
        ccxt.NetworkError:   After all retries are exhausted.
    """
    for attempt in range(1, max_retries + 1):
        try:
            logger.debug(
                "Fetching %d '%s' candles for %s (attempt %d/%d)",
                limit, timeframe, symbol, attempt, max_retries,
            )
            raw: list = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)

            if not raw:
                raise ValueError(
                    f"Exchange returned empty OHLCV data for {symbol}."
                )

            df = pd.DataFrame(
                raw,
                columns=["timestamp", "open", "high", "low", "close", "volume"],
            )

            # Convert millisecond timestamps → UTC datetime index
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            df.set_index("timestamp", inplace=True)

            # Ensure correct dtypes for numeric columns
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            df.dropna(inplace=True)  # Drop any rows with conversion failures

            logger.info(
                "Fetched %d candles for %s [%s]",
                len(df), symbol, timeframe,
            )
            return df

        except ccxt.BadSymbol as exc:
            # Non-retryable: symbol simply doesn't exist
            logger.error("Bad symbol '%s': %s", symbol, exc)
            raise

        except (ccxt.NetworkError, ccxt.ExchangeNotAvailable) as exc:
            logger.warning(
                "Network error on attempt %d/%d: %s", attempt, max_retries, exc
            )
            if attempt == max_retries:
                logger.error("All %d retries exhausted. Raising.", max_retries)
                raise
            time.sleep(retry_delay * attempt)  # Exponential back-off

        except ccxt.ExchangeError as exc:
            # Catch-all for other exchange-level errors (rate limits, etc.)
            logger.error("Exchange error: %s", exc)
            raise

    # Should never reach here, but keeps linters happy
    raise RuntimeError("fetch_ohlcv exited retry loop unexpectedly.")


# ---------------------------------------------------------------------------
# CSV loader (used by the backtester)
# ---------------------------------------------------------------------------

def load_ohlcv_from_csv(filepath: str) -> pd.DataFrame:
    """
    Load historical OHLCV data from a CSV file for backtesting.

    Expected columns (case-insensitive):
        timestamp | open | high | low | close | volume

    Args:
        filepath: Path to the CSV file.

    Returns:
        Cleaned DataFrame with a UTC DatetimeIndex.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError:        If required columns are missing.
    """
    logger.info("Loading OHLCV data from '%s'", filepath)

    df = pd.read_csv(filepath)
    df.columns = df.columns.str.lower().str.strip()

    required_cols = {"open", "high", "low", "close", "volume"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    # Accept 'timestamp', 'date', or 'datetime' as the time column
    time_col = next(
        (c for c in df.columns if c in {"timestamp", "date", "datetime"}),
        None,
    )
    if time_col:
        df[time_col] = pd.to_datetime(df[time_col], utc=True)
        df.set_index(time_col, inplace=True)
    else:
        logger.warning(
            "No timestamp column found; using default integer index."
        )

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.dropna(subset=["open", "high", "low", "close"], inplace=True)
    df.sort_index(inplace=True)

    logger.info("Loaded %d rows from CSV.", len(df))
    return df

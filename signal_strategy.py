"""
signal_strategy.py
------------------
Modular signal-generation layer. Each strategy subclasses BaseStrategy
and implements a single `generate_signals(df)` method that annotates
the DataFrame with a 'signal' column.

Signal convention
-----------------
  +1  →  BUY  (go long)
   0  →  HOLD / flat
  -1  →  SELL (close long / go short)
"""

import logging
from abc import ABC, abstractmethod

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Indicator helpers  (pure functions, no side-effects)
# ---------------------------------------------------------------------------

def ema(series: pd.Series, period: int) -> pd.Series:
    """
    Exponential Moving Average.

    Uses pandas' built-in EWM (exponentially weighted mean) which applies
    the standard smoothing factor α = 2 / (period + 1).
    """
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index (Wilder smoothing).

    RSI = 100 - (100 / (1 + RS))
    where RS = avg_gain / avg_loss over `period` bars.

    Args:
        series: Close price series.
        period: Look-back window (default 14).

    Returns:
        RSI series in the range [0, 100].
    """
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Wilder's smoothing ≈ EMA with alpha = 1/period
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)  # Avoid division by zero
    return 100 - (100 / (1 + rs))


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseStrategy(ABC):
    """
    All trading strategies must inherit from this class and implement
    `generate_signals`. This enforces a consistent interface so strategies
    are interchangeable within the backtester and live execution engine.
    """

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Annotate *df* with indicator columns and a 'signal' column.

        Args:
            df: OHLCV DataFrame (must contain at least 'close').

        Returns:
            The same DataFrame with added columns (in-place modification
            is acceptable; a copy is NOT required for performance).
        """
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.__dict__})"


# ---------------------------------------------------------------------------
# Trend-Following: EMA crossover + RSI momentum filter
# ---------------------------------------------------------------------------

class EMACrossoverStrategy(BaseStrategy):
    """
    Trend-following strategy combining two EMAs with an RSI filter.

    Entry logic
    -----------
    BUY  (+1): fast EMA crosses *above* slow EMA  AND  RSI > rsi_buy_threshold
    SELL (-1): fast EMA crosses *below* slow EMA  AND  RSI < rsi_sell_threshold
    HOLD  (0): no crossover, or RSI does not confirm the signal

    The RSI filter keeps the strategy from entering longs in overbought
    territory and shorts in oversold territory, reducing false signals
    during extreme market conditions.

    Args:
        fast_period:        Period for the fast EMA (default 20).
        slow_period:        Period for the slow EMA (default 50).
        rsi_period:         Look-back window for RSI (default 14).
        rsi_buy_threshold:  RSI must be ABOVE this level to confirm a buy.
        rsi_sell_threshold: RSI must be BELOW this level to confirm a sell.
    """

    def __init__(
        self,
        fast_period: int = 20,
        slow_period: int = 50,
        rsi_period: int = 14,
        rsi_buy_threshold: float = 50.0,
        rsi_sell_threshold: float = 50.0,
    ) -> None:
        if fast_period >= slow_period:
            raise ValueError(
                f"fast_period ({fast_period}) must be less than "
                f"slow_period ({slow_period})."
            )
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.rsi_period = rsi_period
        self.rsi_buy_threshold = rsi_buy_threshold
        self.rsi_sell_threshold = rsi_sell_threshold

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute EMA fast/slow, RSI, and derive trading signals.

        Returns:
            DataFrame with added columns:
              ema_fast, ema_slow, rsi, signal
        """
        if "close" not in df.columns:
            raise ValueError("DataFrame must contain a 'close' column.")

        min_rows = self.slow_period + self.rsi_period
        if len(df) < min_rows:
            raise ValueError(
                f"Need at least {min_rows} rows to compute indicators; "
                f"got {len(df)}."
            )

        close = df["close"]

        # ── Indicators ──────────────────────────────────────────────────────
        df["ema_fast"] = ema(close, self.fast_period)
        df["ema_slow"] = ema(close, self.slow_period)
        df["rsi"] = rsi(close, self.rsi_period)

        # ── Crossover detection ─────────────────────────────────────────────
        # prev_fast > prev_slow  AND  curr_fast <= curr_slow  → bearish cross
        # prev_fast < prev_slow  AND  curr_fast >= curr_slow  → bullish cross

        fast = df["ema_fast"]
        slow = df["ema_slow"]
        rsi_col = df["rsi"]

        # Boolean masks: was fast below/above slow on the previous bar?
        prev_fast_below = fast.shift(1) < slow.shift(1)
        prev_fast_above = fast.shift(1) > slow.shift(1)

        bullish_cross = prev_fast_below & (fast >= slow)
        bearish_cross = prev_fast_above & (fast <= slow)

        # RSI confirmation
        rsi_confirms_buy = rsi_col > self.rsi_buy_threshold
        rsi_confirms_sell = rsi_col < self.rsi_sell_threshold

        # ── Compose final signal ─────────────────────────────────────────────
        df["signal"] = 0  # Default: hold

        df.loc[bullish_cross & rsi_confirms_buy, "signal"] = 1
        df.loc[bearish_cross & rsi_confirms_sell, "signal"] = -1

        # Drop rows where indicators couldn't be computed (NaN warm-up bars)
        valid_from = df[["ema_fast", "ema_slow", "rsi"]].notna().all(axis=1)
        df.loc[~valid_from, "signal"] = 0

        buy_count = (df["signal"] == 1).sum()
        sell_count = (df["signal"] == -1).sum()
        logger.info(
            "EMACrossover signals: %d BUY, %d SELL over %d bars.",
            buy_count, sell_count, len(df),
        )

        return df

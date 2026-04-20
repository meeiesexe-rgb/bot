"""
backtester.py
-------------
Event-driven backtester that iterates over historical OHLCV data bar-by-bar,
applying a strategy and risk manager to simulate portfolio performance.

Outputs
-------
  - Sharpe Ratio  : risk-adjusted return (annualised, assumes 252 trading days)
  - Max Drawdown  : worst peak-to-trough equity decline (%)
  - Full trade log and equity curve as DataFrames
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from signal_strategy import BaseStrategy
from risk_manager import RiskManager, Position

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class BacktestResult:
    """
    Holds all outputs produced by a completed backtest run.

    Attributes:
        equity_curve:  DataFrame indexed by timestamp with an 'equity' column.
        trade_log:     DataFrame; one row per closed trade.
        sharpe_ratio:  Annualised Sharpe Ratio of daily returns.
        max_drawdown:  Maximum peak-to-trough drawdown as a negative fraction.
        total_return:  Overall portfolio return fraction over the period.
        n_trades:      Number of round-trip trades completed.
        win_rate:      Fraction of trades that were profitable.
    """
    equity_curve: pd.DataFrame
    trade_log: pd.DataFrame
    sharpe_ratio: float
    max_drawdown: float
    total_return: float
    n_trades: int
    win_rate: float

    def summary(self) -> str:
        """Return a human-readable performance summary."""
        return (
            f"\n{'='*50}\n"
            f"  BACKTEST RESULTS\n"
            f"{'='*50}\n"
            f"  Total Return   : {self.total_return:+.2%}\n"
            f"  Sharpe Ratio   : {self.sharpe_ratio:.3f}\n"
            f"  Max Drawdown   : {self.max_drawdown:.2%}\n"
            f"  No. of Trades  : {self.n_trades}\n"
            f"  Win Rate       : {self.win_rate:.1%}\n"
            f"{'='*50}\n"
        )


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------

class Backtester:
    """
    Walk-forward event loop over historical OHLCV bars.

    For every bar the backtester:
      1. Updates the trailing stop on any open position.
      2. Checks if the stop was triggered → close the position.
      3. If flat, reads the strategy signal → open a new position.

    Assumptions / Simplifications
    ------------------------------
    - Execution price = bar's *close* price (no slippage model).
    - No commissions by default (set `commission_pct` to simulate fees).
    - Only one position open at a time (no pyramiding).
    - Long-only (short signals close longs but don't open shorts).

    Args:
        strategy:       Instantiated BaseStrategy subclass.
        risk_manager:   Instantiated RiskManager.
        initial_equity: Starting portfolio value in quote currency.
        commission_pct: Round-trip commission fraction, e.g. 0.001 = 0.1%.
        symbol:         Label used in the trade log.
    """

    def __init__(
        self,
        strategy: BaseStrategy,
        risk_manager: RiskManager,
        initial_equity: float = 10_000.0,
        commission_pct: float = 0.001,
        symbol: str = "ASSET/QUOTE",
    ) -> None:
        if initial_equity <= 0:
            raise ValueError("initial_equity must be positive.")

        self.strategy = strategy
        self.risk_manager = risk_manager
        self.initial_equity = initial_equity
        self.commission_pct = commission_pct
        self.symbol = symbol

    # ── Public entry point ───────────────────────────────────────────────────

    def run(self, df: pd.DataFrame) -> BacktestResult:
        """
        Execute the backtest over the provided OHLCV DataFrame.

        Args:
            df: Historical OHLCV data (see data_fetcher.load_ohlcv_from_csv).

        Returns:
            BacktestResult with all performance metrics.
        """
        logger.info(
            "Starting backtest: %d bars, equity=%.2f, symbol=%s",
            len(df), self.initial_equity, self.symbol,
        )

        # Step 1: Generate all signals upfront (vectorised, efficient)
        df = df.copy()
        df = self.strategy.generate_signals(df)

        # Step 2: Walk forward bar-by-bar
        equity_records: list[dict] = []
        trade_records: list[dict] = []

        equity: float = self.initial_equity
        position: Optional[Position] = None

        for timestamp, row in df.iterrows():
            close = float(row["close"])
            signal = int(row.get("signal", 0))

            # ── A) Update trailing stop if we have an open position ──────────
            if position is not None:
                position = self.risk_manager.update_trailing_stop(
                    position, close
                )

                # ── B) Check stop-loss trigger ───────────────────────────────
                if self.risk_manager.is_stop_triggered(position, close):
                    exit_price = position.stop_loss_price  # Fill at stop price
                    pnl, equity = self._close_position(
                        position, exit_price, equity, "stop_loss"
                    )
                    trade_records.append(
                        self._trade_record(
                            position, exit_price, pnl, "stop_loss", timestamp
                        )
                    )
                    position = None

            # ── C) Strategy exit signal (SELL while long) ────────────────────
            if position is not None and signal == -1:
                pnl, equity = self._close_position(
                    position, close, equity, "signal_exit"
                )
                trade_records.append(
                    self._trade_record(
                        position, close, pnl, "signal_exit", timestamp
                    )
                )
                position = None

            # ── D) Strategy entry signal (BUY while flat) ────────────────────
            if position is None and signal == 1:
                position = self.risk_manager.open_position(
                    symbol=self.symbol,
                    entry_price=close,
                    equity=equity,
                )
                if position is not None:
                    # Deduct entry commission
                    commission = position.quantity * close * self.commission_pct
                    equity -= commission

            # ── E) Record equity snapshot ────────────────────────────────────
            # Mark-to-market: if long, equity = cash + unrealised position value
            if position is not None:
                unrealised = position.quantity * (close - position.entry_price)
                snapshot_equity = equity + unrealised
            else:
                snapshot_equity = equity

            equity_records.append(
                {"timestamp": timestamp, "equity": snapshot_equity}
            )

        # Close any open position at the final bar's close
        if position is not None:
            final_close = float(df["close"].iloc[-1])
            pnl, equity = self._close_position(
                position, final_close, equity, "end_of_data"
            )
            trade_records.append(
                self._trade_record(
                    position, final_close, pnl, "end_of_data",
                    df.index[-1],
                )
            )

        # ── Step 3: Assemble result ───────────────────────────────────────────
        equity_curve = pd.DataFrame(equity_records).set_index("timestamp")
        trade_log = pd.DataFrame(trade_records) if trade_records else pd.DataFrame()

        sharpe = self._sharpe_ratio(equity_curve["equity"])
        max_dd = self._max_drawdown(equity_curve["equity"])
        total_return = (equity - self.initial_equity) / self.initial_equity
        n_trades = len(trade_log)
        win_rate = (
            (trade_log["pnl"] > 0).mean() if n_trades > 0 else 0.0
        )

        result = BacktestResult(
            equity_curve=equity_curve,
            trade_log=trade_log,
            sharpe_ratio=sharpe,
            max_drawdown=max_dd,
            total_return=total_return,
            n_trades=n_trades,
            win_rate=float(win_rate),
        )

        logger.info("Backtest complete.%s", result.summary())
        return result

    # ── Private helpers ───────────────────────────────────────────────────────

    def _close_position(
        self,
        position: Position,
        exit_price: float,
        equity: float,
        reason: str,
    ) -> tuple[float, float]:
        """
        Calculate PnL, apply exit commission, update equity.

        Returns:
            Tuple of (trade_pnl, new_equity).
        """
        gross_pnl = (exit_price - position.entry_price) * position.quantity
        commission = position.quantity * exit_price * self.commission_pct
        net_pnl = gross_pnl - commission

        # Cash from closing: original cost basis + net PnL
        original_cost = position.entry_price * position.quantity
        equity += original_cost + net_pnl

        logger.debug(
            "Closed %s @ %.4f [%s]: gross_pnl=%.2f, commission=%.2f, "
            "net_pnl=%.2f, new_equity=%.2f",
            position.symbol, exit_price, reason,
            gross_pnl, commission, net_pnl, equity,
        )
        return net_pnl, equity

    @staticmethod
    def _trade_record(
        position: Position,
        exit_price: float,
        pnl: float,
        exit_reason: str,
        exit_timestamp,
    ) -> dict:
        """Build a flat dict for the trade log DataFrame."""
        return {
            "symbol": position.symbol,
            "entry_price": position.entry_price,
            "exit_price": exit_price,
            "quantity": position.quantity,
            "pnl": pnl,
            "return_pct": (exit_price - position.entry_price) / position.entry_price,
            "exit_reason": exit_reason,
            "exit_timestamp": exit_timestamp,
        }

    # ── Performance metrics ──────────────────────────────────────────────────

    @staticmethod
    def _sharpe_ratio(equity: pd.Series, periods_per_year: int = 252) -> float:
        """
        Annualised Sharpe Ratio (risk-free rate assumed = 0).

        Sharpe = (mean daily return / std daily return) × √periods_per_year

        Returns NaN if there is insufficient data or zero variance.
        """
        if len(equity) < 2:
            return float("nan")

        daily_returns = equity.pct_change().dropna()

        if daily_returns.std() == 0 or daily_returns.empty:
            return float("nan")

        sharpe = (
            daily_returns.mean() / daily_returns.std()
        ) * np.sqrt(periods_per_year)

        return float(sharpe)

    @staticmethod
    def _max_drawdown(equity: pd.Series) -> float:
        """
        Maximum peak-to-trough drawdown over the equity curve.

        Returns:
            A negative fraction, e.g. -0.25 represents a 25% drawdown.
            Returns 0.0 if equity never declined.
        """
        if equity.empty:
            return 0.0

        # Rolling cumulative maximum (the "high-water mark")
        rolling_max = equity.cummax()

        # Drawdown at each point = (current - peak) / peak
        drawdown = (equity - rolling_max) / rolling_max

        return float(drawdown.min())

"""
risk_manager.py
---------------
Priority module: all position sizing and stop-loss logic lives here.

Design philosophy
-----------------
- No trade should risk more than `risk_per_trade` (default 1%) of total equity.
- A trailing stop loss locks in profits by moving the stop up as price rises.
- A minimum USD value guard prevents sub-exchange-minimum "dust" orders.
- All log strings use ASCII only -- no Unicode symbols -- for Windows safety.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Position:
    """
    Represents an open trading position.

    Attributes:
        symbol:           Trading pair or ticker, e.g. 'BTC/USD' or 'NVDA'.
        entry_price:      Price at which the position was opened.
        quantity:         Number of units held.
        stop_loss_price:  Current stop-loss level (ratchets up with trailing stop).
        highest_price:    Highest price seen since entry (drives trailing stop).
        side:             'long' (short positions not yet supported).
    """
    symbol: str
    entry_price: float
    quantity: float
    stop_loss_price: float
    highest_price: float = field(init=False)
    side: str = "long"

    def __post_init__(self) -> None:
        self.highest_price = self.entry_price

    @property
    def is_open(self) -> bool:
        return self.quantity > 0


# ---------------------------------------------------------------------------
# Core risk manager
# ---------------------------------------------------------------------------

class RiskManager:
    """
    Fixed-fractional position sizing + trailing stop-loss.

    Fixed-Fractional Sizing
    -----------------------
        risk_amount   = equity * risk_per_trade
        risk_per_unit = entry_price - stop_loss_price
        quantity      = risk_amount / risk_per_unit

    Position size scales automatically with account growth and shrinks
    on drawdowns, compounding gains while limiting ruin probability.

    Trailing Stop
    -------------
    Stop starts `trail_pct` below entry. As price rises, the stop follows
    `trail_pct` below the new high -- but NEVER moves back down.

    Small-Account Guard
    -------------------
    `min_usd_value` prevents the bot from suggesting trades smaller than
    most exchanges will accept (Kraken minimum is typically $10).

    Args:
        risk_per_trade:    Max fraction of equity risked per trade.
                           DEFAULT 1% -- do NOT raise this for a small account.
                           Higher % = faster ruin on a losing streak.
        trail_pct:         Trailing stop distance as a price fraction.
                           3% gives more room than 2% on volatile assets.
        max_position_pct:  Hard cap: position value cannot exceed this fraction.
                           20% keeps any single trade from dominating the account.
        min_usd_value:     Skip trades where position value is below this amount.
                           Set to your exchange's minimum order size (e.g. $10).
        min_quantity:      Dust threshold for fractional assets (crypto).
    """

    def __init__(
        self,
        risk_per_trade: float = 0.01,       # 1% -- keep this conservative
        trail_pct: float = 0.03,            # 3% gives room on volatile assets
        max_position_pct: float = 0.20,     # 20% hard cap per position
        min_usd_value: float = 10.0,        # Skip trades below $10 (exchange minimums)
        min_quantity: float = 1e-8,
    ) -> None:
        if not (0 < risk_per_trade <= 0.05):
            raise ValueError(
                f"risk_per_trade must be in (0, 0.05]. Got {risk_per_trade}."
            )
        if not (0 < trail_pct < 1):
            raise ValueError(
                f"trail_pct must be in (0, 1). Got {trail_pct}."
            )

        self.risk_per_trade = risk_per_trade
        self.trail_pct = trail_pct
        self.max_position_pct = max_position_pct
        self.min_usd_value = min_usd_value
        self.min_quantity = min_quantity

        logger.info(
            "RiskManager ready: risk=%.1f%%, trail=%.1f%%, "
            "max_pos=%.1f%%, min_usd=$%.2f",
            risk_per_trade * 100,
            trail_pct * 100,
            max_position_pct * 100,
            min_usd_value,
        )

    # ---- Position sizing ----------------------------------------------------

    def calculate_position_size(
        self,
        equity: float,
        entry_price: float,
        stop_loss_price: float,
    ) -> float:
        """
        Return how many units to buy given current equity and stop distance.

        Returns 0.0 if the setup is unsafe or below the minimum trade size.
        """
        if equity <= 0:
            logger.warning("Equity is zero or negative (%.4f). Skipping.", equity)
            return 0.0

        if stop_loss_price >= entry_price:
            logger.warning(
                "Stop loss (%.4f) is not below entry (%.4f). "
                "Invalid setup -- trade skipped.",
                stop_loss_price, entry_price,
            )
            return 0.0

        risk_amount   = equity * self.risk_per_trade
        risk_per_unit = entry_price - stop_loss_price
        raw_quantity  = risk_amount / risk_per_unit

        # Hard cap: no position can exceed max_position_pct of equity
        max_quantity = (equity * self.max_position_pct) / entry_price
        quantity = min(raw_quantity, max_quantity)

        # Minimum USD value guard (exchange minimum order size)
        usd_value = quantity * entry_price
        if usd_value < self.min_usd_value:
            logger.warning(
                "Trade value $%.2f is below minimum $%.2f -- trade skipped. "
                "Account ($%.2f) may be too small to trade this asset at "
                "current risk settings.",
                usd_value, self.min_usd_value, equity,
            )
            return 0.0

        if quantity < self.min_quantity:
            logger.warning(
                "Quantity %.8f is below dust threshold %.8f. Skipped.",
                quantity, self.min_quantity,
            )
            return 0.0

        logger.debug(
            "Size: equity=%.2f entry=%.4f stop=%.4f -> qty=%.6f "
            "value=$%.2f (risk $%.2f)",
            equity, entry_price, stop_loss_price,
            quantity, usd_value, risk_amount,
        )
        return quantity

    # ---- Stop-loss helpers --------------------------------------------------

    def initial_stop_loss(self, entry_price: float) -> float:
        """Return the starting stop: `trail_pct` below entry."""
        stop = entry_price * (1 - self.trail_pct)
        logger.debug(
            "Initial stop: entry=%.4f -> stop=%.4f (%.1f%% below)",
            entry_price, stop, self.trail_pct * 100,
        )
        return stop

    def update_trailing_stop(
        self, position: Position, current_price: float
    ) -> Position:
        """
        Ratchet the stop upward if price has made a new high.

        The stop NEVER moves down -- only up.
        """
        if not position.is_open:
            return position

        if current_price > position.highest_price:
            position.highest_price = current_price
            new_stop = current_price * (1 - self.trail_pct)

            if new_stop > position.stop_loss_price:
                old_stop = position.stop_loss_price
                position.stop_loss_price = new_stop
                logger.debug(
                    "Trailing stop raised: %.4f -> %.4f (new high: %.4f)",
                    old_stop, new_stop, current_price,
                )

        return position

    def is_stop_triggered(
        self, position: Position, current_price: float
    ) -> bool:
        """
        Return True if current_price has fallen to or below the stop level.

        ASCII-only log strings for Windows cp1252/cp850 terminal safety.
        """
        if not position.is_open:
            return False

        triggered = current_price <= position.stop_loss_price

        if triggered:
            pnl_pct = (
                (current_price - position.entry_price) / position.entry_price
            ) * 100
            logger.info(
                "STOP HIT for %s: price %.4f <= stop %.4f "
                "(entry %.4f | PnL: %.2f%%)",
                position.symbol,
                current_price,
                position.stop_loss_price,
                position.entry_price,
                pnl_pct,
            )

        return triggered

    # ---- Convenience builder ------------------------------------------------

    def open_position(
        self,
        symbol: str,
        entry_price: float,
        equity: float,
    ) -> Optional[Position]:
        """
        Calculate size, set initial stop, and return a new Position.

        Returns None if sizing produces a zero or sub-minimum quantity.
        """
        stop = self.initial_stop_loss(entry_price)
        qty  = self.calculate_position_size(equity, entry_price, stop)

        if qty == 0.0:
            return None

        pos = Position(
            symbol=symbol,
            entry_price=entry_price,
            quantity=qty,
            stop_loss_price=stop,
        )
        logger.info(
            "Opened: %s qty=%.6f @ %.4f stop=%.4f (value=$%.2f)",
            symbol, qty, entry_price, stop, qty * entry_price,
        )
        return pos

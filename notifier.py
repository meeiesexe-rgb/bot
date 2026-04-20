"""
notifier.py
-----------
WhatsApp signal alerts via Twilio's free sandbox.

Setup (one-time, 5 minutes, no credit card):
---------------------------------------------
1. Sign up at https://www.twilio.com/try-twilio  (free)
2. Go to Messaging → Try it out → Send a WhatsApp message
3. You'll see a sandbox number like: +14155238886
4. Send the join code from YOUR WhatsApp to that number
   e.g.  "join bright-tiger"  (Twilio shows you the exact phrase)
5. You're connected. Now set these env vars on Render:

   TWILIO_ACCOUNT_SID   = ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
   TWILIO_AUTH_TOKEN    = your_auth_token
   TWILIO_FROM          = whatsapp:+14155238886   (sandbox number)
   TWILIO_TO            = whatsapp:+1XXXXXXXXXX   (YOUR number)

That's it — completely free for sandbox use.
No credit card. No approval needed. Works instantly.

Notes
-----
- The sandbox requires you to re-join every 72 hours of inactivity
  (just send the join phrase again from WhatsApp).
- For production (send to anyone, no join step), upgrade to a paid
  Twilio number (~$1/month). But sandbox is perfect for personal alerts.
"""

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def _twilio_client():
    """
    Lazy-load the Twilio client only when credentials are present.
    Returns None (silently) if Twilio is not configured so the rest of
    the app keeps running without it.
    """
    sid   = os.getenv("TWILIO_ACCOUNT_SID",  "")
    token = os.getenv("TWILIO_AUTH_TOKEN",   "")

    if not sid or not token:
        return None

    try:
        from twilio.rest import Client
        return Client(sid, token)
    except ImportError:
        logger.warning(
            "twilio package not installed. "
            "Run: pip install twilio"
        )
        return None
    except Exception as exc:
        logger.error("Twilio client error: %s", exc)
        return None


def send_whatsapp(message: str) -> bool:
    """
    Send a WhatsApp message via the Twilio sandbox.

    Args:
        message: Plain text message body.

    Returns:
        True if sent successfully, False otherwise.
        Never raises — alert failures must not crash the bot.
    """
    from_num = os.getenv("TWILIO_FROM", "")
    to_num   = os.getenv("TWILIO_TO",   "")

    if not from_num or not to_num:
        logger.debug("WhatsApp not configured (TWILIO_FROM/TO not set). Skipping.")
        return False

    client = _twilio_client()
    if client is None:
        return False

    try:
        msg = client.messages.create(
            from_=from_num,
            to=to_num,
            body=message,
        )
        logger.info("WhatsApp sent: SID=%s  body=%r", msg.sid, message[:60])
        return True
    except Exception as exc:
        logger.error("WhatsApp send failed: %s", exc)
        return False


def signal_change_message(
    symbol: str,
    old_signal: str,
    new_signal: str,
    price: float,
    rsi: float,
    ema_fast: float,
    ema_slow: float,
) -> str:
    """
    Build the WhatsApp message body for a signal change.

    Returns a clean, readable message with all the context needed
    to act on it from your phone.
    """
    # Action line
    action_map = {
        "BUY":  "BUY signal - consider entering long",
        "SELL": "SELL signal - consider closing position",
        "HOLD": "Signal changed to HOLD - no new action",
    }
    action = action_map.get(new_signal, f"Signal: {new_signal}")

    # Build message
    lines = [
        f"QUANT-BOT ALERT",
        f"",
        f"{symbol}  |  {new_signal}",
        f"",
        f"Action  : {action}",
        f"Price   : ${price:,.2f}",
        f"RSI     : {rsi:.1f}",
        f"EMA 20  : ${ema_fast:,.2f}",
        f"EMA 50  : ${ema_slow:,.2f}",
        f"",
        f"Changed : {old_signal} -> {new_signal}",
        f"",
        f"Remember: verify on the dashboard before acting.",
        f"No orders are placed automatically.",
    ]
    return "\n".join(lines)

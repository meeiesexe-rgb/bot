# QUANT-BOT — Crypto Signal Dashboard

A professional-grade algorithmic trading signal framework with a live web dashboard.  
Built with Python (Flask + ccxt) and deployable to Render in under 5 minutes.

![Dashboard](https://img.shields.io/badge/status-live-00e5a0?style=flat-square)
![Python](https://img.shields.io/badge/python-3.10+-4dabf7?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-f5a623?style=flat-square)

---

## Features

- **Live Signal Monitor** — EMA-20/50 crossover + RSI-14 momentum confirmation
- **Risk Manager** — Fixed-fractional sizing (1% per trade), trailing stop loss (3%)
- **Backtester** — Sharpe Ratio, Max Drawdown, full trade log
- **Web Dashboard** — Real-time price chart, equity curve, RSI gauge, trade log
- **CSV Upload** — Drag in any OHLCV CSV to backtest your own data

---

## Project structure

```
quant-bot/
├── app.py              ← Flask API server
├── backtester.py       ← Event-loop backtester (Sharpe, drawdown)
├── data_fetcher.py     ← ccxt exchange connector + CSV loader
├── get_data.py         ← Download stock data via yfinance
├── main.py             ← CLI entry point (live/backtest/demo)
├── risk_manager.py     ← Position sizing + trailing stop
├── signal_strategy.py  ← EMA crossover + RSI strategy
├── static/
│   └── index.html      ← Dashboard UI (Chart.js)
├── requirements.txt
├── render.yaml         ← Render.com deployment config
├── Procfile
└── .gitignore
```

---

## Quick start (local)

```bash
# 1. Clone and install
git clone https://github.com/YOUR_USERNAME/quant-bot.git
cd quant-bot
pip install -r requirements.txt

# 2. Run the web dashboard
python app.py
# Open http://localhost:5000

# 3. (Optional) Download real stock data for backtesting
python get_data.py NVDA        # saves nvda_data.csv
python get_data.py TSLA 2y 1d  # 2 years of daily TSLA

# 4. CLI backtest
python main.py --mode backtest --csv nvda_data.csv

# 5. CLI live signal (Kraken, US-friendly)
python main.py --mode live --exchange kraken --symbol BTC/USD
```

---

## Deploy to Render (free tier)

**One-time setup — takes about 3 minutes:**

### Step 1 — Push to GitHub

```bash
git init
git add .
git commit -m "initial commit"
git remote add origin https://github.com/YOUR_USERNAME/quant-bot.git
git push -u origin main
```

### Step 2 — Create Render Web Service

1. Go to **https://dashboard.render.com**
2. Click **New → Web Service**
3. Connect your GitHub account and select the `quant-bot` repo
4. Render auto-detects `render.yaml` — no manual config needed
5. Click **Create Web Service**

Render will install dependencies and start the server. Your dashboard will be live at:
```
https://quant-bot.onrender.com
```
(Render assigns a URL based on your service name)

### Step 3 — Environment variables (optional overrides)

Set these in **Render → Environment** tab if you want to change defaults:

| Variable   | Default    | Description                              |
|------------|------------|------------------------------------------|
| EXCHANGE   | `kraken`   | `kraken` or `binance`                    |
| SYMBOL     | `BTC/USD`  | Trading pair                             |
| TIMEFRAME  | `1h`       | Candle interval: `5m`, `15m`, `1h`, `4h` |
| RISK_PCT   | `1.0`      | % of equity risked per trade             |
| TRAIL_PCT  | `3.0`      | Trailing stop distance %                 |
| EMA_FAST   | `20`       | Fast EMA period                          |
| EMA_SLOW   | `50`       | Slow EMA period                          |

---

## API endpoints

| Method | Path                    | Description                          |
|--------|-------------------------|--------------------------------------|
| GET    | `/`                     | Dashboard UI                         |
| GET    | `/api/status`           | Server health + current config       |
| GET    | `/api/signal`           | Latest signal, price, RSI, EMA       |
| GET    | `/api/backtest`         | Backtest on demo GBM data            |
| POST   | `/api/backtest/upload`  | Upload CSV + run backtest            |
| GET    | `/api/candles`          | Raw OHLCV candles                    |

---

## Important notes

- **No orders are placed.** This bot generates signals for manual review only.
- US users: use `EXCHANGE=kraken`. Binance.com is geo-restricted in the US.
- For stock signals (NVDA, TSLA): use `get_data.py` to create a CSV, then upload it via the dashboard.
- The free Render tier spins down after 15 minutes of inactivity. Upgrade to "Starter" ($7/mo) for always-on.

---

## Risk disclaimer

This software is for educational purposes only. Past backtest performance does not guarantee future results. Never risk money you cannot afford to lose.
"# quant-bot-initial" 

"""
app.py
------
Flask web server — ALL files self-contained in this single module.
No static/ folder needed. The dashboard HTML is embedded directly
so Render (and any other host) always has it after a plain git push.

Endpoints
---------
GET  /                    - Dashboard UI (served from embedded HTML)
GET  /api/status          - Server health + current bot config
GET  /api/signal          - Latest signal for configured symbol
GET  /api/backtest        - Run backtest on demo data, return metrics
POST /api/backtest/upload - Upload a CSV and run backtest on it
GET  /api/candles         - Last N OHLCV candles with indicators
"""

import io
import logging
import os
import traceback

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, Response
from flask_cors import CORS

from backtester import Backtester
from data_fetcher import load_ohlcv_from_csv, create_exchange, fetch_ohlcv
from risk_manager import RiskManager
from signal_strategy import EMACrossoverStrategy
from notifier import send_whatsapp, signal_change_message

# ---------------------------------------------------------------------------
# Dashboard HTML — embedded directly so no static/ folder is needed.
# Edit the HTML here; no separate file to manage or commit.
# ---------------------------------------------------------------------------

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>QUANT-BOT / Signal Dashboard</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow+Condensed:wght@300;400;600;700&display=swap" rel="stylesheet">
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>

<style>
  /* ── Design language: industrial terminal / trading floor ── */
  :root {
    --bg:        #080b0f;
    --bg2:       #0d1117;
    --bg3:       #111820;
    --border:    #1e2d3d;
    --border2:   #243040;
    --text:      #c8d6e5;
    --text-dim:  #4a6278;
    --text-bright: #e8f4ff;
    --green:     #00e5a0;
    --green-dim: #00875f;
    --red:       #ff3d6b;
    --red-dim:   #8c1a30;
    --amber:     #f5a623;
    --amber-dim: #7a5012;
    --blue:      #4dabf7;
    --blue-dim:  #1a3a5c;
    --cyan:      #22d3ee;
    --glow-g:    0 0 20px rgba(0,229,160,0.25);
    --glow-r:    0 0 20px rgba(255,61,107,0.25);
    --glow-a:    0 0 20px rgba(245,166,35,0.25);
  }

  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 14px;
    min-height: 100vh;
    overflow-x: hidden;
  }

  /* Scanline overlay */
  body::before {
    content: '';
    position: fixed; inset: 0; z-index: 9999;
    background: repeating-linear-gradient(
      0deg,
      transparent,
      transparent 2px,
      rgba(0,0,0,0.03) 2px,
      rgba(0,0,0,0.03) 4px
    );
    pointer-events: none;
  }

  /* Noise texture */
  body::after {
    content: '';
    position: fixed; inset: 0; z-index: 9998;
    opacity: 0.018;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
    pointer-events: none;
  }

  /* ── Layout ── */
  .header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 24px;
    border-bottom: 1px solid var(--border);
    background: var(--bg2);
    position: sticky; top: 0; z-index: 100;
  }

  .logo {
    display: flex; align-items: center; gap: 12px;
  }

  .logo-mark {
    width: 32px; height: 32px;
    border: 2px solid var(--green);
    display: flex; align-items: center; justify-content: center;
    box-shadow: var(--glow-g);
    position: relative;
    animation: pulse-border 3s ease-in-out infinite;
  }

  .logo-mark::before {
    content: '';
    position: absolute;
    width: 10px; height: 10px;
    background: var(--green);
    clip-path: polygon(50% 0%, 100% 100%, 0% 100%);
    box-shadow: var(--glow-g);
  }

  @keyframes pulse-border {
    0%, 100% { box-shadow: var(--glow-g); }
    50%       { box-shadow: 0 0 30px rgba(0,229,160,0.45); }
  }

  .logo-text {
    font-family: 'Share Tech Mono', monospace;
    font-size: 15px;
    color: var(--text-bright);
    letter-spacing: 3px;
    text-transform: uppercase;
  }

  .logo-text span { color: var(--green); }

  .header-right {
    display: flex; align-items: center; gap: 20px;
  }

  .status-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 8px var(--green);
    animation: blink 2s step-end infinite;
  }

  @keyframes blink {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.3; }
  }

  .clock {
    font-family: 'Share Tech Mono', monospace;
    font-size: 13px;
    color: var(--text-dim);
    letter-spacing: 1px;
  }

  .refresh-btn {
    font-family: 'Share Tech Mono', monospace;
    font-size: 11px;
    letter-spacing: 2px;
    padding: 6px 14px;
    background: transparent;
    border: 1px solid var(--border2);
    color: var(--text-dim);
    cursor: pointer;
    transition: all 0.2s;
    text-transform: uppercase;
  }

  .refresh-btn:hover {
    border-color: var(--green);
    color: var(--green);
    box-shadow: var(--glow-g);
  }

  /* ── Main grid ── */
  .main {
    display: grid;
    grid-template-columns: 280px 1fr;
    grid-template-rows: auto 1fr;
    gap: 1px;
    background: var(--border);
    min-height: calc(100vh - 57px);
  }

  .sidebar {
    background: var(--bg2);
    grid-row: 1 / 3;
    display: flex; flex-direction: column;
    border-right: 1px solid var(--border);
  }

  .content-top {
    background: var(--bg);
    border-bottom: 1px solid var(--border);
  }

  .content-bottom {
    background: var(--bg);
  }

  /* ── Panel headers ── */
  .panel-header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 16px;
    border-bottom: 1px solid var(--border);
    background: var(--bg3);
  }

  .panel-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 10px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--text-dim);
  }

  .panel-tag {
    font-family: 'Share Tech Mono', monospace;
    font-size: 9px;
    padding: 2px 6px;
    border: 1px solid var(--border2);
    color: var(--text-dim);
    letter-spacing: 1px;
  }

  /* ── Signal card (sidebar top) ── */
  .signal-card {
    padding: 24px 20px;
    border-bottom: 1px solid var(--border);
    text-align: center;
  }

  .signal-badge {
    display: inline-flex;
    align-items: center; justify-content: center;
    width: 100%;
    padding: 18px 0;
    font-family: 'Share Tech Mono', monospace;
    font-size: 28px;
    letter-spacing: 6px;
    font-weight: 700;
    text-transform: uppercase;
    border: 2px solid;
    margin-bottom: 14px;
    transition: all 0.4s ease;
    position: relative;
    overflow: hidden;
  }

  .signal-badge::before {
    content: '';
    position: absolute; inset: 0;
    opacity: 0.06;
  }

  .signal-badge.BUY  { color: var(--green); border-color: var(--green); box-shadow: var(--glow-g); }
  .signal-badge.BUY::before  { background: var(--green); }
  .signal-badge.SELL { color: var(--red);   border-color: var(--red);   box-shadow: var(--glow-r); }
  .signal-badge.SELL::before { background: var(--red); }
  .signal-badge.HOLD { color: var(--amber); border-color: var(--amber); box-shadow: var(--glow-a); }
  .signal-badge.HOLD::before { background: var(--amber); }

  .signal-meta {
    display: grid; grid-template-columns: 1fr 1fr;
    gap: 10px;
  }

  .meta-item {
    background: var(--bg3);
    border: 1px solid var(--border);
    padding: 10px 12px;
  }

  .meta-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 9px;
    letter-spacing: 2px;
    color: var(--text-dim);
    text-transform: uppercase;
    margin-bottom: 4px;
  }

  .meta-value {
    font-family: 'Share Tech Mono', monospace;
    font-size: 16px;
    color: var(--text-bright);
    font-weight: 600;
  }

  .meta-value.up   { color: var(--green); }
  .meta-value.down { color: var(--red); }

  /* ── Config panel ── */
  .config-section {
    padding: 16px;
    border-bottom: 1px solid var(--border);
    flex: 1;
  }

  .config-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 0;
    border-bottom: 1px solid var(--border);
  }

  .config-row:last-child { border-bottom: none; }

  .config-key {
    font-family: 'Share Tech Mono', monospace;
    font-size: 10px;
    letter-spacing: 1px;
    color: var(--text-dim);
  }

  .config-val {
    font-family: 'Share Tech Mono', monospace;
    font-size: 11px;
    color: var(--blue);
  }

  /* ── Metrics strip ── */
  .metrics-strip {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    border-bottom: 1px solid var(--border);
  }

  .metric {
    padding: 16px 20px;
    border-right: 1px solid var(--border);
    position: relative;
  }

  .metric:last-child { border-right: none; }

  .metric-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 9px;
    letter-spacing: 2px;
    color: var(--text-dim);
    text-transform: uppercase;
    margin-bottom: 6px;
  }

  .metric-value {
    font-family: 'Share Tech Mono', monospace;
    font-size: 22px;
    font-weight: 700;
    color: var(--text-bright);
    line-height: 1;
  }

  .metric-value.positive { color: var(--green); }
  .metric-value.negative { color: var(--red); }
  .metric-value.neutral  { color: var(--amber); }

  .metric-unit {
    font-size: 11px;
    color: var(--text-dim);
    margin-top: 2px;
    font-family: 'Share Tech Mono', monospace;
  }

  /* ── Chart area ── */
  .chart-area {
    display: grid;
    grid-template-columns: 1fr 280px;
    height: 320px;
  }

  .chart-wrap {
    padding: 16px 20px;
    position: relative;
    border-right: 1px solid var(--border);
  }

  .rsi-wrap {
    padding: 16px 20px;
    display: flex; flex-direction: column; gap: 16px;
  }

  /* RSI gauge */
  .rsi-gauge {
    flex: 1;
    display: flex; flex-direction: column; justify-content: center;
  }

  .rsi-number {
    font-family: 'Share Tech Mono', monospace;
    font-size: 48px;
    font-weight: 700;
    text-align: center;
    line-height: 1;
    margin-bottom: 8px;
  }

  .rsi-bar-track {
    height: 6px;
    background: var(--bg3);
    border: 1px solid var(--border2);
    position: relative;
    margin: 8px 0;
  }

  .rsi-bar-fill {
    height: 100%;
    transition: width 0.6s ease, background 0.4s;
  }

  .rsi-labels {
    display: flex; justify-content: space-between;
    font-family: 'Share Tech Mono', monospace;
    font-size: 9px;
    color: var(--text-dim);
    letter-spacing: 1px;
  }

  .rsi-zone {
    text-align: center;
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 12px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--text-dim);
    margin-top: 4px;
  }

  /* ── Bottom: backtest + trade log ── */
  .bottom-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    height: 340px;
  }

  .equity-wrap {
    padding: 16px 20px;
    border-right: 1px solid var(--border);
    border-top: 1px solid var(--border);
  }

  .trade-log-wrap {
    border-top: 1px solid var(--border);
    overflow: hidden;
    display: flex; flex-direction: column;
  }

  /* ── Trade log table ── */
  .trade-table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'Share Tech Mono', monospace;
    font-size: 11px;
  }

  .trade-table th {
    padding: 7px 12px;
    text-align: right;
    font-size: 9px;
    letter-spacing: 2px;
    color: var(--text-dim);
    border-bottom: 1px solid var(--border);
    background: var(--bg3);
    font-weight: 400;
    text-transform: uppercase;
  }

  .trade-table th:first-child { text-align: left; }

  .trade-table td {
    padding: 7px 12px;
    text-align: right;
    border-bottom: 1px solid var(--border);
    color: var(--text);
  }

  .trade-table td:first-child { text-align: left; color: var(--text-dim); }

  .trade-table tr:hover td { background: var(--bg3); }

  .pnl-positive { color: var(--green) !important; }
  .pnl-negative { color: var(--red)   !important; }

  .reason-tag {
    display: inline-block;
    padding: 1px 5px;
    font-size: 9px;
    border: 1px solid;
    letter-spacing: 1px;
  }

  .reason-tag.stop_loss    { color: var(--red);   border-color: var(--red-dim);   }
  .reason-tag.signal_exit  { color: var(--blue);  border-color: var(--blue-dim);  }
  .reason-tag.end_of_data  { color: var(--amber); border-color: var(--amber-dim); }

  .table-scroll {
    overflow-y: auto;
    flex: 1;
    max-height: 280px;
  }

  /* ── Upload section ── */
  .upload-zone {
    padding: 16px;
    border-bottom: 1px solid var(--border);
  }

  .upload-btn-wrap {
    display: flex; gap: 8px; align-items: center;
  }

  .file-input { display: none; }

  .upload-btn {
    font-family: 'Share Tech Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    padding: 8px 14px;
    background: transparent;
    border: 1px solid var(--border2);
    color: var(--text-dim);
    cursor: pointer;
    transition: all 0.2s;
    text-transform: uppercase;
    flex: 1;
  }

  .upload-btn:hover, .upload-btn.active {
    border-color: var(--cyan);
    color: var(--cyan);
    box-shadow: 0 0 12px rgba(34,211,238,0.2);
  }

  .upload-filename {
    font-family: 'Share Tech Mono', monospace;
    font-size: 9px;
    color: var(--text-dim);
    padding: 4px 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 200px;
  }

  /* ── Loading / error states ── */
  .loading-overlay {
    position: absolute; inset: 0;
    display: flex; align-items: center; justify-content: center;
    background: rgba(8,11,15,0.85);
    z-index: 10;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.2s;
  }

  .loading-overlay.visible {
    opacity: 1;
    pointer-events: all;
  }

  .spinner {
    width: 32px; height: 32px;
    border: 2px solid var(--border2);
    border-top-color: var(--green);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }

  @keyframes spin {
    to { transform: rotate(360deg); }
  }

  .source-tag {
    display: inline-flex; align-items: center; gap: 5px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 9px;
    letter-spacing: 1px;
    color: var(--text-dim);
  }

  .source-tag .dot {
    width: 5px; height: 5px; border-radius: 50%;
  }

  .source-tag .dot.live         { background: var(--green); box-shadow: 0 0 6px var(--green); }
  .source-tag .dot.demo_fallback { background: var(--amber); }

  /* ── Animations ── */
  @keyframes fadeIn {
    from { opacity: 0; transform: translateY(4px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  .fade-in { animation: fadeIn 0.4s ease forwards; }

  /* ── Position tracker ── */
  .position-panel {
    padding: 14px 16px;
    border-bottom: 1px solid var(--border);
  }

  .pos-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 6px 0;
    border-bottom: 1px solid var(--border);
    font-family: 'Share Tech Mono', monospace;
  }

  .pos-row:last-child { border-bottom: none; }

  .pos-key {
    font-size: 9px; letter-spacing: 2px;
    color: var(--text-dim); text-transform: uppercase;
  }

  .pos-val { font-size: 12px; color: var(--text-bright); }

  .pos-pnl-positive { color: var(--green) !important; font-size: 14px; font-weight: 700; }
  .pos-pnl-negative { color: var(--red)   !important; font-size: 14px; font-weight: 700; }

  .stop-bar-wrap {
    margin: 8px 0 4px;
  }

  .stop-bar-track {
    height: 4px; background: var(--bg3);
    border: 1px solid var(--border2); position: relative;
  }

  .stop-bar-fill {
    height: 100%; background: var(--green);
    transition: width 0.6s ease, background 0.4s;
  }

  .stop-labels {
    display: flex; justify-content: space-between;
    font-family: 'Share Tech Mono', monospace;
    font-size: 8px; color: var(--text-dim);
    margin-top: 3px;
  }

  .no-position {
    font-family: 'Share Tech Mono', monospace;
    font-size: 9px; letter-spacing: 2px;
    color: var(--text-dim); text-align: center;
    padding: 10px 0;
  }

  /* ── WhatsApp status badge ── */
  .wa-badge {
    display: flex; align-items: center; gap: 7px;
    padding: 8px 16px;
    border-bottom: 1px solid var(--border);
    font-family: 'Share Tech Mono', monospace;
    font-size: 9px; letter-spacing: 2px;
    color: var(--text-dim); text-transform: uppercase;
  }

  .wa-dot {
    width: 7px; height: 7px; border-radius: 50%;
    flex-shrink: 0;
  }

  .wa-dot.on  { background: var(--green); box-shadow: 0 0 6px var(--green); }
  .wa-dot.off { background: var(--text-dim); }

  /* ── Responsive ── */
  @media (max-width: 1100px) {
    .main {
      grid-template-columns: 240px 1fr;
    }
    .metrics-strip {
      grid-template-columns: repeat(3, 1fr);
    }
    .chart-area {
      grid-template-columns: 1fr;
      height: auto;
    }
    .rsi-wrap { border-top: 1px solid var(--border); height: 200px; }
  }

  @media (max-width: 768px) {
    .main { grid-template-columns: 1fr; }
    .sidebar { grid-row: auto; }
    .bottom-grid { grid-template-columns: 1fr; height: auto; }
    .metrics-strip { grid-template-columns: 1fr 1fr; }
  }
</style>
</head>
<body>

<!-- ── Header ─────────────────────────────────────────────── -->
<header class="header">
  <div class="logo">
    <div class="logo-mark"></div>
    <span class="logo-text">QUANT<span>-</span>BOT</span>
  </div>
  <div class="header-right">
    <div class="source-tag" id="sourceTag">
      <div class="dot demo_fallback" id="sourceDot"></div>
      <span id="sourceLabel">CONNECTING</span>
    </div>
    <div class="status-dot"></div>
    <div class="clock" id="clock">--:--:--</div>
    <button class="refresh-btn" onclick="refreshAll()">[ REFRESH ]</button>
  </div>
</header>

<!-- ── Main layout ────────────────────────────────────────── -->
<div class="main">

  <!-- ── Sidebar ── -->
  <aside class="sidebar">
    <div class="panel-header">
      <span class="panel-label">Signal Output</span>
      <span class="panel-tag" id="symbolTag">--/--</span>
    </div>

    <div class="signal-card">
      <div class="signal-badge HOLD" id="signalBadge">HOLD</div>
      <div class="signal-meta">
        <div class="meta-item">
          <div class="meta-label">Price</div>
          <div class="meta-value" id="priceVal">--</div>
        </div>
        <div class="meta-item">
          <div class="meta-label">RSI</div>
          <div class="meta-value" id="rsiSideVal">--</div>
        </div>
        <div class="meta-item">
          <div class="meta-label">EMA Fast</div>
          <div class="meta-value" id="emaFastVal">--</div>
        </div>
        <div class="meta-item">
          <div class="meta-label">EMA Slow</div>
          <div class="meta-value" id="emaSlowVal">--</div>
        </div>
      </div>
    </div>

    <!-- Position tracker -->
    <div class="panel-header" style="margin-top:0">
      <span class="panel-label">Open Position</span>
      <span class="panel-tag" id="posStatus">NONE</span>
    </div>
    <div class="position-panel" id="posPanel">
      <div class="no-position" id="noPosMsg">NO OPEN POSITION</div>
      <div id="posDetails" style="display:none">
        <div class="pos-row">
          <span class="pos-key">Entry</span>
          <span class="pos-val" id="posEntry">--</span>
        </div>
        <div class="pos-row">
          <span class="pos-key">Current</span>
          <span class="pos-val" id="posCurrent">--</span>
        </div>
        <div class="pos-row">
          <span class="pos-key">Stop Loss</span>
          <span class="pos-val" id="posStop" style="color:var(--red)">--</span>
        </div>
        <div class="pos-row">
          <span class="pos-key">Unrealised P&L</span>
          <span class="pos-val pos-pnl-positive" id="posPnl">--</span>
        </div>
        <div class="stop-bar-wrap">
          <div class="stop-bar-track">
            <div class="stop-bar-fill" id="posBarFill" style="width:50%"></div>
          </div>
          <div class="stop-labels">
            <span id="posBarStop">stop</span>
            <span>price safety margin</span>
            <span id="posBarEntry">entry</span>
          </div>
        </div>
      </div>
    </div>

    <div class="panel-header" style="margin-top:0">
      <span class="panel-label">Bot Config</span>
    </div>

    <div class="config-section" id="configList">
      <div class="config-row">
        <span class="config-key">Loading...</span>
        <span class="config-val">--</span>
      </div>
    </div>

    <!-- WhatsApp status -->
    <div class="panel-header">
      <span class="panel-label">Alerts</span>
      <span class="panel-tag" id="waAlertCount">0 SENT</span>
    </div>
    <div class="wa-badge" id="waBadge">
      <div class="wa-dot off" id="waDot"></div>
      <span id="waLabel">WHATSAPP NOT CONFIGURED</span>
    </div>

    <!-- CSV upload -->
    <div class="panel-header">
      <span class="panel-label">Backtest Upload</span>
    </div>
    <div class="upload-zone">
      <div class="upload-btn-wrap">
        <label class="upload-btn" for="csvInput">[ LOAD CSV ]</label>
        <input type="file" id="csvInput" class="file-input" accept=".csv">
      </div>
      <div class="upload-filename" id="uploadFilename">No file selected</div>
      <button class="upload-btn" id="runUploadBtn" style="width:100%;margin-top:6px;display:none"
              onclick="runUploadBacktest()">[ RUN BACKTEST ]</button>
    </div>
  </aside>

  <!-- ── Right column: top ── -->
  <div class="content-top">

    <!-- Metrics strip -->
    <div class="metrics-strip" id="metricsStrip">
      <div class="metric"><div class="metric-label">Total Return</div><div class="metric-value" id="mReturn">--</div><div class="metric-unit">percent</div></div>
      <div class="metric"><div class="metric-label">Sharpe Ratio</div><div class="metric-value" id="mSharpe">--</div><div class="metric-unit">annualised</div></div>
      <div class="metric"><div class="metric-label">Max Drawdown</div><div class="metric-value" id="mDrawdown">--</div><div class="metric-unit">percent</div></div>
      <div class="metric"><div class="metric-label">No. Trades</div><div class="metric-value" id="mTrades">--</div><div class="metric-unit">round trips</div></div>
      <div class="metric"><div class="metric-label">Win Rate</div><div class="metric-value" id="mWinrate">--</div><div class="metric-unit">percent</div></div>
    </div>

    <!-- Price chart + RSI gauge -->
    <div class="chart-area">
      <div class="chart-wrap">
        <div class="panel-header" style="margin: -16px -20px 12px; padding: 8px 16px;">
          <span class="panel-label">Price / EMA</span>
          <span class="panel-tag">60 BARS</span>
        </div>
        <canvas id="priceChart" style="height: 240px;"></canvas>
        <div class="loading-overlay" id="priceLoader">
          <div class="spinner"></div>
        </div>
      </div>

      <div class="rsi-wrap">
        <div class="panel-header" style="margin: -16px -20px 0; padding: 8px 16px;">
          <span class="panel-label">RSI-14</span>
        </div>
        <div class="rsi-gauge">
          <div class="rsi-number" id="rsiGaugeNum" style="color: var(--amber)">--</div>
          <div class="rsi-bar-track">
            <div class="rsi-bar-fill" id="rsiBarFill" style="width:50%; background: var(--amber)"></div>
          </div>
          <div class="rsi-labels">
            <span>0 OVERSOLD</span>
            <span>50</span>
            <span>OVERBOUGHT 100</span>
          </div>
          <div class="rsi-zone" id="rsiZone">--</div>
        </div>
      </div>
    </div>
  </div>

  <!-- ── Right column: bottom ── -->
  <div class="content-bottom">
    <div class="bottom-grid">

      <!-- Equity curve -->
      <div class="equity-wrap">
        <div class="panel-header" style="margin: -16px -20px 12px; padding: 8px 16px;">
          <span class="panel-label">Equity Curve</span>
          <span class="panel-tag" id="backtestSource">DEMO</span>
        </div>
        <canvas id="equityChart" style="height: 260px;"></canvas>
        <div class="loading-overlay" id="equityLoader">
          <div class="spinner"></div>
        </div>
      </div>

      <!-- Trade log -->
      <div class="trade-log-wrap">
        <div class="panel-header">
          <span class="panel-label">Trade Log</span>
          <span class="panel-tag" id="tradeCount">0 TRADES</span>
        </div>
        <div class="table-scroll">
          <table class="trade-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Entry</th>
                <th>Exit</th>
                <th>Qty</th>
                <th>PnL ($)</th>
                <th>Ret %</th>
                <th>Reason</th>
              </tr>
            </thead>
            <tbody id="tradeTableBody">
              <tr><td colspan="7" style="text-align:center; color: var(--text-dim); padding: 20px; font-family: 'Share Tech Mono', monospace; font-size:10px; letter-spacing: 2px;">LOADING BACKTEST...</td></tr>
            </tbody>
          </table>
        </div>
      </div>

    </div>
  </div>

</div>

<script>
// ── Chart instances ──────────────────────────────────────────
let priceChart  = null;
let equityChart = null;

// ── Chart.js defaults ────────────────────────────────────────
Chart.defaults.color = '#4a6278';
Chart.defaults.borderColor = '#1e2d3d';
Chart.defaults.font.family = "'Share Tech Mono', monospace";
Chart.defaults.font.size = 10;

// ── Clock ────────────────────────────────────────────────────
function updateClock() {
  document.getElementById('clock').textContent =
    new Date().toTimeString().slice(0, 8);
}
setInterval(updateClock, 1000);
updateClock();

// ── Loader helpers ────────────────────────────────────────────
function showLoader(id)  { document.getElementById(id).classList.add('visible'); }
function hideLoader(id)  { document.getElementById(id).classList.remove('visible'); }

// ── Fetch wrapper ─────────────────────────────────────────────
async function apiFetch(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

// ── Format helpers ────────────────────────────────────────────
const fmt = (n, d=2) => n == null ? '--' : parseFloat(n).toFixed(d);
const fmtPrice = (n) => n > 1000 ? fmt(n,2) : fmt(n,4);

// ── Status & config ───────────────────────────────────────────
// ── Position state (manually entered by user) ────────────────
// Update these values to match your actual open trade.
// In a future version this can be synced via Robinhood API.
const MY_POSITION = {
  active:     true,
  symbol:     'BTC',
  entry:      77100.24,    // your fill price
  qty:        0.00012972,  // BTC amount
  stop_pct:   0.03,        // 3% trailing stop (matches bot config)
};

function updatePositionTracker(currentPrice) {
  const p = MY_POSITION;
  if (!p.active || !currentPrice) {
    document.getElementById('noPosMsg').style.display  = 'block';
    document.getElementById('posDetails').style.display = 'none';
    document.getElementById('posStatus').textContent   = 'NONE';
    return;
  }

  document.getElementById('noPosMsg').style.display  = 'none';
  document.getElementById('posDetails').style.display = 'block';
  document.getElementById('posStatus').textContent   = 'LONG';
  document.getElementById('posStatus').style.color   = 'var(--green)';

  const stopPrice  = p.entry * (1 - p.stop_pct);
  const pnl        = (currentPrice - p.entry) * p.qty;
  const pnlPct     = ((currentPrice - p.entry) / p.entry) * 100;
  const isProfit   = pnl >= 0;

  document.getElementById('posEntry').textContent   = '$' + p.entry.toLocaleString('en-US', {minimumFractionDigits:2});
  document.getElementById('posCurrent').textContent = '$' + currentPrice.toLocaleString('en-US', {minimumFractionDigits:2});
  document.getElementById('posStop').textContent    = '$' + stopPrice.toFixed(2);

  const pnlEl = document.getElementById('posPnl');
  pnlEl.textContent  = (isProfit ? '+' : '') + '$' + pnl.toFixed(4) + ' (' + pnlPct.toFixed(2) + '%)';
  pnlEl.className    = 'pos-val ' + (isProfit ? 'pos-pnl-positive' : 'pos-pnl-negative');

  // Safety margin bar: how far price is above stop, as % of (entry - stop) range
  const range      = p.entry - stopPrice;
  const aboveStop  = currentPrice - stopPrice;
  const barPct     = Math.max(0, Math.min(100, (aboveStop / range) * 100));
  const barFill    = document.getElementById('posBarFill');
  barFill.style.width      = barPct + '%';
  barFill.style.background = barPct > 50 ? 'var(--green)' : barPct > 20 ? 'var(--amber)' : 'var(--red)';

  document.getElementById('posBarStop').textContent  = '$' + stopPrice.toFixed(0);
  document.getElementById('posBarEntry').textContent = '$' + p.entry.toFixed(0);
}

async function loadStatus() {
  try {
    const d = await apiFetch('/api/status');
    const cfg = d.config;
    const rows = [
      ['exchange',   cfg.exchange   || 'kraken'],
      ['symbol',     cfg.symbol     || 'BTC/USD'],
      ['timeframe',  cfg.timeframe  || '1h'],
      ['risk/trade', (cfg.risk_pct  || '1.0') + '%'],
      ['trail stop', (cfg.trail_pct || '3.0') + '%'],
      ['ema fast',   cfg.ema_fast   || '20'],
      ['ema slow',   cfg.ema_slow   || '50'],
    ];
    document.getElementById('configList').innerHTML = rows.map(([k,v]) =>
      `<div class="config-row">
        <span class="config-key">${k}</span>
        <span class="config-val">${v}</span>
       </div>`
    ).join('');
    // WhatsApp status
    const waOn = d.whatsapp === 'configured';
    document.getElementById('waDot').className   = 'wa-dot ' + (waOn ? 'on' : 'off');
    document.getElementById('waLabel').textContent = waOn
      ? 'WHATSAPP ALERTS ACTIVE'
      : 'WHATSAPP NOT CONFIGURED';
    document.getElementById('waAlertCount').textContent =
      (d.alerts_sent || 0) + ' SENT';

  } catch(e) {
    // Fallback: show hard-coded defaults if /api/status fails
    const rows = [
      ['exchange','kraken'],['symbol','BTC/USD'],['timeframe','1h'],
      ['risk/trade','1%'],['trail stop','3%'],['ema fast','20'],['ema slow','50'],
    ];
    document.getElementById('configList').innerHTML = rows.map(([k,v]) =>
      `<div class="config-row">
        <span class="config-key">${k}</span>
        <span class="config-val">${v}</span>
       </div>`
    ).join('');
  }
}

// ── Signal panel ──────────────────────────────────────────────
async function loadSignal() {
  showLoader('priceLoader');
  try {
    const d = await apiFetch('/api/signal');

    // Symbol tag
    document.getElementById('symbolTag').textContent = d.symbol;

    // Source indicator
    const dot   = document.getElementById('sourceDot');
    const label = document.getElementById('sourceLabel');
    dot.className   = 'dot ' + d.source;
    label.textContent = d.source === 'live' ? 'LIVE' : 'DEMO';

    // Signal badge
    const badge = document.getElementById('signalBadge');
    badge.className = 'signal-badge ' + d.signal;
    badge.textContent = d.signal;

    // Meta values
    document.getElementById('priceVal').textContent  = fmtPrice(d.price);
    document.getElementById('rsiSideVal').textContent = fmt(d.rsi, 1);
    document.getElementById('emaFastVal').textContent = fmtPrice(d.ema_fast);
    document.getElementById('emaSlowVal').textContent = fmtPrice(d.ema_slow);

    // Position tracker
    updatePositionTracker(d.price);

    // Alert counter
    if (d.alert_count !== undefined) {
      document.getElementById('waAlertCount').textContent = d.alert_count + ' SENT';
    }

    // RSI gauge
    updateRsiGauge(d.rsi);

    // Price chart
    buildPriceChart(d.candles);

  } catch(e) {
    console.error('Signal error', e);
  } finally {
    hideLoader('priceLoader');
  }
}

function updateRsiGauge(rsi) {
  const el   = document.getElementById('rsiGaugeNum');
  const bar  = document.getElementById('rsiBarFill');
  const zone = document.getElementById('rsiZone');
  const pct  = Math.max(0, Math.min(100, rsi));

  el.textContent = fmt(rsi, 1);
  bar.style.width = pct + '%';

  let color, zoneText;
  if (rsi < 30)       { color = 'var(--green)'; zoneText = 'OVERSOLD'; }
  else if (rsi > 70)  { color = 'var(--red)';   zoneText = 'OVERBOUGHT'; }
  else                { color = 'var(--amber)';  zoneText = 'NEUTRAL'; }

  el.style.color      = color;
  bar.style.background = color;
  zone.textContent    = zoneText;
  zone.style.color    = color;
}

function buildPriceChart(candles) {
  const labels   = candles.map(c => c.t.slice(11,16));
  const prices   = candles.map(c => c.close);
  const emaFast  = candles.map(c => c.ema_fast);
  const emaSlow  = candles.map(c => c.ema_slow);

  // Buy/sell markers
  const buyPoints  = candles.map(c => c.signal ===  1 ? c.close : null);
  const sellPoints = candles.map(c => c.signal === -1 ? c.close : null);

  const datasets = [
    {
      label: 'Price',
      data: prices,
      borderColor: '#4dabf7',
      borderWidth: 1.5,
      pointRadius: 0,
      tension: 0.3,
      fill: {
        target: 'origin',
        above: 'rgba(77,171,247,0.04)',
      },
    },
    {
      label: 'EMA Fast',
      data: emaFast,
      borderColor: '#00e5a0',
      borderWidth: 1,
      pointRadius: 0,
      tension: 0.3,
      borderDash: [],
    },
    {
      label: 'EMA Slow',
      data: emaSlow,
      borderColor: '#ff3d6b',
      borderWidth: 1,
      pointRadius: 0,
      tension: 0.3,
      borderDash: [4,3],
    },
    {
      label: 'Buy',
      data: buyPoints,
      borderColor: 'transparent',
      backgroundColor: '#00e5a0',
      pointRadius: 6,
      pointStyle: 'triangle',
      showLine: false,
    },
    {
      label: 'Sell',
      data: sellPoints,
      borderColor: 'transparent',
      backgroundColor: '#ff3d6b',
      pointRadius: 6,
      pointStyle: 'rectRot',
      showLine: false,
    },
  ];

  if (priceChart) { priceChart.destroy(); priceChart = null; }

  const ctx = document.getElementById('priceChart').getContext('2d');
  priceChart = new Chart(ctx, {
    type: 'line',
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: '#0d1117',
          borderColor: '#1e2d3d',
          borderWidth: 1,
          titleFont: { family: "'Share Tech Mono', monospace", size: 10 },
          bodyFont:  { family: "'Share Tech Mono', monospace", size: 10 },
        },
      },
      scales: {
        x: { ticks: { maxTicksLimit: 8 }, grid: { color: '#0d1520' } },
        y: { position: 'right', grid: { color: '#0d1520' },
             ticks: { callback: v => fmtPrice(v) } },
      },
    },
  });
}

// ── Backtest ──────────────────────────────────────────────────
async function loadBacktest(data) {
  if (!data) {
    showLoader('equityLoader');
    try {
      data = await apiFetch('/api/backtest');
    } catch(e) {
      console.error('Backtest error', e);
      return;
    } finally {
      hideLoader('equityLoader');
    }
  }

  // Metrics
  const ret = data.total_return;
  document.getElementById('mReturn').textContent   = fmt(ret) + '%';
  document.getElementById('mReturn').className     = 'metric-value ' + (ret >= 0 ? 'positive' : 'negative');
  document.getElementById('mSharpe').textContent   = fmt(data.sharpe, 3);
  document.getElementById('mSharpe').className     = 'metric-value ' + (data.sharpe >= 1 ? 'positive' : data.sharpe >= 0 ? 'neutral' : 'negative');
  document.getElementById('mDrawdown').textContent = fmt(data.max_drawdown) + '%';
  document.getElementById('mDrawdown').className   = 'metric-value negative';
  document.getElementById('mTrades').textContent   = data.n_trades;
  document.getElementById('mTrades').className     = 'metric-value';
  document.getElementById('mWinrate').textContent  = fmt(data.win_rate) + '%';
  document.getElementById('mWinrate').className    = 'metric-value ' + (data.win_rate >= 50 ? 'positive' : 'negative');

  document.getElementById('backtestSource').textContent =
    (data.source === 'upload' ? data.filename : 'DEMO GBM').toUpperCase();

  // Equity chart
  buildEquityChart(data.equity_curve);

  // Trade log
  buildTradeTable(data.trades);
}

function buildEquityChart(curve) {
  const labels = curve.map(p => p.t.slice(0,10));
  const values = curve.map(p => p.v);

  if (equityChart) { equityChart.destroy(); equityChart = null; }

  const ctx = document.getElementById('equityChart').getContext('2d');

  const grad = ctx.createLinearGradient(0, 0, 0, 260);
  grad.addColorStop(0,   'rgba(0,229,160,0.18)');
  grad.addColorStop(1,   'rgba(0,229,160,0.01)');

  equityChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [{
        label: 'Equity',
        data: values,
        borderColor: '#00e5a0',
        borderWidth: 1.5,
        pointRadius: 0,
        tension: 0.4,
        fill: true,
        backgroundColor: grad,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: '#0d1117',
          borderColor: '#1e2d3d',
          borderWidth: 1,
          titleFont: { family: "'Share Tech Mono', monospace", size: 10 },
          bodyFont:  { family: "'Share Tech Mono', monospace", size: 10 },
          callbacks: { label: ctx => ' $' + fmt(ctx.raw) },
        },
      },
      scales: {
        x: { ticks: { maxTicksLimit: 6 }, grid: { color: '#0d1520' } },
        y: { position: 'right', grid: { color: '#0d1520' },
             ticks: { callback: v => '$' + fmt(v, 0) } },
      },
    },
  });
}

function buildTradeTable(trades) {
  const tbody = document.getElementById('tradeTableBody');
  document.getElementById('tradeCount').textContent = trades.length + ' TRADES';

  if (!trades.length) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center; color:var(--text-dim); padding:20px; font-family:'Share Tech Mono',monospace; font-size:10px; letter-spacing:2px;">NO TRADES</td></tr>`;
    return;
  }

  tbody.innerHTML = trades.map((t, i) => `
    <tr class="fade-in">
      <td>${i + 1}</td>
      <td>${fmtPrice(t.entry)}</td>
      <td>${fmtPrice(t.exit)}</td>
      <td>${fmt(t.qty, 4)}</td>
      <td class="${t.pnl >= 0 ? 'pnl-positive' : 'pnl-negative'}">${t.pnl >= 0 ? '+' : ''}${fmt(t.pnl)}</td>
      <td class="${t.return >= 0 ? 'pnl-positive' : 'pnl-negative'}">${t.return >= 0 ? '+' : ''}${fmt(t.return)}%</td>
      <td><span class="reason-tag ${t.reason}">${t.reason.replace('_',' ')}</span></td>
    </tr>
  `).join('');
}

// ── CSV upload ────────────────────────────────────────────────
const csvInput    = document.getElementById('csvInput');
const uploadBtn   = document.getElementById('runUploadBtn');
const uploadLabel = document.getElementById('uploadFilename');
let   uploadedFile = null;

csvInput.addEventListener('change', e => {
  const f = e.target.files[0];
  if (!f) return;
  uploadedFile = f;
  uploadLabel.textContent = f.name;
  uploadBtn.style.display = 'block';
});

async function runUploadBacktest() {
  if (!uploadedFile) return;
  showLoader('equityLoader');
  try {
    const form = new FormData();
    form.append('file', uploadedFile);
    const r = await fetch('/api/backtest/upload', { method: 'POST', body: form });
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    await loadBacktest(d);
  } catch(e) {
    alert('Upload failed: ' + e.message);
  } finally {
    hideLoader('equityLoader');
  }
}

// ── Full refresh ──────────────────────────────────────────────
async function refreshAll() {
  await Promise.all([
    loadStatus(),
    loadSignal(),
    loadBacktest(null),
  ]);
}

// ── Auto-refresh every 5 minutes ─────────────────────────────
setInterval(() => loadSignal(), 5 * 60 * 1000);

// ── Boot ──────────────────────────────────────────────────────
refreshAll();
</script>

</body>
</html>
"""

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = Flask(__name__)
CORS(app)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Bot configuration (override via environment variables on Render)
# ---------------------------------------------------------------------------

CONFIG = {
    "exchange":     os.getenv("EXCHANGE",    "kraken"),
    "symbol":       os.getenv("SYMBOL",      "BTC/USD"),
    "timeframe":    os.getenv("TIMEFRAME",   "1h"),
    "risk_pct":     float(os.getenv("RISK_PCT",    "1.0")),
    "trail_pct":    float(os.getenv("TRAIL_PCT",   "3.0")),
    "ema_fast":     int(os.getenv("EMA_FAST",      "20")),
    "ema_slow":     int(os.getenv("EMA_SLOW",      "50")),
    "candle_limit": int(os.getenv("CANDLE_LIMIT",  "120")),
}

# ---------------------------------------------------------------------------
# Signal state — persists in memory across API calls so we can detect changes.
# On Render free tier with a single worker this works reliably.
# On multi-worker deploys, replace with a Redis key or a tiny SQLite file.
# ---------------------------------------------------------------------------

class _SignalState:
    """Thread-safe-enough signal state for a single-worker deployment."""
    def __init__(self):
        self.last_signal: str = "HOLD"   # previous signal value
        self.last_price:  float = 0.0
        self.last_rsi:    float = 50.0
        self.alert_count: int = 0        # total alerts sent this session

_STATE = _SignalState()

# ---------------------------------------------------------------------------
# Helper: synthetic OHLCV via GBM (demo / fallback)
# ---------------------------------------------------------------------------

def _make_demo_df(n_bars: int = 800) -> pd.DataFrame:
    np.random.seed(42)
    dt, mu, sigma = 1 / (24 * 365), 0.5, 0.8
    prices = [30_000.0]
    for _ in range(n_bars - 1):
        shock = np.exp(
            (mu - 0.5 * sigma**2) * dt
            + sigma * np.sqrt(dt) * np.random.randn()
        )
        prices.append(prices[-1] * shock)
    timestamps = pd.date_range(start="2023-01-01", periods=n_bars, freq="1h", tz="UTC")
    opens, highs, lows, closes, vols = [], [], [], [], []
    for i, close in enumerate(prices):
        o = prices[i - 1] if i > 0 else close
        noise = close * 0.005
        highs.append(max(o, close) + abs(np.random.normal(0, noise)))
        lows.append(min(o, close)  - abs(np.random.normal(0, noise)))
        opens.append(o); closes.append(close)
        vols.append(np.random.uniform(100, 2000))
    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=timestamps,
    )
    df.index.name = "timestamp"
    return df


def _run_backtest_on_df(df: pd.DataFrame, symbol: str = "DEMO") -> dict:
    strategy = EMACrossoverStrategy(
        fast_period=CONFIG["ema_fast"], slow_period=CONFIG["ema_slow"]
    )
    risk_mgr = RiskManager(
        risk_per_trade=CONFIG["risk_pct"]  / 100,
        trail_pct    =CONFIG["trail_pct"] / 100,
        min_usd_value=10.0,
    )
    bt = Backtester(
        strategy=strategy, risk_manager=risk_mgr,
        initial_equity=10_000.0, commission_pct=0.001, symbol=symbol,
    )
    result = bt.run(df)
    eq = result.equity_curve["equity"].resample("4h").last().dropna()
    equity_series = [{"t": str(ts), "v": round(float(v), 2)} for ts, v in eq.items()]
    trades = []
    if not result.trade_log.empty:
        for _, row in result.trade_log.iterrows():
            trades.append({
                "entry":  round(float(row["entry_price"]), 4),
                "exit":   round(float(row["exit_price"]),  4),
                "qty":    round(float(row["quantity"]),    6),
                "pnl":    round(float(row["pnl"]),         2),
                "return": round(float(row["return_pct"]) * 100, 2),
                "reason": str(row["exit_reason"]),
            })
    return {
        "total_return": round(result.total_return * 100, 2),
        "sharpe":       round(result.sharpe_ratio,       3),
        "max_drawdown": round(result.max_drawdown * 100, 2),
        "n_trades":     result.n_trades,
        "win_rate":     round(result.win_rate * 100,     1),
        "equity_curve": equity_series,
        "trades":       trades,
    }

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET", "HEAD"])
def index():
    """Serve the embedded dashboard. Works on GET and HEAD (Render health check)."""
    return Response(DASHBOARD_HTML, status=200, mimetype="text/html")


@app.route("/api/status")
def status():
    wa_configured = bool(
        os.getenv("TWILIO_ACCOUNT_SID") and
        os.getenv("TWILIO_AUTH_TOKEN")  and
        os.getenv("TWILIO_FROM")        and
        os.getenv("TWILIO_TO")
    )
    return jsonify({
        "status":         "online",
        "config":         CONFIG,
        "version":        "1.0.0",
        "whatsapp":       "configured" if wa_configured else "not_configured",
        "last_signal":    _STATE.last_signal,
        "alerts_sent":    _STATE.alert_count,
    })


@app.route("/api/backtest")
def backtest_demo():
    try:
        df = _make_demo_df(800)
        payload = _run_backtest_on_df(df, symbol="BTC/USDT-DEMO")
        payload["source"] = "demo"
        return jsonify(payload)
    except Exception as exc:
        logger.error("Backtest error: %s", traceback.format_exc())
        return jsonify({"error": str(exc)}), 500


@app.route("/api/backtest/upload", methods=["POST"])
def backtest_upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Send a CSV as 'file'."}), 400
    file = request.files["file"]
    if not file.filename.endswith(".csv"):
        return jsonify({"error": "Only CSV files are supported."}), 400
    try:
        content = file.read().decode("utf-8")
        df = pd.read_csv(io.StringIO(content))
        df.columns = df.columns.str.lower().str.strip()
        time_col = next(
            (c for c in df.columns if c in {"timestamp", "date", "datetime"}), None
        )
        if time_col:
            df[time_col] = pd.to_datetime(df[time_col], utc=True)
            df = df.set_index(time_col)
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["open", "high", "low", "close"]).sort_index()
        symbol = file.filename.replace(".csv", "").upper()
        payload = _run_backtest_on_df(df, symbol=symbol)
        payload["source"] = "upload"
        payload["filename"] = file.filename
        return jsonify(payload)
    except Exception as exc:
        logger.error("Upload error: %s", traceback.format_exc())
        return jsonify({"error": str(exc)}), 500


@app.route("/api/signal")
def live_signal():
    try:
        exchange = create_exchange(CONFIG["exchange"])
        df = fetch_ohlcv(exchange, CONFIG["symbol"], CONFIG["timeframe"],
                         limit=CONFIG["candle_limit"])
        source = "live"
    except Exception as exc:
        logger.warning("Exchange unavailable (%s), using demo data.", exc)
        df = _make_demo_df(CONFIG["candle_limit"])
        source = "demo_fallback"

    strategy = EMACrossoverStrategy(
        fast_period=CONFIG["ema_fast"], slow_period=CONFIG["ema_slow"]
    )
    df = strategy.generate_signals(df)
    last = df.iloc[-1]
    signal_val = int(last["signal"])
    signal_map = {1: "BUY", -1: "SELL", 0: "HOLD"}

    chart_df = df.tail(60)[["close", "ema_fast", "ema_slow", "rsi", "signal"]]
    candles = [
        {
            "t":        str(ts),
            "close":    round(float(row["close"]),    4),
            "ema_fast": round(float(row["ema_fast"]), 4) if not pd.isna(row["ema_fast"]) else None,
            "ema_slow": round(float(row["ema_slow"]), 4) if not pd.isna(row["ema_slow"]) else None,
            "rsi":      round(float(row["rsi"]),      2) if not pd.isna(row["rsi"])      else None,
            "signal":   int(row["signal"]),
        }
        for ts, row in chart_df.iterrows()
    ]
    current_signal = signal_map.get(signal_val, "HOLD")
    current_price  = round(float(last["close"]),    4)
    current_rsi    = round(float(last["rsi"]),      2)
    current_ema_f  = round(float(last["ema_fast"]), 4)
    current_ema_s  = round(float(last["ema_slow"]), 4)

    # ── Signal change detection + WhatsApp alert ─────────────────
    # Only fire on a real change (HOLD -> BUY, BUY -> HOLD, etc.)
    # Ignore HOLD -> HOLD noise.
    if current_signal != _STATE.last_signal:
        logger.info(
            "Signal change: %s -> %s @ $%.2f",
            _STATE.last_signal, current_signal, current_price,
        )
        msg = signal_change_message(
            symbol    = CONFIG["symbol"],
            old_signal= _STATE.last_signal,
            new_signal= current_signal,
            price     = current_price,
            rsi       = current_rsi,
            ema_fast  = current_ema_f,
            ema_slow  = current_ema_s,
        )
        sent = send_whatsapp(msg)
        if sent:
            _STATE.alert_count += 1

    # Update state
    _STATE.last_signal = current_signal
    _STATE.last_price  = current_price
    _STATE.last_rsi    = current_rsi

    return jsonify({
        "symbol":       CONFIG["symbol"],
        "timeframe":    CONFIG["timeframe"],
        "signal":       current_signal,
        "signal_val":   signal_val,
        "price":        current_price,
        "ema_fast":     current_ema_f,
        "ema_slow":     current_ema_s,
        "rsi":          current_rsi,
        "source":       source,
        "candles":      candles,
        "alert_count":  _STATE.alert_count,
    })


@app.route("/api/candles")
def candles():
    limit = int(request.args.get("limit", 60))
    try:
        exchange = create_exchange(CONFIG["exchange"])
        df = fetch_ohlcv(exchange, CONFIG["symbol"], CONFIG["timeframe"], limit=limit)
        source = "live"
    except Exception as exc:
        logger.warning("Exchange fallback: %s", exc)
        df = _make_demo_df(limit)
        source = "demo_fallback"
    records = [
        {"t": str(ts), "o": round(float(r["open"]), 4), "h": round(float(r["high"]), 4),
         "l": round(float(r["low"]), 4), "c": round(float(r["close"]), 4),
         "v": round(float(r["volume"]), 2)}
        for ts, r in df.iterrows()
    ]
    return jsonify({"symbol": CONFIG["symbol"], "source": source, "candles": records})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    logger.info("Starting server on port %d", port)
    app.run(host="0.0.0.0", port=port, debug=False)

# 🏆 XAUUSD AI Trading Bot v3.2 Pro

![XAUUSD AI Trading Bot](assets/social_previews/xau_traderbot_preview.jpg)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![MetaTrader 5](https://img.shields.io/badge/MetaTrader-5-red.svg)](https://www.metatrader5.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-AI-green.svg)](https://xgboost.readthedocs.io/)
[![Gemini LLM](https://img.shields.io/badge/Google-Gemini_2.0_Flash-4285F4.svg)](https://ai.google.dev/)
[![Changelog](https://img.shields.io/badge/Changelog-v3.2.0-orange.svg)](CHANGELOG.md)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

An institutional-grade, capital-preserving autonomous AI trading bot designed for **XAUUSD (Gold)** on **MetaTrader 5**. Features a **Multi-Timeframe Confirmation Gate Engine**, **Dynamic Drawdown Scaling & Circuit Breakers**, **Temporal Self-Attention Market Scorer**, **Purged TimeSeriesSplit XGBoost Model**, **Evidence-Based Self-Learning (live edge vs backtest)**, **Rollover Protection Shield**, and a **Real-Time Web Dashboard** with live TradingView position overlays.

---

## 📑 Table of Contents

- [🌟 Key Features & Innovations](#-key-features--innovations)
  - [⚡ v5.1 Intraday Scalper & Evidence-Based Learning](#-v51-intraday-scalper--evidence-based-learning)
  - [⚡ 1. Execution Pipeline Integrity & Livelock Prevention (v3.2)](#-1-execution-pipeline-integrity--livelock-prevention-v32)
  - [🛡️ 2. Institutional Capital Protection & Resilience Engine (v3.1)](#️-2-institutional-capital-protection--resilience-engine-v31)
  - [🧠 3. Regularized Purged TimeSeriesSplit XGBoost Engine](#-3-regularized-purged-timeseriessplit-xgboost-engine)
  - [🧠 4. Temporal Self-Attention Market Scorer](#-4-temporal-self-attention-market-scorer)
  - [📊 5. Candlestick Physics & Stationarity Engine](#-5-candlestick-physics--stationarity-engine)
  - [🧠 6. Evidence-Based Self-Learning](#-6-evidence-based-self-learning)
  - [🛡️ 7. Pending Order Guardian & Smart Midway Exits](#️-7-pending-order-guardian--smart-midway-exits)
  - [📰 8. Multi-Layer News & Sentiment Deduplication](#-8-multi-layer-news--sentiment-deduplication)
  - [📈 9. Interactive Real-Time Web Dashboard](#-9-interactive-real-time-web-dashboard)
  - [📱 10. Telegram Remote Bot Controller](#-10-telegram-remote-bot-controller)
- [🏗️ System Architecture](#️-system-architecture)
- [📂 Project Structure](#-project-structure)
- [🔑 Credentials & API Setup Guide](#-credentials--api-setup-guide)
  - [1. MetaTrader 5 Account & Terminal](#1-metatrader-5-account--terminal)
  - [2. Google Gemini AI API Key](#2-google-gemini-ai-api-key)
  - [3. Telegram Bot Token & Chat ID](#3-telegram-bot-token--chat-id)
  - [4. Financial News APIs (Optional / Supplementary)](#4-financial-news-apis-optional--supplementary)
  - [5. Web Dashboard Credentials](#5-web-dashboard-credentials)
- [⚡ Installation & Setup Guide](#-installation--setup-guide)
  - [1. Prerequisites](#1-prerequisites)
  - [2. Clone Repository & Install Dependencies](#2-clone-repository--install-dependencies)
  - [3. Configure Environment Variables](#3-configure-environment-variables)
- [🚀 Running the Bot](#-running-the-bot)
  - [🔄 Auto-Start on PC Boot (Background Daemon)](#-auto-start-on-pc-boot-background-daemon)
  - [Start Full Suite (Trading Bot + Web Dashboard + Telegram Bot)](#start-full-suite-trading-bot--web-dashboard--telegram-bot)
  - [Start Trading Bot Only (Headless)](#start-trading-bot-only-headless)
  - [🛑 Managing Background Processes](#-managing-background-processes)
  - [Retrain XGBoost AI Model](#retrain-xgboost-ai-model)
  - [Run Diagnostic System Audit & Automated Tests](#run-diagnostic-system-audit--automated-tests)
  - [🔬 Run Multi-Timeframe Historical Backtests](#-run-multi-timeframe-historical-backtests)
- [📱 Telegram Commands & Controls](#-telegram-commands--controls)
- [❓ Frequently Asked Questions (FAQ)](#-frequently-asked-questions-faq)
- [🛡️ Risk & Safety Disclaimer](#️-risk--safety-disclaimer)
- [📜 License](#-license)

---

## 🌟 Key Features & Innovations

### ⚡ v5.1 Intraday Scalper & Evidence-Based Learning
The trend strategy holds positions for days or weeks by design. v5.1 adds a validated **intraday** strategy, so the bot also trades within the day.

- **Trend-dip scalper** ([strategies/scalping.py](strategies/scalping.py)) runs on M15. When the D1 and H1 trends agree, it fades a sharp short-term move against them: it buys when RSI(2) < 10 in an uptrend and sells when RSI(2) > 90 in a downtrend. Entries are taken 07:00–20:00 UTC. The stop is 2.5×ATR and the target 1.5R, with no breakeven or trail.
- **Never an overnight position**: a scalp is closed after 6 hours at the latest (`max_hold_minutes`) and the bot is flat by 20:00 UTC (`flatten_after_utc`). The live bot and the backtester apply the same time-stop.
- **Backtest** (live decision path, $0.30 spread + slippage, Oct 2024 – Nov 2026): 489 trades, 52% winners, **+0.11R/trade**, PF 1.29, t = 2.5, max drawdown −12R, about 4–5 trades a week.
- **Caveat**: the edge is thinner recently: 2025 +0.14R, 2026 +0.06R. The same rules on M5 were roughly flat. Scalps therefore risk **half** the mode's per-trade risk (`scalping.risk_multiplier: 0.5`), and the learner sizes them down or suspends them if live results fall significantly below +0.10R.
- **Evidence-based learner** (see [section 6](#-6-evidence-based-self-learning)) replaces the old heuristic penalties: it compares each strategy's live R record against its backtest and acts only on statistically significant differences.
- **Fixes**:
  - Partially closed positions now record their full P&L. Only the last exit deal used to be read.
  - Changing mode or risk settings from Telegram no longer strips the comments from `trading_params.yaml`.
  - The Telegram signals screen no longer crashes when a strategy has a setup.

### 📐 v5. Evidence-Driven Trading: Validated Edge, Faithful Backtests, Exposure Caps
v5 re-built the trading core around what the data supports. The new backtester feeds real MT5 history through the bot's actual decision code.

| Strategy | Backtest (costs incl.) | Expectancy | Status |
|---|---|---|---|
| **Trend Pullback** (H4 entry, D1 trend, 3×ATR trail) | 2005–2026, 529 trades | **+0.30R/trade**, PF 1.59, t = 3.6; out-of-sample 2019+: +0.38R | ✅ **enabled** |
| **Scalping v3** (M15 RSI(2) dip in D1+H1 trend, 6 h max) | Oct 2024–Nov 2026, 489 trades | **+0.11R/trade**, PF 1.29, t = 2.5; last 30%: +0.06R | ✅ **enabled** (half risk) |
| Scalping v2 (M5 EMA/MACD/RSI) | Mar–Nov 2026, 685 trades | +0.003R | replaced in v5.1 |
| Day trading (H1) | 2023–2026 | +0.03R (t = 1.1) with gate opened | ⛔ disabled |
| Swing (H4) | 2016–2026 | +0.06R (t = 0.8) with gate opened | ⛔ disabled |

- **Trend Pullback strategy** ([strategies/trend_pullback.py](strategies/trend_pullback.py)) enters when an H4 bar dips to EMA20 and closes back above it, with EMA20 > EMA50, inside a daily uptrend (D1 close > EMA200 and EMA50 > EMA200). Shorts mirror this. The stop is 2×ATR, and a 3×ATR chandelier trail lets winners run. No parameter was optimised: all 27 neighbouring settings were profitable, as were the 2012–15 bear market, longs and shorts. Expect about 25 trades a year, about 40% winners, and some losing years.
- **One decision path** ([strategies/decision.py](strategies/decision.py)) is shared by the live bot and the backtester, so backtest results describe the code that actually trades.
- **Stop-sizing bug fixed.** v4 handed strategies a frame without ATR, so every stop used a hard-coded fallback: $1.50 on scalps, $4 on day trades.
- **Exposure caps.** These cover positions per direction and total open risk at the stops. Same-direction stacking caused about 90% of the historical losses.
- **AI skill gate.** The XGBoost model only votes, penalises or triggers exits once its validation balanced accuracy is ≥ `ai.min_balanced_accuracy` (0.40). The deployed model scores 0.36, close to chance (0.33).
- **Risk per trade** is resized to the measured worst drawdown of −16R: safe 0.5%, moderate 1%, aggressive 1.5%.
- **Lot cap scales with balance** (v5.1.1): `max_lot_per_10k` is 0.02 / 0.03 / 0.04 lots per $10k for safe / moderate / aggressive. Risk % does the sizing, and the cap only catches unusually tight stops.
- **Simultaneous signals** (v5.1.1): when the trend and scalp strategies fire on the same bar, both are executed, trend first.

### 🛡️ 0. Safety Guardian, Secure Dashboard & Execution Integrity (v4.0)
A persisted, account-level safety layer every new trade must pass — and it survives restarts:
- **Kill switch**: `/killswitch on|off` in Telegram, the dashboard API, or simply create `data/KILL_SWITCH`. Blocks all new entries; open positions are still managed.
- **Equity-based daily loss limit**: measured from the day's starting equity *including floating P&L*, locks entries until the next UTC day.
- **Persisted peak-equity drawdown**: halves size at 5 %, suspends entries at 10 % (no longer reset by a restart).
- **Loss-streak circuit breaker**: 3 consecutive losses → 90-minute cool-down (configurable).
- **Market-aware**: weekend / stale-feed detection, configurable rollover window, Friday pre-weekend cut-off.
- **Regime filter enforced**: the regime detector's "don't trade" verdicts (news pause, high-vol chop) are now honoured in every mode.
- **Closed-candle signals**: strategies evaluate completed bars only (no intrabar repainting) and act at most once per bar.
- **Live-price re-anchoring**: SL/TP are shifted to the actual fill price (risk:reward preserved) and entries are skipped if price has already run away from the setup.
- **Broker-exact sizing**: lot size uses MT5's own profit calculator, floors to the volume step, and refuses trades where even the minimum lot would massively exceed the risk budget.
- **Restart-safe trailing stops**: trail only after breakeven, per-strategy ATR, persisted bookkeeping (no repeated partial closes after a restart), broker stop-level aware.
- **Ownership-aware management**: trailing / smart exits / pending-order guardian only touch the bot's own orders (magic number) — your manual trades are left alone.
- **Safer AI retraining**: model fed the timeframe it was trained on, purged validation, atomic model writes, and a promotion gate that never replaces a better model with a worse one.
- **Secure dashboard**: login required (HMAC session cookie, SameSite=Strict), CSRF protection, login rate-limiting, Telegram Mini App requests verified via signed `initData`.
- **Health monitoring**: heartbeat file, `/api/health`, `/health` in Telegram and `python main.py --healthcheck`.

### ⚡ 1. Execution Pipeline Integrity & Livelock Prevention (v3.2)
Engineered to guarantee continuous, deadlock-free execution in all market environments:
- **Proportional Neutral Feed Scaling**: Eliminates mathematical deadlocks when AI prediction is `HOLD` or news sentiment is neutral. Dynamically scales confluence target (from 50.0 to ~42.5), allowing strong technical setups to execute cleanly without artificial stalls.
- **Ranging Regime Directional Neutrality**: Configures `RANGING` market regimes as trend-neutral (`trend_direction = "NEUTRAL"`), enabling two-way oscillating execution (buying support and selling resistance) without false counter-trend vetoes.
- **Lossless Trade Strategy & Regime Attribution**: Guarantees persistence of strategy names and trade context across external MT5 deal synchronizations and trailing stop closures, eliminating misattribution between day trading and scalping.
- **Time-Decay Rehabilitation Engine**: Automatically rehabilitates penalized strategies dormant for >12 hours back towards baseline `1.0` multiplier, preventing permanent learning lockouts.
- **Responsive Multi-Timeframe Trend Gates**: Employs directional ADX and fast EMA20/EMA50 alignment across M5, H1, H4, and D1 to align strategy setup generation with live macro regimes.

### 🛡️ 2. Institutional Capital Protection & Resilience Engine (v3.1)
Built specifically to eliminate catastrophic drawdowns and counter-trend loss streaks on gold:
- **Multi-Timeframe Trend Gates (MTF)**:
  - **M5 Scalping**: Must align with H1 trend (EMA 20 vs EMA 50) and blocks entries during low-volume Asian hours (`vol_intensity < 1.0` during 21:00-07:00 UTC).
  - **H1 Day Trading**: Requires H4 macro trend alignment before entering. Counter-trend pullbacks into falling knives are strictly vetoed.
  - **H4 Swing Trading**: Requires D1 macro trend alignment (D1 EMA 20 vs EMA 50).
- **Dynamic Drawdown Position Halving & Freeze**:
  - **5% Drawdown**: Risk per trade is cut by 50% and max lot size is capped at 50%.
  - **10% Drawdown**: Hard trading freeze blocks all new entries until equity recovers.
- **Loss-Streak Circuit Breakers**:
  - 3 consecutive losses on any strategy triggers an exponential cooldown (`15m -> 30m -> 60m -> 120m`).
  - Asymmetric confidence decay (0.78x multiplier drop on loss, 1.03x recovery on win).
  - 2-hour auto-probation timeout on win-rate suspensions so strategies can re-qualify after market regimes shift.
- **Market Rollover Shield**: Blocks new trade execution between 21:00-22:00 UTC to protect against massive spread spikes.

### 🧠 3. Regularized Purged TimeSeriesSplit XGBoost Engine
- **Anti-Overfitting Regularization**: 300 estimators, `gamma=0.3`, `reg_alpha=0.5`, `reg_lambda=2.0`, `min_child_weight=5`.
- **Purged Cross-Validation**: 5-fold `TimeSeriesSplit` with a 20-bar purge gap to completely eliminate look-ahead data leakage.
- **Uncertainty Margin Gate**: Directional calls require at least a 10% probability margin between top classes, otherwise defaulting safely to `HOLD`.

### 🧠 4. Temporal Self-Attention Market Scorer
Inspired by official MQL5 Algorithmic Trading Neural Network research:
- **Scaled Dot-Product Self-Attention**: Quantifies inter-period query/key relationships across multi-scale rolling feature windows (M1, M5, M15, H1).
- **Attention Concentration Index (ACI)**: Measures weight dispersion to detect regime switches, market compression, and breakout conviction.
- **Dynamic Threshold Adaptation**: Automatically tightens or loosens trade entry confidence requirements based on real-time market entropy.

### 📊 5. Candlestick Physics & Stationarity Engine
Processes 61 normalized features computed on every tick/candle:
- **Anatomy Ratios**: `candle_body_ratio`, `upper_wick_ratio`, `lower_wick_ratio`, and `candle_conviction`.
- **Stationarity Transformation**: Z-score normalized log-returns (`log_return_zscore_20`) preventing non-stationary drift.
- **Volume & Force Metrics**: `volume_intensity` and `effort_result_ratio` to validate institutional liquidity surges.

### 🧠 6. Evidence-Based Self-Learning
The learner ([ai/trade_learner.py](ai/trade_learner.py)) asks one question: *is this strategy performing live the way it did in the backtest?*
- **Live record in R.** Every closed trade is stored as an R-multiple with its direction, session, regime, holding time and excursions (MFE/MAE), in `data/learner_state.json`. When a strategy's `version` changes in the config, its record starts fresh.
- **Compared with the backtest.** Each strategy's `expected_r` is the prior. The live recency-weighted mean is turned into a z-score against it:

  | Status | Condition | Effect |
  |---|---|---|
  | LEARNING | fewer than 10 live trades | no influence |
  | HEALTHY | z > −1.5 | position size `clamp(1 + 0.15·z, 0.5, 1.25)` |
  | UNDERPERFORMING | z ≤ −1.5 | position size `clamp(1 + 0.15·z, 0.5, 1.25)` |
  | SUSPENDED | 30+ trades and t ≤ −2 | suspended for 7 days |
  | PROBATION | after a suspension | minimum size until the strategy proves itself |
- **Context vetoes need evidence.** A direction × session × regime context is blocked only with 20+ trades, a mean below −0.10R and t ≤ −2. A single loss never blocks a setup.
- **Calibrated streak breaker.** A cooldown starts only after a losing streak that has less than a 1% chance at the strategy's own win rate. That is 7 losses in a row for the scalper and 10 for the trend strategy.
- **Exit diagnostics.** The learner reports how many losers were +1R in profit first. It is the evidence to backtest an exit change against; exit rules are never auto-tuned on a handful of trades.
- **Confluence weights** (day/swing only) move when trades where the AI or the news agreed have a measurably different R from trades where they did not.
- See it with `/learning` in Telegram or on the dashboard.

Federated sync still shares anonymised lessons, but other accounts' numbers never change this account's sizing or vetoes.

### 🛡️ 7. Pending Order Guardian & Smart Midway Exits
- **Limit/Stop Order Guardian**: Continuously evaluates pending orders against shifted technical indicators or high-impact news, autonomously canceling obsolete limit orders.
- **Smart Midway Exits**: Monitors active position health, trailing stop loss based on ATR volatility, and exiting early if market sentiment flips sharply against open positions.

### 📰 8. Multi-Layer News & Sentiment Deduplication
- **SHA-256 Canonical Hashing**: Prevents redundant processing of duplicate RSS headlines across sources.
- **Temporal & Normalized Matching**: Strips timestamps, dynamic numbers, and source tags to eliminate repetitive news notifications and sentiment bias.
- **Impact Classification**: Integrates high-impact economic calendar events directly into signal filtering.

### 📈 9. Interactive Real-Time Web Dashboard
- **Live TradingView Position Overlay**: View real-time XAUUSD price action with interactive lines showing open `BUY`/`SELL` entries, Stop Loss, and Take Profit levels.
- **Streaming Metrics**: WebSocket-powered live P&L, balance, equity, win rate, drawdown, and risk meter.
- **Interactive Control Modal**: Quick regime inspection, model barometer score breakdown, and system status toggles.

### 📱 10. Telegram Remote Bot Controller
- **Interactive Keyboards**: Quick menu buttons for status, balance, manual trade triggers, and regime breakdown.
- **Commands**: `/regime`, `/status`, `/balance`, `/closeall`, `/cancelall`, `/help`.
- **Real-Time Push Notifications**: instant trade placement, pending order execution, stop loss hits, and news summary alerts.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Market Data & MT5
        MT5[MetaTrader 5 Terminal] -->|Ticks & OHLCV| DataFetcher[Data Fetcher & Streamer]
        NewsRSS[Economic News RSS Feeds] -->|Raw Headlines| NewsDedup[News Deduplication & SHA-256 Engine]
    end

    subgraph Feature Engineering & Signal Engine
        DataFetcher --> TechEngine[Technical Indicator & Physics Engine]
        TechEngine -->|61 Stationarity Features| AttentionScorer[Temporal Self-Attention Scorer]
        TechEngine -->|Normalized Features| XGBoost[XGBoost AI Classifier]
        NewsDedup --> GeminiNews[Gemini Sentiment Analyzer]
        
        AttentionScorer --> Aggregator[Signal Aggregator]
        XGBoost --> Aggregator
        GeminiNews --> Aggregator
    end

    subgraph Execution & Memory Safety
        Aggregator --> MistakeGuard[Evidence-Based Learner Guard]
        MistakeGuard -->|Approved Signal| OrderExecutor[MT5 Trade Executor]
        OrderExecutor -->|Open Trades / Pending Orders| OrderGuardian[Pending Guardian & Smart Exits]
        OrderGuardian -->|Cancel / Close| MT5
    end

    subgraph Interface & Monitoring
        OrderExecutor -->|WebSockets| Dashboard[FastAPI Web Dashboard]
        OrderExecutor -->|Alerts| Telegram[Telegram Bot]
    end
```

---

## 📂 Project Structure

```
XAUUSD-AI-Trading-Bot/
├── ai/                        # Machine Learning & Attention Scorer
│   ├── attention_scorer.py    # Temporal Self-Attention & Concentration Index
│   ├── classifier.py          # XGBoost Model Loading & Inference
│   ├── self_learning.py       # Gemini LLM Trade Post-Mortem & Vector DB Memory
│   └── models/                # Saved XGBoost (.json/.pkl) & Scalers
├── analysis/                  # Technical Indicators & Market Physics
│   ├── technical.py           # 61 Stationarity Features & Candlestick Anatomy
│   └── regime_detector.py     # Volatility, Trend & Entropy Regime Detection
├── config/                    # Configuration Files
│   ├── settings.py            # Central System Configuration & Parameters
│   └── .env                   # Environment Variables & API Keys
├── core/                      # Core Trading Engine
│   ├── bot.py                 # Main Trading Bot Orchestrator
│   ├── executor.py            # MT5 Trade Placement, SL/TP & Orders
│   ├── models.py              # Data Models (Signal, Trade, Regime)
│   └── mt5_interface.py       # MetaTrader 5 API Wrapper
├── dashboard/                 # Real-Time Web Interface
│   ├── app.py                 # FastAPI Web Server & API Routes
│   ├── templates/             # HTML Dashboard UI
│   └── static/                # CSS, JavaScript (Chart.js & TradingView)
├── database/                  # SQLite Database Storage
│   └── crud.py                # Trade History, System Logs & Metrics Persistence
├── news/                      # News & Sentiment Engine
│   ├── fetcher.py             # RSS Economic News Scraper
│   ├── news_utils.py          # SHA-256 Headline Normalization & Deduplication
│   └── analyzer.py            # Gemini Sentiment Analysis
├── notifications/             # Remote Telegram Interface
│   ├── telegram_bot.py        # Telegram Bot Commands & Async Handlers
│   └── keyboards.py           # Interactive Inline Keyboard Menus
├── scripts/                   # Training & Utility Scripts
│   └── train_ai.py            # XGBoost Model Training Script (10,000 candles)
├── audit_full_system.py       # System Diagnostic & End-to-End Verification
├── main.py                    # Application Entry Point
├── README.md                  # Project Documentation
└── requirements.txt           # Python Dependencies
```

---

## 🔑 Credentials & API Setup Guide

This section provides step-by-step instructions and official links to gather all accounts, credentials, and API keys needed to populate `config/.env`.

### 1. MetaTrader 5 Account & Terminal
The bot communicates directly with the desktop MetaTrader 5 terminal via the Python `MetaTrader5` library.

- **Broker Account**:
  - Sign up with a broker supporting MetaTrader 5 and XAUUSD trading (e.g., [Exness](https://www.exness.com/), [IC Markets](https://www.icmarkets.com/), [Tickmill](https://www.tickmill.com/), etc.).
  - Create an **MT5 Demo Account** (recommended for testing) or Live Account.
  - From your broker client portal or confirmation email, locate:
    - **`MT5_LOGIN`**: Your numeric account login (e.g., `12345678`).
    - **`MT5_PASSWORD`**: Trading master password for this account.
    - **`MT5_SERVER`**: The exact server name specified by your broker (e.g., `Exness-MT5Trial6` or `ICMarketsSC-Demo`).
- **Desktop Terminal**:
  - Download and install MetaTrader 5: [MetaTrader 5 Official Download](https://www.metatrader5.com/en/download).
  - Note your executable installation path for **`MT5_PATH`** (defaults to `C:\Program Files\MetaTrader 5\terminal64.exe`).
  - Open MT5, log into your account, and navigate to **Tools -> Options -> Expert Advisors**:
    - Check **"Allow Algo Trading"**.
    - (Optional) Uncheck "Disable Algo Trading when account/profile has been changed".

### 2. Google Gemini AI API Key
Used for news sentiment scoring, trade post-mortem self-learning, and the mistake memory guard.

- **Portal**: [Google AI Studio](https://aistudio.google.com/)
- **Steps**:
  1. Sign in with your Google account.
  2. Click on **"Get API key"** (or navigate to [API Keys](https://aistudio.google.com/app/apikey)).
  3. Click **"Create API key"** and choose or create a Google Cloud project.
  4. Copy the generated key and assign it to **`GEMINI_API_KEY`**.

### 3. Telegram Bot Token & Chat ID
Enables real-time trade signals, performance telemetry, and remote interactive commands (`/status`, `/regime`, `/balance`, `/closeall`).

- **Telegram Bot Token (`TELEGRAM_BOT_TOKEN`)**:
  1. Open Telegram and search for the official [@BotFather](https://t.me/BotFather).
  2. Start a chat and send `/newbot`.
  3. Enter a display name and unique username ending in `bot` (e.g., `MyGoldTradingBot`).
  4. BotFather will provide an API token formatted like `123456789:ABCdefGhIJKlmNoPQRsTUVwxyZ`.
- **Telegram Chat ID (`TELEGRAM_CHAT_ID`)**:
  1. Open your newly created bot in Telegram and click **Start** (or send any text message to it).
  2. To get your numeric user or group Chat ID:
     - Search and start [@userinfobot](https://t.me/userinfobot) or [@IDBot](https://t.me/myidbot), which will reply with your `Id` (e.g., `987654321`).
     - Alternatively, open your browser and visit:  
       `https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getUpdates`  
       Look for `"chat":{"id": 987654321}` in the returned JSON.
  3. Set this ID as **`TELEGRAM_CHAT_ID`**.

### 4. Financial News APIs (Optional / Supplementary)
The bot incorporates economic calendar RSS feeds out-of-the-box. You can optionally add dedicated news API keys for higher coverage:

- **Finnhub (`FINNHUB_API_KEY`)**:
  - Register at [Finnhub.io](https://finnhub.io/).
  - Obtain a free API key from your [Finnhub Dashboard](https://finnhub.io/dashboard).
- **Alpha Vantage (`ALPHA_VANTAGE_API_KEY`)**:
  - Claim a free key at [Alpha Vantage](https://www.alphavantage.co/support/#api-key).

### 5. Web Dashboard Credentials
**Required** — every dashboard page and API call needs a login session. If `DASHBOARD_PASSWORD` is empty a random one-time password is printed to the console at start-up. Use 12+ characters.

- **`DASHBOARD_SECRET_KEY`**: Set a strong random string (e.g., generated with `python -c "import secrets; print(secrets.token_hex(32))"`).
- **`DASHBOARD_USERNAME`**: Default is `admin` (or any custom username).
- **`DASHBOARD_PASSWORD`**: Strong password to log into the web dashboard at `http://127.0.0.1:8080`.

---

## ⚡ Installation & Setup Guide

### 1. Prerequisites
- **Operating System**: Windows 10 / 11 (Required for MetaTrader 5 Python API).
- **Python**: Python 3.10 or higher.
- **MetaTrader 5**: Installed with an active Demo or Live trading account (Exness, IC Markets, etc.). Ensure **"Allow Algo Trading"** is enabled in MT5 `Tools -> Options -> Expert Advisors`.

### 2. Clone Repository & Install Dependencies
```bash
git clone https://github.com/YourUsername/XAUUSD-AI-Trading-Bot.git
cd XAUUSD-AI-Trading-Bot

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `config/.env.example` to `config/.env` and update with the credentials retrieved above:
```bash
copy config\.env.example config\.env
```
Example `.env`:
```env
# MetaTrader 5 Credentials
MT5_LOGIN=12345678
MT5_PASSWORD=YourPasswordHere
MT5_SERVER=Exness-MT5Trial6
MT5_PATH=C:\Program Files\MetaTrader 5\terminal64.exe

# Telegram Bot Integration
TELEGRAM_BOT_TOKEN=123456789:ABCdefGhIJKlmNoPQRsTUVwxyZ
TELEGRAM_CHAT_ID=987654321

# Google Gemini API Key (For Sentiment & Self-Learning Memory)
GEMINI_API_KEY=AIzaSyYourGeminiApiKeyHere

# News APIs (Optional)
FINNHUB_API_KEY=your_finnhub_key_here
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_key_here

# Web Dashboard Security
DASHBOARD_SECRET_KEY=generate_a_random_secret_key_here
DASHBOARD_USERNAME=admin
DASHBOARD_PASSWORD=your_secure_password

# Database (Default local SQLite)
DATABASE_URL=sqlite:///./data/trading_bot.db
```

---

## 🚀 Running the Bot

### 🔄 Auto-Start on PC Boot (Background Daemon)
To configure the bot to automatically start actively trading in the background whenever your PC boots up:
1. Double-click `install_startup_service.bat`.
2. The bot will automatically launch in **Active Trading** mode (live or demo) upon startup and connect to MT5.
3. You can pause, monitor, or stop it anytime using the Telegram remote controller on your phone.

### Start Full Suite (Trading Bot + Web Dashboard + Telegram Bot)
```bash
python main.py --dashboard
```
- **Web Dashboard**: Access at [`http://127.0.0.1:8080`](http://127.0.0.1:8080)
- **Telegram Bot**: Active and responding to chat commands.

### Start Trading Bot Only (Headless)
```bash
python main.py
```

### 🛑 Managing Background Processes
- **Stop Trading Bot Cleanly**: Double-click `stop_bot.bat` (safely terminates only the bot process without affecting any other desktop windows).
- **Toggle MetaTrader 5 Terminal Visibility**: Double-click `toggle_mt5.bat` or send `/show_mt5` / `/hide_mt5` from Telegram to toggle MT5 charts visible or hidden on your desktop.

### Retrain XGBoost AI Model
To fetch fresh historical data from MT5 (timeframe from `ai.timeframe`, default M15) and train the XGBoost classifier on 10,000 candles:
```bash
python scripts/train_ai.py            # only promoted if it beats the deployed model
python scripts/train_ai.py 10000 M15 --force   # replace the deployed model unconditionally
```

### Health Check & Kill Switch
```bash
python main.py --healthcheck   # prints heartbeat + guardian state, exit code 1 if the bot is stale
```
Create an empty file `data/KILL_SWITCH` (or send `/killswitch on` in Telegram) to stop all new entries immediately.

### Run Diagnostic System Audit & Automated Tests
To run the automated test suite verifying trading rules, regime detection, risk management, and security:
```bash
python -m pytest tests/ -v
```
The suite runs fully isolated: it uses a temporary database and config copy and blanks every credential, so it is safe to run while the live bot is trading.

### 🔬 Run Multi-Timeframe Historical Backtests
The v5 engine replays real MT5 history through the live decision code. Each strategy runs on its own timeframe and only sees closed bars. Fills happen at the next bar's open with the spread charged. Results are reported in R, with in-sample and out-of-sample splits:
```bash
# 1. Export candles from the running MT5 terminal (read-only, safe while the bot trades)
python scripts/export_history.py

# 2. Backtest (all strategies, or pick some; --set overrides config in memory only)
python scripts/backtest.py
python scripts/backtest.py --strategies scalping --spread 0.20
python scripts/backtest.py --strategies trend_pullback --mode safe
python scripts/backtest.py --strategies trend_pullback --set trend_pullback.atr_sl_multiplier=2.5
```
Rule of thumb: only enable a strategy whose E[R] is above 0 both in-sample and out-of-sample, with t > 2.

Legacy scripts (single-timeframe, kept for reference):
```bash
# Detailed audit on recent real MT5 market data (M5 & H1 multi-TF)
python scripts/backtest_last_week_detailed.py

# Multi-strategy benchmark comparison
python scripts/run_recent_backtest.py
```

---

## 📱 Telegram Commands & Controls

| Command | Description |
| :--- | :--- |
| `/start` | Launch interactive menu and main dashboard overview |
| `/startbot` · `/stopbot` | Resume / pause automated entries (positions stay managed) |
| `/status` | Account balance, equity, margin and bot state |
| `/positions` | Open positions with per-trade close buttons |
| `/health` | Safety guardian: drawdown, daily loss, loss streak, pauses, market status |
| `/killswitch on\|off` | Block / allow all new entries (persists across restarts) |
| `/signal` | Live signal & confluence breakdown |
| `/regime` | Market regime, volatility and recommended strategies |
| `/mode` | Switch Safe / Moderate / Aggressive profile |
| `/risk`, `/setlot`, `/setrisk` | Position sizing controls |
| `/pnl` · `/trades` · `/news` · `/learning` · `/price` | Reporting |
| `/closeall` | Emergency close all open positions (with confirmation) |
| `/help` | Command reference |

---

## ❓ Frequently Asked Questions (FAQ)

### What is the XAUUSD AI Trading Bot?
The XAUUSD AI Trading Bot is an institutional-grade, quantitative algorithmic trading system engineered for MetaTrader 5. It trades Gold (XAUUSD) using regularized XGBoost classification, temporal self-attention market scoring, and Google Gemini LLM trade post-mortem analysis.

### How does the bot prevent overfitting and look-ahead bias?
The machine learning pipeline implements a 5-fold Purged TimeSeriesSplit with a 20-bar purge buffer between train and test windows, eliminating data leakage from future candles into model predictions.

### How does the system handle high-volatility events and drawdowns on Gold?
The bot enforces multi-layered risk protocols:
- Dynamic drawdown position halving at 5% drawdown and a hard freeze at 10% drawdown.
- Consecutive loss circuit breakers that enforce exponential cooldown intervals (15m to 120m).
- Market rollover shield preventing trade entry between 21:00 and 22:00 UTC when broker spreads widen drastically.

### Can the bot run 24/7 without manual intervention?
Yes. The system runs fully autonomously on a Windows VPS or local machine with direct MetaTrader 5 execution, Telegram notification alerts, and a FastAPI web dashboard for remote telemetry.

---

## 🛡️ Risk & Safety Disclaimer

> [!WARNING]
> Trading Forex and Gold (XAUUSD) involves substantial risk of loss and is not suitable for all investors. Past performance of algorithmic or machine learning models is not indicative of future results. Always test thoroughly on a **Demo Account** before deploying live capital.

---

## 📜 License
This project is licensed under the [MIT License](LICENSE).

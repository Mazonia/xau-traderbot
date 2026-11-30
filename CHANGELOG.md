# 📜 Changelog & Release Notes

All notable changes to the **XAUUSD AI Trading Bot** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [v5.0.0] - 2026-11-30 - Evidence-Driven Trading Core

### 🔎 Why
The live record was 132 trades, a 26.5% win rate and −$5,008:
- 101 trades were same-direction re-entries within an hour. They produced −$4,430.
- 103 trades were taken while the AI said HOLD. They produced −$8,183.
- The AI model's validation accuracy was 34%, against a 46% majority baseline.

There was no way to tell whether any strategy had an edge: the old backtester ran every strategy on one timeframe of synthetic data.

### 🚨 Critical fix
- **Every stop since v4 used a hard-coded fallback ATR.** `generate_signal()` received the raw frame without the `atr` column. The result was $1.50 scalp stops, $4 day-trade stops and $15 swing stops, whatever the volatility. Strategies now compute ATR when the column is missing (`BaseStrategy.atr_of`), and the analysed frame is passed on.

### ✨ New
- `backtesting/engine.py` + `scripts/backtest.py` form a faithful multi-timeframe backtester:
  - Real MT5 history is replayed through the live decision code.
  - It uses closed bars only, fills at the next open, and charges the spread on the correct side.
  - It mirrors the live breakeven, partial, trail and structural-exit rules.
  - It converts broker time to UTC.
  - Results come in R, with in-sample/out-of-sample splits and t-stats.
- `scripts/export_history.py` is a read-only candle export from the running terminal.
- `strategies/decision.py` is the single per-strategy decision path, used by both the bot and the backtester.
- **`trend_pullback` strategy** (H4 entry, D1 trend filter, 2×ATR stop, 3×ATR trail from the first bar): +0.30R per trade over 2005–2026 (529 trades, PF 1.59, t = 3.6), and +0.38R out-of-sample. Its trailing rules are set per strategy (`trailing_stop.per_strategy`), and the H1 structural exit and learner vetoes don't apply to it.
- **Portfolio exposure caps**: `max_positions_per_direction` and `max_total_risk_pct` per mode.
- **AI skill gate**: the model is ignored for entries, penalties and AI exits unless its balanced accuracy is ≥ `ai.min_balanced_accuracy` (0.40).
- Rotated logs are zip-compressed (they reached 60 MB a day).

### ⚙️ Changed defaults
- Scalping, day trading and swing are **disabled**: backtest expectancy is ≈0R after costs. Set `enabled: true` to re-enable any of them.
- Risk per trade is now safe 0.5% / moderate 1% / aggressive 1.5% (was 1.5 / 2.5 / 4), sized to the −16R worst historical drawdown.

### 🧪 Tests
- 16 new tests.
- Fixed a flaky integration test (randomised `hash()` seed) and a leak of the global trade-learner patch.
- 158 tests pass.

---

## [v4.0.0] - 2026-11-28 - Safety Guardian, Secure Dashboard & Execution Integrity

### 🚨 Critical fixes
- **Rollover busy-loop**: during 21:00–22:00 UTC the main loop `continue`d without sleeping, hammering MT5 for an hour and skipping trailing stops / exits / deal sync. Position management now runs every cycle and every cycle sleeps.
- **Regime "do not trade" ignored**: `RegimeAnalysis.should_trade` (news pause, high-volatility chop) was never checked, so pauses did nothing in moderate/aggressive mode. Now enforced.
- **Trailing stop choked swing trades**: the ATR trail (H1) moved a fresh swing stop far inside its initial risk on the first cycle. Trailing now starts after breakeven and uses each strategy's own timeframe ATR.
- **Repeated partial closes after restart**: in-memory bookkeeping made the bot partially close the same position again after every restart. Bookkeeping is persisted and stops already at/beyond entry are recognised.
- **AI timeframe mismatch**: the model is trained on M15 but was fed H1 candles. Predictions now use the training timeframe (stored in model metadata).
- **Retraining killed the live MT5 session**: the scheduled retrain created a second connector and called `mt5.shutdown()` on the process-global session from a worker thread. It now reuses the bot's connector.
- **Dashboard had no authentication**: anyone (or any website, via CSRF) could close positions, place orders or switch modes. Login + CSRF protection added; the Mini App is verified via Telegram `initData`.
- **Telegram photo handler had no authorization** (anyone could burn the Gemini quota) and **fabricated a fake "BUY" chart analysis** when Gemini failed. Both fixed; webapp/voice handlers also authorized.
- **Tests wrote to the live database and rewrote the live config** while the bot was running. The suite is now fully isolated.
- **Learner never rewarded the AI**: weight adaptation looked for `BULL/BEAR` while the classifier emits `BUY/SELL`, so the regime weight drifted upward forever.
- **Fake $0 closes**: externally closed trades without immediate deal history were recorded at entry price with $0 P&L, corrupting stats/learning. Sync now retries until the deal appears.
- **Strategy confluence override wiped on first read** (`BaseStrategy._last_active_mode` started as `None`).
- `/api/price` always failed (`get_symbol_ticker` did not exist); duplicate `close_position` route handlers; duplicate `_retrain_model_task`.

### 🛡️ New
- `core/guardian.py` — persisted Trading Guardian (kill switch, equity daily-loss lock, peak drawdown, loss-streak breaker, deadline-based timed pauses, weekend/stale-feed detection, rollover window, Friday cut-off).
- `core/state_store.py` — atomic, corruption-tolerant JSON state.
- Live-price re-anchoring of SL/TP with an entry-drift guard; broker-exact sizing via `order_calc_profit`; minimum-lot over-risk refusal; floor-to-step rounding.
- Closed-candle signal evaluation and one-attempt-per-bar de-duplication (also stops rejection spam in the DB/logs).
- Position ownership via magic number (`execution.manage_external_positions`).
- R-multiple based smart exits (configurable in `smart_exit`), AI invalidation limited to short-horizon strategies.
- Model promotion gate (balanced accuracy vs deployed model), purged validation, atomic model writes, label leakage fix.
- News fetch exponential backoff (logs had ~90,000 repeated API errors) and no overlapping fetches.
- Telegram `/health`, `/killswitch on|off`, guardian button; dashboard `/api/health`, `/api/killswitch`, login page.
- Heartbeat file + `python main.py --healthcheck`.
- 63 new tests (guardian, trailing, execution, dashboard security, orchestrator, integration cycle, ML pipeline).

---

## [v3.2.0] - 2026-10-29 - Execution Livelock Resolution & Pipeline Integrity Engine

### 🚨 Critical Execution & Strategy Attribution Upgrades
This release resolves real-world execution lockouts that prevented trades from executing during quiet, neutral, or ranging market conditions. It fixes strategy misattribution in position synchronization, eliminates false counter-trend vetoes in ranging markets, introduces proportional threshold scaling for neutral AI/news feeds, and adds time-decay rehabilitation to the self-learning engine.

### 🛡️ Key Improvements & Fixes

#### 1. Proportional Confluence Threshold Scaling for Neutral Feeds
- **Eliminated Mathematical Lockout**: When the AI classifier is in `HOLD` (uncertain) and news sentiment is neutral, the target confluence threshold now dynamically scales down proportionally (from 50.0 to ~42.5). High-conviction technical setups (70%+ setup score) backed by volume and regime alignment can now execute without being penalized by the absence of directional news or AI bias.

#### 2. Ranging Regime Neutrality & Oscillation Allowance
- **Fixed Ranging Vetoes**: Market regimes with ADX < 25 (`MarketRegime.RANGING`) now unequivocally set `trend_direction = "NEUTRAL"`.
- **Two-Way Range Execution**: In ranging markets, oscillating trades (buying support, selling resistance) are recognized as structurally valid and are exempted from counter-trend directional vetoes. Over 370+ false vetoes experienced during ranging conditions are permanently eradicated.

#### 3. Lossless Strategy & Regime Attribution in `sync_positions`
- **Fixed Strategy Misattribution**: Corrected `sync_positions()` in `execution/trade_executor.py` to preserve original strategy, regime, confluence, and sentiment metadata from database records when MT5 positions close externally. Day trading stop-loss hits are no longer erroneously blamed on Scalping.
- **Sanitized Order Comments**: Improved strategy resolution in `close_trade()` to parse pipe-delimited comments cleanly and prevent corrupted strategy keys in `adaptive_weights`.

#### 4. Time-Decay Rehabilitation for Penalized Strategies
- **Prevented Permanent Deadlocks**: Introduced a time-decay mechanism in `TradeLearner`: if a penalized strategy has not experienced losses in >12 hours, its performance multiplier automatically recovers towards baseline `1.0` (mean reversion).
- **Proactive Database Healing**: Added automatic cleanup and sanitization of persisted adaptive weights on boot.

#### 5. Responsive Multi-Timeframe Trend Detection
- **ADX + Fast EMA Directional Movement**: Upgraded higher-timeframe filters in `ScalpingStrategy` (H1), `DayTradingStrategy` (H4), and `SwingTradingStrategy` (D1) to evaluate EMA20 vs EMA50 and directional movement (`+DI` vs `-DI`) instead of lagging 200-bar Golden/Death crosses, ensuring strategies align with macro regimes before generating signals.

#### 6. Comprehensive Automated Test Suite
- Added `tests/test_v3_institutional_fixes.py` verifying ranging neutrality, neutral feed threshold scaling, strategy persistence, and time-decay rehabilitation. All 72 project tests pass.

---

## [v3.1.0] - 2026-10-27 - Institutional Capital Protection & Resilience Engine

### 🚨 Critical Resilience Upgrades & Anti-Drawdown Protections
This release directly tackles real-world trading drawdowns on gold (XAUUSD) by shifting from a high-frequency entry bias to an **institutional capital preservation architecture**. The bot now treats capital defense as the #1 priority, preventing repetitive counter-trend traps, dead-market chop entries, and catastrophic drawdown spirals.

### 🛡️ New Features & Enhancements

#### 1. Multi-Timeframe (MTF) Trend Confirmation Gates
- **M5 Scalping**: Now requires strict H1 higher-timeframe trend alignment (H1 EMA 20 vs EMA 50) and blocks all low-volume entries during the dead Asian market window (21:00–07:00 UTC with `volume_intensity < 1.0`).
- **H1 Day Trading**: Now requires strict H4 macro trend alignment before entering any direction. Counter-trend pullbacks are cleanly vetoed.
- **H4 Swing Trading**: Now requires D1 macro trend alignment (D1 EMA 20 vs EMA 50) to prevent buying into multi-week institutional selloffs.

#### 2. Account Drawdown Dynamic Scaling & Hard Freeze
- **Tier 1 (5% Drawdown)**: If account equity drops 5% below its peak balance, risk per trade is immediately cut in half (0.5x), and maximum lot size is capped at 50% (`effective_max_lot`).
- **Tier 2 (10% Drawdown)**: If account equity drops 10% below peak balance, a hard trading freeze is engaged. All new entries are suspended until manual review or equity recovery.

#### 3. Loss-Streak Circuit Breakers & Cooldowns
- **Exponential Cooldown**: 3 consecutive losses on any individual strategy automatically triggers a timed cooldown (`15m -> 30m -> 60m -> 120m`).
- **Asymmetric Confidence Decay**: Strategy multiplier decays aggressively on loss (0.78x) and rebuilds cautiously on wins (1.03x).
- **Time-Bounded DB Loading**: Trade learner now only evaluates outcomes from the past 24 hours on boot, preventing old historic losses from permanently locking the bot.
- **Auto-Probation Timeout**: Strategies suspended due to low win-rate receive an automatic 2-hour probation window to re-qualify once market conditions rotate.

#### 4. Broker Rollover & Spread Shield
- Automatically pauses all new entries during the high-spread daily rollover window (21:00–22:00 UTC) when broker spreads on XAUUSD widen 5–10x.

#### 5. Machine Learning (XGBoost v2) Regularization & Leakage Elimination
- **Regularization Hyperparameters**: Upgraded to 300 estimators with `gamma=0.3`, `reg_alpha=0.5`, `reg_lambda=2.0`, and `min_child_weight=5` to prevent overfitting noisy financial series.
- **Purged Cross-Validation**: Implemented 5-fold `TimeSeriesSplit` with a 20-bar purge gap to completely eliminate look-ahead information leakage between train and validation sets.
- **Uncertainty Margin Gate**: Directional signals require a minimum 10% probability margin between top predictions, otherwise defaulting safely to `HOLD`.
- **Pure Indicator Features**: Explicitly stripped non-feature columns (`time`, timestamps, raw volumes) to ensure numerical stability and zero runtime type-casting crashes.

#### 6. Scaled Confluence & Volume Confirmation
- **ADX-Scaled Regime Scoring**: Regime contribution scales continuously with trend strength (ADX 40+ awards full 100% conviction, ADX < 25 discounts score).
- **Volume Confirmation Factor**: Signals backed by >1.5x average volume receive a +3.0 point boost, while signals occurring on <0.5x dry volume receive a -2.0 point penalty.
- **Offline Backtest Normalization**: Automatically scales target confluence thresholds when live news sentiment is inactive.

#### 7. Backtester Engine v2
- Added look-ahead-free multi-timeframe candle slicing (`higher_tf_df`) across backtests.
- Direct integration with trained ML classifiers and realistic spread/slippage modeling.

---

## [v3.0.0] - 2026-10-15 - Temporal Self-Attention & LLM Self-Learning

### Added
- Temporal Self-Attention Market Scorer (Scaled dot-product attention across M1, M5, M15, H1).
- Google Gemini LLM trade post-mortem analysis and ChromaDB vector memory.
- Fast, asynchronous FastAPI web dashboard with TradingView charts.
- Telegram remote control interface with interactive inline buttons.
- SHA-256 headline deduplication and economic news impact filtering.

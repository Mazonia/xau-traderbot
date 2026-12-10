# 📜 Changelog & Release Notes

All notable changes to the **XAUUSD AI Trading Bot** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [v5.4.0] - 2026-12-10 - Uptime alerts; YaggaFX lessons tested

### 🔎 Why
- **The bot was offline about half the time.** From 24 Nov to 10 Dec it was down ~155 of ~290 weekday market hours.
  - The Windows event log shows 60 sleeps: 53 from closing the lid or pressing the power button, 4 from a low battery.
  - It also shows 5 hard power losses (battery dead during power cuts).
  - Nothing told the owner, and no strategy earns while the PC sleeps.
- **The YaggaFX VVIP channel audit** found three habits worth testing on the bot's own strategies: 107 signals were replayed on real prices (report: `Desktop/yaggafx_research/YAGGAFX_AUDIT.md`).

### ✨ Added
- `core/uptime_watch.py` sends Telegram alerts:
  - On start-up or after waking from sleep: how long the bot was offline (market hours only) and the weekly total.
  - When the charger is disconnected or the power is cut.
  - When the battery falls to 30% and to 15% while not charging (once per discharge).
  - When the charger is reconnected.
- `entry_filter_veto` in `strategies/decision.py` adds optional per-strategy entry filters:
  - `range_filter_hours` / `range_position_max`: buy only at a "discount", sell only at a "premium".
  - `entry_hours_utc`: session windows.
  - `skip_weekdays`.
  - All are **off**. They run on the same path live and in the backtester.

### 📊 Verdict on the YaggaFX habits (live strategies, full history, costs included)
| Filter | scalping (base +0.11R, 53.9R) | trend_pullback (+0.30R, 159.0R) | trend_pullback_fast (+0.16R, 136.1R) |
|---|---|---|---|
| Discount/premium, 24 h range | +0.03R, 7.0R | +0.33R, 113.5R | +0.14R, 57.4R |
| His session windows | +0.05R, 9.0R | — | +0.21R, 119.6R |
| No Mondays | +0.10R, 41.0R | +0.33R, 164.6R | +0.18R, 141.0R |

- **None is adopted.** The first two filters cut total profit everywhere.
- **Mondays are not losers** (trend_pullback ≈ 0R in both halves; scalping and fast +0.16R). Dropping a weekday on this evidence would be curve-fitting.
- **What did hold up in his signals is already in the bot:** trading with the D1 trend (his with-trend signals +0.39R, the rest ≈ 0) and letting winners run (moving to break-even at TP1 halved his expectancy).

### ✅ Checked
- A replay of 1–10 Dec on MT5 data reproduces the two live trend_pullback losses to within $0.35.
- It shows no setups on any strategy since 3 Dec. The missed scalps on 1–2 Dec fell inside PC sleep / no-internet windows.

### 🧪 Tests
- 14 new tests. 210 pass.

---

## [v5.3.0] - 2026-12-08 - Popular discretionary methods, tested

### 🔎 Why
Two retail methods were requested: **The CoffieFX** ("TCF Strategies" / "TCF Breakdown" playlists, 9 of 11 transcripts read) and **Trades By Sci's ICC** (indication → correction → continuation). Neither publishes statistics; every video shows a hand-picked winner. Both were turned into rules and backtested on the live path before deciding anything.

### ✨ Added (research only — not registered in the live bot)
- `strategies/price_action.py`: fractal swing points, "turning point" level clustering, engulfing / rejection confirmation candles, EMA trend. Shared, closed-bar only, no look-ahead.
- `strategies/sr_retest.py` — TCF: H1 confirmation candle at an H4 level that price has turned at 2+ times, with the D1 trend; stop just past the candle; target the next level.
- `strategies/icc.py` — ICC: H4 break of structure, H1 pullback of at least 38.2% that does not take out the origin, entry on the first H1 close back through the pullback's lower high. Bearish setups run the same code on a price-mirrored frame.
- Both are wired into `scripts/backtest.py` (`--strategies sr_retest,icc`).

### 📊 Verdict (2018-07 → 2026-11, costs included)
- **TCF: no edge in any variant.** Its own "only to the nearest zone, don't be greedy" rule *loses* significantly (E[R] −0.10, t −2.16); without the trend filter it is worse (−0.11, t −2.5).
- **ICC: no edge as taught** (−0.04 to −0.10R with fixed 1.5R/2R/3R targets). It only turns positive with the bot's existing D1 trend filter **and** chandelier trail (+0.12R, t 1.33), which is below the t > 2 bar. Added to the live pair it raises return but lowers return-per-drawdown (0.669 → 0.625–0.658) and profitable months (54% → 48%).
- Neither is enabled. Full tables are in `config/trading_params.yaml`.

### 🧪 Tests
- 11 new tests (`tests/test_price_action_strategies.py`).

---

## [v5.2.0] - 2026-12-08 - Second trend stream

- **Added `trend_pullback_fast`**: the validated `trend_pullback` rules one frame down (H1 entry, H4 trend), at half risk. No parameter was re-tuned. Trade frequency, not edge per trade, was limiting returns.
  - Over the same period (2018-07 → 2026-11): 8.8 → 16.9 R/yr, return/drawdown 0.55 → 0.67, profitable months 37% → 54%.
  - Profitable in 6/6 neighbouring parameter sets. Caveat: its edge is concentrated in recent years (in-sample t 0.84, out-of-sample t 2.89), hence half risk with learner gating.
- 8 new tests (`tests/test_trend_pullback_fast.py`).

---

## [v5.1.2] - 2026-12-01 - Lower CPU use

- **The H4 regime and the AI prediction are now computed once per closed bar, not every 30-second cycle.** Their inputs only change when a bar closes, so the results are identical.
  - The AI prediction was about 90% of each cycle's CPU (~180 ms), even though the model is currently ignored for trading.
  - The cache keys include the news-pause flag and the loaded model, so a news pause or a newly promoted model takes effect immediately.
- **XGBoost training in `SignalClassifier.train` uses 4 threads instead of every core** (`ai.train_n_jobs`).
- 1 new test. 177 tests pass.

---

## [v5.1.1] - 2026-12-01 - Sizing & Simultaneous Signals

### 🐛 Fixes
- **Fixed lot cap was doing the sizing.** In aggressive mode `max_lot_size: 0.1` made a $95k account risk about 0.65% per trend trade instead of the configured 1.5%. A new per-mode `max_lot_per_10k` setting raises the cap with balance:
  - safe 0.02, moderate 0.03, aggressive 0.04 lots per $10k.
  - `max_lot_size` is now the minimum the cap can fall to.
  - The risk % sizes trades again; the cap only binds on unusually tight stops.
  - Drawdown scaling and trade validation use the same cap.
- **Simultaneous signals lost a trade.** An H4 close is also an M15 close. When the trend and scalp strategies fired together, only one was executed. The 2-minute global cooldown then rejected the other and marked its bar as tried, so a trend setup could be lost to a scalp.
  - The bot now executes every approved strategy in the cycle, in priority order: trend first, scalp last.
  - The global cooldown now applies only to repeat fills of the same strategy.
  - Different strategies are still limited by the exposure caps and conflicting-position checks.

### 🧪 Tests
- 3 new tests. 176 tests pass.

---

## [v5.1.0] - 2026-12-01 - Intraday Scalper & Evidence-Based Learning

### 🔎 Why
- The only enabled strategy (`trend_pullback`) holds trades for days or weeks by design, so the bot had no intraday activity.
- The self-learning engine could not tell an edge from bad luck:
  - Each loss cut a strategy's multiplier by 22%, while a win added about 3%×R. Any normal win rate drifted to the floor.
  - A single loss vetoed similar setups afterwards.
  - A win rate under 30% over 10 trades suspended strategies whose normal win rate is 35–40%.

### ✨ Scalping v3: trend-dip scalper (enabled)
- **Rules**: runs on M15. The D1 trend (close and EMA50 vs EMA200) and the H1 trend (EMA50 vs EMA200, close vs EMA50) must agree. It buys when RSI(2) < 10 in an uptrend and sells when RSI(2) > 90 in a downtrend. Entries are taken 07:00–20:00 UTC. The stop is 2.5×ATR(14) and the target 1.5R, with no breakeven, partial close or trail.
- **Time stop**: a scalp is closed after 6 hours (`max_hold_minutes: 360`) and the bot is flat by 20:00 UTC (`flatten_after_utc`). The live bot and the backtester both enforce it.
- **Backtest** (live decision path, $0.30 spread + slippage, Oct 2024 – Nov 2026):
  - 489 trades, 52.4% winners, **+0.11R/trade**, PF 1.29, t = 2.48, max drawdown −12.1R.
  - In-sample +0.13R; most recent 30%: +0.06R, positive but not significant on its own. By year: 2025 +0.14R (t = 2.4), 2026 +0.06R (t = 0.8).
  - Research run: positive in both halves at $0.40 and $0.21 round-trip costs.
  - The same rules on M5 (Mar–Nov 2026) were roughly flat (+0.01 to +0.03R). The edge is real over two years but thinner recently, so the scalper is sized at half risk and the learner checks it against +0.10R.
- **Sizing**: scalps risk half the mode's per-trade risk (`risk_multiplier: 0.5`).
- The v2 M5 scalper (E[R] +0.003 over 685 trades) is replaced. The learner's record for scalping starts fresh (`version: '3'`).
- **Plumbing**:
  - Strategies can receive extra context frames (`CONTEXT_FRAMES`, D1 for the scalper).
  - The bot fetches M15.
  - The scalper is excluded from the H1 structural exit and AI invalidation, since it trades against short-term structure by design.

### 🧠 Evidence-based learner (v4)
- **Live record in R**: each closed trade is stored per strategy with direction, session, regime, holding time and MFE/MAE, in `data/learner_state.json`.
- **Judged against the backtest**: each strategy's live recency-weighted mean is turned into a z-score against its `expected_r`.
  - Size multiplier = `clamp(1 + 0.15·z, 0.5, 1.25)`, applied on top of the regime and strategy multipliers.
  - Below 10 trades the learner has no influence.
  - With 30+ trades and t ≤ −2 the strategy is suspended for 7 days, then trades on probation at minimum size.
- **Context vetoes** need 20+ trades, a mean below −0.10R and t ≤ −2. Single-loss "mistake memory" vetoes are gone.
- **Streak breaker** is calibrated to each strategy's win rate (`expected_win_rate`). It triggers only on a streak with less than a 1% chance.
- **Exit diagnostics**: reports, for example, the share of losers that were +1R first. Exit rules are reported on, never auto-tuned.
- **Confluence weights** move only on measured R differences between trades where the AI or the news agreed and trades where they did not.
- **Lessons** are factual descriptions (R, hold time, excursions, context) plus what the learner did. The canned "rules" are gone.
- Federated data is shown for reference but never changes local sizing or vetoes.
- `learner_gating` is now on for `trend_pullback` too. The learner only acts on significant evidence, so this is safe.
- Telegram `/learning` and the dashboard show live edge vs backtest per strategy.

### 🐛 Fixes
- **Partial-close P&L was lost**: `get_closed_deal_info` returned only the last exit deal, so the TP1 partial's profit never reached the DB, the stats or the learner. Exit deals are now summed (VWAP exit price).
- **Config comments stripped**: switching mode, or changing lot/risk from Telegram, re-dumped `trading_params.yaml`. One-line in-place updates (`update_yaml_scalar`) now keep comments and layout.
- **Telegram signals screen crashed** whenever a strategy had a setup (`TradingSignal.score` does not exist). It also ran the scalper on 100 M5 bars without a D1 trend. It now shows the real scalper and trend-pullback signals on the last closed bar.
- `scripts/backtest.py` crashed printing `≈` on Windows consoles.
- Hold times are measured with the bot's UTC clock. MT5 deal times are broker server time (UTC+2/+3).

### 🧪 Tests
- 22 new tests in `tests/test_v51_scalper_learner.py`. Tests of the removed heuristics were deleted or adapted.
- 173 tests pass. The learner state is isolated in tests (`LEARNER_STATE_FILE`).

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

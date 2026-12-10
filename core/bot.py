"""
Main Bot Orchestrator (v3)

The central event loop that coordinates all components:
Data → Analysis → Strategy → AI → Sentiment → Confluence → Guardian → Execution

v3 highlights
-------------
* Position management (trailing stops, smart exits, deal sync) runs EVERY
  cycle — entry blocks (rollover, news, pause) no longer skip it, and the
  rollover hour no longer turns the loop into a tight busy-loop.
* All entry gates go through one place (``_entry_block_reason``) including the
  persisted ``TradingGuardian`` (kill switch, equity daily loss, drawdown,
  loss-streak breaker, market closed, Friday cut-off) and the regime
  detector's ``should_trade`` flag (previously ignored).
* Signals are computed on CLOSED candles (no repainting) and each strategy
  acts at most once per closed bar.
* The AI model is fed the timeframe it was trained on.
* Smart exits / pending-order guardian / trailing stops only touch
  positions the bot owns (magic number) on the bot's symbol.
* Heartbeat file for the dashboard's /api/health and external watchdogs.
"""

import asyncio
import html
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Optional

from loguru import logger

from analysis.sentiment import SentimentAggregator
from analysis.technical import TechnicalAnalyzer
from ai.price_predictor import PricePredictor
from ai.signal_classifier import SignalClassifier
from config.settings import get_settings, LOGS_DIR, DATA_DIR
from core.guardian import TradingGuardian, active_sessions
from core.mt5_connector import MT5Connector
from core.scheduler import BotScheduler
from core.state_store import StateStore
from core.uptime_watch import UptimeWatch, read_battery
from news.economic_events import EconomicEventsManager
from database import crud
from database.models import init_database
from execution.risk_manager import RiskManager
from execution.trade_executor import TradeExecutor
from execution.trailing_stop import TrailingStopManager, strategy_from_comment
from news.news_fetcher import NewsFetcher
from news.news_analyzer import NewsAnalyzer
from strategies.day_trading import DayTradingStrategy
from strategies.decision import (
    STRATEGY_FRAMES as _STRATEGY_FRAMES,
    context_for,
    evaluate_strategy,
    learner_gating_enabled,
)
from strategies.regime_detector import RegimeDetector
from strategies.scalping import ScalpingStrategy
from strategies.signal_aggregator import SignalAggregator
from strategies.swing_trading import SwingTradingStrategy
from strategies.trend_pullback import TrendPullbackStrategy
from notifications.telegram_bot import TelegramNotifier

HEARTBEAT_FILE = DATA_DIR / "heartbeat.json"

# Entry-block reasons that deserve a one-off Telegram risk alert when they start
_ALERT_KEYWORDS = ("kill switch", "daily equity", "drawdown", "loss-streak")


def _atr_of(df) -> Optional[float]:
    try:
        if df is not None and "atr" in df.columns:
            val = float(df["atr"].iloc[-1])
            if val == val and val > 0:  # not NaN
                return val
    except Exception:
        pass
    return None


class TradingBot:
    """
    Main trading bot orchestrator.

    Manages the trading loop:
    1. Fetch market data from MT5
    2. Analyze with technical indicators
    3. Detect market regime
    4. Run active strategies based on regime (closed bars)
    5. Get AI predictions
    6. Check news sentiment
    7. Calculate confluence score
    8. Pass the account guardian & risk manager
    9. Execute, then manage open positions
    10. Repeat
    """

    def __init__(self, start_paused: bool = False):
        self.settings = get_settings()
        self._running = False
        self._shutdown_event = asyncio.Event()

        # ── Safety layer ─────────────────────────────────────────────────
        self.guardian = TradingGuardian(
            state=StateStore(DATA_DIR / "guardian_state.json"),
            params=self.settings.guardian_params,
            data_dir=DATA_DIR,
        )

        # ── Core Components ──────────────────────────────────────────────
        self.mt5 = MT5Connector()
        self.risk_manager = RiskManager(self.mt5, guardian=self.guardian)
        self.trade_executor = TradeExecutor(self.mt5, self.risk_manager)
        self.trailing_stop = TrailingStopManager.persistent(self.mt5)

        # ── Analysis ─────────────────────────────────────────────────────
        self.technical = TechnicalAnalyzer()
        self.regime_detector = RegimeDetector()
        self.signal_aggregator = SignalAggregator()
        self.sentiment_aggregator = SentimentAggregator()

        # ── Strategies ───────────────────────────────────────────────────
        self.strategies = {
            "scalping": ScalpingStrategy(),
            "day_trading": DayTradingStrategy(),
            "swing_trading": SwingTradingStrategy(),
            "trend_pullback": TrendPullbackStrategy(),
            "trend_pullback_fast": TrendPullbackStrategy("trend_pullback_fast"),
        }

        # ── AI & Self-Learning ───────────────────────────────────────────
        self.price_predictor = PricePredictor()
        self.signal_classifier = SignalClassifier()
        from ai.attention_scorer import AttentionMarketScorer
        self.attention_scorer = AttentionMarketScorer(window=25)
        from ai.trade_learner import trade_learner
        self.trade_learner = trade_learner
        self.risk_manager.trade_learner = self.trade_learner

        # ── News & Macro ─────────────────────────────────────────────────
        self.news_fetcher = NewsFetcher()
        self.news_analyzer = NewsAnalyzer()
        self.economic_events = EconomicEventsManager()
        self.scheduler = BotScheduler()

        # ── Notifications ────────────────────────────────────────────────
        self.telegram = TelegramNotifier(bot_instance=self)
        # Offline-time and battery alerts (the PC sleeping was costing ~half the market hours)
        self.uptime = UptimeWatch(DATA_DIR / "uptime_state.json")

        # ── State ────────────────────────────────────────────────────────
        self._cycle_count = 0
        self._last_news_check: Optional[datetime] = None
        self._last_regime = None
        self._trading_paused = start_paused
        self._last_block_reason: Optional[str] = None
        self._last_market_open: Optional[bool] = None
        self._attempted_bars: dict[str, str] = {}
        # Per-closed-bar caches: the regime (H4) and AI prediction (M15) only
        # change when a new bar closes, but used to be recomputed every 30s.
        self._bar_cache: dict[str, tuple] = {}
        self._retrain_lock = asyncio.Lock()
        self._news_lock = asyncio.Lock()
        self.last_cycle_info: dict = {}

    # ── Logging ──────────────────────────────────────────────────────────

    def _setup_logging(self):
        """Configure loguru logging."""
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8")
        logger.remove()  # Remove default handler

        logger.add(
            sys.stdout,
            format=(
                "<green>{time:HH:mm:ss}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan> | "
                "<level>{message}</level>"
            ),
            level=self.settings.log_level,
            colorize=True,
        )

        logger.add(
            str(LOGS_DIR / "bot_{time:YYYY-MM-DD}.log"),
            rotation="1 day",
            retention="30 days",
            compression="zip",  # daily logs reach 50 MB+; zipped they're ~5%
            level="DEBUG",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function} | {message}",
        )

    # ── Lifecycle ────────────────────────────────────────────────────────

    async def start(self):
        """Start the trading bot."""
        self._setup_logging()

        logger.info("=" * 60)
        logger.info("  XAUUSD AI Trading Bot — Starting Up (v3)")
        logger.info("=" * 60)

        init_database()

        # Start interactive 2-way Telegram polling immediately so bot is responsive
        await self.telegram.start_polling()

        # Connect to MT5 terminal (in a worker thread so Telegram stays responsive)
        mt5_connected = await asyncio.to_thread(self.mt5.connect)
        if not mt5_connected:
            logger.error("Initial MT5 connection failed — continuing and reconnecting in the background")
            await self.telegram.send_bot_status(
                "CONNECTING",
                "⚠️ MetaTrader 5 terminal is offline or loading. The bot keeps retrying in the background "
                "and will start scanning as soon as the terminal is reachable.",
            )

        self.price_predictor.load_model()
        self.signal_classifier.load_model()

        account = self.mt5.get_account_info(auto_reconnect=False) if mt5_connected else None
        if account:
            self.guardian.update_equity(account)
            logger.info(
                f"Account: {account['login']} | "
                f"Balance: ${account['balance']:,.2f} | "
                f"Equity: ${account['equity']:,.2f} | "
                f"Leverage: 1:{account['leverage']}"
            )

        if self.settings.demo_mode:
            logger.warning("⚠️ DEMO MODE flag is set — verify the MT5 account type before trusting results")

        await self._send_startup_status(account)
        await self._uptime_check(startup=True)

        # Background jobs (news, economic calendar, daily report, retraining)
        self.scheduler.add_news_job(
            self._process_news,
            interval_minutes=self.settings.news_params.get("check_interval_minutes", 15),
        )
        self.scheduler.add_economic_events_job(self.economic_events.fetch_upcoming_events, interval_hours=1)
        summary_h, summary_m = self._daily_summary_time()
        self.scheduler.add_daily_summary_job(self._send_daily_summary_task, hour=summary_h, minute=summary_m)
        self.scheduler.add_model_retrain_job(self._retrain_model_task, interval_hours=12)
        self.scheduler.start()

        # Kick off calendar + news immediately so protection is active from cycle 1
        asyncio.create_task(self.economic_events.fetch_upcoming_events())
        asyncio.create_task(self._process_news())

        self._running = True
        try:
            await self._main_loop()
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received")
        except Exception as e:
            logger.critical(f"Bot crashed: {e}")
            raise
        finally:
            await self.stop()

    async def _send_startup_status(self, account: Optional[dict]):
        mode = "DEMO" if self.settings.demo_mode else "LIVE"
        balance_str = f"${account['balance']:,.2f}" if account else "N/A"
        active_profile = self.settings.active_mode.upper()
        profile_emoji = {"SAFE": "🛡️", "MODERATE": "⚖️", "AGGRESSIVE": "⚡"}.get(active_profile, "🎛️")
        mt5_privacy_str = (
            "🙈 Hidden in Background" if getattr(self.settings.mt5, "hide_terminal", True) else "👁️ Visible on Desktop"
        )
        login = account["login"] if account else "N/A"
        server = account.get("server", "") if account else ""
        guard = self.guardian.status(account)
        guard_line = "🛑 KILL SWITCH ENGAGED" if guard["kill_switch"] else "✅ Armed"

        if self._trading_paused:
            status_title = "STANDBY (PC Online — Ready to Start)"
            details = (
                f"🔌 <b>PC Online & Connected to Internet</b>\n\n"
                f"• <b>Account:</b> <code>{login}</code> ({server})\n"
                f"• <b>Balance:</b> <code>{balance_str}</code>\n"
                f"• <b>Active Profile:</b> {profile_emoji} <code>{active_profile}</code>\n"
                f"• <b>MT5 Terminal:</b> {mt5_privacy_str}\n"
                f"• <b>Safety Guardian:</b> {guard_line}\n"
                f"• <b>Trading Engine:</b> 🟡 STANDBY (Ready)\n\n"
                f"<i>Tap <b>🚀 START TRADING BOT</b> below or send <code>/startbot</code> anytime from your phone to start live trading.</i>"
            )
        else:
            status_title = f"RUNNING ({mode})"
            details = (
                f"🟢 <b>Automated Trading Engine Active & Scanning</b>\n\n"
                f"• <b>Account:</b> <code>{login}</code>\n"
                f"• <b>Balance:</b> <code>{balance_str}</code>\n"
                f"• <b>Active Profile:</b> {profile_emoji} <code>{active_profile}</code>\n"
                f"• <b>MT5 Terminal:</b> {mt5_privacy_str}\n"
                f"• <b>Safety Guardian:</b> {guard_line}\n"
                f"• <b>Symbol:</b> <code>{self.settings.symbol}</code>"
            )
        await self.telegram.send_bot_status(status_title, details)

    def _daily_summary_time(self) -> tuple[int, int]:
        raw = str((self.settings.trading_params.get("telegram", {}) or {}).get("daily_summary_time", "21:00"))
        try:
            hh, mm = raw.split(":")[:2]
            return int(hh) % 24, int(mm) % 60
        except Exception:
            return 21, 0

    async def stop(self):
        """Gracefully stop the bot."""
        logger.info("Shutting down...")
        self._running = False
        self._shutdown_event.set()
        try:
            self.scheduler.shutdown()
        except Exception as e:
            logger.debug(f"Scheduler shutdown: {e}")
        await self.telegram.stop_polling()
        self.mt5.disconnect()
        self._write_heartbeat(status="STOPPED")
        logger.info("Bot stopped successfully")

    async def _uptime_check(self, startup: bool = False):
        """Tell the owner about offline gaps and battery trouble. Never raises."""
        try:
            msgs = [self.uptime.on_startup(HEARTBEAT_FILE) if startup else self.uptime.on_cycle(),
                    self.uptime.on_battery(await asyncio.to_thread(read_battery))]
            for m in filter(None, msgs):
                logger.warning(m.replace("\n", " | "))
                await self.telegram.send_message(html.escape(m))
        except Exception as e:
            logger.debug(f"Uptime check failed: {e}")

    # ── Main loop ────────────────────────────────────────────────────────

    async def _main_loop(self):
        """Main trading loop — every cycle always sleeps; errors never spin."""
        loop_interval = max(5, int(self.settings.execution_params.get("loop_interval_seconds", 30)))
        logger.info(f"Main loop started | Check interval: {loop_interval}s")

        while self._running:
            self._cycle_count += 1
            cycle_start = time.time()
            await self._uptime_check()
            try:
                await self._run_cycle()
            except Exception as e:
                logger.exception(f"Error in main loop cycle #{self._cycle_count}: {e}")
                self._write_heartbeat(status="ERROR", extra={"error": str(e)[:200]})

            elapsed = time.time() - cycle_start
            sleep_time = max(1.0, loop_interval - elapsed)
            try:
                await asyncio.wait_for(self._shutdown_event.wait(), timeout=sleep_time)
            except asyncio.TimeoutError:
                pass

    def _fetch_frames(self) -> dict:
        frames = {}
        ai_tf = self.signal_classifier.timeframe
        for tf in dict.fromkeys(["M15", "H1", "H4", "D1", ai_tf]):
            frames[tf] = self.mt5.get_rates(timeframe=tf, count=500)
        return frames

    @staticmethod
    def _closed(df, use_closed: bool):
        """Drop the still-forming candle so signals don't repaint intrabar."""
        if df is None:
            return None
        if use_closed and len(df) > 2:
            return df.iloc[:-1].copy()
        return df.copy()

    async def _run_cycle(self):
        # ── Step 1: Ensure MT5 connection ────────────────────────────────
        if not self.mt5.ensure_connected():
            if self._cycle_count % 10 == 1:
                logger.warning("MT5 disconnected — waiting for reconnect...")
            self._write_heartbeat(status="MT5_OFFLINE")
            return

        now_utc = datetime.now(timezone.utc)
        tick = self.mt5.get_current_tick()
        account = self.mt5.get_account_info()
        self.guardian.update_equity(account)

        # ── Step 2: Market open? (weekend / stale feed) ──────────────────
        market_open, market_msg = self.guardian.is_market_open(tick, now_utc)
        if market_open != self._last_market_open:
            (logger.info if market_open else logger.warning)(f"🕒 Market status: {market_msg}")
            self._last_market_open = market_open
        if not market_open:
            # Nothing can fill while the market is closed — just keep DB in sync occasionally
            if self._cycle_count % 20 == 0:
                await self._sync_and_learn()
            self._write_heartbeat(status="MARKET_CLOSED", extra={"reason": market_msg})
            return

        # ── Step 3: Fetch market data ────────────────────────────────────
        use_closed = bool(self.settings.execution_params.get("use_closed_bars", True))
        frames = self._fetch_frames()
        df_h1_raw = frames.get("H1")
        if df_h1_raw is None:
            logger.warning("Failed to fetch H1 data — syncing positions only this cycle")
            await self._sync_and_learn()
            self._write_heartbeat(status="DATA_UNAVAILABLE")
            return

        closed = {tf: self._closed(df, use_closed) for tf, df in frames.items()}

        # ── Step 4: Market regime (H4) ───────────────────────────────────
        regime = None
        if closed.get("H4") is not None and len(closed["H4"]):
            regime_key = (str(closed["H4"].index[-1]), getattr(self.regime_detector, "_news_pause_active", None))
            regime = self._per_bar(
                "regime", regime_key,
                lambda: self.regime_detector.analyze(self.technical.add_all_indicators(closed["H4"].copy())),
            )
            self._last_regime = regime

        # ── Step 5: AI prediction on the timeframe the model was trained on ──
        ai_df = closed.get(self.signal_classifier.timeframe)
        if ai_df is None:
            ai_df = closed.get("H1")
        if ai_df is not None and len(ai_df):
            ai_key = (str(ai_df.index[-1]), id(getattr(self.signal_classifier, "_model", None)))
            raw_ai = self._per_bar("ai", ai_key, lambda: self.signal_classifier.predict(ai_df))
        else:
            raw_ai = {"direction": "HOLD", "confidence": 0.0}
        if self.signal_classifier.has_skill:
            ai_prediction = dict(raw_ai, validated=True)
        else:
            # Unvalidated model: treated as unavailable (no score, no penalty, no AI exits).
            ai_prediction = None
            if self._cycle_count % 120 == 1:
                logger.info("🤖 AI model below skill threshold — ignored for entries/exits until a better model is promoted")
        ai_info = ai_prediction or {"direction": "HOLD", "confidence": 0.0}

        # ── Step 6: Economic events & sentiment ──────────────────────────
        imminent, ev_name = self.economic_events.is_high_impact_imminent()
        sentiment = self.sentiment_aggregator.get_signal()

        # ATR per strategy timeframe (for trailing stops)
        atr_by_strategy = {}
        for strat in self.strategies:          # research-only frame entries are skipped
            tf = _STRATEGY_FRAMES[strat][0]
            df_tf = closed.get(tf)
            if df_tf is not None:
                df_tf = self.technical.add_atr(df_tf.copy())
                val = _atr_of(df_tf)
                if val:
                    atr_by_strategy[strat] = val
        df_h1_atr = self.technical.add_atr(closed["H1"].copy()) if "atr" not in closed["H1"].columns else closed["H1"]
        h1_atr = _atr_of(df_h1_atr) or 2.0

        # ── Step 7: Entry gating ─────────────────────────────────────────
        block_reason = self._entry_block_reason(account, tick, regime, imminent, ev_name, now_utc)
        await self._report_block_transition(block_reason)

        candidates = []
        if block_reason is None:
            candidates = self._evaluate_candidates(closed, regime, ai_prediction, sentiment, now_utc)

        # ── Step 8: Execute every approved strategy (priority order) ─────
        # An H4 close is also an M15 close, so the trend and scalp strategies
        # can fire on the same cycle. Executing only the "best" one dropped the
        # other's signal for that bar.
        for signal, confluence in candidates:
            self._attempted_bars[signal.strategy] = str(signal.metadata.get("_bar_time", ""))
            risk_modifier = self._risk_modifier(signal.strategy, regime)
            result = None
            if risk_modifier <= 0:
                logger.warning(f"Entry skipped: {signal.strategy} has a zero size multiplier (suspended)")
            else:
                result = self.trade_executor.execute_signal(
                    signal=signal,
                    confluence_score=confluence.total_score,
                    sentiment_score=sentiment.get("score", 0) if sentiment else 0,
                    ai_prediction=ai_info.get("direction", "") if ai_prediction else "N/A",
                    ai_confidence=ai_info.get("confidence", 0),
                    regime=regime.regime.value if regime else "",
                    risk_modifier=risk_modifier,
                )
            if result:
                logger.success(f"🎯 Trade opened: {result}")
                await self.telegram.send_trade_opened(result)

        # ── Step 9: Manage open positions (ALWAYS runs) ──────────────────
        await self._manage_positions(regime, ai_info, atr_by_strategy, imminent, ev_name,
                                     df_h1=df_h1_atr, h1_atr=h1_atr)

        # ── Step 10: Periodic snapshot + heartbeat ───────────────────────
        if self._cycle_count % 100 == 0:
            await self._save_performance_snapshot()

        self.last_cycle_info = {
            "regime": regime.regime.value if regime else None,
            "ai": {"direction": raw_ai.get("direction"), "confidence": round(float(raw_ai.get("confidence", 0) or 0), 3),
                   "validated": bool(ai_prediction)},
            "sentiment": sentiment.get("direction") if sentiment else None,
            "block_reason": block_reason,
            "sessions": active_sessions(now_utc, self.settings.session_config),
        }
        self._write_heartbeat(status="PAUSED" if self._trading_paused else "RUNNING", extra=self.last_cycle_info)

        if self._cycle_count % 10 == 0:
            logger.debug(
                f"Cycle #{self._cycle_count} | Regime: {regime.regime.value if regime else 'N/A'} | "
                f"Sentiment: {sentiment.get('direction', 'N/A') if sentiment else 'N/A'} | "
                f"Entries: {'BLOCKED — ' + block_reason if block_reason else 'open'}"
            )

    def _per_bar(self, name: str, key, compute):
        """Return the cached value for ``name`` while ``key`` (closed-bar time, ...) is unchanged."""
        cache = getattr(self, "_bar_cache", None)
        if cache is None:
            cache = self._bar_cache = {}
        hit = cache.get(name)
        if hit is not None and hit[0] == key:
            return hit[1]
        value = compute()
        cache[name] = (key, value)
        return value

    # ── Entry gate ───────────────────────────────────────────────────────

    def _entry_block_reason(self, account, tick, regime, imminent, ev_name, now_utc) -> Optional[str]:
        if self._trading_paused:
            return "Trading paused (standby)"
        if imminent:
            return f"High-impact economic event imminent: {ev_name}"
        guard = self.guardian.entry_block_reason(
            account=account,
            tick=tick,
            now=now_utc,
            max_daily_loss_pct=self.risk_manager.max_daily_loss_pct,
        )
        if guard:
            return guard
        if regime is not None and not getattr(regime, "should_trade", True):
            why = "; ".join(regime.reasons[-1:]) if getattr(regime, "reasons", None) else regime.regime.value
            return f"Regime filter: {why}"
        return None

    async def _report_block_transition(self, reason: Optional[str]):
        """Log entry-block changes once (not every 30s) and alert on critical ones."""
        if reason == self._last_block_reason:
            return
        prev = self._last_block_reason
        self._last_block_reason = reason
        if reason:
            logger.warning(f"⛔ New entries blocked: {reason}")
            if any(k in reason.lower() for k in _ALERT_KEYWORDS):
                try:
                    await self.telegram.send_risk_alert(f"New entries blocked: {reason}")
                except Exception as e:
                    logger.debug(f"Risk alert send failed: {e}")
        elif prev:
            logger.info(f"✅ Entry gate open again (was: {prev})")

    # ── Strategy evaluation ──────────────────────────────────────────────

    # Lower number = executed first when several strategies fire together:
    # the rarer, higher-expectancy trend setup must never lose its bar to a scalp.
    _PRIORITY = {"trend_pullback": 0, "swing_trading": 1, "day_trading": 2, "scalping": 3}

    def _evaluate_strategies(self, closed: dict, regime, ai_prediction: dict, sentiment, now_utc):
        """Highest-priority approved (signal, confluence), or (None, None)."""
        candidates = self._evaluate_candidates(closed, regime, ai_prediction, sentiment, now_utc)
        return candidates[0] if candidates else (None, None)

    def _evaluate_candidates(self, closed: dict, regime, ai_prediction: dict, sentiment, now_utc) -> list:
        """Every approved (signal, confluence), in execution-priority order."""
        approved_list = []
        allow_counter = bool(self.settings.active_mode_config.get("allow_counter_trend", False))
        regime_name = regime.regime.value if regime else "RANGING"

        for strategy_name, strategy in self.strategies.items():
            tf, htf = _STRATEGY_FRAMES[strategy_name]
            df = closed.get(tf)
            if df is None or len(df) < 60:
                continue

            # Act at most once per closed bar per strategy
            bar_time = str(df.index[-1])
            if self._attempted_bars.get(strategy_name) == bar_time:
                continue

            decision = evaluate_strategy(
                strategy_name, strategy, df, closed.get(htf), regime,
                ai_prediction=ai_prediction, sentiment=sentiment,
                aggregator=self.signal_aggregator, regime_detector=self.regime_detector,
                session_config=self.settings.session_config, allow_counter=allow_counter,
                now_utc=now_utc, attention_scorer=self.attention_scorer,
                context=context_for(strategy_name, closed),
            )
            if decision.reason.startswith("counter-trend"):
                logger.info(f"🚫 Counter-trend signal vetoed: {strategy_name} — {decision.reason}")
            if not decision.should_execute:
                continue
            signal, confluence = decision.signal, decision.confluence
            signal.metadata["_bar_time"] = bar_time

            if not learner_gating_enabled(strategy_name):
                approved, guard_reason, penalty = True, "learner gating off for validated strategy", 0.0
            else:
                approved, guard_reason, penalty = self.trade_learner.screen_prospective_signal(
                    strategy_name=strategy_name,
                    direction=signal.direction.value,
                    confluence_score=confluence.total_score,
                    regime_val=regime_name,
                    sentiment_score=sentiment.get("score", 0) if sentiment else 0.0,
                    now=now_utc,
                )
            if not approved:
                logger.warning(f"🛡️ Signal vetoed by the learner: {guard_reason}")
                self._attempted_bars[strategy_name] = bar_time
                continue

            confluence.effective_score = confluence.total_score - penalty
            approved_list.append((signal, confluence))

        approved_list.sort(key=lambda sc: (self._PRIORITY.get(sc[0].strategy, 9),
                                           -getattr(sc[1], "effective_score", sc[1].total_score)))
        return approved_list

    # ── Position management ──────────────────────────────────────────────

    async def _manage_positions(self, regime, ai_prediction, atr_by_strategy, imminent, ev_name,
                                df_h1=None, h1_atr: float = 2.0):
        try:
            self.trailing_stop.update_all_positions(h1_atr, atr_by_strategy=atr_by_strategy)
        except Exception as e:
            logger.error(f"Trailing stop manager error: {e}")

        try:
            is_managed = getattr(self.mt5, "is_managed", None)
            positions = [p for p in (self.mt5.get_open_positions() or [])
                         if not callable(is_managed) or is_managed(p)]
            self.trade_learner.observe_open_positions(positions)
            await self._enforce_time_exits(positions, datetime.now(timezone.utc))
        except Exception as e:
            logger.error(f"Time-exit / excursion tracking error: {e}")

        if ai_prediction is not None:
            await self._check_smart_midway_exits(
                regime=regime,
                ai_prediction=ai_prediction,
                df_h1=df_h1,
                imminent_event=imminent,
                event_name=ev_name if imminent else "",
            )
            await self._check_pending_orders_validity(
                regime=regime,
                ai_prediction=ai_prediction,
                imminent_event=imminent,
                event_name=ev_name if imminent else "",
                df_h1=df_h1,
            )

        await self._sync_and_learn()

    def _risk_modifier(self, strategy: str, regime) -> float:
        """
        Position-size multiplier for one entry:
        regime modifier x the strategy's configured ``risk_multiplier`` x the
        learner's live-vs-backtest size multiplier (when learner gating is on).
        """
        mod = float(getattr(regime, "position_size_modifier", 1.0) or 1.0) if regime is not None else 1.0
        cfg = self.settings.trading_params.get(strategy, {}) or {}
        try:
            mod *= float(cfg.get("risk_multiplier", 1.0) or 1.0)
        except (TypeError, ValueError):
            pass
        if learner_gating_enabled(strategy):
            try:
                mod *= float(self.trade_learner.get_size_multiplier(strategy))
            except Exception as e:
                logger.debug(f"Learner size multiplier unavailable: {e}")
        return round(max(0.0, mod), 4)

    @staticmethod
    def _parse_hhmm(raw) -> Optional[tuple]:
        if raw in (None, "", False):
            return None
        try:
            hh, mm = str(raw).split(":")[:2]
            return int(hh) % 24, int(mm) % 60
        except Exception:
            return None

    def time_exit_reason(self, strategy: str, opened_at: Optional[datetime], now_utc: datetime) -> Optional[str]:
        """Why a position of ``strategy`` must be closed now (max hold / end-of-day flat), or None."""
        cfg = self.settings.trading_params.get(strategy, {}) or {}
        try:
            max_hold = float(cfg.get("max_hold_minutes", 0) or 0)
        except (TypeError, ValueError):
            max_hold = 0.0
        if max_hold > 0 and opened_at is not None:
            opened = opened_at if opened_at.tzinfo else opened_at.replace(tzinfo=timezone.utc)
            held = (now_utc - opened).total_seconds() / 60.0
            if held >= max_hold:
                return f"max hold {max_hold:.0f} min reached ({held:.0f} min)"
        flat = self._parse_hhmm(cfg.get("flatten_after_utc"))
        if flat is not None and (now_utc.hour, now_utc.minute) >= flat:
            return f"end-of-day flat ({flat[0]:02d}:{flat[1]:02d} UTC)"
        return None

    async def _enforce_time_exits(self, positions: list, now_utc: datetime):
        """Close intraday positions that outlived their strategy's time limits."""
        for pos in positions:
            strat = strategy_from_comment(pos.get("comment", ""))
            cfg = self.settings.trading_params.get(strat, {}) or {}
            if not cfg.get("max_hold_minutes") and not cfg.get("flatten_after_utc"):
                continue
            trade = crud.get_trade_by_ticket(pos["ticket"])
            opened_at = getattr(trade, "opened_at", None) if trade else None
            why = self.time_exit_reason(strat, opened_at, now_utc)
            if not why:
                continue
            logger.info(f"⏱️ Time exit #{pos['ticket']} ({strat}): {why}")
            closed_ok = await asyncio.to_thread(self.trade_executor.close_trade, pos["ticket"], "time_exit")
            if closed_ok:
                await self.telegram.send_trade_closed({
                    "ticket": pos["ticket"],
                    "direction": pos.get("type", ""),
                    "profit": float(pos.get("profit", 0.0) or 0.0) + float(pos.get("swap", 0.0) or 0.0),
                    "entry_price": pos.get("price_open"),
                    "exit_price": pos.get("price_current"),
                    "reason": f"Time exit: {why}",
                })

    async def _sync_and_learn(self):
        closed_trades = self.trade_executor.sync_positions()
        for c_trade in closed_trades:
            try:
                self.trade_learner.on_trade_closed(c_trade)
            except Exception as e:
                logger.error(f"Error running trade learning on #{c_trade.get('ticket')}: {e}")
            await self.telegram.send_trade_closed(c_trade)

    def _position_r_multiple(self, pos: dict, fallback_atr: float) -> float:
        """Floating P&L expressed in multiples of the position's initial risk."""
        entry = float(pos.get("price_open", 0.0))
        price = float(pos.get("price_current", entry))
        is_buy = pos.get("type", "BUY") == "BUY"
        move = (price - entry) if is_buy else (entry - price)
        rec = {}
        try:
            rec = self.trailing_stop._records().get(str(pos.get("ticket")), {})
        except Exception:
            pass
        risk = float(rec.get("risk") or 0.0)
        if risk <= 0:
            sl = float(pos.get("sl") or 0.0)
            on_loss_side = sl and ((sl < entry) if is_buy else (sl > entry))
            risk = abs(entry - sl) if on_loss_side else max(fallback_atr * 1.5, 0.01)
        return move / risk if risk > 0 else 0.0

    async def _check_smart_midway_exits(
        self,
        regime,
        ai_prediction: dict,
        df_h1,
        imminent_event: bool = False,
        event_name: str = "",
    ):
        """
        Smart Midway Exit Guardian (bot-owned positions only).

        1. Imminent high-impact event: lock profit ≥ X R, or cut losers worse than −Y R.
        2. High-conviction AI reversal (configurable strategies only — never swings
           on short-timeframe noise).
        3. Structural break: closed H1 candle breaks the prior bar against the
           position while it is already > N ATR under water.
        """
        cfg = self.settings.trading_params.get("smart_exit", {}) or {}
        if cfg.get("enabled", True) is False:
            return
        ai_conf_threshold = float(cfg.get("ai_invalidation_confidence", 0.75))
        ai_strategies = set(cfg.get("ai_invalidation_strategies", ["scalping", "day_trading"]))
        lock_r = float(cfg.get("pre_event_lock_min_r", 0.3))
        cut_r = float(cfg.get("pre_event_cut_loss_r", 0.5))
        break_atr = float(cfg.get("structural_break_atr", 1.2))
        structural_strategies = set(cfg.get("structural_exit_strategies",
                                            ["scalping", "day_trading", "swing_trading", "unknown"]))

        try:
            positions = self.mt5.get_managed_positions()
            if not positions:
                return

            atr_val = _atr_of(df_h1) or 3.0

            for pos in positions:
                ticket = pos.get("ticket")
                pos_type = pos.get("type", "BUY")
                entry_price = pos.get("price_open", 0.0)
                current_price = pos.get("price_current", 0.0)
                profit = pos.get("profit", 0.0)
                strategy = strategy_from_comment(pos.get("comment", ""))
                r_mult = self._position_r_multiple(pos, atr_val)

                should_exit = False
                exit_reason = ""

                # 1. Imminent high-impact economic shock
                if imminent_event:
                    if r_mult >= lock_r:
                        should_exit, exit_reason = True, f"Pre-Event Risk Lock ({event_name}) at {r_mult:+.2f}R"
                    elif r_mult <= -cut_r:
                        should_exit, exit_reason = True, f"Pre-Event Adverse Cut ({event_name}) at {r_mult:+.2f}R"

                # 2. High-conviction AI reversal (only from a model with proven skill)
                if not should_exit and strategy in ai_strategies and ai_prediction.get("validated"):
                    ai_dir = ai_prediction.get("direction", "")
                    ai_conf = float(ai_prediction.get("confidence", 0.0) or 0.0)
                    if ai_conf >= ai_conf_threshold and (
                        (pos_type == "BUY" and ai_dir == "SELL") or (pos_type == "SELL" and ai_dir == "BUY")
                    ):
                        should_exit, exit_reason = True, f"AI Invalidation: {ai_dir} conviction {ai_conf:.0%}"

                # 3. Structural breakdown on closed H1 bars
                if (not should_exit and strategy in structural_strategies
                        and df_h1 is not None and len(df_h1) > 2 and profit < 0):
                    latest_bar = df_h1.iloc[-1]
                    prev_bar = df_h1.iloc[-2]
                    if pos_type == "BUY" and latest_bar["close"] < prev_bar["low"]:
                        if (entry_price - current_price) > (break_atr * atr_val):
                            should_exit, exit_reason = True, f"Structural Breakdown: lost prior low by {break_atr} ATR"
                    elif pos_type == "SELL" and latest_bar["close"] > prev_bar["high"]:
                        if (current_price - entry_price) > (break_atr * atr_val):
                            should_exit, exit_reason = True, f"Structural Breakdown: broke prior high by {break_atr} ATR"

                if should_exit:
                    logger.warning(
                        f"🛡️ SMART MIDWAY EXIT TRIGGERED | Ticket #{ticket} ({pos_type}) | "
                        f"Reason: {exit_reason} | Floating P&L: ${profit:+.2f}"
                    )
                    success = self.trade_executor.close_trade(ticket, reason=f"smart_midway:{exit_reason[:25]}")
                    if success:
                        try:
                            await self.telegram.send_message(
                                f"🛡️ <b>SMART MIDWAY EXIT EXECUTED</b>\n"
                                f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                                f"• Ticket: <code>#{ticket}</code> ({pos_type})\n"
                                f"• Exit Price: <b>${current_price:,.2f}</b>\n"
                                f"• P&L: <b>{'🟢' if profit >= 0 else '🔴'} ${profit:+,.2f}</b> ({r_mult:+.2f}R)\n"
                                f"• Reason: <i>{exit_reason}</i>\n"
                                f"<i>Early protective closure executed to safeguard capital before full SL hit.</i>"
                            )
                        except Exception as e:
                            logger.error(f"Error sending smart exit Telegram message: {e}")
        except Exception as e:
            logger.error(f"Error in _check_smart_midway_exits: {e}")

    async def _check_pending_orders_validity(
        self,
        regime,
        ai_prediction: dict,
        imminent_event: bool = False,
        event_name: str = "",
        df_h1=None,
    ):
        """
        Autonomous Pending Order Guardian (bot-owned orders only).

        1. Cancels pending orders if a high-impact event is imminent.
        2. Cancels if the AI strongly contradicts the order direction.
        3. Cancels BUY orders during a high-volatility down-cascade (and vice versa).
        4. Cancels stale orders unfilled for > 24 hours.
        """
        try:
            pending_orders = [o for o in self.mt5.get_pending_orders() if self.mt5.is_managed(o)]
            if not pending_orders:
                return

            now_utc = datetime.now(timezone.utc)
            validated = bool(ai_prediction.get("validated"))
            ai_dir = ai_prediction.get("direction", "") if validated else ""
            ai_conf = float(ai_prediction.get("confidence", 0.0) or 0.0) if validated else 0.0

            for ord_data in pending_orders:
                ticket = ord_data.get("ticket")
                ord_type = ord_data.get("type", "")
                target_price = ord_data.get("price", 0.0)
                ord_time = ord_data.get("time")

                should_cancel = False
                cancel_reason = ""

                is_buy_order = "BUY" in ord_type.upper()
                is_sell_order = "SELL" in ord_type.upper()

                if imminent_event:
                    should_cancel, cancel_reason = True, f"Macro Event Protection: {event_name} imminent"

                if is_buy_order and ai_dir == "SELL" and ai_conf >= 0.70:
                    should_cancel, cancel_reason = True, f"AI Invalidation: SELL conviction {ai_conf:.1%}"
                elif is_sell_order and ai_dir == "BUY" and ai_conf >= 0.70:
                    should_cancel, cancel_reason = True, f"AI Invalidation: BUY conviction {ai_conf:.1%}"

                if regime and regime.regime.value == "HIGH_VOLATILITY" and df_h1 is not None and len(df_h1) > 1:
                    last_c = df_h1["close"].iloc[-1]
                    prev_c = df_h1["close"].iloc[-2]
                    if is_buy_order and last_c < prev_c:
                        should_cancel, cancel_reason = True, "Regime Shock: High volatility cascade against limit"
                    elif is_sell_order and last_c > prev_c:
                        should_cancel, cancel_reason = True, "Regime Shock: High volatility squeeze against limit"

                if ord_time:
                    if ord_time.tzinfo is None:
                        ord_time = ord_time.replace(tzinfo=timezone.utc)
                    age_hours = (now_utc - ord_time).total_seconds() / 3600.0
                    if age_hours >= 24.0:
                        should_cancel, cancel_reason = True, f"Order Stale: Unfilled for {age_hours:.1f} hours"

                if should_cancel:
                    logger.warning(
                        f"🛡️ PENDING ORDER GUARDIAN CANCELLED | Order #{ticket} ({ord_type} @ {target_price}) | "
                        f"Reason: {cancel_reason}"
                    )
                    if self.mt5.cancel_order(ticket):
                        try:
                            await self.telegram.send_message(
                                f"🛡️ <b>AUTONOMOUS ORDER CANCELLED</b>\n"
                                f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                                f"• Order: <code>#{ticket}</code> ({ord_type})\n"
                                f"• Target Price: <b>${target_price:,.2f}</b>\n"
                                f"• Reason: <i>{cancel_reason}</i>\n"
                                f"<i>Autonomous guardian cancelled pending order to prevent adverse execution.</i>"
                            )
                        except Exception as e:
                            logger.error(f"Error sending Telegram order cancel alert: {e}")

        except Exception as e:
            logger.error(f"Error in _check_pending_orders_validity: {e}")

    # ── Background jobs ──────────────────────────────────────────────────

    async def _retrain_model_task(self):
        """Periodically retrain the AI model on the bot's own MT5 session (never disconnects it)."""
        if self._retrain_lock.locked():
            logger.info("Model retrain already running — skipping overlapping trigger")
            return
        async with self._retrain_lock:
            try:
                logger.info("🤖 Periodic AI model retrain task triggered...")
                from scripts.train_ai import run_training_pipeline
                metrics = await asyncio.to_thread(
                    run_training_pipeline,
                    timeframe=self.signal_classifier.timeframe,
                    count=10000,
                    connector=self.mt5,
                )
                if isinstance(metrics, dict) and metrics.get("promoted"):
                    self.signal_classifier.load_model()
                    logger.success(
                        f"✅ Retrained model promoted | balanced acc "
                        f"{metrics.get('balanced_accuracy', 0):.2%} (was {metrics.get('deployed_balanced_accuracy')})"
                    )
                else:
                    logger.info("Retrain finished — deployed model kept (new model was not better)")
            except Exception as e:
                logger.error(f"Error in periodic AI model retraining task: {e}")

    async def _process_news(self):
        """Fetch and analyze news with strict deduplication (never runs concurrently)."""
        if self._news_lock.locked():
            return
        async with self._news_lock:
            try:
                articles = await self.news_fetcher.fetch_all_news()
                if not articles:
                    return

                for article in articles[:5]:
                    headline = article.get("headline", "")
                    url = article.get("url", "")

                    if crud.is_news_already_saved(headline, url):
                        logger.debug(f"Skipping already recorded news: {headline[:60]}")
                        continue

                    analysis = await self.news_analyzer.analyze_article(article)

                    self.sentiment_aggregator.add_sentiment(
                        score=analysis["combined_score"],
                        impact_level=analysis["impact_level"],
                        published_at=article.get("published_at"),
                    )

                    crud.save_news_event(
                        source=article.get("source", ""),
                        headline=headline,
                        summary=article.get("summary", ""),
                        url=url,
                        sentiment=analysis["sentiment"],
                        sentiment_score=analysis["combined_score"],
                        finbert_score=analysis["finbert"]["score"],
                        gemini_score=analysis.get("gemini", {}).get("score", 0),
                        gemini_analysis=analysis.get("gemini", {}).get("analysis", ""),
                        impact_level=analysis["impact_level"],
                        published_at=article.get("published_at"),
                    )

                    pub_time = article.get("published_at")
                    is_fresh = True
                    if pub_time:
                        try:
                            if not pub_time.tzinfo:
                                pub_time = pub_time.replace(tzinfo=timezone.utc)
                            age_min = (datetime.now(timezone.utc) - pub_time).total_seconds() / 60
                            is_fresh = age_min <= 30
                        except Exception:
                            pass

                    if analysis["impact_level"] == "HIGH" and is_fresh:
                        logger.warning(f"⚠️ HIGH IMPACT NEWS: {headline[:80]}")
                        pause_minutes = self.settings.news_params.get("high_impact_pause_minutes", 30)
                        # Deadline-based pause: a later headline extends, an earlier timer never cuts it short
                        self.guardian.pause_entries(pause_minutes, f"High-impact news: {headline[:60]}")
                        await self.telegram.send_news_alert(
                            headline=headline,
                            sentiment=analysis["sentiment"],
                            impact=analysis["impact_level"],
                            score=analysis["combined_score"],
                        )
            except Exception as e:
                logger.error(f"News processing error: {e}")

    async def _save_performance_snapshot(self):
        """Save periodic performance metrics."""
        try:
            account = self.mt5.get_account_info()
            if not account:
                return

            stats = crud.get_trade_stats(days=30)
            daily_pnl = crud.get_daily_pnl()

            crud.save_performance_snapshot(
                balance=account["balance"],
                equity=account["equity"],
                daily_pnl=daily_pnl,
                total_pnl=account["profit"],
                total_trades=stats["total_trades"],
                winning_trades=stats["winning_trades"],
                losing_trades=stats["losing_trades"],
                win_rate=stats["win_rate"],
                profit_factor=stats["profit_factor"],
            )
        except Exception as e:
            logger.error(f"Performance snapshot error: {e}")

    async def _send_daily_summary_task(self):
        """Send end-of-day summary to Telegram."""
        try:
            account = self.mt5.get_account_info(auto_reconnect=False)
            balance = account["balance"] if account else 0.0
            daily_pnl = crud.get_daily_pnl()
            stats = crud.get_trade_stats(days=1)
            await self.telegram.send_daily_summary(
                balance=balance,
                daily_pnl=daily_pnl,
                total_trades=stats.get("total_trades", 0),
                winning=stats.get("winning_trades", 0),
                losing=stats.get("losing_trades", 0),
                win_rate=stats.get("win_rate", 0.0),
            )
            logger.info("Daily performance report sent to Telegram")
        except Exception as e:
            logger.error(f"Daily summary task error: {e}")

    # ── Heartbeat ────────────────────────────────────────────────────────

    def _write_heartbeat(self, status: str, extra: Optional[dict] = None):
        """Atomically write a small status file for the dashboard / external watchdogs."""
        try:
            payload = {
                "status": status,
                "cycle": self._cycle_count,
                "time": datetime.now(timezone.utc).isoformat(),
                "pid": os.getpid(),
                "paused": bool(self._trading_paused),
                "mode": self.settings.active_mode,
            }
            if extra:
                payload.update(extra)
            HEARTBEAT_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = HEARTBEAT_FILE.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, default=str)
            os.replace(tmp, HEARTBEAT_FILE)
        except Exception as e:
            logger.debug(f"Heartbeat write failed: {e}")

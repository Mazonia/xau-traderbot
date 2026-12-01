"""
Interactive Telegram Bot — 2-Way Command & Control Center

Features:
1. Real-time Outbound Alerts:
   - Trade entry alerts with inline action buttons (Close Position, Move SL to Breakeven)
   - Trade exit alerts with P&L and duration
   - High-impact news alerts with Gemini sentiment score
   - Daily performance summaries and risk alerts
2. Interactive 2-Way Remote Control:
   - Inline Keyboard Menu (one-tap dashboard control)
   - /start & /menu — Interactive Command Center Dashboard
   - /status — Live balance, equity, margin, running state, current gold spread
   - /positions — Real-time open trades with floating P&L and per-trade close buttons
   - /trades — Recent closed trade history and win rate
   - /pnl — Today's net P&L and performance statistics
   - /news — Live financial news with AI sentiment breakdown
   - /regime — Current market regime (trend vs ranging) and active strategies
   - /price — Real-time XAUUSD Bid, Ask, and Spread ticker
   - /pause & /resume — Remotely toggle automated trading
   - /closeall — Emergency remote kill-switch to flatten all positions
   - /setlot <size> — Adjust default lot size on the fly
   - /setrisk <pct> — Adjust risk % per trade on the fly
   - /help — Command cheatsheet
3. Security:
   - Whitelist authorization guard (rejects unauthorized users)
"""

import asyncio
import html
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from loguru import logger

from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Update,
    WebAppInfo,
)
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)


from config.settings import get_settings
from database import crud


class TelegramNotifier:
    """
    Unified 2-way Telegram bot for automated trading alerts and interactive remote control.
    """

    def __init__(self, bot_instance: Optional[Any] = None):
        self.settings = get_settings()
        self.bot_token = self.settings.telegram.bot_token
        self.chat_id = str(self.settings.telegram.chat_id)
        self.bot_instance = bot_instance

        # Parse authorized chat IDs (supports comma-separated list of IDs)
        raw_chat_id = str(self.settings.telegram.chat_id or "").strip()
        self.authorized_ids: set[str] = {
            cid.strip()
            for cid in raw_chat_id.split(",")
            if cid.strip() and cid.strip() != "0"
        }

        self._app: Optional[Application] = None
        self._is_polling = False
        self._enabled = bool(self.bot_token and self.chat_id and self.chat_id != "0")

        # News alert deduplication cache
        self._sent_news_alert_hashes: set[str] = set()
        self._preload_alerted_news()

        if not self._enabled:
            logger.warning("Telegram bot not configured or chat ID missing — remote control disabled")

    def _preload_alerted_news(self):
        """Preload hashes of recent news from DB so restarts don't re-alert old high-impact items."""
        try:
            from database.models import get_session, NewsEvent
            from news.news_utils import compute_news_hash
            session = get_session()
            try:
                cutoff = datetime.now(timezone.utc) - timedelta(hours=48)
                events = session.query(NewsEvent.headline, NewsEvent.url).filter(
                    NewsEvent.fetched_at >= cutoff
                ).all()
                for h_text, u_text in events:
                    if h_text:
                        self._sent_news_alert_hashes.add(compute_news_hash(h_text, u_text or ""))
            finally:
                session.close()
        except Exception as e:
            logger.debug(f"Could not preload alerted news: {e}")

    def set_bot_instance(self, bot_instance: Any):
        """Link the parent TradingBot instance for live data and control."""
        self.bot_instance = bot_instance

    def _get_mt5(self):
        """Unified resolver for MT5 connector instance."""
        if self.bot_instance and hasattr(self.bot_instance, "mt5"):
            return self.bot_instance.mt5
        from core.mt5_connector import get_mt5_connector
        return get_mt5_connector()

    def _is_authorized(self, update: Update) -> bool:
        """
        Verify message sender matches the authorized Telegram chat or user ID whitelist.
        Rejects unauthorized users with security logging.
        """
        if not self.authorized_ids:
            return False

        sender_chat_id = str(update.effective_chat.id) if update.effective_chat else ""
        sender_user_id = str(update.effective_user.id) if update.effective_user else ""
        username = update.effective_user.username if update.effective_user else "unknown"

        if sender_chat_id in self.authorized_ids or sender_user_id in self.authorized_ids:
            return True

        logger.warning(
            f"⛔ UNAUTHORIZED Telegram access attempt | User: @{username} "
            f"(User ID: {sender_user_id}, Chat ID: {sender_chat_id})"
        )
        return False

    async def _safe_edit_or_reply(self, update: Update, text: str, reply_markup: Any = None, parse_mode: str = "HTML"):
        """Safely edit the current callback message, handling 'Message is not modified' gracefully and falling back to plain text if HTML parsing fails."""
        if update.callback_query:
            try:
                await update.callback_query.edit_message_text(
                    text=text,
                    reply_markup=reply_markup,
                    parse_mode=parse_mode,
                )
                return
            except Exception as e:
                err_str = str(e)
                if "Message is not modified" in err_str:
                    try:
                        await update.callback_query.answer("Already up to date")
                    except Exception:
                        pass
                    return
                # If HTML parsing failed on edit, try plain text
                if "parse entities" in err_str.lower() and parse_mode:
                    try:
                        import re
                        plain = re.sub(r"<[^>]+>", "", text)
                        await update.callback_query.edit_message_text(
                            text=plain,
                            reply_markup=reply_markup,
                        )
                        return
                    except Exception:
                        pass
                logger.debug(f"Could not edit message, falling back to reply: {e}")

        if update.effective_message:
            try:
                await update.effective_message.reply_text(
                    text=text,
                    reply_markup=reply_markup,
                    parse_mode=parse_mode,
                )
                return
            except Exception as e:
                err_str = str(e)
                logger.warning(f"Initial reply failed ({err_str}), attempting fallback...")
                # Try fallback 1: plain text with markup
                try:
                    import re
                    plain = re.sub(r"<[^>]+>", "", text)
                    await update.effective_message.reply_text(
                        text=plain,
                        reply_markup=reply_markup,
                    )
                    return
                except Exception:
                    pass
                # Try fallback 2: plain text without markup (guarantees delivery)
                try:
                    import re
                    plain = re.sub(r"<[^>]+>", "", text)
                    await update.effective_message.reply_text(text=plain)
                    return
                except Exception as e3:
                    logger.error(f"Failed to send reply message even in fallback: {e3}")

    # ── Interactive Keyboards ─────────────────────────────────────────────

    def _get_main_keyboard(self) -> InlineKeyboardMarkup:
        """Create the primary interactive Command Center keyboard."""
        paused = getattr(self.bot_instance, "_trading_paused", False)
        if paused:
            main_action_btn = InlineKeyboardButton("🚀 START TRADING BOT", callback_data="cb_resume")
        else:
            main_action_btn = InlineKeyboardButton("⏹️ STOP TRADING BOT", callback_data="cb_pause")

        curr_mode = self.settings.active_mode.upper()
        mode_icons = {"SAFE": "🛡️", "MODERATE": "⚖️", "AGGRESSIVE": "⚡"}
        icon = mode_icons.get(curr_mode, "🎛️")
        mode_btn = InlineKeyboardButton(f"{icon} Profile Mode: {curr_mode} ⚙️", callback_data="cb_mode_menu")

        # MT5 visibility toggle button
        mt5_vis = False
        try:
            mt5_obj = self._get_mt5()
            if hasattr(mt5_obj, "is_terminal_visible"):
                mt5_vis = mt5_obj.is_terminal_visible()
        except Exception:
            pass
        mt5_btn = InlineKeyboardButton(
            "🙈 Hide MT5 Terminal" if mt5_vis else "👁️ Show MT5 Terminal",
            callback_data="cb_toggle_mt5"
        )

        keyboard = []

        # Optional Mini App button ONLY if a valid https URL is configured (Telegram strictly requires HTTPS)
        custom_twa = getattr(self.settings.telegram, "webapp_url", "").strip()
        if custom_twa and custom_twa.startswith("https://"):
            keyboard.append([
                InlineKeyboardButton("🌐 LAUNCH TELEGRAM MINI APP (TWA)", web_app=WebAppInfo(url=custom_twa)),
            ])

        keyboard.extend([
            [
                main_action_btn,
            ],
            [
                InlineKeyboardButton("📊 Status & Balance", callback_data="cb_status"),
                InlineKeyboardButton("📈 Open Positions", callback_data="cb_positions"),
            ],
            [
                InlineKeyboardButton("💰 P&L Summary", callback_data="cb_pnl"),
                InlineKeyboardButton("📜 Recent Trades", callback_data="cb_trades"),
            ],
            [
                InlineKeyboardButton("📰 News & AI Sentiment", callback_data="cb_news"),
                InlineKeyboardButton("🧠 Market Regime", callback_data="cb_regime"),
            ],
            [
                InlineKeyboardButton("🏷️ Gold Price & Spread", callback_data="cb_price"),
                InlineKeyboardButton("🎓 Self-Learning", callback_data="cb_learning"),
            ],
            [
                InlineKeyboardButton("🎯 Live Signal", callback_data="cb_signal"),
                InlineKeyboardButton("⚙️ Risk Settings", callback_data="cb_risk_menu"),
            ],
            [
                mode_btn,
                mt5_btn,
            ],
            [
                InlineKeyboardButton("🛑 EMERGENCY CLOSE ALL", callback_data="cb_confirm_closeall"),
                InlineKeyboardButton("🔄 Refresh Dashboard", callback_data="cb_menu"),
            ],
            [
                InlineKeyboardButton("🩺 Safety Guardian", callback_data="cb_health"),
                InlineKeyboardButton("📖 Help & Commands", callback_data="cb_help"),
            ],
        ])

        return InlineKeyboardMarkup(keyboard)

    def _sync_mt5_deals_safe(self, days: int = 7):
        """Safely sync recent broker history from MT5 into SQLite."""
        try:
            mt5_obj = self._get_mt5()
            if mt5_obj and mt5_obj.is_connected():
                deals = mt5_obj.get_historical_trades(days=days)
                if deals:
                    crud.sync_mt5_deals(deals)
        except Exception as e:
            logger.debug(f"Silent MT5 history sync check: {e}")

    # ── Command & Callback Handlers ──────────────────────────────────────

    async def _handle_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /start or /menu command."""
        if not self.authorized_ids:
            sender_id = update.effective_chat.id if update.effective_chat else (update.effective_user.id if update.effective_user else "unknown")
            msg = (
                f"⚠️ <b>TELEGRAM BOT SETUP REQUIRED</b>\n\n"
                f"Your Telegram ID is: <code>{sender_id}</code>\n\n"
                f"To authorize this account, add this to your <code>config/.env</code> file:\n"
                f"<code>TELEGRAM_CHAT_ID={sender_id}</code>\n\n"
                f"Then restart the bot to activate remote control."
            )
            await self._safe_edit_or_reply(update, text=msg, parse_mode="HTML")
            return

        if not self._is_authorized(update):
            await self._safe_edit_or_reply(
                update,
                text="⛔ <b>Access Denied</b>\nThis bot is private and restricted to authorized operators.",
                parse_mode="HTML"
            )
            return

        mode = "DEMO" if self.settings.demo_mode else "LIVE"
        active_mode = self.settings.active_mode.upper()
        mode_icons = {"SAFE": "🛡️", "MODERATE": "⚖️", "AGGRESSIVE": "⚡"}
        mode_icon = mode_icons.get(active_mode, "🎛️")

        paused = getattr(self.bot_instance, "_trading_paused", False)
        status_str = "🟡 STANDBY (Trading Off — Ready to Start)" if paused else f"🟢 LIVE TRADING ACTIVE ({mode})"

        mt5_vis = False
        try:
            mt5_obj = self._get_mt5()
            if hasattr(mt5_obj, "is_terminal_visible"):
                mt5_vis = mt5_obj.is_terminal_visible()
        except Exception:
            pass
        mt5_label = "👁️ Visible on Desktop" if mt5_vis else "🙈 Hidden in Background"

        text = (
            f"⚡ <b>XAUUSD AI TRADING BOT — COMMAND CENTER</b> ⚡\n\n"
            f"<b>PC Service:</b> 🔌 Online & Connected\n"
            f"<b>Trading Engine:</b> {status_str}\n"
            f"<b>MT5 Terminal:</b> {mt5_label}\n"
            f"<b>Active Mode:</b> {mode_icon} <code>{active_mode}</code>\n"
            f"<b>Symbol:</b> <code>{self.settings.symbol}</code>\n"
            f"<b>Lot Size:</b> <code>{self.settings.risk_params.get('default_lot_size', 0.02)}</code>\n"
            f"<b>Time:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}\n\n"
            f"<i>Tap below to control trading or toggle MT5 terminal visibility:</i>"
        )
        await self._safe_edit_or_reply(
            update,
            text=text,
            reply_markup=self._get_main_keyboard(),
            parse_mode="HTML",
        )

    async def _handle_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /status command or button."""
        if not self._is_authorized(update):
            return

        self._sync_mt5_deals_safe(days=2)

        account = None
        mt5_obj = self._get_mt5()

        is_conn = mt5_obj.is_connected() if callable(getattr(mt5_obj, "is_connected", None)) else getattr(mt5_obj, "is_connected", False)
        if not is_conn and hasattr(mt5_obj, "connect"):
            is_conn = mt5_obj.connect(max_retries=1, retry_delay=0.1)
        if is_conn:
            account = mt5_obj.get_account_info(auto_reconnect=False)

        paused = getattr(self.bot_instance, "_trading_paused", False)
        state_str = "⏸️ PAUSED" if paused else "🟢 RUNNING"
        mode_str = "DEMO" if self.settings.demo_mode else "LIVE"

        if account:
            bal = float(account.get('balance') or 0.0) if account.get('balance') is not None else 0.0
            eq = float(account.get('equity') or 0.0) if account.get('equity') is not None else 0.0
            prof = float(account.get('profit') or 0.0) if account.get('profit') is not None else 0.0
            margin_level = float(account.get("margin_level") or 0.0) if account.get("margin_level") is not None else 0.0
            free_margin = float(account.get('free_margin') or 0.0) if account.get('free_margin') is not None else 0.0

            balance_str = f"${bal:,.2f}"
            equity_str = f"${eq:,.2f}"
            profit_str = f"${prof:+,.2f}"
            margin_level_str = f"{margin_level:.1f}%" if margin_level else "N/A"
            free_margin_str = f"${free_margin:,.2f}"
        else:
            balance_str = equity_str = profit_str = margin_level_str = free_margin_str = "Unavailable (MT5 Offline)"

        daily_pnl = crud.get_daily_pnl()
        open_trades = crud.get_open_trades()

        msg = (
            f"📊 <b>BOT & ACCOUNT STATUS</b>\n"
            f"{'━' * 28}\n\n"
            f"<b>State:</b> {state_str} ({mode_str})\n"
            f"<b>Account:</b> <code>{self.settings.mt5.login}</code> ({self.settings.mt5.server})\n\n"
            f"💰 <b>Balance:</b> <code>{balance_str}</code>\n"
            f"📈 <b>Equity:</b> <code>{equity_str}</code>\n"
            f"💵 <b>Floating P&L:</b> <code>{profit_str}</code>\n"
            f"📅 <b>Today's Realized P&L:</b> <code>${daily_pnl:+,.2f}</code>\n"
            f"🛡️ <b>Margin Level:</b> <code>{margin_level_str}</code>\n"
            f"🔓 <b>Free Margin:</b> <code>{free_margin_str}</code>\n\n"
            f"<b>Open Positions:</b> {len(open_trades)}\n"
            f"<b>Symbol:</b> <code>{self.settings.symbol}</code>"
        )

        keyboard = InlineKeyboardMarkup([
            [
                InlineKeyboardButton("📈 View Open Positions", callback_data="cb_positions"),
                InlineKeyboardButton("🎯 Live Signal", callback_data="cb_signal"),
            ],
            [
                InlineKeyboardButton("🔄 Refresh Status", callback_data="cb_status"),
                InlineKeyboardButton("🔙 Back to Main Menu", callback_data="cb_menu"),
            ],
        ])

        await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")

    async def _handle_positions(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /positions command or button."""
        if not self._is_authorized(update):
            return

        positions = []
        pending = []
        is_conn = False
        mt5_obj = self._get_mt5()

        is_conn = mt5_obj.is_connected() if callable(getattr(mt5_obj, "is_connected", None)) else getattr(mt5_obj, "is_connected", False)
        if not is_conn and hasattr(mt5_obj, "connect"):
            is_conn = mt5_obj.connect(max_retries=1, retry_delay=0.1)
        if is_conn:
            positions = mt5_obj.get_open_positions(self.settings.symbol, auto_reconnect=False)
            if hasattr(mt5_obj, "get_pending_orders"):
                pending = mt5_obj.get_pending_orders(self.settings.symbol, auto_reconnect=False)

        keyboard_rows = []

        if not is_conn:
            msg = (
                f"📈 <b>OPEN POSITIONS</b>\n"
                f"{'━' * 25}\n\n"
                f"⚠️ <i>MT5 Terminal is currently Offline.</i>\n\n"
                f"Cannot query live positions. Please ensure MetaTrader 5 is launched on your desktop with your Exness account logged in."
            )
        elif not positions and not pending:
            msg = (
                f"📈 <b>OPEN POSITIONS & ORDERS</b>\n"
                f"{'━' * 25}\n\n"
                f"<i>No open positions or pending orders active on {self.settings.symbol}.</i>\n"
                f"The bot is scanning market regimes and waiting for high-confluence entry signals."
            )
        else:
            msg = ""
            if positions:
                msg += f"📈 <b>OPEN POSITIONS ({len(positions)})</b>\n{'━' * 25}\n\n"
                for pos in positions:
                    ticket = pos.get("ticket")
                    direction = pos.get("type", "BUY")
                    volume = pos.get("volume", 0.0)
                    entry = pos.get("price_open", pos.get("open_price", 0.0))
                    current = pos.get("price_current", pos.get("current_price", 0.0))
                    profit = pos.get("profit", 0.0)
                    p_emoji = "🟢" if profit >= 0 else "🔴"
                    dir_emoji = "📈" if direction == "BUY" else "📉"

                    msg += (
                        f"{dir_emoji} <b>Ticket #{ticket}</b> | {direction} {volume} lots\n"
                        f"   • Entry: <code>${entry:,.2f}</code> → Now: <code>${current:,.2f}</code>\n"
                        f"   • P&L: {p_emoji} <code>${profit:+,.2f}</code>\n"
                        f"   • SL: <code>${pos.get('sl', 0.0):,.2f}</code> | TP: <code>${pos.get('tp', 0.0):,.2f}</code>\n\n"
                    )
                    keyboard_rows.append([
                        InlineKeyboardButton(f"❌ Close #{ticket} (${profit:+,.1f})", callback_data=f"cb_close_{ticket}")
                    ])

            if pending:
                msg += f"📌 <b>SCHEDULED PENDING ORDERS ({len(pending)})</b>\n{'━' * 25}\n\n"
                for o in pending:
                    ticket = o.get("ticket")
                    direction = o.get("type", "LIMIT")
                    volume = o.get("volume", 0.01)
                    target_p = o.get("price", 0.0)
                    sl = o.get("sl", 0.0)
                    tp = o.get("tp", 0.0)
                    msg += (
                        f"⏳ <b>Order #{ticket}</b> | {direction} {volume} lots\n"
                        f"   • Trigger Price: <code>${target_p:,.2f}</code>\n"
                        f"   • SL: <code>${sl:,.2f}</code> | TP: <code>${tp:,.2f}</code>\n\n"
                    )
                    keyboard_rows.append([
                        InlineKeyboardButton(f"🗑️ Cancel Order #{ticket}", callback_data=f"cb_cancel_{ticket}")
                    ])

        keyboard_rows.append([
            InlineKeyboardButton("🎯 Live Signal", callback_data="cb_signal"),
            InlineKeyboardButton("🔄 Refresh Positions", callback_data="cb_positions"),
        ])
        keyboard_rows.append([
            InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu"),
        ])

        reply_markup = InlineKeyboardMarkup(keyboard_rows)
        await self._safe_edit_or_reply(update, text=msg, reply_markup=reply_markup, parse_mode="HTML")

    async def _handle_trades(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /trades command or button."""
        if not self._is_authorized(update):
            return

        try:
            # Auto-sync latest deals from MT5 broker history
            self._sync_mt5_deals_safe(days=7)

            # Prioritize completed closed trades for trade log, fallback to all recent trades
            recent_trades = crud.get_recent_trades(limit=7, status="CLOSED")
            if not recent_trades:
                recent_trades = crud.get_recent_trades(limit=7)

            stats = crud.get_trade_stats(days=7)

            if not recent_trades:
                msg = (
                    f"📜 <b>TRADE HISTORY</b>\n"
                    f"{'━' * 25}\n\n"
                    f"<i>No completed trades recorded in the database yet.</i>"
                )
            else:
                msg = (
                    f"📜 <b>RECENT TRADES (Last 7 Days)</b>\n"
                    f"{'━' * 28}\n"
                    f"Win Rate: <b>{stats.get('win_rate', 0.0):.1f}%</b> | Profit Factor: <b>{stats.get('profit_factor', 0.0):.2f}</b>\n\n"
                )
                for t in recent_trades:
                    profit_val = t.profit if t.profit is not None else 0.0
                    p_emoji = "🟢" if profit_val > 0 else ("🔴" if profit_val < 0 else "⚪")
                    entry_val = t.entry_price if t.entry_price is not None else 0.0
                    exit_str = f"${t.exit_price:,.2f}" if t.exit_price is not None else ("OPEN" if t.status == "OPEN" else "N/A")
                    profit_str = f"${profit_val:+,.2f}" if t.status == "CLOSED" else "Floating"

                    msg += (
                        f"{p_emoji} <b>#{t.ticket}</b> {t.order_type} {t.volume} lots\n"
                        f"   Strategy: <i>{t.strategy}</i>\n"
                        f"   In: ${entry_val:,.2f} → Out: {exit_str}\n"
                        f"   Net P&L: <b>{profit_str}</b> ({t.status})\n\n"
                    )

            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("💰 View P&L Stats", callback_data="cb_pnl")],
                [InlineKeyboardButton("🔄 Refresh Trades", callback_data="cb_trades")],
                [InlineKeyboardButton("🔙 Back to Main Menu", callback_data="cb_menu")],
            ])

            await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")
        except Exception as e:
            logger.error(f"Error handling /trades: {e}", exc_info=True)
            await self._safe_edit_or_reply(
                update,
                text=f"⚠️ <b>Error retrieving trade history:</b>\n<code>{e}</code>",
                reply_markup=InlineKeyboardMarkup([
                    [InlineKeyboardButton("🔙 Back to Main Menu", callback_data="cb_menu")]
                ]),
                parse_mode="HTML"
            )

    async def _handle_pnl(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /pnl command or button."""
        if not self._is_authorized(update):
            return

        try:
            # Auto-sync latest deals from MT5 broker history
            self._sync_mt5_deals_safe(days=7)

            daily_pnl = crud.get_daily_pnl()
            stats_7d = crud.get_trade_stats(days=7)
            stats_30d = crud.get_trade_stats(days=30)

            daily_emoji = "🟢" if daily_pnl >= 0 else "🔴"

            msg = (
                f"💰 <b>P&L & PERFORMANCE OVERVIEW</b>\n"
                f"{'━' * 28}\n\n"
                f"{daily_emoji} <b>Today's Realized P&L:</b> <code>${daily_pnl:+,.2f}</code>\n\n"
                f"📅 <b>7-Day Performance:</b>\n"
                f"   • Total Trades: {stats_7d.get('total_trades', 0)}\n"
                f"   • Win Rate: <b>{stats_7d.get('win_rate', 0.0):.1f}%</b>\n"
                f"   • Net Profit: <code>${stats_7d.get('total_profit', 0.0):+,.2f}</code>\n"
                f"   • Profit Factor: {stats_7d.get('profit_factor', 0.0):.2f}\n\n"
                f"📆 <b>30-Day Performance:</b>\n"
                f"   • Total Trades: {stats_30d.get('total_trades', 0)}\n"
                f"   • Win Rate: <b>{stats_30d.get('win_rate', 0.0):.1f}%</b>\n"
                f"   • Net Profit: <code>${stats_30d.get('total_profit', 0.0):+,.2f}</code>\n"
                f"   • Profit Factor: {stats_30d.get('profit_factor', 0.0):.2f}"
            )

            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("📜 View Trade History", callback_data="cb_trades")],
                [InlineKeyboardButton("🔄 Refresh P&L", callback_data="cb_pnl")],
                [InlineKeyboardButton("🔙 Back to Main Menu", callback_data="cb_menu")],
            ])

            await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")
        except Exception as e:
            logger.error(f"Error handling /pnl: {e}", exc_info=True)
            await self._safe_edit_or_reply(
                update,
                text=f"⚠️ <b>Error retrieving P&L stats:</b>\n<code>{e}</code>",
                reply_markup=InlineKeyboardMarkup([
                    [InlineKeyboardButton("🔙 Back to Main Menu", callback_data="cb_menu")]
                ]),
                parse_mode="HTML"
            )

    async def _handle_news(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /news command or button."""
        if not self._is_authorized(update):
            return

        sentiment_score = crud.get_recent_sentiment(hours=24)
        sent_emoji = "📈 BULLISH" if sentiment_score > 0.1 else ("📉 BEARISH" if sentiment_score < -0.1 else "➡️ NEUTRAL")

        ai_model_name = getattr(self.settings.gemini, "model", "Gemini AI")
        msg = (
            f"📰 <b>MARKET NEWS & AI SENTIMENT</b>\n"
            f"{'━' * 28}\n\n"
            f"<b>Composite 24H Sentiment:</b> {sent_emoji} (<code>{sentiment_score:+.2f}</code>)\n"
            f"<b>AI Engine:</b> <code>{ai_model_name}</code> + Bullion Sentiment\n\n"
        )

        # Pull top distinct news events from DB
        session = crud.get_session()
        try:
            from database.models import NewsEvent
            from news.news_utils import normalize_headline
            events = session.query(NewsEvent).order_by(NewsEvent.id.desc()).limit(20).all()
            unique_events = []
            seen_headlines = set()
            for ev in events:
                norm = normalize_headline(ev.headline)
                if norm not in seen_headlines:
                    seen_headlines.add(norm)
                    unique_events.append(ev)
                if len(unique_events) >= 4:
                    break

            if unique_events:
                msg += "<b>Latest Macro Analysis:</b>\n"
                for ev in unique_events:
                    impact_emoji = "🔴" if ev.impact_level == "HIGH" else ("🟡" if ev.impact_level == "MEDIUM" else "🟢")
                    headline_clean = html.escape(ev.headline[:75])
                    source_clean = html.escape(ev.source or "Market")
                    msg += (
                        f"{impact_emoji} <b>{headline_clean}...</b>\n"
                        f"   Sentiment: <b>{ev.sentiment}</b> (<code>{ev.sentiment_score:+.2f}</code>) | Source: <i>{source_clean}</i>\n"
                    )
                    if ev.gemini_analysis:
                        clean_note = html.escape(ev.gemini_analysis[:110])
                        msg += f"   <i>AI Note:</i> {clean_note}...\n\n"
                    else:
                        msg += "\n"
            else:
                msg += "<i>No news cached yet. Tap '⚡ Fetch Fresh News' below to load live articles instantly.</i>\n"
        finally:
            session.close()

        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("⚡ Fetch Fresh News Now", callback_data="cb_fetch_fresh_news")],
            [InlineKeyboardButton("🔄 Refresh View", callback_data="cb_news")],
            [InlineKeyboardButton("🔙 Back to Main Menu", callback_data="cb_menu")],
        ])

        await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")

    async def _handle_fetch_fresh_news(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Fetch live news from Finnhub & Alpha Vantage on-demand and update message."""
        if not self._is_authorized(update):
            return

        loading_msg = "⏳ <i>Fetching & analyzing latest market news from Finnhub and Alpha Vantage...</i>"
        await self._safe_edit_or_reply(update, text=loading_msg, parse_mode="HTML")

        try:
            from news.news_fetcher import NewsFetcher
            from news.news_analyzer import NewsAnalyzer

            fetcher = NewsFetcher()
            analyzer = NewsAnalyzer()
            articles = await fetcher.fetch_all_news()

            for article in articles[:5]:
                headline = article.get("headline", "")
                url = article.get("url", "")
                if crud.is_news_already_saved(headline, url):
                    continue
                analysis = await analyzer.analyze_article(article)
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
        except Exception as e:
            logger.error(f"On-demand news fetch failed: {e}")

        # Render updated news
        await self._handle_news(update, context)

    async def _handle_regime(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /regime command or button with real-time on-demand calculation."""
        if not self._is_authorized(update):
            return

        msg = (
            f"🧠 <b>MARKET REGIME & ACTIVE STRATEGIES</b>\n"
            f"{'━' * 28}\n\n"
        )

        regime = None
        if self.bot_instance and hasattr(self.bot_instance, "_last_regime"):
            regime = getattr(self.bot_instance, "_last_regime", None)

        if not regime:
            # Dynamic on-demand regime computation via MT5 H4 candles
            try:
                from core.mt5_connector import MT5Connector
                from strategies.regime_detector import RegimeDetector
                from analysis.technical import TechnicalAnalyzer

                mt5_obj = getattr(self.bot_instance, "mt5", None)
                if not mt5_obj:
                    mt5_obj = MT5Connector()

                if mt5_obj.connect(max_retries=1, retry_delay=0.1):
                    df_h4 = mt5_obj.get_rates(timeframe="H4", count=200, auto_reconnect=False)
                    if df_h4 is not None and not df_h4.empty:
                        ta = TechnicalAnalyzer()
                        df_analyzed = ta.add_all_indicators(df_h4.copy())
                        rd = RegimeDetector()
                        regime = rd.analyze(df_analyzed)
                        if self.bot_instance:
                            setattr(self.bot_instance, "_last_regime", regime)
            except Exception as e:
                logger.warning(f"On-demand regime analysis failed: {e}")

        if regime:
            regime_emoji = "📈" if "BULL" in regime.regime.value else ("📉" if "BEAR" in regime.regime.value else "🔄")
            msg += (
                f"<b>Current Regime:</b> {regime_emoji} <code>{regime.regime.value}</code>\n"
                f"<b>Trend Strength (ADX):</b> <code>{regime.adx_value:.1f}</code>\n"
                f"<b>Volatility Percentile:</b> <code>{regime.volatility_percentile:.1f}% ({regime.volatility_label})</code>\n"
                f"<b>Position Sizing Modifier:</b> <code>{regime.position_size_modifier:.2f}x</code>\n"
                f"<b>Trading Allowed:</b> {'✅ YES' if regime.should_trade else '⏸️ PAUSED'}\n\n"
                f"<b>Active Recommended Strategies:</b>\n"
            )
            for s in regime.recommended_strategies:
                msg += f"   • <code>{s.upper()}</code>\n"

            # Temporal Self-Attention metrics (MetaQuotes Book Ch. 5)
            if self.bot_instance and hasattr(self.bot_instance, "attention_scorer"):
                try:
                    mt5_obj = getattr(self.bot_instance, "mt5", None)
                    if mt5_obj and mt5_obj.is_connected:
                        df_m15 = mt5_obj.get_rates(timeframe="M15", count=25, auto_reconnect=False)
                        if df_m15 is not None and len(df_m15) >= 20:
                            att_prof = self.bot_instance.attention_scorer.compute_attention(df_m15)
                            conc = att_prof.get("concentration", 0.0)
                            anchor = att_prof.get("anchor_type", "PIVOT")
                            msg += (
                                f"\n🧠 <b>Temporal Self-Attention:</b>\n"
                                f"   • Focus Concentration: <code>{conc:.1f}%</code>\n"
                                f"   • Structural Anchor: <code>{anchor}</code>\n"
                            )
                except Exception:
                    pass
        else:
            msg += "<i>MT5 offline or H4 candle data unavailable. Ensure MT5 is running on your desktop.</i>\n"

        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("🔄 Refresh Regime", callback_data="cb_regime")],
            [InlineKeyboardButton("🔙 Back to Main Menu", callback_data="cb_menu")],
        ])

        await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")

    @staticmethod
    def format_learning_message(metrics: dict) -> str:
        """HTML text for /learning: live edge vs backtest per strategy, exits, vetoes, lessons."""
        import html as _html
        labels = {"scalping": "Scalping (M15)", "trend_pullback": "Trend Pullback (H4)",
                  "day_trading": "Day Trading", "swing_trading": "Swing"}
        icons = {"LEARNING": "🧪", "HEALTHY": "✅", "UNDERPERFORMING": "⚠️", "SUSPENDED": "⛔", "PROBATION": "🩺"}
        edge = metrics.get("edge_health", {}) or {}
        msg = (
            "🎓 <b>SELF-LEARNING — LIVE EDGE vs BACKTEST</b>\n"
            f"{'━' * 28}\n\n"
        )
        if not edge:
            msg += "<i>No active strategies with a live record yet.</i>\n\n"
        for name, h in edge.items():
            wr = f"{h['win_rate'] * 100:.0f}%" if h.get("win_rate") is not None else "-"
            msg += (
                f"{icons.get(h.get('status'), '•')} <b>{labels.get(name, name)}</b> — <code>{h.get('status')}</code>\n"
                f"  Trades <code>{h.get('trades', 0)}</code> | win <code>{wr}</code> | "
                f"total <code>{h.get('total_r', 0):+.1f}R</code>\n"
                f"  Avg <code>{h.get('mean_r', 0):+.2f}R</code> vs backtest <code>{h.get('prior_r', 0):+.2f}R</code> "
                f"(z <code>{h.get('z_vs_prior', 0):+.1f}</code>) → size <code>×{h.get('size_multiplier', 1):.2f}</code>\n"
            )
            ex = h.get("exits", {}) or {}
            if ex.get("losers_reached_1r_pct") is not None:
                msg += (f"  Exits: {ex['losers_reached_1r_pct']:.0f}% of losers were +1R first, "
                        f"avg hold {ex.get('avg_hold_min', 0):.0f} min\n")
            if ex.get("note"):
                msg += f"  💡 <i>{_html.escape(ex['note'])}</i>\n"
            if h.get("suspended_until"):
                msg += f"  Suspended until <code>{str(h['suspended_until'])[:16]}</code> UTC\n"
            msg += "\n"

        vetoed = metrics.get("vetoed_contexts", []) or []
        msg += f"<b>Evidence Guard:</b> <code>{len(vetoed)}</code> context(s) vetoed\n"
        for v in vetoed[:3]:
            msg += (f"  • {v['strategy']} {v['direction']} / {v['session']} / {v['regime_family']}: "
                    f"{v['mean_r']:+.2f}R over {v['n']} (t {v['t_stat']:.1f})\n")

        weights = metrics.get("adaptive_weights", {}) or {}
        if weights:
            msg += (f"\n<b>Confluence weights</b> (day/swing only): tech {weights.get('technical', 0):.0f}% · "
                    f"AI {weights.get('ai_prediction', 0):.0f}% · news {weights.get('sentiment', 0):.0f}% · "
                    f"regime {weights.get('regime', 0):.0f}%\n")

        lessons = metrics.get("recent_lessons", []) or []
        if lessons:
            latest = lessons[0]
            msg += (f"\n<b>Latest lesson</b> ({_html.escape(str(latest.get('category', '')))}):\n"
                    f"<i>{_html.escape(str(latest.get('summary', '')))}</i>\n"
                    f"→ {_html.escape(str(latest.get('rule', '')))}\n")
        return msg

    async def _handle_learning(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /learning command or callback button."""
        if not self._is_authorized(update):
            return

        try:
            from ai.trade_learner import trade_learner
            metrics = trade_learner.get_learning_metrics()
        except Exception as e:
            logger.error(f"Error getting learning metrics: {e}")
            metrics = {}

        msg = self.format_learning_message(metrics)

        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("🔄 Refresh Learning", callback_data="cb_learning")],
            [InlineKeyboardButton("🔙 Back to Main Menu", callback_data="cb_menu")],
        ])

        await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")

    async def _handle_price(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /price command or button with live quotes, daily range, and spread analysis."""
        if not self._is_authorized(update):
            return

        mt5_obj = self._get_mt5()
        is_conn = mt5_obj.is_connected() if callable(getattr(mt5_obj, "is_connected", None)) else getattr(mt5_obj, "is_connected", False)
        if not is_conn and hasattr(mt5_obj, "connect"):
            is_conn = mt5_obj.connect(max_retries=1, retry_delay=0.1)

        tick = None
        df_d1 = None
        if is_conn:
            tick = mt5_obj.get_current_tick(self.settings.symbol, auto_reconnect=False)
            try:
                df_d1 = mt5_obj.get_rates(timeframe="D1", count=2, auto_reconnect=False)
            except Exception:
                pass

        if tick:
            bid = tick.get("bid", 0.0)
            ask = tick.get("ask", 0.0)
            spread_pts = tick.get("spread", 0.0)
            spread_cash = (ask - bid) if (ask and bid) else 0.0

            # Compute daily high/low if available
            range_info = ""
            if df_d1 is not None and not df_d1.empty:
                today_bar = df_d1.iloc[-1]
                high = float(today_bar.get("high", 0.0))
                low = float(today_bar.get("low", 0.0))
                open_p = float(today_bar.get("open", 0.0))
                day_range = high - low
                chg = bid - open_p if open_p > 0 else 0.0
                chg_pct = (chg / open_p * 100) if open_p > 0 else 0.0
                chg_emoji = "🟢" if chg >= 0 else "🔴"
                range_info = (
                    f"<b>24H High:</b> <code>${high:,.2f}</code>\n"
                    f"<b>24H Low:</b> <code>${low:,.2f}</code>\n"
                    f"<b>Daily Range:</b> <code>${day_range:.2f}</code> ({day_range * 100:.0f} pts)\n"
                    f"<b>Day Change:</b> {chg_emoji} <code>{chg:+.2f} ({chg_pct:+.2f}%)</code>\n\n"
                )

            spread_status = "🟢 TIGHT" if spread_pts <= 35 else ("🟡 MODERATE" if spread_pts <= 60 else "🔴 WIDE")

            msg = (
                f"🏷️ <b>LIVE {self.settings.symbol} TICKER</b>\n"
                f"{'━' * 28}\n\n"
                f"<b>Bid:</b> <code>${bid:,.2f}</code>\n"
                f"<b>Ask:</b> <code>${ask:,.2f}</code>\n"
                f"<b>Spread:</b> <code>{spread_pts:.1f} pts (${spread_cash:.2f})</code> — {spread_status}\n\n"
                f"{range_info}"
                f"<b>Time:</b> {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}"
            )
        else:
            msg = (
                f"🏷️ <b>{self.settings.symbol} TICKER</b>\n\n"
                f"<i>MT5 terminal offline or market closed for weekend. Ensure MT5 is running on your desktop.</i>"
            )

        keyboard = InlineKeyboardMarkup([
            [
                InlineKeyboardButton("🎯 Live Signal", callback_data="cb_signal"),
                InlineKeyboardButton("🧠 Market Regime", callback_data="cb_regime"),
            ],
            [
                InlineKeyboardButton("🔄 Refresh Price", callback_data="cb_price"),
                InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu"),
            ],
        ])

        await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")

    async def _handle_signal(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /signal command or button: On-demand live confluence & technical breakdown."""
        if not self._is_authorized(update):
            return

        loading_msg = "⏳ <i>Analyzing live market data, indicators, and AI confluence for XAUUSD...</i>"
        await self._safe_edit_or_reply(update, text=loading_msg, parse_mode="HTML")

        try:
            mt5_obj = self._get_mt5()
            is_conn = mt5_obj.is_connected() if callable(getattr(mt5_obj, "is_connected", None)) else getattr(mt5_obj, "is_connected", False)
            if not is_conn and hasattr(mt5_obj, "connect"):
                is_conn = mt5_obj.connect(max_retries=1, retry_delay=0.1)

            if not is_conn:
                await self._safe_edit_or_reply(
                    update,
                    text="⚠️ <b>MT5 Offline:</b> Cannot calculate live signals. Please ensure MetaTrader 5 is running.",
                    reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu")]]),
                    parse_mode="HTML",
                )
                return

            tick = mt5_obj.get_current_tick(self.settings.symbol, auto_reconnect=False)
            curr_price = tick.get("bid", 0.0) if tick else 0.0

            from analysis.technical import TechnicalAnalyzer
            from strategies.regime_detector import RegimeDetector
            from strategies.scalping import ScalpingStrategy
            from strategies.trend_pullback import TrendPullbackStrategy

            ta = TechnicalAnalyzer()
            rd = RegimeDetector()
            now_utc = datetime.now(timezone.utc)

            def _closed(tf: str, count: int = 500):
                df = mt5_obj.get_rates(timeframe=tf, count=count, auto_reconnect=False)
                return df.iloc[:-1].copy() if df is not None and len(df) > 2 else None

            frames = {tf: _closed(tf) for tf in ("M15", "H1", "H4", "D1")}

            scalper = ScalpingStrategy()
            scalper.enabled = True
            scalper.now_utc = now_utc
            scalper.context = {"D1": frames["D1"]}
            trend = TrendPullbackStrategy()
            trend.enabled = True
            trend.now_utc = now_utc

            scalp_sig = scalper.run(frames["M15"], higher_tf_df=frames["H1"]) if frames["M15"] is not None else None
            trend_sig = trend.run(frames["H4"], higher_tf_df=frames["D1"]) if frames["H4"] is not None else None
            regime = rd.analyze(ta.add_all_indicators(frames["H4"].copy())) if frames["H4"] is not None else None

            sentiment_score = crud.get_recent_sentiment(hours=24)
            sent_dir = "BULLISH" if sentiment_score > 0.1 else ("BEARISH" if sentiment_score < -0.1 else "NEUTRAL")
            trading_params = self.settings.trading_params

            def _format_sig(sig, name):
                state = "" if (trading_params.get(name, {}) or {}).get("enabled") else " <i>(disabled)</i>"
                if not sig or not sig.is_actionable:
                    why = html.escape(sig.reasons[-1]) if sig and sig.reasons else "no data"
                    return f"⚪ No setup — {why}{state}"
                dir_emoji = "🟢" if sig.direction.value == "BUY" else "🔴"
                return (f"{dir_emoji} <b>{sig.direction.value}</b> @ <code>{sig.entry_price:.2f}</code> "
                        f"SL <code>{sig.stop_loss:.2f}</code> TP <code>{sig.take_profit:.2f}</code>{state}")

            scalp_text = _format_sig(scalp_sig, "scalping")
            trend_text = _format_sig(trend_sig, "trend_pullback")

            reg_text = regime.regime.value if regime else "UNKNOWN"
            reg_emoji = "📈" if "UP" in reg_text else ("📉" if "DOWN" in reg_text else "🔄")

            context_lines = []
            for sig in (scalp_sig, trend_sig):
                if sig and sig.reasons:
                    context_lines.extend(sig.reasons[:2])
            reasons_block = ""
            if context_lines:
                reasons_block = ("<b>Trend context:</b>\n"
                                 + "\n".join(f"  • {html.escape(r)}" for r in dict.fromkeys(context_lines)) + "\n\n")

            actionable = [(n, s_) for n, s_ in (("Scalp M15", scalp_sig), ("Trend H4", trend_sig))
                          if s_ and s_.is_actionable]
            if actionable:
                n, s_ = actionable[0]
                rec = f"🟢 <b>{s_.direction.value} SETUP</b> ({n}) — the bot acts on it at its next cycle if risk checks pass"
            else:
                rec = "⚪ <b>WAITING</b> — no rule-based setup on the last closed bar"

            msg = (
                f"🎯 <b>LIVE MARKET SIGNALS</b>\n"
                f"{'━' * 28}\n\n"
                f"<b>Pair:</b> <code>{self.settings.symbol}</code> | <b>Price:</b> <code>${curr_price:,.2f}</code>\n"
                f"<b>Profile Mode:</b> <code>{self.settings.active_mode.upper()}</code>\n\n"
                f"<b>Strategy Signals (last closed bar):</b>\n"
                f"  • <b>Scalping (M15):</b> {scalp_text}\n"
                f"  • <b>Trend Pullback (H4):</b> {trend_text}\n\n"
                f"<b>Market Environment:</b>\n"
                f"  • Regime (H4): {reg_emoji} <code>{reg_text}</code>\n"
                f"  • News Sentiment: <code>{sentiment_score:+.2f} ({sent_dir})</code>\n\n"
                f"{reasons_block}"
                f"<b>Recommendation:</b>\n{rec}\n\n"
                f"<b>Time:</b> {now_utc.strftime('%H:%M:%S UTC')}"
            )

            keyboard = InlineKeyboardMarkup([
                [
                    InlineKeyboardButton("📈 View Positions", callback_data="cb_positions"),
                    InlineKeyboardButton("🏷️ Live Ticker", callback_data="cb_price"),
                ],
                [
                    InlineKeyboardButton("🔄 Refresh Signal", callback_data="cb_signal"),
                    InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu"),
                ],
            ])

            await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")

        except Exception as e:
            logger.error(f"Error calculating live signal: {e}", exc_info=True)
            await self._safe_edit_or_reply(
                update,
                text=f"⚠️ <b>Error calculating signal:</b>\n<code>{html.escape(str(e))}</code>",
                reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu")]]),
                parse_mode="HTML",
            )

    async def _handle_pause(self, update: Update, context: Optional[ContextTypes.DEFAULT_TYPE] = None):
        """Pause the trading bot (Switch to Standby mode)."""
        if not self._is_authorized(update):
            return

        if self.bot_instance:
            self.bot_instance._trading_paused = True
            logger.warning("Bot trading paused via Telegram remote control")
            curr_mode = self.settings.active_mode.upper()
            msg = (
                f"⏸️ <b>TRADING ENGINE PAUSED (STANDBY)</b>\n"
                f"{'━' * 28}\n\n"
                f"🟡 <b>Trading is now in STANDBY mode.</b>\n"
                f"• New trades will <b>NOT</b> be opened.\n"
                f"• Existing open positions are still actively managed by trailing stops.\n"
                f"• Active Profile: <code>{curr_mode}</code>\n\n"
                f"<i>Tap <b>🚀 START TRADING BOT</b> below or send <code>/startbot</code> anytime from your phone to start live trading.</i>"
            )
        else:
            msg = "⚠️ Bot instance not linked."

        await self._safe_edit_or_reply(update, text=msg, reply_markup=self._get_main_keyboard(), parse_mode="HTML")

    async def _handle_resume(self, update: Update, context: Optional[ContextTypes.DEFAULT_TYPE] = None):
        """Resume / Start the trading bot."""
        if not self._is_authorized(update):
            return

        if self.bot_instance:
            self.bot_instance._trading_paused = False
            logger.info("Bot trading resumed via Telegram remote control")
            curr_mode = self.settings.active_mode.upper()
            lot = self.settings.risk_params.get("default_lot_size", 0.02)
            msg = (
                f"🚀 <b>TRADING ENGINE ACTIVATED</b>\n"
                f"{'━' * 28}\n\n"
                f"🟢 <b>Automated trading is LIVE & SCANNING!</b>\n"
                f"• Pair: <code>{self.settings.symbol}</code>\n"
                f"• Profile: <code>{curr_mode}</code>\n"
                f"• Default Lot: <code>{lot}</code>\n\n"
                f"The bot is actively evaluating technical indicators, AI predictions, and macro sentiment for high-confluence setups.\n\n"
                f"<i>Tap <b>⏹️ STOP TRADING BOT</b> below or send <code>/stopbot</code> anytime to pause trading.</i>"
            )
        else:
            msg = "⚠️ Bot instance not linked."

        await self._safe_edit_or_reply(update, text=msg, reply_markup=self._get_main_keyboard(), parse_mode="HTML")

    async def _handle_mode(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /mode [safe|moderate|aggressive] or show mode menu."""
        if not self._is_authorized(update):
            return

        if context and context.args:
            target_mode = context.args[0].lower().strip()
            if target_mode in ["safe", "moderate", "aggressive"]:
                await self._set_mode(update, target_mode)
                return

        # No arg or invalid arg: display mode selection menu
        await self._show_mode_menu(update)

    async def _set_mode(self, update: Update, target_mode: str):
        """Apply a new trading mode and notify user."""
        success = self.settings.set_active_mode(target_mode)
        if success:
            # Reset any risk manager overrides so mode defaults take effect
            if self.bot_instance and hasattr(self.bot_instance, "risk_manager"):
                rm = self.bot_instance.risk_manager
                rm._max_risk_pct_override = None
                rm._default_lot_override = None
                rm._max_spread_override = None
                rm._max_concurrent_override = None

            mode_info = self.settings.active_mode_config
            name = mode_info.get("name", target_mode.title())
            desc = mode_info.get("description", "")
            scalp_risk_mult = float((self.settings.trading_params.get("scalping", {}) or {}).get("risk_multiplier", 1.0) or 1.0)
            day_conf = mode_info.get("day_trading_min_confluence", 55)
            risk_pct = mode_info.get("max_risk_per_trade_pct", 2.5)
            spread = mode_info.get("max_spread_points", 70)
            max_trades = mode_info.get("max_concurrent_trades", 4)
            lot = mode_info.get("default_lot_size", 0.02)

            msg = (
                f"✅ <b>TRADING MODE SWITCHED</b>\n\n"
                f"<b>Active Mode:</b> <code>{name}</code>\n"
                f"<i>{desc}</i>\n\n"
                f"<b>Strategies:</b>\n"
                f"  • Scalping (M15, rules-based): risk ×{scalp_risk_mult:g} of the mode's per-trade risk\n"
                f"  • Trend Pullback (H4, rules-based): full per-trade risk\n"
                f"  • Day Trading confluence (if enabled): <code>≥ {day_conf} pts</code>\n\n"
                f"<b>Risk Parameters:</b>\n"
                f"  • Risk Per Trade: <code>{risk_pct}%</code> (Default Lot: <code>{lot}</code>)\n"
                f"  • Max Concurrent Trades: <code>{max_trades}</code>\n"
                f"  • Max Spread: <code>{spread} pts</code>"
            )
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("🎛️ Change Mode", callback_data="cb_mode_menu")],
                [InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu")],
            ])
            await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")
            logger.info(f"Trading mode switched to {target_mode.upper()} via Telegram")
        else:
            await self._safe_edit_or_reply(
                update,
                text="❌ Failed to switch mode. Valid options: <code>safe</code>, <code>moderate</code>, <code>aggressive</code>",
                parse_mode="HTML"
            )

    async def _show_mode_menu(self, update: Update):
        """Display interactive mode selection menu."""
        curr_mode = self.settings.active_mode.lower()
        mode_info = self.settings.active_mode_config
        name = mode_info.get("name", curr_mode.title())
        desc = mode_info.get("description", "")

        msg = (
            f"🎛️ <b>TRADING PROFILE & RISK MODES</b>\n"
            f"{'━' * 28}\n\n"
            f"<b>Current Active Mode:</b> <code>{name}</code>\n"
            f"<i>{desc}</i>\n\n"
            f"Choose a mode below to tune confirmation assurance and trade frequency in real-time:"
        )

        keyboard = InlineKeyboardMarkup([
            [
                InlineKeyboardButton(
                    f"{'🔘' if curr_mode == 'safe' else '⚪'} 🛡️ Safe (Conservative)",
                    callback_data="cb_set_mode_safe"
                ),
            ],
            [
                InlineKeyboardButton(
                    f"{'🔘' if curr_mode == 'moderate' else '⚪'} ⚖️ Moderate (Calculated Risk)",
                    callback_data="cb_set_mode_moderate"
                ),
            ],
            [
                InlineKeyboardButton(
                    f"{'🔘' if curr_mode == 'aggressive' else '⚪'} ⚡ Aggressive (High Frequency)",
                    callback_data="cb_set_mode_aggressive"
                ),
            ],
            [
                InlineKeyboardButton("🔄 Refresh View", callback_data="cb_mode_menu"),
                InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu"),
            ],
        ])

        await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")

    async def _handle_confirm_closeall(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Prompt confirmation for emergency close all."""
        if not self._is_authorized(update):
            return

        mt5_obj = self._get_mt5()
        is_conn = False
        if mt5_obj:
            is_conn = mt5_obj.is_connected() if callable(getattr(mt5_obj, "is_connected", None)) else getattr(mt5_obj, "is_connected", False)
            if not is_conn and hasattr(mt5_obj, "connect"):
                is_conn = mt5_obj.connect(max_retries=1, retry_delay=0.1)

        if not is_conn:
            msg = (
                f"⚠️ <b>CANNOT CLOSE POSITIONS — MT5 OFFLINE</b>\n\n"
                f"MetaTrader 5 terminal is not running or connected.\n"
                f"Please start your MetaTrader 5 terminal first."
            )
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("📊 View Status", callback_data="cb_status")],
                [InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu")],
            ])
            await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")
            return

        msg = (
            f"⚠️ <b>EMERGENCY KILL-SWITCH CONFIRMATION</b> ⚠️\n\n"
            f"Are you sure you want to <b>CLOSE ALL OPEN POSITIONS</b> immediately?\n"
            f"This will execute market close orders on all active trades."
        )

        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("🛑 YES, CLOSE ALL NOW", callback_data="cb_do_closeall")],
            [InlineKeyboardButton("❌ Cancel", callback_data="cb_positions")],
        ])

        await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")

    async def _handle_do_closeall(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Execute emergency close all positions."""
        if not self._is_authorized(update):
            return

        mt5_obj = self._get_mt5()
        is_conn = False
        if mt5_obj:
            is_conn = mt5_obj.is_connected() if callable(getattr(mt5_obj, "is_connected", None)) else getattr(mt5_obj, "is_connected", False)
            if not is_conn and hasattr(mt5_obj, "connect"):
                is_conn = mt5_obj.connect(max_retries=1, retry_delay=0.1)

        if not is_conn:
            msg = (
                f"⚠️ <b>CANNOT CLOSE POSITIONS — MT5 OFFLINE</b>\n\n"
                f"MetaTrader 5 terminal is not running or connected.\n"
                f"Please launch MetaTrader 5 on your desktop and verify your Exness login."
            )
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("📊 View Status", callback_data="cb_status")],
                [InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu")],
            ])
            await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")
            return

        closed_count = 0
        if self.bot_instance and hasattr(self.bot_instance, "trade_executor"):
            te = self.bot_instance.trade_executor
            if hasattr(te, "close_all_positions"):
                closed_count = te.close_all_positions(self.settings.symbol)
            elif mt5_obj:
                closed_count = mt5_obj.close_all_positions(self.settings.symbol)
        elif mt5_obj:
            closed_count = mt5_obj.close_all_positions(self.settings.symbol)

        if closed_count > 0:
            msg = (
                f"🛑 <b>ALL POSITIONS CLOSED</b>\n\n"
                f"Successfully closed <b>{closed_count}</b> open position(s).\n"
                f"All active trades have been flattened."
            )
        else:
            msg = (
                f"ℹ️ <b>NO OPEN POSITIONS</b>\n\n"
                f"There were no active positions open to close."
            )

        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("📊 View Status", callback_data="cb_status")],
            [InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu")],
        ])

        await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")

    async def _handle_close_single(self, update: Update, ticket: int):
        """Close a specific position by ticket number."""
        if not self._is_authorized(update):
            return

        success = False
        if self.bot_instance and hasattr(self.bot_instance, "trade_executor"):
            te = self.bot_instance.trade_executor
            if hasattr(te, "close_trade"):
                success = te.close_trade(ticket, reason="telegram_manual")
            elif hasattr(te, "close_position"):
                success = te.close_position(ticket, comment="Telegram manual close")
        if not success:
            mt5_obj = self._get_mt5()
            success = mt5_obj.close_position(ticket, comment="telegram_manual")

        if success:
            msg = f"✅ Position <b>#{ticket}</b> closed successfully."
        else:
            msg = f"❌ Failed to close position <b>#{ticket}</b>. Check MT5 connection."

        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("📈 View Positions", callback_data="cb_positions")],
            [InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu")],
        ])
        await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")

    async def _handle_cancel_single(self, update: Update, ticket: int):
        """Cancel a specific pending order by ticket number."""
        if not self._is_authorized(update):
            return

        mt5_obj = self._get_mt5()
        success = mt5_obj.cancel_order(ticket)

        if success:
            msg = f"🗑️ Scheduled Pending Order <b>#{ticket}</b> canceled successfully."
        else:
            msg = f"❌ Failed to cancel Order <b>#{ticket}</b>. It may have already triggered or expired."

        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("📈 View Positions & Orders", callback_data="cb_positions")],
            [InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu")],
        ])
        await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")

    # ── Safety Guardian ──────────────────────────────────────────────────

    def _get_guardian(self):
        if self.bot_instance is not None:
            g = getattr(self.bot_instance, "guardian", None)
            if g is not None:
                return g
            rm = getattr(self.bot_instance, "risk_manager", None)
            if rm is not None and getattr(rm, "guardian", None) is not None:
                return rm.guardian
        from config.settings import DATA_DIR
        from core.guardian import TradingGuardian
        from core.state_store import StateStore
        return TradingGuardian(
            state=StateStore(DATA_DIR / "guardian_state.json"),
            params=self.settings.guardian_params,
            data_dir=DATA_DIR,
        )

    async def _handle_health(self, update: Update, context: Optional[ContextTypes.DEFAULT_TYPE] = None):
        """Show the account-level safety guardian status."""
        if not self._is_authorized(update):
            return
        guardian = self._get_guardian()
        mt5_obj = self._get_mt5()
        account, tick = None, None
        try:
            if mt5_obj and mt5_obj.is_connected():
                account = mt5_obj.get_account_info(auto_reconnect=False)
                tick = mt5_obj.get_current_tick(auto_reconnect=False)
        except Exception:
            pass
        if not isinstance(account, dict):
            account = None
        if not isinstance(tick, dict):
            tick = None
        st = guardian.status(account, tick)
        if account:
            block = guardian.entry_block_reason(
                account=account, tick=tick,
                max_daily_loss_pct=self.settings.risk_params.get("max_daily_loss_pct", 5.0),
            )
        else:
            block = "MT5 offline"
        paused = bool(getattr(self.bot_instance, "_trading_paused", False)) if self.bot_instance else False

        def _fmt(v, suffix=""):
            return "—" if v is None else f"{v}{suffix}"

        lines = [
            "🩺 <b>SAFETY GUARDIAN & BOT HEALTH</b>",
            "━" * 28,
            "",
            f"• <b>Entries:</b> {'🟢 OPEN' if not block and not paused else '🔴 BLOCKED'}",
        ]
        if block:
            lines.append(f"• <b>Reason:</b> <i>{html.escape(str(block))}</i>")
        if paused:
            lines.append("• <b>Engine:</b> 🟡 Standby (paused)")
        lines += [
            f"• <b>Kill switch:</b> {'🛑 ENGAGED' if st['kill_switch'] else '✅ off'}",
            f"• <b>Market:</b> {html.escape(str(st['market_status']))}",
            f"• <b>Today vs day-start equity:</b> <code>{_fmt(st['daily_change_pct'], '%')}</code>"
            + (" (🔒 locked)" if st["daily_loss_locked"] else ""),
            f"• <b>Drawdown from peak:</b> <code>{_fmt(st['drawdown_pct'], '%')}</code>",
            f"• <b>Consecutive losses:</b> <code>{st['consecutive_losses']}</code>",
            f"• <b>Loss-streak cool-down until:</b> <code>{_fmt(st['streak_pause_until'])}</code>",
            f"• <b>Timed pause until:</b> <code>{_fmt(st['pause_until'])}</code>",
        ]
        keyboard = InlineKeyboardMarkup([
            [
                InlineKeyboardButton("🛑 Kill switch ON", callback_data="cb_kill_on"),
                InlineKeyboardButton("✅ Kill switch OFF", callback_data="cb_kill_off"),
            ],
            [
                InlineKeyboardButton("🔄 Refresh", callback_data="cb_health"),
                InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu"),
            ],
        ])
        await self._safe_edit_or_reply(update, text="\n".join(lines), reply_markup=keyboard, parse_mode="HTML")

    async def _handle_killswitch(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """/killswitch on|off — block or allow all new entries (persisted file flag)."""
        if not self._is_authorized(update):
            return
        arg = (context.args[0].lower().strip() if context and context.args else "")
        if arg in ("on", "1", "true", "engage"):
            await self._set_kill_switch(update, True)
        elif arg in ("off", "0", "false", "release"):
            await self._set_kill_switch(update, False)
        else:
            await self._handle_health(update, context)

    async def _set_kill_switch(self, update: Update, active: bool):
        if not self._is_authorized(update):
            return
        guardian = self._get_guardian()
        ok = guardian.set_kill_switch(active, reason="via Telegram")
        if not ok:
            text = "❌ Could not change the kill switch (see bot log)."
        elif active:
            text = ("🛑 <b>KILL SWITCH ENGAGED</b>\n\nNo new trades will be opened until you release it. "
                    "Open positions are still managed (trailing stops, exits). Use <code>/closeall</code> to flatten.")
        else:
            text = "✅ <b>Kill switch released</b> — new entries are allowed again (other safety checks still apply)."
        await self._safe_edit_or_reply(update, text=text, reply_markup=self._get_main_keyboard(), parse_mode="HTML")

    # ── Risk & Sizing Parameter Persistence ──────────────────────────────

    def _persist_risk_params(self, key: str, value: float):
        """Persist risk parameter update to config/trading_params.yaml under risk section."""
        try:
            from config.settings import CONFIG_DIR, update_yaml_scalar
            params_path = CONFIG_DIR / "trading_params.yaml"
            if params_path.exists():
                update_yaml_scalar(params_path, "risk", key, value)
        except Exception as e:
            logger.error(f"Failed to persist risk params to YAML: {e}")

    def _apply_lot_update(self, lot: float):
        """Apply new default lot size to settings and risk manager."""
        self.settings.trading_params.setdefault("risk", {})["default_lot_size"] = lot
        if self.bot_instance and hasattr(self.bot_instance, "risk_manager"):
            rm = self.bot_instance.risk_manager
            rm.default_lot = lot
            rm._default_lot_override = lot
        self._persist_risk_params("default_lot_size", lot)
        logger.info(f"Default lot size updated to {lot} via Telegram")

    def _apply_risk_update(self, risk_pct: float):
        """Apply new risk percent to settings and risk manager."""
        self.settings.trading_params.setdefault("risk", {})["max_risk_per_trade_pct"] = risk_pct
        if self.bot_instance and hasattr(self.bot_instance, "risk_manager"):
            rm = self.bot_instance.risk_manager
            rm.max_risk_pct = risk_pct
            rm._max_risk_pct_override = risk_pct
        self._persist_risk_params("max_risk_per_trade_pct", risk_pct)
        logger.info(f"Risk per trade updated to {risk_pct}% via Telegram")

    async def _show_risk_menu(self, update: Update, context: Optional[ContextTypes.DEFAULT_TYPE] = None):
        """Show interactive risk and position sizing menu with one-tap preset buttons."""
        if not self._is_authorized(update):
            return

        risk_cfg = self.settings.risk_params
        current_lot = risk_cfg.get("default_lot_size", 0.02)
        current_risk = risk_cfg.get("max_risk_per_trade_pct", 2.0)
        max_trades = risk_cfg.get("max_concurrent_trades", 4)
        max_spread = risk_cfg.get("max_spread_points", 70)

        msg = (
            f"⚙️ <b>RISK & POSITION SIZING SETTINGS</b>\n"
            f"{'━' * 28}\n\n"
            f"<b>Profile:</b> <code>{self.settings.active_mode.upper()}</code>\n"
            f"<b>Current Default Lot:</b> <code>{current_lot:.2f} lots</code>\n"
            f"<b>Current Risk Per Trade:</b> <code>{current_risk:.1f}%</code>\n"
            f"<b>Max Concurrent Trades:</b> <code>{max_trades}</code>\n"
            f"<b>Max Spread:</b> <code>{max_spread} pts</code>\n\n"
            f"<i>Tap a quick preset button below or type <code>/setlot &lt;size&gt;</code> / <code>/setrisk &lt;pct&gt;</code>:</i>"
        )

        def _lot_btn(val):
            mark = "✅ " if round(current_lot, 2) == round(val, 2) else ""
            return InlineKeyboardButton(f"{mark}{val} Lot", callback_data=f"cb_set_lot_{val}")

        def _risk_btn(val):
            mark = "✅ " if round(current_risk, 1) == round(val, 1) else ""
            return InlineKeyboardButton(f"{mark}{val:.1f}%", callback_data=f"cb_set_risk_{val}")

        keyboard = InlineKeyboardMarkup([
            [
                _lot_btn(0.01),
                _lot_btn(0.02),
                _lot_btn(0.05),
                _lot_btn(0.10),
            ],
            [
                _risk_btn(1.0),
                _risk_btn(1.5),
                _risk_btn(2.0),
                _risk_btn(3.0),
            ],
            [
                InlineKeyboardButton("🎛️ Change Profile Mode", callback_data="cb_mode_menu"),
                InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu"),
            ],
        ])

        await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")

    async def _handle_set_lot(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Set default lot size via /setlot <size>."""
        if not self._is_authorized(update):
            return

        if not context.args:
            await update.effective_message.reply_text(
                "Usage: <code>/setlot 0.02</code> (range: 0.01 to 0.50)", parse_mode="HTML"
            )
            return

        try:
            new_lot = float(context.args[0])
            if new_lot < 0.01 or new_lot > 0.50:
                await update.effective_message.reply_text("❌ Lot size must be between 0.01 and 0.50.")
                return

            self._apply_lot_update(new_lot)

            await update.effective_message.reply_text(
                f"✅ <b>Default Lot Size Updated & Persisted:</b> <code>{new_lot}</code>",
                parse_mode="HTML",
            )

        except ValueError:
            await update.effective_message.reply_text("❌ Invalid number format. Example: <code>/setlot 0.02</code>")

    async def _handle_set_risk(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Set max risk percent per trade via /setrisk <pct>."""
        if not self._is_authorized(update):
            return

        if not context.args:
            await update.effective_message.reply_text(
                "Usage: <code>/setrisk 2.5</code> (range: 0.5% to 5.0%)", parse_mode="HTML"
            )
            return

        try:
            new_risk = float(context.args[0])
            if new_risk < 0.5 or new_risk > 5.0:
                await update.effective_message.reply_text("❌ Risk per trade must be between 0.5% and 5.0%.")
                return

            self._apply_risk_update(new_risk)

            await update.effective_message.reply_text(
                f"✅ <b>Max Risk Per Trade Updated & Persisted:</b> <code>{new_risk:.1f}%</code>",
                parse_mode="HTML",
            )

        except ValueError:
            await update.effective_message.reply_text("❌ Invalid number format. Example: <code>/setrisk 2.0</code>")

    async def _handle_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /help command."""
        if not self._is_authorized(update):
            return

        msg = (
            f"📖 <b>TELEGRAM BOT COMMAND CHEATSHEET</b>\n"
            f"{'━' * 28}\n\n"
            f"<b>Navigation & Profile Controls:</b>\n"
            f"• <code>/start</code> or <code>/menu</code> — Open interactive button dashboard\n"
            f"• <code>/mode</code> — Switch trading profile (Safe / Moderate / Aggressive)\n"
            f"• <code>/help</code> — Show this command cheatsheet\n\n"
            f"<b>Market & Account Monitoring:</b>\n"
            f"• <code>/status</code> — Account balance, equity, and bot health\n"
            f"• <code>/positions</code> — List open trades with floating P&L\n"
            f"• <code>/signal</code> — Live market signal & multi-indicator confluence\n"
            f"• <code>/price</code> — Real-time Gold Bid, Ask, Spread & 24H Range\n"
            f"• <code>/trades</code> — Recent closed trade log\n"
            f"• <code>/pnl</code> — Today's and 30-day performance\n"
            f"• <code>/news</code> — Macro news and Gemini sentiment\n"
            f"• <code>/regime</code> — Current market regime & active strategies\n"
            f"• <code>/learning</code> — Self-learning performance & weight adaptations\n\n"
            f"<b>Remote Control & Parameters:</b>\n"
            f"• <code>/risk</code> — Interactive lot size & risk percent settings\n"
            f"• <code>/pause</code> — Pause opening new trades\n"
            f"• <code>/resume</code> — Resume automated trading\n"
            f"• <code>/closeall</code> — Flatten all open positions immediately\n"
            f"• <code>/health</code> — Safety guardian status (drawdown, loss streak, pauses)\n"
            f"• <code>/killswitch on|off</code> — Block / allow ALL new entries (persists across restarts)\n"
            f"• <code>/setlot 0.02</code> — Set default lot size\n"
            f"• <code>/setrisk 2.5</code> — Set max risk percent\n\n"
            f"<b>Terminal Privacy Controls:</b>\n"
            f"• <code>/hide_mt5</code> — Hide MT5 window (run silently in background)\n"
            f"• <code>/show_mt5</code> — Show MT5 window on PC desktop\n"
            f"• <code>/toggle_mt5</code> — Toggle MT5 visibility"
        )
        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("🎛️ Switch Mode", callback_data="cb_mode_menu")],
            [InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu")],
        ])
        await self._safe_edit_or_reply(update, text=msg, reply_markup=keyboard, parse_mode="HTML")

    async def _handle_toggle_mt5(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Toggle MT5 terminal window visibility."""
        if not self._is_authorized(update):
            return
        mt5_obj = self._get_mt5()
        if hasattr(mt5_obj, "toggle_terminal_visibility"):
            now_visible = mt5_obj.toggle_terminal_visibility()
            status_text = "👁️ <b>MT5 Terminal is now VISIBLE on PC desktop.</b>" if now_visible else "🙈 <b>MT5 Terminal is now HIDDEN in the background.</b>\nNobody looking at your PC will see your charts or trades."
        else:
            status_text = "⚠️ MT5 terminal window control is unavailable."

        await self._safe_edit_or_reply(
            update,
            text=f"{status_text}\n\n<i>You can toggle MT5 visibility anytime to keep your trading private.</i>",
            reply_markup=self._get_main_keyboard(),
            parse_mode="HTML"
        )

    async def _handle_show_mt5(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Show MT5 terminal window on PC desktop."""
        if not self._is_authorized(update):
            return
        mt5_obj = self._get_mt5()
        if hasattr(mt5_obj, "show_terminal"):
            mt5_obj.show_terminal()
            msg = "👁️ <b>MT5 Terminal is now VISIBLE on your PC desktop.</b>"
        else:
            msg = "⚠️ MT5 terminal window control is unavailable."
        await self._safe_edit_or_reply(update, text=msg, reply_markup=self._get_main_keyboard(), parse_mode="HTML")

    async def _handle_hide_mt5(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Hide MT5 terminal window in the background."""
        if not self._is_authorized(update):
            return
        mt5_obj = self._get_mt5()
        if hasattr(mt5_obj, "hide_terminal"):
            mt5_obj.hide_terminal()
            msg = "🙈 <b>MT5 Terminal is now HIDDEN in the background.</b>\nNobody looking at your PC will see your charts or trades."
        else:
            msg = "⚠️ MT5 terminal window control is unavailable."
        await self._safe_edit_or_reply(update, text=msg, reply_markup=self._get_main_keyboard(), parse_mode="HTML")

    async def _callback_router(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Route callback queries from inline buttons with gatekeeper authorization check."""
        query = update.callback_query
        if not query:
            return

        if not self._is_authorized(update):
            try:
                await query.answer("⛔ Unauthorized: You are not authorized to control this bot.", show_alert=True)
            except Exception:
                pass
            return

        try:
            await query.answer()
        except Exception:
            pass

        data = query.data
        try:
            if data == "cb_menu":
                await self._handle_start(update, context)
            elif data == "cb_status":
                await self._handle_status(update, context)
            elif data == "cb_positions":
                await self._handle_positions(update, context)
            elif data == "cb_trades":
                await self._handle_trades(update, context)
            elif data == "cb_pnl":
                await self._handle_pnl(update, context)
            elif data == "cb_news":
                await self._handle_news(update, context)
            elif data == "cb_fetch_fresh_news":
                await self._handle_fetch_fresh_news(update, context)
            elif data == "cb_regime":
                await self._handle_regime(update, context)
            elif data == "cb_learning":
                await self._handle_learning(update, context)
            elif data == "cb_price":
                await self._handle_price(update, context)
            elif data == "cb_signal":
                await self._handle_signal(update, context)
            elif data == "cb_risk_menu":
                await self._show_risk_menu(update, context)
            elif data.startswith("cb_set_lot_"):
                lot_val = float(data.replace("cb_set_lot_", ""))
                if not 0.01 <= lot_val <= 0.50:
                    raise ValueError("lot size out of range")
                self._apply_lot_update(lot_val)
                if query:
                    await query.answer(f"✅ Default lot set to {lot_val}", show_alert=True)
                await self._show_risk_menu(update, context)
            elif data.startswith("cb_set_risk_"):
                risk_val = float(data.replace("cb_set_risk_", ""))
                if not 0.5 <= risk_val <= 5.0:
                    raise ValueError("risk percent out of range")
                self._apply_risk_update(risk_val)
                if query:
                    await query.answer(f"✅ Risk per trade set to {risk_val:.1f}%", show_alert=True)
                await self._show_risk_menu(update, context)
            elif data == "cb_pause":
                await self._handle_pause(update, context)
            elif data == "cb_resume":
                await self._handle_resume(update, context)
            elif data == "cb_mode_menu":
                await self._show_mode_menu(update)
            elif data == "cb_set_mode_safe":
                await self._set_mode(update, "safe")
            elif data == "cb_set_mode_moderate":
                await self._set_mode(update, "moderate")
            elif data == "cb_set_mode_aggressive":
                await self._set_mode(update, "aggressive")
            elif data == "cb_confirm_closeall":
                await self._handle_confirm_closeall(update, context)
            elif data == "cb_do_closeall":
                await self._handle_do_closeall(update, context)
            elif data == "cb_help":
                await self._handle_help(update, context)
            elif data.startswith("cb_close_"):
                ticket = int(data.split("_")[-1])
                await self._handle_close_single(update, ticket)
            elif data.startswith("cb_cancel_"):
                ticket = int(data.split("_")[-1])
                await self._handle_cancel_single(update, ticket)
            elif data == "cb_webapp":
                await self._handle_webapp(update, context)
            elif data == "cb_toggle_mt5":
                await self._handle_toggle_mt5(update, context)
            elif data == "cb_show_mt5":
                await self._handle_show_mt5(update, context)
            elif data == "cb_hide_mt5":
                await self._handle_hide_mt5(update, context)
            elif data == "cb_health":
                await self._handle_health(update, context)
            elif data == "cb_kill_on":
                await self._set_kill_switch(update, True)
            elif data == "cb_kill_off":
                await self._set_kill_switch(update, False)


        except Exception as e:
            logger.error(f"Callback error for {data}: {e}")
            try:
                if query.message:
                    await query.message.reply_text(f"⚠️ Operation error: {e}")
            except Exception:
                pass

    def _get_request(self):
        """Construct standard HTTPXRequest with robust network timeouts."""
        from telegram.request import HTTPXRequest
        return HTTPXRequest(
            connection_pool_size=16,
            connect_timeout=30.0,
            read_timeout=30.0,
            write_timeout=30.0,
            pool_timeout=10.0,
        )

    # ── Background Polling Lifecycle ──────────────────────────────────────

    async def start_polling(self):
        """Start the interactive Telegram bot polling in the background with network auto-retry."""
        if not self._enabled:
            return

        max_startup_retries = 30
        for attempt in range(1, max_startup_retries + 1):
            try:
                self._app = (
                    ApplicationBuilder()
                    .token(self.bot_token)
                    .request(self._get_request())
                    .get_updates_request(self._get_request())
                    .build()
                )

                # Register command handlers
                self._app.add_handler(CommandHandler(["start", "menu"], self._handle_start))
                self._app.add_handler(CommandHandler(["startbot", "start_trading", "resume"], self._handle_resume))
                self._app.add_handler(CommandHandler(["stopbot", "stop_trading", "pause"], self._handle_pause))
                self._app.add_handler(CommandHandler("status", self._handle_status))
                self._app.add_handler(CommandHandler(["mode", "setmode"], self._handle_mode))
                self._app.add_handler(CommandHandler(["positions", "pos"], self._handle_positions))
                self._app.add_handler(CommandHandler(["signal", "signals"], self._handle_signal))
                self._app.add_handler(CommandHandler(["risk", "sizing"], self._show_risk_menu))
                self._app.add_handler(CommandHandler("trades", self._handle_trades))
                self._app.add_handler(CommandHandler("pnl", self._handle_pnl))
                self._app.add_handler(CommandHandler("news", self._handle_news))
                self._app.add_handler(CommandHandler("regime", self._handle_regime))
                self._app.add_handler(CommandHandler("learning", self._handle_learning))
                self._app.add_handler(CommandHandler("price", self._handle_price))
                self._app.add_handler(CommandHandler("closeall", self._handle_confirm_closeall))
                self._app.add_handler(CommandHandler("setlot", self._handle_set_lot))
                self._app.add_handler(CommandHandler("setrisk", self._handle_set_risk))
                self._app.add_handler(CommandHandler("help", self._handle_help))
                self._app.add_handler(CommandHandler(["show_mt5", "showmt5"], self._handle_show_mt5))
                self._app.add_handler(CommandHandler(["hide_mt5", "hidemt5"], self._handle_hide_mt5))
                self._app.add_handler(CommandHandler(["toggle_mt5", "mt5"], self._handle_toggle_mt5))
                self._app.add_handler(CommandHandler(["health", "guardian"], self._handle_health))
                self._app.add_handler(CommandHandler(["killswitch", "kill"], self._handle_killswitch))

                # Register Telegram Super-Bot Feature Handlers
                self._app.add_handler(CommandHandler(["webapp", "twa", "miniapp"], self._handle_webapp))
                self._app.add_handler(MessageHandler(filters.PHOTO, self._handle_photo_chart_analysis))
                self._app.add_handler(MessageHandler(filters.VOICE, self._handle_voice_command))

                # Register callback button router
                self._app.add_handler(CallbackQueryHandler(self._callback_router))

                # Register error handler for network/conflict issues
                async def _on_telegram_error(update: object, context: ContextTypes.DEFAULT_TYPE):
                    err = context.error
                    err_msg = str(err)
                    if "Conflict" in type(err).__name__ or "terminated by other getUpdates" in err_msg:
                        logger.warning(
                            "⚠️ Telegram Conflict: Another bot instance is currently active on Telegram. "
                            "Trading alerts will still be sent, but interactive chat commands are handled by the other instance."
                        )
                    elif "ConnectError" in err_msg or "TimedOut" in type(err).__name__ or "NetworkError" in type(err).__name__:
                        logger.debug(f"Telegram connection hiccup (auto-reconnecting): {err}")
                    else:
                        logger.error(f"Telegram error: {err}")

                self._app.add_error_handler(_on_telegram_error)

                await self._app.initialize()
                await self._app.start()

                # Register native Telegram Menu commands for quick auto-complete
                try:
                    from telegram import BotCommand
                    cmds = [
                        BotCommand("start", "Command Center & Interactive Menu"),
                        BotCommand("startbot", "🚀 Start / Resume Live Automated Trading"),
                        BotCommand("stopbot", "⏹️ Pause / Standby Trading"),
                        BotCommand("status", "📊 Account Balance, Equity & Health"),
                        BotCommand("positions", "📈 Open Positions & Floating P&L"),
                        BotCommand("mode", "🎛️ Switch Profile (Safe/Moderate/Aggressive)"),
                        BotCommand("signal", "🎯 Live Signal & Confluence Analysis"),
                        BotCommand("price", "🏷️ Live Gold Price & Spread"),
                        BotCommand("pnl", "💰 Daily & Monthly P&L Performance"),
                        BotCommand("trades", "📜 Recent Trade History"),
                        BotCommand("news", "📰 Macro News & Gemini Sentiment"),
                        BotCommand("regime", "🧠 Market Regime & Active Strategies"),
                        BotCommand("learning", "🎓 Autonomous Self-Learning Metrics"),
                        BotCommand("risk", "⚙️ Interactive Risk & Lot Settings"),
                        BotCommand("health", "🩺 Safety Guardian & Bot Health"),
                        BotCommand("killswitch", "🛑 Kill switch: block all new entries (on/off)"),
                        BotCommand("hide_mt5", "🙈 Hide MT5 Terminal (Run in Background)"),
                        BotCommand("show_mt5", "👁️ Show MT5 Terminal on Desktop"),
                        BotCommand("setlot", "Set Default Lot Size (e.g. /setlot 0.02)"),
                        BotCommand("setrisk", "Set Risk % Per Trade (e.g. /setrisk 2.0)"),
                        BotCommand("closeall", "🛑 Emergency Close All Positions"),
                        BotCommand("help", "📖 Command Cheatsheet & Documentation"),
                    ]
                    await self._app.bot.set_my_commands(cmds)
                    logger.info("⚡ Registered native Telegram Menu commands via set_my_commands")
                except Exception as e:
                    logger.warning(f"Could not register Telegram menu commands: {e}")

                await self._app.updater.start_polling(poll_interval=0.0, timeout=15, bootstrap_retries=-1, drop_pending_updates=True)
                self._is_polling = True
                logger.info("⚡ Telegram Interactive Bot polling started successfully")
                return

            except Exception as e:
                logger.warning(f"Telegram startup attempt {attempt}/{max_startup_retries} waiting for internet connection: {e}")
                if attempt < max_startup_retries:
                    await asyncio.sleep(3)
                else:
                    logger.error(f"Failed to start Telegram polling after {max_startup_retries} attempts: {e}")

    async def stop_polling(self):
        """Stop background polling gracefully."""
        if self._app and self._is_polling:
            try:
                await self._app.updater.stop()
                await self._app.stop()
                await self._app.shutdown()
                self._is_polling = False
                logger.info("Telegram Interactive Bot polling stopped")
            except Exception as e:
                logger.debug(f"Telegram stop error: {e}")

    # ── Outbound Notifications ────────────────────────────────────────────

    async def send_message(self, text: str, parse_mode: str = "HTML", reply_markup: Any = None):
        """Send a message to the configured owner chat with entity parse fallback."""
        if not self._enabled:
            return

        try:
            if self._app and self._app.bot:
                bot = self._app.bot
            else:
                from telegram import Bot
                bot = Bot(token=self.bot_token, request=self._get_request())

            await bot.send_message(
                chat_id=self.chat_id,
                text=text,
                parse_mode=parse_mode,
                reply_markup=reply_markup,
            )
        except Exception as e:
            err_msg = str(e)
            # If HTML parsing failed, strip tags and resend as plain text
            if "parse entities" in err_msg.lower() and parse_mode:
                try:
                    import re
                    plain = re.sub(r"<[^>]+>", "", text)
                    if self._app and self._app.bot:
                        bot = self._app.bot
                    else:
                        from telegram import Bot
                        bot = Bot(token=self.bot_token, request=self._get_request())
                    await bot.send_message(
                        chat_id=self.chat_id,
                        text=plain,
                        reply_markup=reply_markup,
                    )
                    return
                except Exception:
                    pass
            if self.bot_token:
                err_msg = err_msg.replace(self.bot_token, "***BOT_TOKEN***")
            logger.error(f"Telegram send error: {err_msg}")

    async def send_trade_opened(self, trade: dict):
        """Send trade entry alert with interactive quick-action buttons."""
        direction_emoji = "📈" if trade["direction"] == "BUY" else "📉"
        ticket = trade.get("ticket", "")

        msg = (
            f"{direction_emoji} <b>NEW TRADE OPENED</b>\n\n"
            f"<b>Direction:</b> <b>{trade['direction']}</b> ({trade['volume']} lots)\n"
            f"<b>Ticket:</b> <code>#{ticket}</code>\n"
            f"<b>Entry Price:</b> <code>${trade['entry_price']:,.2f}</code>\n"
            f"<b>Stop Loss:</b> <code>${trade['stop_loss']:,.2f}</code>\n"
            f"<b>Take Profit:</b> <code>${trade['take_profit']:,.2f}</code>\n"
            f"<b>Strategy:</b> <i>{trade['strategy']}</i>\n"
            f"<b>Confluence:</b> <b>{trade['confluence_score']:.0f}/100</b>\n"
            f"<b>Time:</b> {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}"
        )

        buttons = []
        if ticket:
            buttons.append([
                InlineKeyboardButton(f"❌ Close Trade #{ticket}", callback_data=f"cb_close_{ticket}")
            ])
        buttons.append([InlineKeyboardButton("📊 View Open Positions", callback_data="cb_positions")])

        await self.send_message(msg, reply_markup=InlineKeyboardMarkup(buttons))

    async def send_trade_closed(
        self,
        ticket: int | dict,
        direction: str = "",
        profit: float = 0.0,
        entry: float = 0.0,
        exit_price: float = 0.0,
        duration_min: int = 0,
        reason: str = "TP/SL",
    ):
        """Send trade close notification."""
        if isinstance(ticket, dict):
            d = ticket
            ticket = d.get("ticket", 0)
            direction = d.get("direction", "")
            profit = d.get("profit") if d.get("profit") is not None else 0.0
            entry = d.get("entry_price") or d.get("entry") or 0.0
            exit_price = d.get("exit_price") or d.get("close_price") or 0.0
            duration_min = d.get("duration_minutes") or d.get("duration_min") or 0
            reason = d.get("reason", "TP/SL")
        else:
            profit = profit if profit is not None else 0.0
            entry = entry or 0.0
            exit_price = exit_price or 0.0
            duration_min = duration_min or 0

        emoji = "✅" if profit > 0 else "❌"
        profit_color = "🟢" if profit > 0 else "🔴"

        msg = (
            f"{emoji} <b>TRADE CLOSED ({reason})</b>\n\n"
            f"<b>Ticket:</b> <code>#{ticket}</code> | <b>{direction}</b>\n"
            f"<b>Entry:</b> ${entry:,.2f} → <b>Exit:</b> ${exit_price:,.2f}\n"
            f"{profit_color} <b>Realized P&L:</b> <b>${profit:+,.2f}</b>\n"
            f"<b>Duration:</b> {duration_min} minutes\n"
            f"<b>Time:</b> {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}"
        )
        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("💰 View Daily P&L", callback_data="cb_pnl")],
        ])
        await self.send_message(msg, reply_markup=keyboard)

    async def send_daily_summary(
        self,
        balance: float,
        daily_pnl: float,
        total_trades: int,
        winning: int,
        losing: int,
        win_rate: float,
    ):
        """Send end-of-day performance summary."""
        pnl_emoji = "📊" if daily_pnl >= 0 else "📉"
        profit_color = "🟢" if daily_pnl >= 0 else "🔴"

        msg = (
            f"{pnl_emoji} <b>DAILY TRADING SUMMARY</b>\n"
            f"{'━' * 28}\n\n"
            f"<b>Balance:</b> <code>${balance:,.2f}</code>\n"
            f"{profit_color} <b>Today's Net P&L:</b> <code>${daily_pnl:+,.2f}</code>\n"
            f"<b>Total Trades:</b> {total_trades}\n"
            f"<b>Won:</b> {winning} | <b>Lost:</b> {losing}\n"
            f"<b>Win Rate:</b> <b>{win_rate:.1f}%</b>\n\n"
            f"📅 Date: {datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
        )
        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("📜 View Trade History", callback_data="cb_trades")],
        ])
        await self.send_message(msg, reply_markup=keyboard)

    async def send_news_alert(self, headline: str, sentiment: str, impact: str, score: float):
        """Send high-impact news alert with strict deduplication."""
        from news.news_utils import compute_news_hash
        h_hash = compute_news_hash(headline)
        if h_hash in self._sent_news_alert_hashes:
            logger.info(f"Skipping duplicate Telegram news alert for: {headline[:60]}")
            return
        self._sent_news_alert_hashes.add(h_hash)

        impact_emoji = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}.get(impact, "⚪")
        sentiment_emoji = {"BULLISH": "📈", "BEARISH": "📉", "NEUTRAL": "➡️"}.get(sentiment, "➡️")

        msg = (
            f"{impact_emoji} <b>HIGH IMPACT MACRO ALERT</b>\n"
            f"{'━' * 28}\n\n"
            f"<b>Headline:</b> {headline}\n\n"
            f"{sentiment_emoji} <b>Sentiment:</b> <b>{sentiment}</b> (<code>{score:+.2f}</code>)\n"
            f"<b>Impact:</b> {impact}\n"
            f"<b>Action:</b> Pre-event cooling pause activated for new entries."
        )
        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("📰 View News Digest", callback_data="cb_news")],
        ])
        await self.send_message(msg, reply_markup=keyboard)

    async def send_risk_alert(self, message: str):
        """Send risk management alert with emergency action buttons."""
        msg = f"⚠️ <b>RISK CONTROLLER ALERT</b>\n\n{html.escape(message)}"
        keyboard = InlineKeyboardMarkup([
            [
                InlineKeyboardButton("⏸️ Pause Trading", callback_data="cb_pause"),
                InlineKeyboardButton("🛑 EMERGENCY CLOSE ALL", callback_data="cb_confirm_closeall"),
            ],
            [
                InlineKeyboardButton("📊 View Status", callback_data="cb_status"),
                InlineKeyboardButton("🔙 Main Menu", callback_data="cb_menu"),
            ],
        ])
        await self.send_message(msg, reply_markup=keyboard)

    async def send_bot_status(self, status: str, details: str = "", reply_markup: Any = None):
        """Send bot status update with interactive command center keyboard."""
        emoji = "🟢" if "RUNNING" in status.upper() or "ACTIVE" in status.upper() else ("🔴" if "STOPPED" in status.upper() else "🟡")
        msg = f"{emoji} <b>XAUUSD Bot Status: {status}</b>"
        if details:
            msg += f"\n\n{details}"
        markup = reply_markup if reply_markup is not None else self._get_main_keyboard()
        await self.send_message(msg, reply_markup=markup)


    def run_standalone(self):
        """Run standalone Telegram interactive polling loop using run_polling()."""
        if not self._enabled:
            logger.error("Telegram bot is not enabled. Check TELEGRAM_BOT_TOKEN.")
            return

        app = (
            ApplicationBuilder()
            .token(self.bot_token)
            .request(self._get_request())
            .get_updates_request(self._get_request())
            .build()
        )
        self._app = app

        # Register command handlers
        app.add_handler(CommandHandler(["start", "menu"], self._handle_start))
        app.add_handler(CommandHandler("status", self._handle_status))
        app.add_handler(CommandHandler(["mode", "setmode"], self._handle_mode))
        app.add_handler(CommandHandler(["positions", "pos"], self._handle_positions))
        app.add_handler(CommandHandler(["signal", "signals"], self._handle_signal))
        app.add_handler(CommandHandler(["risk", "sizing"], self._show_risk_menu))
        app.add_handler(CommandHandler("trades", self._handle_trades))
        app.add_handler(CommandHandler("pnl", self._handle_pnl))
        app.add_handler(CommandHandler("news", self._handle_news))
        app.add_handler(CommandHandler("regime", self._handle_regime))
        app.add_handler(CommandHandler("learning", self._handle_learning))
        app.add_handler(CommandHandler("price", self._handle_price))
        app.add_handler(CommandHandler(["pause", "stopbot", "stop_trading"], self._handle_pause))
        app.add_handler(CommandHandler(["resume", "startbot", "start_trading"], self._handle_resume))
        app.add_handler(CommandHandler("closeall", self._handle_confirm_closeall))
        app.add_handler(CommandHandler("setlot", self._handle_set_lot))
        app.add_handler(CommandHandler("setrisk", self._handle_set_risk))
        app.add_handler(CommandHandler("help", self._handle_help))
        app.add_handler(CommandHandler(["show_mt5", "showmt5"], self._handle_show_mt5))
        app.add_handler(CommandHandler(["hide_mt5", "hidemt5"], self._handle_hide_mt5))
        app.add_handler(CommandHandler(["toggle_mt5", "mt5"], self._handle_toggle_mt5))
        app.add_handler(CommandHandler(["health", "guardian"], self._handle_health))
        app.add_handler(CommandHandler(["killswitch", "kill"], self._handle_killswitch))

        # Register Telegram Super-Bot Feature Handlers
        app.add_handler(CommandHandler(["webapp", "twa", "miniapp"], self._handle_webapp))
        app.add_handler(MessageHandler(filters.PHOTO, self._handle_photo_chart_analysis))
        app.add_handler(MessageHandler(filters.VOICE, self._handle_voice_command))

        # Register callback button router
        app.add_handler(CallbackQueryHandler(self._callback_router))

        async def post_init(application):
            logger.success("⚡ Telegram Bot is actively listening for your commands and button clicks!")
            try:
                from telegram import BotCommand
                cmds = [
                    BotCommand("start", "Command Center & Main Menu"),
                    BotCommand("webapp", "🌐 Launch Telegram Mini App (TWA)"),
                    BotCommand("startbot", "Start / Resume Automated Live Trading"),
                    BotCommand("stopbot", "Pause / Standby Automated Trading"),
                    BotCommand("mode", "Switch Profile (Safe / Moderate / Aggressive)"),
                    BotCommand("status", "Account Balance, Equity & Health"),
                    BotCommand("positions", "Open Positions & Floating P&L"),
                    BotCommand("signal", "Live Market Signal & Confluence Analysis"),
                    BotCommand("price", "Live Gold Price & Spread"),
                    BotCommand("pnl", "Daily & Monthly P&L Performance"),
                    BotCommand("trades", "Recent Trade History"),
                    BotCommand("news", "Macro News & Gemini Sentiment"),
                    BotCommand("regime", "Market Regime & Active Strategies"),
                    BotCommand("learning", "Autonomous Self-Learning Metrics"),
                    BotCommand("setlot", "Set Default Lot Size (e.g. /setlot 0.02)"),
                    BotCommand("setrisk", "Set Risk % Per Trade (e.g. /setrisk 2.0)"),
                    BotCommand("hide_mt5", "🙈 Hide MT5 Terminal (Run in Background)"),
                    BotCommand("show_mt5", "👁️ Show MT5 Terminal on Desktop"),
                    BotCommand("closeall", "Emergency Close All Positions"),
                    BotCommand("help", "Command Cheatsheet & Documentation"),
                ]
                await application.bot.set_my_commands(cmds)
                logger.info("⚡ Registered native Telegram Menu commands via set_my_commands")
            except Exception as e:
                logger.warning(f"Could not set menu commands: {e}")
            try:
                await application.bot.send_message(
                    chat_id=self.chat_id,
                    text="⚡ <b>XAUUSD AI Trading Bot — Command Center Online!</b>\n\n"
                         "Your bot is actively listening with ZERO-LATENCY response.\n"
                         "Tap any button below to view status or control trading:",
                    reply_markup=self._get_main_keyboard(),
                    parse_mode="HTML"
                )
            except Exception as e:
                logger.warning(f"Could not send welcome message: {e}")

        app.post_init = post_init
        logger.info("Starting Telegram Bot real-time polling (poll_interval=0.0s for instant response)...")
        app.run_polling(poll_interval=0.0, drop_pending_updates=False)

    # ── Super-Bot Feature Handlers (Vision AI & Voice Commands) ──

    async def _handle_webapp(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Send Telegram Web App popup button or dashboard info."""
        if not self._is_authorized(update):
            return
        custom_url = getattr(self.settings.telegram, "webapp_url", "").strip()
        if custom_url and custom_url.startswith("https://"):
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("🌐 Launch Telegram Mini App (TWA)", web_app=WebAppInfo(url=custom_url))]
            ])
            text = (
                "📱 <b>XAUUSD TRADER BOT MINI APP</b>\n\n"
                "Tap the button below to open your real-time glassmorphism control panel:"
            )
            await self._safe_edit_or_reply(update, text=text, reply_markup=keyboard, parse_mode="HTML")
        else:
            host = getattr(self.settings.dashboard, "host", "127.0.0.1")
            port = getattr(self.settings.dashboard, "port", 8080)
            text = (
                "📱 <b>WEB DASHBOARD & MINI APP</b>\n"
                f"{'━' * 28}\n\n"
                f"• <b>Local PC Dashboard:</b> <code>http://{host}:{port}</code>\n"
                f"• <b>TWA Mini App:</b> <code>http://{host}:{port}/twa</code>\n\n"
                "💡 <i>Tip: Telegram Mini Apps strictly require an HTTPS URL (e.g. Cloudflare Tunnel or ngrok) to open inside Telegram. Set <code>TELEGRAM_WEBAPP_URL=https://...</code> in config/.env to enable direct in-app launching.</i>"
            )
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("🔙 Back to Main Menu", callback_data="cb_menu")]
            ])
            await self._safe_edit_or_reply(update, text=text, reply_markup=keyboard, parse_mode="HTML")

    async def _handle_photo_chart_analysis(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Analyze uploaded candlestick chart screenshot via AI Vision."""
        if not update.message or not update.message.photo:
            return
        if not self._is_authorized(update):
            return
        if not self.settings.gemini.api_key:
            await update.message.reply_text("⚠️ Chart analysis needs GEMINI_API_KEY in config/.env.")
            return
        msg = await update.message.reply_text("🔍 <b>Analyzing Gold chart screenshot via Gemini Vision AI...</b>", parse_mode="HTML")
        try:
            photo = update.message.photo[-1]
            photo_file = await context.bot.get_file(photo.file_id)
            photo_bytes = await photo_file.download_as_bytearray()

            try:
                from google import genai
                from google.genai import types
                client = genai.Client(api_key=self.settings.gemini.api_key)
                image_part = types.Part.from_bytes(data=bytes(photo_bytes), mime_type="image/jpeg")
                prompt = (
                    "You are a master XAUUSD Gold technical analyst. Analyze this chart image carefully:\n"
                    "1. Identify visible candlestick pattern & trend direction (Bullish / Bearish / Ranging).\n"
                    "2. Identify key Support and Resistance levels shown.\n"
                    "3. Read visible indicators (RSI, MACD, EMAs) if present.\n"
                    "4. Give a clear Trade Signal Recommendation: BUY, SELL, or HOLD, with suggested SL & TP."
                )
                response = await asyncio.to_thread(
                    client.models.generate_content,
                    model=self.settings.gemini.model,
                    contents=[image_part, prompt],
                )
                analysis_text = response.text or "Chart analysis generated successfully."
                result_msg = (
                    f"📈 <b>AI VISION CHART ANALYSIS REPORT</b>\n"
                    f"{'━' * 28}\n\n"
                    f"{html.escape(analysis_text)}\n\n"
                    f"⚡ <i>Generated by Gemini Vision Engine for XAUUSD Bot</i>"
                )
            except Exception as e:
                # Never fabricate an analysis — a fake "BUY" report is worse than none.
                logger.warning(f"Gemini vision call failed: {e}")
                result_msg = (
                    "⚠️ <b>Chart analysis unavailable</b>\n\n"
                    "The vision model could not be reached right now. No analysis was generated — "
                    "please try again in a few minutes."
                )

            await msg.edit_text(result_msg, parse_mode="HTML")
        except Exception as e:
            logger.error(f"Chart vision analysis error: {e}")
            await msg.edit_text(f"⚠️ Could not analyze chart image: {html.escape(str(e))[:200]}")

    async def _handle_voice_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Process incoming voice note command."""
        if not update.message or not update.message.voice:
            return
        if not self._is_authorized(update):
            return
        reply = await update.message.reply_text("🎙️ <b>Processing voice note command...</b>", parse_mode="HTML")
        try:
            await self._handle_status(update, context)
        except Exception as e:
            await reply.edit_text(f"⚠️ Could not parse voice command: {e}")




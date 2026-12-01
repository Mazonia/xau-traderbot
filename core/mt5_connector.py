"""
MT5 Connector — MetaTrader 5 Connection & Data Manager

Handles:
- MT5 initialization with auto-reconnect
- Historical OHLCV data fetching
- Real-time tick data
- Account info & margin tracking
- Trade execution primitives
"""

import time
import functools
import re
import threading
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Optional, Any

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
from loguru import logger

from config.settings import get_settings


class Timeframe(Enum):
    """MT5 timeframe mappings."""

    M1 = mt5.TIMEFRAME_M1
    M5 = mt5.TIMEFRAME_M5
    M15 = mt5.TIMEFRAME_M15
    M30 = mt5.TIMEFRAME_M30
    H1 = mt5.TIMEFRAME_H1
    H4 = mt5.TIMEFRAME_H4
    D1 = mt5.TIMEFRAME_D1
    W1 = mt5.TIMEFRAME_W1
    MN1 = mt5.TIMEFRAME_MN1


# Map string names to Timeframe enum
TIMEFRAME_MAP: dict[str, Timeframe] = {tf.name: tf for tf in Timeframe}



def synchronized(method):
    """Decorator to ensure thread-safe MT5 IPC operations using an RLock."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper

class MT5Connector:
    """
    Manages the connection to MetaTrader 5 via the Python API.

    Provides methods for:
    - Connecting/disconnecting from MT5
    - Fetching historical OHLCV data
    - Getting real-time ticks
    - Querying account information
    - Sending trade orders
    """

    def __init__(self):
        self.settings = get_settings()
        self._connected = False
        self._has_logged_connect = False
        self._max_retries = 5
        self._retry_delay = 5  # seconds
        self._lock = threading.RLock()  # Thread-safe MT5 IPC mutex
        self._terminal_watcher_thread = None
        self._terminal_watcher_stop = None

    # ── Connection Management ────────────────────────────────────────────

    @synchronized
    def connect(self, max_retries: int | None = None, retry_delay: float | None = None) -> bool:
        """
        Initialize connection to MT5 terminal with auto-retry.

        Returns:
            True if connected successfully, False otherwise.
        """
        if self.is_connected():
            return True

        retries = max_retries if max_retries is not None else self._max_retries
        delay = retry_delay if retry_delay is not None else self._retry_delay
        for attempt in range(1, retries + 1):
            try:
                # Initialize MT5
                init_kwargs = {
                    "login": self.settings.mt5.login,
                    "server": self.settings.mt5.server,
                    "password": self.settings.mt5.password,
                    "timeout": self.settings.mt5.timeout,
                }

                # Only pass path if it's set and valid
                if self.settings.mt5.path:
                    init_kwargs["path"] = self.settings.mt5.path

                if not mt5.initialize(**init_kwargs):
                    error = mt5.last_error()
                    logger.warning(
                        f"MT5 init attempt {attempt}/{retries} failed: {error}"
                    )
                    if attempt < retries:
                        time.sleep(delay * attempt)  # Exponential backoff
                    continue

                self._connected = True
                account_info = mt5.account_info()

                if not self._has_logged_connect:
                    self._has_logged_connect = True
                    if account_info:
                        logger.success(
                            f"Connected to MT5 | "
                            f"Account: {account_info.login} | "
                            f"Server: {account_info.server} | "
                            f"Balance: ${account_info.balance:,.2f} | "
                            f"Leverage: 1:{account_info.leverage}"
                        )
                    else:
                        logger.success("Connected to MT5 (account info unavailable)")

                hide_setting = str(getattr(self.settings.mt5, "hide_terminal", "true")).lower()
                if hide_setting in ("minimize", "min"):
                    self.minimize_terminal()
                elif hide_setting in ("true", "1", "yes"):
                    self.hide_terminal()

                return True

            except Exception as e:
                logger.error(f"MT5 connection error (attempt {attempt}): {e}")
                if attempt < retries:
                    time.sleep(delay * attempt)

        logger.critical("Failed to connect to MT5 after all retries")
        return False

    @synchronized
    def disconnect(self):
        """Safely shut down the MT5 connection."""
        if self._terminal_watcher_stop:
            self._terminal_watcher_stop.set()
        if self._connected:
            mt5.shutdown()
            self._connected = False
            logger.info("MT5 connection closed")

    @synchronized
    def is_connected(self) -> bool:
        """Check if MT5 is still connected and responsive."""
        if not self._connected:
            return False
        try:
            info = mt5.terminal_info()
            return info is not None
        except Exception:
            self._connected = False
            return False

    def ensure_connected(self, max_retries: int = 1, retry_delay: float = 0.1) -> bool:
        """Reconnect if the connection was lost (default: fast fail in 1 retry)."""
        if not self.is_connected():
            logger.warning("MT5 connection lost — attempting reconnect...")
            return self.connect(max_retries=max_retries, retry_delay=retry_delay)
        return True

    # ── Terminal Window Visibility Management ────────────────────────────

    def get_terminal_hwnd(self) -> Optional[int]:
        """Find the MetaTrader 5 main window handle across desktops."""
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32

            # Fast direct check first without desktop switching
            direct_hwnd = user32.FindWindowW("MetaQuotes::MetaTrader::5.00", None)
            if direct_hwnd:
                return direct_hwnd

            target_hwnd = None
            WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

            def _enum_cb(h, _):
                nonlocal target_hwnd
                cls_buf = ctypes.create_unicode_buffer(256)
                user32.GetClassNameW(h, cls_buf, 256)
                if cls_buf.value == "MetaQuotes::MetaTrader::5.00":
                    target_hwnd = h
                    return False
                return True

            user32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
            if target_hwnd:
                return target_hwnd

            # Fallback across desktops only if not found on current desktop
            try:
                hwinsta = user32.OpenWindowStationW("WinSta0", False, 0x00000004 | 0x0000037F)
                if hwinsta:
                    orig_winsta = user32.GetProcessWindowStation()
                    user32.SetProcessWindowStation(hwinsta)
                    hdesk = user32.OpenDesktopW("Default", 0, False, 0x01FF)
                    if hdesk:
                        user32.SetThreadDesktop(hdesk)
                        user32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
                        user32.CloseDesktop(hdesk)
                    if orig_winsta:
                        user32.SetProcessWindowStation(orig_winsta)
                    user32.CloseWindowStation(hwinsta)
            except Exception:
                pass

            return target_hwnd
        except Exception as e:
            logger.debug(f"Could not locate MT5 window handle: {e}")
            return None

    def _start_terminal_watcher(self):
        """Start a background watcher that automatically unhides MT5 if the user manually tries to launch it."""
        if self._terminal_watcher_thread and self._terminal_watcher_thread.is_alive():
            return
        self._terminal_watcher_stop = threading.Event()

        def _watch_loop():
            import psutil
            while not self._terminal_watcher_stop.is_set():
                try:
                    if not self.is_terminal_visible():
                        procs = [p for p in psutil.process_iter(['name']) if p.info.get('name') == 'terminal64.exe']
                        if len(procs) > 1:
                            logger.info("Detected user manual MT5 launch attempt. Restoring terminal to desktop...")
                            self.show_terminal()
                except Exception:
                    pass
                time.sleep(0.2)

        self._terminal_watcher_thread = threading.Thread(
            target=_watch_loop, daemon=True, name="MT5TerminalWatcher"
        )
        self._terminal_watcher_thread.start()

    def hide_terminal(self) -> bool:
        """Hide the MetaTrader 5 terminal window (runs silently in the background with auto-unhide on manual launch)."""
        try:
            import ctypes
            user32 = ctypes.windll.user32
            hwnd = self.get_terminal_hwnd()
            if hwnd:
                SW_HIDE = 0
                user32.ShowWindow(hwnd, SW_HIDE)
                logger.info(f"🙈 MetaTrader 5 terminal window (HWND {hwnd}) hidden in the background.")
                self._start_terminal_watcher()
                return True
        except Exception as e:
            logger.debug(f"Failed to hide MT5 window: {e}")
        return False

    def minimize_terminal(self) -> bool:
        """Minimize MetaTrader 5 terminal window to taskbar (runs in background without stealing focus)."""
        try:
            import ctypes
            user32 = ctypes.windll.user32
            hwnd = self.get_terminal_hwnd()
            if hwnd:
                SW_SHOWMINNOACTIVE = 7
                user32.ShowWindow(hwnd, SW_SHOWMINNOACTIVE)
                logger.info(f"MetaTrader 5 terminal window (HWND {hwnd}) minimized to taskbar.")
                return True
        except Exception as e:
            logger.debug(f"Failed to minimize MT5 window: {e}")
        return False

    def show_terminal(self) -> bool:
        """Show and restore the MetaTrader 5 terminal window on the desktop."""
        try:
            import ctypes
            user32 = ctypes.windll.user32
            hwnd = self.get_terminal_hwnd()
            if hwnd:
                SW_RESTORE = 9
                user32.ShowWindow(hwnd, SW_RESTORE)
                user32.SetForegroundWindow(hwnd)
                logger.info(f"👁️ MetaTrader 5 terminal window (HWND {hwnd}) restored to desktop.")
                return True
        except Exception as e:
            logger.debug(f"Failed to show MT5 window: {e}")
        return False

    def is_terminal_visible(self) -> bool:
        """Check if MetaTrader 5 terminal window is currently visible."""
        try:
            import ctypes
            user32 = ctypes.windll.user32
            hwnd = self.get_terminal_hwnd()
            if hwnd:
                return bool(user32.IsWindowVisible(hwnd))
        except Exception:
            pass
        return False

    def toggle_terminal_visibility(self) -> bool:
        """Toggle MetaTrader 5 terminal visibility. Returns True if now visible, False if hidden."""
        if self.is_terminal_visible():
            self.hide_terminal()
            return False
        else:
            self.show_terminal()
            return True

    # ── Market Data ──────────────────────────────────────────────────────

    @synchronized
    def get_rates(
        self,
        symbol: str | None = None,
        timeframe: str = "H1",
        count: int = 500,
        auto_reconnect: bool = True,
    ) -> pd.DataFrame | None:
        """
        Fetch historical OHLCV data from MT5.

        Args:
            symbol: Trading symbol (defaults to configured XAUUSD).
            timeframe: Timeframe string (M1, M5, M15, M30, H1, H4, D1, W1, MN1).
            count: Number of candles to fetch.
            auto_reconnect: Whether to attempt reconnection if disconnected.

        Returns:
            DataFrame with columns: time, open, high, low, close, tick_volume, spread
        """
        # Smart detection if caller passes timeframe as the first positional argument (e.g. get_rates("M5"))
        if symbol in TIMEFRAME_MAP and (timeframe == "H1" or timeframe not in TIMEFRAME_MAP):
            timeframe = symbol
            symbol = None

        if not self.is_connected():
            if not auto_reconnect or not self.ensure_connected(max_retries=1, retry_delay=0.1):
                return None

        symbol = symbol or self.settings.symbol
        tf = TIMEFRAME_MAP.get(timeframe)

        if tf is None:
            logger.error(f"Invalid timeframe: {timeframe}")
            return None

        rates = mt5.copy_rates_from_pos(symbol, tf.value, 0, count)

        if rates is None or len(rates) == 0:
            error = mt5.last_error()
            logger.error(f"Failed to get rates for {symbol} {timeframe}: {error}")
            return None

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df.set_index("time", inplace=True)

        # Rename columns for consistency
        df.rename(
            columns={
                "tick_volume": "volume",
                "real_volume": "real_volume",
            },
            inplace=True,
        )

        logger.debug(
            f"Fetched {len(df)} candles for {symbol} {timeframe} "
            f"({df.index[0]} → {df.index[-1]})"
        )
        return df

    @synchronized
    def get_rates_range(
        self,
        start_date: datetime,
        end_date: datetime,
        symbol: str | None = None,
        timeframe: str = "H1",
    ) -> pd.DataFrame | None:
        """Fetch historical data for a specific date range."""
        if not self.ensure_connected():
            return None

        symbol = symbol or self.settings.symbol
        tf = TIMEFRAME_MAP.get(timeframe)

        if tf is None:
            logger.error(f"Invalid timeframe: {timeframe}")
            return None

        rates = mt5.copy_rates_range(symbol, tf.value, start_date, end_date)

        if rates is None or len(rates) == 0:
            error = mt5.last_error()
            logger.error(f"Failed to get rate range for {symbol}: {error}")
            return None

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df.set_index("time", inplace=True)
        return df

    @synchronized
    def get_current_tick(self, symbol: str | None = None, auto_reconnect: bool = True) -> dict | None:
        """
        Get the latest tick (bid/ask) for the symbol.

        Returns:
            Dict with: bid, ask, last, volume, time, spread
        """
        if not self.is_connected():
            if not auto_reconnect or not self.ensure_connected(max_retries=1, retry_delay=0.1):
                return None

        symbol = symbol or self.settings.symbol
        tick = mt5.symbol_info_tick(symbol)
        if tick is None or getattr(tick, 'bid', 0.0) == 0.0:
            mt5.symbol_select(symbol, True)
            tick = mt5.symbol_info_tick(symbol)

        if tick is None:
            logger.error(f"Failed to get tick for {symbol}")
            return None

        return {
            "bid": tick.bid,
            "ask": tick.ask,
            "last": tick.last,
            "volume": tick.volume,
            "time": datetime.fromtimestamp(tick.time, tz=timezone.utc),
            "spread": round((tick.ask - tick.bid) * 100, 1),  # In points
        }

    @synchronized
    def get_symbol_info(self, symbol: str | None = None, auto_reconnect: bool = True) -> dict | None:
        """Get symbol specifications (pip value, lot size, etc.)."""
        if not self.is_connected():
            if not auto_reconnect or not self.ensure_connected(max_retries=1, retry_delay=0.1):
                return None

        symbol = symbol or self.settings.symbol
        info = mt5.symbol_info(symbol)

        if info is None:
            logger.error(f"Symbol info not found: {symbol}")
            return None

        return {
            "name": info.name,
            "description": info.description,
            "point": info.point,
            "digits": info.digits,
            "spread": info.spread,
            "trade_contract_size": info.trade_contract_size,
            "volume_min": info.volume_min,
            "volume_max": info.volume_max,
            "volume_step": info.volume_step,
            "trade_stops_level": info.trade_stops_level,
            "swap_long": info.swap_long,
            "swap_short": info.swap_short,
        }

    # ── Account Information ──────────────────────────────────────────────

    @synchronized
    def get_account_info(self, auto_reconnect: bool = True) -> dict | None:
        """Get current account information."""
        if not self.is_connected():
            if not auto_reconnect or not self.ensure_connected():
                return None

        info = mt5.account_info()
        if info is None:
            return None

        return {
            "login": info.login,
            "server": info.server,
            "balance": info.balance,
            "equity": info.equity,
            "margin": info.margin,
            "free_margin": info.margin_free,
            "margin_level": info.margin_level,
            "profit": info.profit,
            "leverage": info.leverage,
            "currency": info.currency,
            "trade_allowed": info.trade_allowed,
        }

    @synchronized
    def get_open_positions(self, symbol: str | None = None, auto_reconnect: bool = True) -> list[dict]:
        """Get all open positions, optionally filtered by symbol."""
        if not self.is_connected():
            if not auto_reconnect or not self.ensure_connected(max_retries=1, retry_delay=0.1):
                return []

        if symbol:
            positions = mt5.positions_get(symbol=symbol)
        else:
            positions = mt5.positions_get()

        if positions is None:
            return []

        return [
            {
                "ticket": pos.ticket,
                "symbol": pos.symbol,
                "type": "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL",
                "volume": pos.volume,
                "price_open": pos.price_open,
                "price_current": pos.price_current,
                "sl": pos.sl,
                "tp": pos.tp,
                "profit": pos.profit,
                "swap": pos.swap,
                "time": datetime.fromtimestamp(pos.time, tz=timezone.utc),
                "comment": pos.comment,
                "magic": pos.magic,
            }
            for pos in positions
        ]

    @synchronized
    def get_pending_orders(self, symbol: str | None = None, auto_reconnect: bool = True) -> list[dict]:
        """Get all pending orders."""
        if not self.is_connected():
            if not auto_reconnect or not self.ensure_connected(max_retries=1, retry_delay=0.1):
                return []

        if symbol:
            orders = mt5.orders_get(symbol=symbol)
        else:
            orders = mt5.orders_get()

        if orders is None:
            return []

        order_type_map = {
            mt5.ORDER_TYPE_BUY_LIMIT: "BUY_LIMIT",
            mt5.ORDER_TYPE_SELL_LIMIT: "SELL_LIMIT",
            mt5.ORDER_TYPE_BUY_STOP: "BUY_STOP",
            mt5.ORDER_TYPE_SELL_STOP: "SELL_STOP",
        }

        return [
            {
                "ticket": order.ticket,
                "symbol": order.symbol,
                "type": order_type_map.get(order.type, "UNKNOWN"),
                "volume": order.volume_current,
                "price": order.price_open,
                "sl": order.sl,
                "tp": order.tp,
                "time": datetime.fromtimestamp(order.time_setup, tz=timezone.utc),
                "comment": order.comment,
                "magic": getattr(order, "magic", 0),
            }
            for order in orders
        ]

    # ── Trade Execution (Primitives) ─────────────────────────────────────

    @synchronized
    def _get_filling_mode(self, symbol: str) -> int:
        """Determine the broker-supported order filling mode (e.g. Exness)."""
        try:
            info = mt5.symbol_info(symbol)
            if info is not None and hasattr(info, "filling_mode"):
                if info.filling_mode & 1:
                    return mt5.ORDER_FILLING_FOK
                elif info.filling_mode & 2:
                    return mt5.ORDER_FILLING_IOC
        except Exception:
            pass
        return mt5.ORDER_FILLING_RETURN

    @staticmethod
    def _sanitize_comment(comment: Any, max_len: int = 27) -> str:
        """Sanitize and truncate comment string for strict MT5 protocol compliance."""
        if not comment:
            return ""
        clean = re.sub(r'[^a-zA-Z0-9_\-]', '_', str(comment))
        return clean[:max_len]

    @synchronized
    def send_market_order(
        self,
        order_type: str,
        symbol: str | None = None,
        volume: float = 0.01,
        sl: float = 0.0,
        tp: float = 0.0,
        comment: str = "XAUUSD_AI_BOT",
        magic: int | None = None,
    ) -> dict | None:
        """
        Send a market order (BUY or SELL).

        Args:
            order_type: "BUY" or "SELL"
            symbol: Trading symbol
            volume: Lot size
            sl: Stop loss price (0 = no SL)
            tp: Take profit price (0 = no TP)
            comment: Order comment
            magic: Magic number for order identification

        Returns:
            Order result dict or None on failure
        """
        if not self.ensure_connected():
            return None

        if magic is None:
            magic = self.settings.magic_number
        symbol = symbol or self.settings.symbol
        volume = self.normalize_volume(volume, symbol)
        if volume <= 0:
            logger.error(f"Refusing order: normalized volume is 0 for {symbol}")
            return None
        tick = mt5.symbol_info_tick(symbol)
        if tick is None or getattr(tick, 'bid', 0.0) == 0.0:
            mt5.symbol_select(symbol, True)
            tick = mt5.symbol_info_tick(symbol)

        if tick is None:
            logger.error(f"Cannot get price for {symbol}")
            return None

        # Determine price based on order type
        if order_type.upper() == "BUY":
            price = tick.ask
            mt5_type = mt5.ORDER_TYPE_BUY
        elif order_type.upper() == "SELL":
            price = tick.bid
            mt5_type = mt5.ORDER_TYPE_SELL
        else:
            logger.error(f"Invalid order type: {order_type}")
            return None

        slippage = int(self.settings.risk_params.get("max_slippage_points", 50))
        safe_comment = self._sanitize_comment(comment, max_len=27)
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": mt5_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": slippage,  # Max price deviation in points
            "magic": magic,
            "comment": safe_comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._get_filling_mode(symbol),
        }

        result = mt5.order_send(request)

        if result is None:
            logger.error(f"Order send returned None: {mt5.last_error()}")
            return None

        result_dict = {
            "retcode": result.retcode,
            "deal": result.deal,
            "order": result.order,
            "volume": result.volume,
            "price": result.price,
            "comment": result.comment,
        }

        if result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.success(
                f"✅ {order_type} {volume} lots {symbol} @ {result.price} "
                f"| SL: {sl} | TP: {tp} | Ticket: {result.order}"
            )
        else:
            logger.error(
                f"❌ Order failed: {result.retcode} — {result.comment}"
            )

        return result_dict

    @synchronized
    def send_pending_order(
        self,
        order_type: str,
        price: float,
        symbol: str | None = None,
        volume: float = 0.01,
        sl: float = 0.0,
        tp: float = 0.0,
        comment: str = "XAUUSD_AI_PENDING",
        magic: int | None = None,
    ) -> dict | None:
        """
        Send a pending order (BUY_LIMIT, SELL_LIMIT, BUY_STOP, SELL_STOP).

        Args:
            order_type: "BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP"
            price: Order execution trigger price
            symbol: Trading symbol (defaults to settings.symbol)
            volume: Lot size
            sl: Stop loss price
            tp: Take profit price
            comment: Order comment
            magic: Magic number

        Returns:
            Order result dict or None on failure
        """
        if not self.ensure_connected():
            return None

        if magic is None:
            magic = self.settings.magic_number
        symbol = symbol or self.settings.symbol
        volume = self.normalize_volume(volume, symbol)
        if volume <= 0:
            logger.error(f"Refusing pending order: normalized volume is 0 for {symbol}")
            return None
        type_map = {
            "BUY_LIMIT": mt5.ORDER_TYPE_BUY_LIMIT,
            "SELL_LIMIT": mt5.ORDER_TYPE_SELL_LIMIT,
            "BUY_STOP": mt5.ORDER_TYPE_BUY_STOP,
            "SELL_STOP": mt5.ORDER_TYPE_SELL_STOP,
        }
        mt5_type = type_map.get(order_type.upper())
        if mt5_type is None:
            logger.error(f"Invalid pending order type: {order_type}")
            return None

        slippage = int(self.settings.risk_params.get("max_slippage_points", 50))
        safe_comment = self._sanitize_comment(comment, max_len=27)
        request = {
            "action": mt5.TRADE_ACTION_PENDING,
            "symbol": symbol,
            "volume": volume,
            "type": mt5_type,
            "price": round(price, 2),
            "sl": round(sl, 2) if sl else 0.0,
            "tp": round(tp, 2) if tp else 0.0,
            "deviation": slippage,
            "magic": magic,
            "comment": safe_comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._get_filling_mode(symbol),
        }

        result = mt5.order_send(request)
        if result is None:
            logger.error(f"Pending order send returned None: {mt5.last_error()}")
            return None

        res_dict = {
            "retcode": result.retcode,
            "order": result.order,
            "price": result.price,
            "volume": result.volume,
            "comment": result.comment,
        }

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"❌ Pending order failed: {result.retcode} — {result.comment}")
            return res_dict

        logger.success(f"📌 {order_type} {volume} lots {symbol} @ {price:.2f} | SL: {sl:.2f} | TP: {tp:.2f} | Order #{result.order}")
        return res_dict

    @synchronized
    def cancel_order(self, order_ticket: int) -> bool:
        """Cancel a pending order by ticket number."""
        if not self.ensure_connected():
            return False

        request = {
            "action": mt5.TRADE_ACTION_REMOVE,
            "order": order_ticket,
        }
        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.success(f"🗑️ Pending order #{order_ticket} canceled successfully")
            return True
        logger.error(f"Failed to cancel order #{order_ticket}: {result.comment if result else mt5.last_error()}")
        return False

    @synchronized
    def modify_position(
        self,
        ticket: int,
        sl: float = 0.0,
        tp: float = 0.0,
    ) -> bool:
        """Modify SL/TP of an existing position."""
        if not self.ensure_connected():
            return False

        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "sl": sl,
            "tp": tp,
        }

        result = mt5.order_send(request)

        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.info(f"Modified position {ticket} | SL: {sl} | TP: {tp}")
            return True

        error = result.comment if result else mt5.last_error()
        logger.error(f"Failed to modify position {ticket}: {error}")
        return False

    @synchronized
    def close_position(
        self,
        ticket: int,
        volume: float | None = None,
        comment: str = "AI_BOT_CLOSE",
    ) -> bool:
        """
        Close an open position (full or partial).

        Args:
            ticket: Position ticket number
            volume: Volume to close (None = close entire position)
            comment: Close comment
        """
        if not self.ensure_connected():
            return False

        # Get current position info
        positions = mt5.positions_get(ticket=ticket)
        if not positions:
            logger.error(f"Position {ticket} not found")
            return False

        position = positions[0]
        symbol = position.symbol
        close_volume = position.volume
        if volume:
            close_volume = min(position.volume, self.normalize_volume(volume, symbol))

        # Determine close order type (opposite of position) with null-safe tick check
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            logger.error(f"Cannot get current price tick to close position {ticket} for {symbol}")
            return False

        if position.type == mt5.ORDER_TYPE_BUY:
            close_type = mt5.ORDER_TYPE_SELL
            price = tick.bid
        else:
            close_type = mt5.ORDER_TYPE_BUY
            price = tick.ask

        slippage = int(self.settings.risk_params.get("max_slippage_points", 50))
        safe_comment = self._sanitize_comment(comment, max_len=27)
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": close_volume,
            "type": close_type,
            "position": ticket,
            "price": price,
            "deviation": slippage,
            "magic": position.magic,
            "comment": safe_comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._get_filling_mode(symbol),
        }

        result = mt5.order_send(request)

        # Failsafe retry: If order failed and a comment was used, retry immediately with empty comment
        if (result is None or result.retcode != mt5.TRADE_RETCODE_DONE) and safe_comment:
            err_msg = str(result.comment if result else mt5.last_error())
            logger.warning(
                f"Close position {ticket} failed with comment '{safe_comment}' ({err_msg}). "
                f"Retrying immediately with clean empty comment..."
            )
            request["comment"] = ""
            result = mt5.order_send(request)

        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.success(
                f"Closed position {ticket} | "
                f"Volume: {close_volume} | "
                f"P&L: ${position.profit:+.2f}"
            )
            return True

        error = result.comment if result else mt5.last_error()
        logger.error(f"Failed to close position {ticket}: {error}")
        return False

    def close_all_positions(self, symbol: str | None = None) -> int:
        """Close all open positions. Returns count of successfully closed."""
        if not self.is_connected() and not self.ensure_connected(max_retries=1, retry_delay=0.1):
            logger.warning("Cannot close positions — MT5 is not connected")
            return 0

        positions = self.get_open_positions(symbol, auto_reconnect=False)
        closed = 0
        for pos in positions:
            if self.close_position(pos["ticket"]):
                closed += 1
        logger.info(f"Closed {closed}/{len(positions)} positions")
        return closed

    # ── Helpers: volume, risk, ownership ─────────────────────────────────

    def normalize_volume(self, volume: float, symbol: str | None = None) -> float:
        """Floor a lot size to the broker's volume step and clamp to [min, max]."""
        try:
            info = mt5.symbol_info(symbol or self.settings.symbol)
        except Exception:
            info = None
        step = float(getattr(info, "volume_step", 0.01) or 0.01) if info else 0.01
        vmin = float(getattr(info, "volume_min", 0.01) or 0.01) if info else 0.01
        vmax = float(getattr(info, "volume_max", 100.0) or 100.0) if info else 100.0
        try:
            vol = float(volume)
        except (TypeError, ValueError):
            return 0.0
        if vol <= 0:
            return 0.0
        steps = int((vol + 1e-9) / step)
        vol = round(steps * step, 8)
        if vol < vmin:
            vol = vmin
        return round(min(vol, vmax), 2)

    @synchronized
    def calc_loss_for_volume(
        self,
        direction: str,
        volume: float,
        entry_price: float,
        stop_loss: float,
        symbol: str | None = None,
    ) -> float | None:
        """
        Exact money lost (positive number, account currency) if a position of
        ``volume`` lots hits ``stop_loss``. Uses the broker's own calculator so
        contract size, tick value and account currency are all correct.
        """
        symbol = symbol or self.settings.symbol
        order_type = mt5.ORDER_TYPE_BUY if direction.upper() == "BUY" else mt5.ORDER_TYPE_SELL
        try:
            profit = mt5.order_calc_profit(order_type, symbol, float(volume), float(entry_price), float(stop_loss))
            if profit is None:
                return None
            return abs(float(profit))
        except Exception as e:
            logger.debug(f"order_calc_profit unavailable: {e}")
            return None

    def is_managed(self, item: dict) -> bool:
        """
        Whether the bot is allowed to manage (trail / auto-close / cancel) a
        position or pending order. By default only orders stamped with the
        bot's magic number on the bot's symbol are touched — manual trades and
        other EAs are left alone. Set execution.manage_external_positions: true
        to manage everything on the bot's symbol.
        """
        symbol = self.settings.symbol
        item_symbol = item.get("symbol") or symbol
        if item_symbol != symbol:
            return False
        if self.settings.execution_params.get("manage_external_positions", False):
            return True
        return int(item.get("magic", 0) or 0) == int(self.settings.magic_number)

    def get_managed_positions(self) -> list[dict]:
        return [p for p in self.get_open_positions() if self.is_managed(p)]

    def get_symbol_ticker(self, symbol: str | None = None) -> dict | None:
        """Tick with a ``spread_pips`` field (used by the Telegram Mini App)."""
        tick = self.get_current_tick(symbol)
        if not tick:
            return None
        tick = dict(tick)
        tick["spread_pips"] = round((tick["ask"] - tick["bid"]) * 10, 1)
        return tick

    # ── Context Manager ──────────────────────────────────────────────────

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()

    @synchronized
    def get_closed_deal_info(self, ticket: int) -> dict | None:
        """Fetch exact closing price, profit, and reason from MT5 deal history."""
        if not self.ensure_connected():
            return None
        try:
            from datetime import timedelta
            now = datetime.now(timezone.utc) + timedelta(days=2)
            from_date = now - timedelta(days=30)
            deals = mt5.history_deals_get(from_date, now, position=ticket)
            if deals and len(deals) > 0:
                # Exit deals: DEAL_ENTRY_OUT (1) and DEAL_ENTRY_OUT_BY (3). A position
                # closed in parts (e.g. the TP1 partial) has several; the P&L is their
                # sum. Only reading the last one dropped the partial's profit from the
                # DB, the stats and the learner.
                exits = [d for d in deals
                         if getattr(d, "entry", None) in (1, 3) and getattr(d, "position_id", 0) == ticket]
                entries = [d for d in deals
                           if getattr(d, "entry", None) == 0 and getattr(d, "position_id", 0) == ticket]
                if exits:
                    last = max(exits, key=lambda d: d.time)
                    vol = sum(float(getattr(d, "volume", 0.0) or 0.0) for d in exits)
                    vwap = (sum(float(d.price) * float(getattr(d, "volume", 0.0) or 0.0) for d in exits) / vol
                            if vol > 0 else float(last.price))
                    entry_commission = sum(float(getattr(d, "commission", 0.0) or 0.0) for d in entries)
                    return {
                        "exit_price": round(vwap, 2),
                        "last_exit_price": float(last.price),
                        "profit": sum(float(d.profit) for d in exits),
                        "swap": sum(float(d.swap) for d in exits),
                        "commission": sum(float(d.commission) for d in exits) + entry_commission,
                        "comment": str(last.comment),
                        "exit_deals": len(exits),
                        "time": datetime.fromtimestamp(last.time, tz=timezone.utc),
                    }
        except Exception as e:
            logger.debug(f"Could not fetch history deal for position #{ticket}: {e}")
        return None

    def get_historical_trades(self, days: int = 30) -> list[dict]:
        """
        Fetch complete closed trades from MT5 deal history reconstructed by position_id.
        Pairs DEAL_ENTRY_IN (0) and DEAL_ENTRY_OUT (1) into unified trade records.
        """
        if not self.ensure_connected():
            return []
        try:
            from datetime import timedelta
            now = datetime.now(timezone.utc) + timedelta(days=2)
            from_date = now - timedelta(days=days)
            deals = mt5.history_deals_get(from_date, now)
            if not deals:
                return []

            positions_map = {}
            for d in deals:
                if not d.symbol:
                    continue
                pos_id = d.position_id
                if pos_id not in positions_map:
                    positions_map[pos_id] = {"in": None, "out": None}
                if d.entry == 0:  # DEAL_ENTRY_IN
                    positions_map[pos_id]["in"] = d
                elif d.entry == 1:  # DEAL_ENTRY_OUT
                    positions_map[pos_id]["out"] = d

            closed_trades = []
            for pos_id, parts in positions_map.items():
                in_d = parts["in"]
                out_d = parts["out"]
                if in_d and out_d:
                    order_type = "BUY" if in_d.type == 0 else "SELL"
                    opened_at = datetime.fromtimestamp(in_d.time, tz=timezone.utc)
                    closed_at = datetime.fromtimestamp(out_d.time, tz=timezone.utc)
                    closed_trades.append({
                        "ticket": pos_id,
                        "symbol": in_d.symbol,
                        "type": order_type,
                        "volume": in_d.volume,
                        "entry_price": float(in_d.price),
                        "exit_price": float(out_d.price),
                        "profit": round(float(out_d.profit), 2),
                        "swap": round(float(out_d.swap), 2),
                        "commission": round(float(out_d.commission), 2),
                        "comment": str(out_d.comment or in_d.comment or ""),
                        "opened_at": opened_at,
                        "closed_at": closed_at,
                        "status": "CLOSED",
                    })
            closed_trades.sort(key=lambda x: x["closed_at"], reverse=True)
            return closed_trades
        except Exception as e:
            logger.error(f"Error fetching MT5 historical trades: {e}")
            return []


_shared_connector: Optional[MT5Connector] = None
_connector_lock = threading.Lock()


def get_mt5_connector() -> MT5Connector:
    """Get or initialize shared MT5Connector singleton instance."""
    global _shared_connector
    if _shared_connector is None:
        with _connector_lock:
            if _shared_connector is None:
                _shared_connector = MT5Connector()
    return _shared_connector

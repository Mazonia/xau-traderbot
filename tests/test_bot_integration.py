"""
End-to-end smoke test: one full TradingBot cycle against a fake MT5 feed.

Exercises the real strategies, regime detector, AI classifier, guardian,
risk manager, trade executor and trailing-stop manager together — only MT5,
Telegram and news I/O are faked.
"""

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

_FREQ = {"M5": "5min", "M15": "15min", "H1": "1h", "H4": "4h", "D1": "1D"}


class FakeMT5:
    """Minimal stand-in for MT5Connector with deterministic trending data."""

    def __init__(self, now):
        self.now = now
        self.orders = []
        self.positions = []
        self.modifications = []

    # connection
    def connect(self, *a, **k): return True
    def ensure_connected(self, *a, **k): return True
    def is_connected(self): return True
    def disconnect(self): pass

    # data
    def get_rates(self, symbol=None, timeframe="H1", count=500, auto_reconnect=True):
        # str hash() is randomized per process — use a stable seed so the
        # generated regime (and therefore the test outcome) is deterministic.
        rng = np.random.default_rng(sum(ord(ch) * 31 ** k for k, ch in enumerate(timeframe)) % 2**32)
        n = count
        drift = np.linspace(0, 60, n)
        close = 2600 + drift + np.cumsum(rng.normal(0, 0.8, n))
        idx = pd.date_range(end=self.now, periods=n, freq=_FREQ.get(timeframe, "1h"), tz="UTC")
        return pd.DataFrame({
            "open": close - rng.normal(0, 0.3, n), "high": close + abs(rng.normal(1.2, 0.4, n)),
            "low": close - abs(rng.normal(1.2, 0.4, n)), "close": close,
            "volume": rng.integers(500, 3000, n).astype(float), "spread": 20, "real_volume": 0,
        }, index=idx)

    def get_current_tick(self, symbol=None, auto_reconnect=True):
        return {"bid": 2660.0, "ask": 2660.2, "last": 0, "volume": 1, "time": self.now, "spread": 20.0}

    def get_account_info(self, auto_reconnect=True):
        return {"login": 1, "server": "Demo", "balance": 10_000.0, "equity": 10_000.0, "margin": 0.0,
                "free_margin": 10_000.0, "margin_level": 0.0, "profit": 0.0, "leverage": 500,
                "currency": "USD", "trade_allowed": True}

    def get_symbol_info(self, symbol=None, auto_reconnect=True):
        return {"name": "XAUUSD", "point": 0.01, "digits": 2, "spread": 20, "trade_contract_size": 100,
                "volume_min": 0.01, "volume_max": 100.0, "volume_step": 0.01, "trade_stops_level": 0}

    def calc_loss_for_volume(self, *a, **k): return None

    # positions / orders
    def get_open_positions(self, symbol=None, auto_reconnect=True): return list(self.positions)
    def get_managed_positions(self): return list(self.positions)
    def get_pending_orders(self, symbol=None, auto_reconnect=True): return []
    def is_managed(self, item): return True
    def get_closed_deal_info(self, ticket): return None
    def get_historical_trades(self, days=30): return []

    def send_market_order(self, **kw):
        self.orders.append(kw)
        return {"retcode": 10009, "order": 1000 + len(self.orders), "deal": 1, "price": kw.get("sl", 0) and 2660.2,
                "volume": kw["volume"], "comment": "done"}

    def modify_position(self, ticket, sl=0.0, tp=0.0):
        self.modifications.append((ticket, sl, tp))
        return True

    def close_position(self, *a, **k): return True
    def cancel_order(self, *a, **k): return True


@pytest.fixture
def bot_factory(tmp_path, monkeypatch):
    import core.bot as core_bot
    monkeypatch.setattr(core_bot, "DATA_DIR", tmp_path)
    monkeypatch.setattr(core_bot, "HEARTBEAT_FILE", tmp_path / "heartbeat.json")
    import execution.trailing_stop as ts_mod
    monkeypatch.setattr(ts_mod, "DATA_DIR", tmp_path)

    def make(now):
        fake = FakeMT5(now)
        with patch("core.bot.MT5Connector", return_value=fake), \
             patch("core.bot.NewsAnalyzer", MagicMock()), \
             patch("core.bot.NewsFetcher", MagicMock()):
            bot = core_bot.TradingBot(start_paused=False)
        bot.telegram = MagicMock()
        for name in ("send_trade_opened", "send_trade_closed", "send_risk_alert", "send_message", "send_bot_status"):
            setattr(bot.telegram, name, AsyncMock())
        bot.economic_events = MagicMock()
        bot.economic_events.is_high_impact_imminent.return_value = (False, "")
        return bot, fake

    return make


@pytest.mark.anyio
async def test_full_cycle_runs_and_writes_heartbeat(bot_factory, tmp_path):
    now = datetime(2026, 11, 25, 14, 0, tzinfo=timezone.utc)  # Wed, London/NY overlap
    bot, fake = bot_factory(now)
    with patch("core.bot.datetime") as dt:
        dt.now.side_effect = lambda tz=None: now
        await bot._run_cycle()
    hb = (tmp_path / "heartbeat.json").read_text(encoding="utf-8")
    assert '"status": "RUNNING"' in hb
    # Every order the bot sends must carry SL/TP and the bot's magic number
    for o in fake.orders:
        assert o["sl"] > 0 and o["tp"] > 0 and o["magic"] == bot.settings.magic_number


@pytest.mark.anyio
async def test_cycle_with_stale_feed_skips_trading(bot_factory, tmp_path):
    now = datetime(2026, 11, 25, 14, 0, tzinfo=timezone.utc)
    bot, fake = bot_factory(now)
    fake.get_current_tick = lambda *a, **k: {"bid": 1, "ask": 1.1, "spread": 10, "time": now - timedelta(hours=2)}
    with patch("core.bot.datetime") as dt:
        dt.now.side_effect = lambda tz=None: now
        await bot._run_cycle()
    assert fake.orders == []
    assert "MARKET_CLOSED" in (tmp_path / "heartbeat.json").read_text(encoding="utf-8")


@pytest.mark.anyio
async def test_cycle_with_kill_switch_still_manages_positions(bot_factory, tmp_path):
    now = datetime(2026, 11, 25, 14, 0, tzinfo=timezone.utc)
    bot, fake = bot_factory(now)
    bot.guardian.set_kill_switch(True)
    fake.positions = [{"ticket": 7, "symbol": "XAUUSD", "type": "BUY", "volume": 0.02, "price_open": 2600.0,
                       "price_current": 2660.0, "sl": 2620.0, "tp": 2700.0, "profit": 120.0, "swap": 0.0,
                       "comment": "day_trading_conf_60", "magic": 123456, "time": now}]
    with patch("core.bot.datetime") as dt:
        dt.now.side_effect = lambda tz=None: now
        await bot._run_cycle()
    assert fake.orders == []                     # no new entries
    assert any(m[0] == 7 for m in fake.modifications)  # but trailing stop still ran
    assert "Kill switch" in (bot._last_block_reason or "")


@pytest.mark.anyio
async def test_cycle_executes_order_with_valid_risk_when_confluence_passes(bot_factory, tmp_path, monkeypatch):
    from strategies.base_strategy import SignalDirection, TradingSignal
    now = datetime(2026, 11, 25, 14, 0, tzinfo=timezone.utc)
    bot, fake = bot_factory(now)
    for name, strat in bot.strategies.items():
        strat.min_confluence_score = 0.0  # force the confluence gate open
        if name == "day_trading":
            strat.enabled = True  # disabled by default since v5; this test drives it explicitly
            strat.generate_signal = lambda df, analysis: TradingSignal(
                direction=SignalDirection.BUY, strategy="day_trading", timeframe="H1", confidence=80,
                entry_price=2660.1, stop_loss=2650.1, take_profit=2680.1, technical_score=80)
        else:
            strat.enabled = False
    # trade_learner is a process-wide singleton: patch via monkeypatch so it is restored afterwards
    monkeypatch.setattr(bot.trade_learner, "screen_prospective_signal", lambda **k: (True, "ok", 0.0))
    bot.regime_detector.is_strategy_recommended = lambda *a, **k: True
    patches = lambda: (patch("database.crud.get_daily_pnl", return_value=0.0),
                       patch("database.crud.get_open_trades", return_value=[]),
                       patch("database.crud.create_trade"), patch("database.crud.create_signal"))

    with patch("core.bot.datetime") as dt:
        dt.now.side_effect = lambda tz=None: now
        p1, p2, p3, p4 = patches()
        with p1, p2, p3, p4:
            with patch.object(type(bot.settings), "active_mode_config", new_callable=lambda: property(lambda self: {"allow_counter_trend": True})):
                await bot._run_cycle()
    assert len(fake.orders) == 1, "expected exactly one order"
    o = fake.orders[0]
    assert o["order_type"] == "BUY"
    assert o["sl"] == 2650.2 and o["tp"] == 2680.2  # re-anchored to live ask 2660.2
    assert 0.01 <= o["volume"] <= bot.risk_manager.max_lot
    assert o["magic"] == bot.settings.magic_number

    # The same closed bar must not be traded twice
    bot.risk_manager._global_last_trade_time = None
    bot.risk_manager._last_trade_times.clear()
    with patch("core.bot.datetime") as dt:
        dt.now.side_effect = lambda tz=None: now
        p1, p2, p3, p4 = patches()
        with p1, p2, p3, p4:
            with patch.object(type(bot.settings), "active_mode_config", new_callable=lambda: property(lambda self: {"allow_counter_trend": True})):
                await bot._run_cycle()
    assert len(fake.orders) == 1

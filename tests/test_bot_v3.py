"""Tests for the v3 orchestrator, news backoff, Telegram hardening and ML pipeline fixes."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from core.bot import TradingBot
from core.guardian import TradingGuardian


def _bare_bot():
    """A TradingBot without running the heavy constructor (no MT5 / models / network)."""
    bot = TradingBot.__new__(TradingBot)
    bot.settings = MagicMock()
    bot.settings.execution_params = {"loop_interval_seconds": 5}
    bot._running = True
    bot._shutdown_event = asyncio.Event()
    bot._cycle_count = 0
    bot._trading_paused = False
    bot._last_block_reason = None
    bot.guardian = TradingGuardian()
    bot.risk_manager = SimpleNamespace(max_daily_loss_pct=5.0)
    bot.telegram = MagicMock()
    bot.telegram.send_risk_alert = AsyncMock()
    bot._write_heartbeat = MagicMock()
    return bot


# ── Main loop never busy-spins ───────────────────────────────────────────

@pytest.mark.anyio
async def test_main_loop_always_sleeps_even_when_cycle_raises():
    bot = _bare_bot()
    calls = {"n": 0}

    async def boom():
        calls["n"] += 1
        if calls["n"] >= 3:
            bot._running = False
        raise RuntimeError("cycle failed")

    bot._run_cycle = boom
    sleeps = []

    async def fake_wait_for(aw, timeout):
        sleeps.append(timeout)
        aw.close()
        raise asyncio.TimeoutError

    with patch("core.bot.asyncio.wait_for", fake_wait_for):
        await bot._main_loop()
    assert calls["n"] == 3
    assert len(sleeps) == 3 and all(s >= 1.0 for s in sleeps)


# ── Entry gate ───────────────────────────────────────────────────────────

def test_entry_gate_respects_regime_should_trade():
    bot = _bare_bot()
    regime = SimpleNamespace(should_trade=False, reasons=["Pausing: high volatility + ranging = dangerous"],
                             regime=SimpleNamespace(value="RANGING"))
    from datetime import datetime, timezone
    now = datetime(2026, 11, 25, 10, 0, tzinfo=timezone.utc)
    tick = {"bid": 1, "ask": 1.1, "time": now}
    reason = bot._entry_block_reason({"balance": 1000, "equity": 1000}, tick, regime, False, "", now)
    assert reason and "Regime filter" in reason


def test_entry_gate_order_pause_then_event_then_guardian():
    bot = _bare_bot()
    from datetime import datetime, timezone
    now = datetime(2026, 11, 25, 10, 0, tzinfo=timezone.utc)
    tick = {"bid": 1, "ask": 1.1, "time": now}
    acct = {"balance": 1000, "equity": 1000}
    bot._trading_paused = True
    assert "paused" in bot._entry_block_reason(acct, tick, None, True, "NFP", now).lower()
    bot._trading_paused = False
    assert "NFP" in bot._entry_block_reason(acct, tick, None, True, "NFP", now)
    assert bot._entry_block_reason(acct, tick, None, False, "", now) is None
    rollover = now.replace(hour=21, minute=10)
    assert "rollover" in bot._entry_block_reason(acct, {**tick, "time": rollover}, None, False, "", rollover).lower()


@pytest.mark.anyio
async def test_block_transitions_logged_once_and_alert_on_critical():
    bot = _bare_bot()
    await bot._report_block_transition("Daily equity loss -6% hit limit")
    await bot._report_block_transition("Daily equity loss -6% hit limit")
    assert bot.telegram.send_risk_alert.await_count == 1
    await bot._report_block_transition("Daily rollover window — spread blow-out shield active")
    assert bot.telegram.send_risk_alert.await_count == 1  # not a critical category
    await bot._report_block_transition(None)
    assert bot._last_block_reason is None


def test_closed_bar_slicing():
    df = pd.DataFrame({"close": [1, 2, 3, 4]})
    assert list(TradingBot._closed(df, True)["close"]) == [1, 2, 3]
    assert list(TradingBot._closed(df, False)["close"]) == [1, 2, 3, 4]
    assert TradingBot._closed(None, True) is None


# ── News backoff ─────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_news_fetcher_backs_off_after_failure():
    from news.news_fetcher import NewsFetcher
    nf = NewsFetcher()
    nf.finnhub_key = "k"
    calls = {"n": 0}

    class FailingClient:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, *a, **k):
            calls["n"] += 1
            raise TimeoutError()

    with patch("news.news_fetcher.httpx.AsyncClient", FailingClient):
        assert await nf.fetch_finnhub_news("general") == []
        assert await nf.fetch_finnhub_news("forex") == []  # skipped by backoff
    assert calls["n"] == 1
    assert nf._backoff["Finnhub"]["failures"] == 1


# ── Telegram hardening ───────────────────────────────────────────────────

def _tg_update(user_id):
    upd = MagicMock()
    upd.effective_chat.id = user_id
    upd.effective_user.id = user_id
    upd.message.photo = [MagicMock()]
    upd.message.reply_text = AsyncMock()
    upd.callback_query = None
    return upd


@pytest.mark.anyio
async def test_unauthorized_photo_does_not_reach_gemini():
    from notifications.telegram_bot import TelegramNotifier
    n = TelegramNotifier()
    n.authorized_ids = {"1"}
    upd = _tg_update(999)
    ctx = MagicMock()
    ctx.bot.get_file = AsyncMock()
    await n._handle_photo_chart_analysis(upd, ctx)
    ctx.bot.get_file.assert_not_called()
    upd.message.reply_text.assert_not_called()


@pytest.mark.anyio
async def test_gemini_failure_never_fabricates_analysis():
    from notifications.telegram_bot import TelegramNotifier
    n = TelegramNotifier()
    n.authorized_ids = {"1"}
    n.settings.gemini.api_key = "fake"
    upd = _tg_update(1)
    status_msg = MagicMock()
    status_msg.edit_text = AsyncMock()
    upd.message.reply_text = AsyncMock(return_value=status_msg)
    ctx = MagicMock()
    f = MagicMock()
    f.download_as_bytearray = AsyncMock(return_value=bytearray(b"img"))
    ctx.bot.get_file = AsyncMock(return_value=f)
    with patch("google.genai.Client", side_effect=RuntimeError("offline")):
        await n._handle_photo_chart_analysis(upd, ctx)
    text = status_msg.edit_text.call_args.args[0]
    assert "unavailable" in text.lower()
    assert "BUY" not in text and "2,725" not in text
    n.settings.gemini.api_key = ""


@pytest.mark.anyio
async def test_killswitch_command_toggles_guardian(tmp_path):
    from notifications.telegram_bot import TelegramNotifier
    n = TelegramNotifier()
    n.authorized_ids = {"1"}
    g = TradingGuardian(data_dir=tmp_path)
    n.bot_instance = SimpleNamespace(guardian=g, _trading_paused=False)
    upd = _tg_update(1)
    upd.effective_message.reply_text = AsyncMock()
    n._get_main_keyboard = MagicMock(return_value=None)
    await n._handle_killswitch(upd, SimpleNamespace(args=["on"]))
    assert g.is_kill_switch_active()
    await n._handle_killswitch(upd, SimpleNamespace(args=["off"]))
    assert not g.is_kill_switch_active()
    # unauthorized users cannot flip it
    await n._handle_killswitch(_tg_update(999), SimpleNamespace(args=["on"]))
    assert not g.is_kill_switch_active()


# ── Learner fix ──────────────────────────────────────────────────────────

def test_learner_rewards_ai_when_it_agreed_with_winner():
    from ai.trade_learner import TradeLearner
    tl = TradeLearner()
    tl.reset_adaptive_state()
    before = tl.component_weights["ai_prediction"]
    tl._adapt_confluence_weights("WIN", {"ai_prediction": "BUY", "direction": "BUY", "sentiment_score": 0})
    assert tl.component_weights["ai_prediction"] > before - 0.01  # normalized, but relatively up
    share_before = before / 100.0
    share_after = tl.component_weights["ai_prediction"] / sum(tl.component_weights.values())
    assert share_after > share_before


def test_federated_multipliers_are_clamped():
    from ai.trade_learner import TradeLearner
    tl = TradeLearner()
    tl.reset_adaptive_state()
    tl.federated_sync.fetch_global_state = lambda: {
        "strategy_multipliers": {"scalping": 99.0, "day_trading": -5, "evil": 3},
        "global_mistakes": ["not-a-dict"],
    }
    tl.sync_federated_state()
    assert all(0.5 <= v <= 1.5 for v in tl.strategy_multipliers.values())


# ── ML pipeline ──────────────────────────────────────────────────────────

def _ohlcv(n=600, seed=0):
    rng = np.random.default_rng(seed)
    close = 2000 + np.cumsum(rng.normal(0, 1.5, n))
    idx = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({
        "open": close + rng.normal(0, 0.3, n), "high": close + 1.5, "low": close - 1.5,
        "close": close, "volume": rng.integers(100, 1000, n).astype(float),
    }, index=idx)


def test_labels_exclude_bars_without_future():
    from scripts.train_ai import engineer_and_label
    df = _ohlcv()
    X, y, cols, clean = engineer_and_label(df, horizon=5)
    assert clean.index[-1] <= df.index[-6]


def test_promotion_gate_keeps_better_model(tmp_path, monkeypatch):
    import scripts.train_ai as tai
    monkeypatch.setattr(tai, "MODELS_DIR", tmp_path)
    df = _ohlcv(900, seed=1)
    monkeypatch.setattr(tai, "fetch_training_data", lambda **k: df)
    first = tai.run_training_pipeline(timeframe="M15", count=900)
    assert first["promoted"] and (tmp_path / "xgboost_classifier.joblib").exists()
    assert (tmp_path / "xgb_metadata.json").exists()
    # Force the deployed model to look unbeatable → new model must not replace it
    monkeypatch.setattr(tai, "evaluate_current_model", lambda *a, **k: 1.01)
    second = tai.run_training_pipeline(timeframe="M15", count=900)
    assert second["promoted"] is False
    assert not list(tmp_path.glob("*.tmp"))


def test_training_reuses_connector_without_disconnecting():
    import scripts.train_ai as tai
    conn = MagicMock()
    conn.get_rates.return_value = _ohlcv(50)
    tai.fetch_training_data("M15", 50, connector=conn)
    conn.disconnect.assert_not_called()
    conn.connect.assert_not_called()

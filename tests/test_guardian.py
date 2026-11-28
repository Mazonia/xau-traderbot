"""Tests for the persisted account-level TradingGuardian."""

from datetime import datetime, timedelta, timezone

from core.guardian import TradingGuardian, active_sessions
from core.state_store import StateStore

# Wednesday 2026-11-25 10:00 UTC — a normal trading time
WED_10 = datetime(2026, 11, 25, 10, 0, tzinfo=timezone.utc)


def _acct(balance=10_000.0, equity=None):
    return {"balance": balance, "equity": balance if equity is None else equity}


def _tick(at=WED_10):
    return {"bid": 2650.0, "ask": 2650.2, "spread": 20, "time": at}


def test_clean_state_allows_entries():
    g = TradingGuardian()
    assert g.entry_block_reason(_acct(), _tick(), now=WED_10, max_daily_loss_pct=5) is None


def test_kill_switch_blocks_and_releases(tmp_path):
    g = TradingGuardian(data_dir=tmp_path)
    assert g.set_kill_switch(True, "test")
    assert (tmp_path / "KILL_SWITCH").exists()
    assert "Kill switch" in g.entry_block_reason(_acct(), _tick(), now=WED_10)
    assert g.set_kill_switch(False)
    assert g.entry_block_reason(_acct(), _tick(), now=WED_10) is None


def test_weekend_and_stale_feed_mean_market_closed():
    g = TradingGuardian()
    saturday = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)
    assert "Weekend" in g.entry_block_reason(_acct(), _tick(saturday), now=saturday)
    stale = _tick(WED_10 - timedelta(minutes=30))
    assert "stale" in g.entry_block_reason(_acct(), stale, now=WED_10)
    # check_market=False ignores market hours (risk manager usage)
    assert g.entry_block_reason(_acct(), stale, now=WED_10, check_market=False) is None


def test_rollover_window_and_friday_cutoff():
    g = TradingGuardian()
    rollover = datetime(2026, 11, 25, 21, 30, tzinfo=timezone.utc)
    assert "rollover" in g.entry_block_reason(_acct(), _tick(rollover), now=rollover).lower()
    friday_late = datetime(2026, 11, 27, 20, 15, tzinfo=timezone.utc)
    assert "Friday" in g.entry_block_reason(_acct(), _tick(friday_late), now=friday_late)
    friday_early = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)
    assert g.entry_block_reason(_acct(), _tick(friday_early), now=friday_early) is None


def test_daily_equity_loss_includes_floating_and_locks_for_the_day():
    g = TradingGuardian()
    assert g.entry_block_reason(_acct(10_000), _tick(), now=WED_10, max_daily_loss_pct=5) is None
    # Floating loss of 6% → locked
    reason = g.entry_block_reason(_acct(10_000, equity=9_400), _tick(), now=WED_10, max_daily_loss_pct=5)
    assert reason and "Daily equity loss" in reason
    # Recovery does not unlock the same day
    later = WED_10 + timedelta(hours=2)
    assert "locked" in g.entry_block_reason(_acct(10_000), _tick(later), now=later, max_daily_loss_pct=5)
    # New UTC day resets
    tomorrow = WED_10 + timedelta(days=1)
    assert g.entry_block_reason(_acct(10_000), _tick(tomorrow), now=tomorrow, max_daily_loss_pct=5) is None


def test_drawdown_reduce_and_suspend():
    g = TradingGuardian()
    g.update_equity(_acct(10_000), now=WED_10)
    assert g.drawdown_size_modifier(_acct(10_000, 9_400)) == 0.5
    assert g.drawdown_size_modifier(_acct(10_000, 9_800)) == 1.0
    g.state.set("day_start_equity", 8_900)  # isolate drawdown from the daily-loss rule
    reason = g.entry_block_reason(_acct(10_000, 8_900), _tick(), now=WED_10, max_daily_loss_pct=50)
    assert reason and "drawdown" in reason.lower()


def test_loss_streak_breaker_trips_and_expires():
    g = TradingGuardian(params={"max_consecutive_losses": 3, "consecutive_loss_pause_minutes": 60})
    for _ in range(2):
        g.record_trade_result(-10, now=WED_10)
    assert g.entry_block_reason(_acct(), _tick(), now=WED_10) is None
    g.record_trade_result(-10, now=WED_10)
    assert "Loss-streak" in g.entry_block_reason(_acct(), _tick(), now=WED_10)
    after = WED_10 + timedelta(minutes=61)
    assert g.entry_block_reason(_acct(), _tick(after), now=after) is None


def test_win_resets_streak():
    g = TradingGuardian(params={"max_consecutive_losses": 3})
    g.record_trade_result(-5, now=WED_10)
    g.record_trade_result(-5, now=WED_10)
    g.record_trade_result(+5, now=WED_10)
    g.record_trade_result(-5, now=WED_10)
    assert g.status()["consecutive_losses"] == 1


def test_timed_pause_is_never_shortened():
    g = TradingGuardian()
    g.pause_entries(60, "big news", now=WED_10)
    g.pause_entries(10, "small news", now=WED_10)  # must not cut the 60-min pause short
    at_30 = WED_10 + timedelta(minutes=30)
    assert "big news" in g.entry_block_reason(_acct(), _tick(at_30), now=at_30)
    at_61 = WED_10 + timedelta(minutes=61)
    assert g.entry_block_reason(_acct(), _tick(at_61), now=at_61) is None


def test_state_survives_restart(tmp_path):
    path = tmp_path / "guardian_state.json"
    g1 = TradingGuardian(state=StateStore(path), params={"max_consecutive_losses": 2})
    g1.update_equity(_acct(12_000), now=WED_10)
    g1.record_trade_result(-1, now=WED_10)
    g1.record_trade_result(-1, now=WED_10)

    g2 = TradingGuardian(state=StateStore(path), params={"max_consecutive_losses": 2})
    assert g2.state.get("peak_equity") == 12_000
    assert "Loss-streak" in g2.entry_block_reason(_acct(12_000), _tick(), now=WED_10)


def test_state_store_atomic_and_corruption_tolerant(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("{not valid json", encoding="utf-8")
    store = StateStore(path)  # must not raise
    assert store.get("x") is None
    store.set("x", 1)
    assert StateStore(path).get("x") == 1
    assert not path.with_suffix(".json.tmp").exists()


def test_active_sessions_from_config():
    cfg = {"asian": {"start": "00:00", "end": "08:00"}, "london": {"start": "08:00", "end": "16:00"},
           "new_york": {"start": "13:00", "end": "21:00"}, "london_ny_overlap": {"start": "13:00", "end": "16:00"}}
    at_14 = datetime(2026, 11, 25, 14, 0, tzinfo=timezone.utc)
    assert set(active_sessions(at_14, cfg)) == {"london", "new_york", "london_ny_overlap"}
    at_3 = datetime(2026, 11, 25, 3, 0, tzinfo=timezone.utc)
    assert active_sessions(at_3, cfg) == ["asian"]
    cfg["asian"]["enabled"] = False
    assert active_sessions(at_3, cfg) == []
    # Wrap-around windows (e.g. 22:00 → 02:00) are supported
    assert "sydney" in active_sessions(at_3.replace(hour=1), {"sydney": {"start": "22:00", "end": "02:00"}})

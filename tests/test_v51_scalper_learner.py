"""
v5.1 — trend-dip scalper, evidence-based learner, time exits, deal aggregation.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from config.settings import get_settings
from core.state_store import StateStore
from strategies.base_strategy import SignalDirection


# ── Helpers ──────────────────────────────────────────────────────────────


def _trend_frame(n, freq, end, start_price, step, seed=0, noise=0.2):
    rng = np.random.default_rng(seed)
    close = start_price + np.arange(n) * step + rng.normal(0, noise, n)
    idx = pd.date_range(end=end, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({
        "open": close - step / 2, "high": close + abs(step) + 0.5, "low": close - abs(step) - 0.5,
        "close": close, "volume": 1000.0,
    }, index=idx)


def _scalp_frames(direction="UP", flush=True):
    """D1 + H1 trending in ``direction``; M15 ends with a sharp counter-move (RSI(2) extreme)."""
    sgn = 1 if direction == "UP" else -1
    d1 = _trend_frame(400, "1D", "2026-11-30", 3000, 2.0 * sgn, seed=1)
    h1 = _trend_frame(500, "1h", "2026-11-30 13:00", 3500, 0.5 * sgn, seed=2)
    m15 = _trend_frame(300, "15min", "2026-11-30 13:45", 3700, 0.1 * sgn, seed=3, noise=0.05)
    if flush:
        # three bars hard against the trend → RSI(2) near 0 (or 100)
        for k, i in enumerate(range(-3, 0)):
            c = m15["close"].iloc[i - 1] - sgn * 6.0
            m15.iloc[i, m15.columns.get_loc("close")] = c
            m15.iloc[i, m15.columns.get_loc("low")] = min(m15["low"].iloc[i], c - 0.5)
            m15.iloc[i, m15.columns.get_loc("high")] = max(m15["high"].iloc[i], c + 0.5)
    return m15, h1, d1


def _scalper(now="2026-11-30 14:00"):
    from strategies.scalping import ScalpingStrategy
    s = ScalpingStrategy()
    s.enabled = True
    s.now_utc = pd.Timestamp(now, tz="UTC").to_pydatetime()
    return s


# ── Scalper v3 ───────────────────────────────────────────────────────────


def test_scalper_is_enabled_rule_based_on_m15():
    from strategies.decision import CONTEXT_FRAMES, STRATEGY_FRAMES
    params = get_settings().trading_params["scalping"]
    assert params["enabled"] is True
    assert STRATEGY_FRAMES["scalping"] == ("M15", "H1")
    assert CONTEXT_FRAMES["scalping"] == ("D1",)
    s = _scalper()
    assert s.self_contained is True
    assert s.min_confluence_score == 0.0
    assert s.active_sessions == []  # the strategy's own UTC window applies, not the mode's session list


def test_scalper_buys_flush_in_uptrend_with_atr_stop_and_1_5r_target():
    m15, h1, d1 = _scalp_frames("UP")
    s = _scalper()
    s.context = {"D1": d1}
    sig = s.run(m15, higher_tf_df=h1)
    assert sig.direction == SignalDirection.BUY, sig.reasons
    risk = sig.entry_price - sig.stop_loss
    atr = s.atr_of(m15)
    assert risk == pytest.approx(2.5 * atr, rel=0.02)
    assert sig.take_profit - sig.entry_price == pytest.approx(1.5 * risk, rel=0.02)


def test_scalper_sells_spike_in_downtrend():
    m15, h1, d1 = _scalp_frames("DOWN")
    s = _scalper()
    s.context = {"D1": d1}
    sig = s.run(m15, higher_tf_df=h1)
    assert sig.direction == SignalDirection.SELL, sig.reasons
    assert sig.stop_loss > sig.entry_price > sig.take_profit


def test_scalper_needs_both_trends_and_the_window():
    m15, h1, d1 = _scalp_frames("UP")
    _, h1_down, _ = _scalp_frames("DOWN")
    s = _scalper()
    s.context = {"D1": d1}
    assert s.run(m15, higher_tf_df=h1_down).direction == SignalDirection.HOLD  # H1 disagrees
    s.context = {}
    assert s.run(m15, higher_tf_df=h1).direction == SignalDirection.HOLD      # no D1 → no bias
    late = _scalper("2026-11-30 21:30")
    late.context = {"D1": d1}
    sig = late.run(m15, higher_tf_df=h1)
    assert sig.direction == SignalDirection.HOLD
    assert any("entry window" in r for r in sig.reasons)
    m15_calm, _, _ = _scalp_frames("UP", flush=False)
    s.context = {"D1": d1}
    assert s.run(m15_calm, higher_tf_df=h1).direction == SignalDirection.HOLD  # no RSI extreme


def test_decision_path_hands_context_to_scalper():
    from strategies.decision import evaluate_strategy
    m15, h1, d1 = _scalp_frames("UP")
    s = _scalper()
    d = evaluate_strategy(
        "scalping", s, m15, h1, regime=None, ai_prediction=None, sentiment=None,
        aggregator=None, regime_detector=None, session_config={}, allow_counter=False,
        now_utc=s.now_utc, context={"D1": d1},
    )
    assert d.should_execute and d.signal.direction == SignalDirection.BUY
    assert d.reason == "rule-based setup"


# ── Time exits ───────────────────────────────────────────────────────────


def test_time_exit_rules():
    from core.bot import TradingBot
    bot = TradingBot.__new__(TradingBot)
    bot.settings = get_settings()
    opened = datetime(2026, 11, 30, 9, 0, tzinfo=timezone.utc)
    assert bot.time_exit_reason("scalping", opened, opened + timedelta(hours=2)) is None
    assert "max hold" in bot.time_exit_reason("scalping", opened, opened + timedelta(hours=6, minutes=1))
    assert "end-of-day" in bot.time_exit_reason("scalping", opened.replace(hour=18), opened.replace(hour=20, minute=5))
    # naive DB timestamps are UTC
    assert "max hold" in bot.time_exit_reason("scalping", opened.replace(tzinfo=None), opened + timedelta(hours=7))
    # trend trades are never time-stopped
    assert bot.time_exit_reason("trend_pullback", opened, opened + timedelta(days=30)) is None


def test_risk_modifier_combines_regime_strategy_and_learner(monkeypatch):
    from core.bot import TradingBot
    bot = TradingBot.__new__(TradingBot)
    bot.settings = get_settings()
    bot.trade_learner = SimpleNamespace(get_size_multiplier=lambda s: 0.8)
    regime = SimpleNamespace(position_size_modifier=0.9)
    assert bot._risk_modifier("scalping", regime) == pytest.approx(0.9 * 0.5 * 0.8)
    assert bot._risk_modifier("trend_pullback", None) == pytest.approx(0.8)
    bot.trade_learner = SimpleNamespace(get_size_multiplier=lambda s: 0.0)
    assert bot._risk_modifier("scalping", regime) == 0.0


def test_engine_time_stop_and_vectorised_clock():
    from backtesting.engine import BacktestConfig, server_to_utc, server_to_utc_index
    idx = pd.DatetimeIndex(["2026-01-15 10:00", "2026-07-15 10:00", "2026-03-09 08:35"], tz="UTC")
    assert list(server_to_utc_index(idx)) == [pd.Timestamp(server_to_utc(t)) for t in idx]
    cfg = BacktestConfig().resolved("scalping")
    assert cfg.max_hold_minutes == 360 and cfg.flatten_after_utc == "20:00"
    assert cfg.breakeven_rr == 999 and cfg.partial_close_pct == 0 and cfg.structural_exit is False
    tp = BacktestConfig().resolved("trend_pullback")
    assert tp.max_hold_minutes == 0 and not tp.flatten_after_utc


def test_engine_scalper_never_holds_past_limits():
    from backtesting.engine import BacktestConfig, run_strategy
    end = "2026-11-27 19:45"
    rng = np.random.default_rng(7)
    n = 6000
    close = 3000 + np.cumsum(rng.normal(0.08, 2.0, n))
    idx = pd.date_range(end=end, periods=n, freq="15min", tz="UTC")
    m15 = pd.DataFrame({"open": close, "high": close + 2, "low": close - 2, "close": close, "volume": 1000.0}, index=idx)
    h1 = m15.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    h4 = m15.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    d1 = _trend_frame(600, "1D", "2026-11-26", 2500, 1.0, seed=4)
    trades = run_strategy("scalping", {"M15": m15, "H1": h1, "H4": h4, "D1": d1},
                          config=BacktestConfig(), use_attention=False)
    for t in trades:
        assert t.bars_held <= 24, t
        assert t.exit_reason in ("SL", "TP", "TIME", "END")


# ── Evidence-based learner ───────────────────────────────────────────────


@pytest.fixture
def fresh_learner(tmp_path):
    from ai.trade_learner import TradeLearner
    fed = SimpleNamespace(enabled=False, client_id="t", sync_url="", global_blend_ratio=0.0,
                          build_telemetry_payload=lambda **k: k, push_lesson=lambda p: None,
                          fetch_global_state=lambda: {})
    return TradeLearner(state=StateStore(tmp_path / "learner.json"), federated=fed)


def _close(learner, r, strategy="scalping", direction="BUY", ticket=[0], opened=None, regime="MODERATE_TREND_UP"):
    ticket[0] += 1
    risk_dollars = 100.0  # 10 price units x 100 oz x 0.1 lot
    return learner.on_trade_closed({
        "ticket": ticket[0], "strategy": strategy, "direction": direction,
        "profit": r * risk_dollars, "volume": 0.1, "entry_price": 3000.0, "stop_loss": 2990.0,
        "balance": 100000.0, "regime": regime,
        "opened_at": opened or datetime(2026, 11, 30, 9, 0, tzinfo=timezone.utc),
    })


def test_learner_does_nothing_on_small_samples(fresh_learner):
    for _ in range(4):
        _close(fresh_learner, -1.0)
    assert fresh_learner.get_size_multiplier("scalping") == 1.0
    ok, why, _ = fresh_learner.screen_prospective_signal("scalping", "BUY", 100, "MODERATE_TREND_UP",
                                                          now=datetime(2026, 11, 30, 9, 30, tzinfo=timezone.utc))
    assert ok, why  # no single-loss "mistake memory" veto any more
    assert fresh_learner.edge_report()["scalping"]["status"] == "LEARNING"


def test_normal_variance_never_drives_size_to_the_floor(fresh_learner):
    # A record matching the backtest (52% x +0.93R / 48% x -0.79R ≈ +0.10R)
    rng = np.random.default_rng(0)
    for _ in range(60):
        _close(fresh_learner, 0.93 if rng.random() < 0.52 else -0.79)
    h = fresh_learner.edge_report()["scalping"]
    assert h["status"] in ("HEALTHY", "UNDERPERFORMING")
    assert 0.75 <= h["size_multiplier"] <= 1.25
    assert not fresh_learner.is_strategy_suspended("scalping")


def test_significantly_negative_edge_suspends_then_probation(fresh_learner):
    for i in range(40):
        _close(fresh_learner, 0.9 if i % 5 == 0 else -1.0)  # 20% wins → ≈ -0.62R/trade
    assert fresh_learner.is_strategy_suspended("scalping")
    ok, why, _ = fresh_learner.screen_prospective_signal("scalping", "BUY", 100, "RANGING")
    assert not ok and "suspended" in why
    assert fresh_learner.get_size_multiplier("scalping") == 0.0
    later = datetime.now(timezone.utc) + timedelta(days=8)
    h = fresh_learner._evaluate_health("scalping", now=later)
    assert h["status"] == "PROBATION"
    assert h["size_multiplier"] == pytest.approx(0.5)


def test_outperformance_raises_size_within_cap(fresh_learner):
    for i in range(60):
        _close(fresh_learner, 1.5 if i % 3 else -1.0)  # ≈ +0.67R/trade
    m = fresh_learner.get_size_multiplier("scalping")
    assert 1.0 < m <= 1.25


def test_context_bucket_vetoed_only_on_evidence(fresh_learner):
    london = datetime(2026, 11, 30, 9, 0, tzinfo=timezone.utc)
    ny = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)
    for i in range(25):
        _close(fresh_learner, -1.0 if i % 6 else 0.9, opened=london)   # BUY / london: losing
        _close(fresh_learner, 1.2 if i % 3 else -1.0, opened=ny)       # BUY / new_york: winning
    vetoed = {(v["direction"], v["session"]) for v in fresh_learner.mistake_memory}
    assert ("BUY", "london") in vetoed and ("BUY", "new_york") not in vetoed
    ok, why, _ = fresh_learner.screen_prospective_signal(
        "scalping", "BUY", 100, "MODERATE_TREND_UP", now=london.replace(hour=10))
    assert not ok and "vetoed" in why
    ok, _, _ = fresh_learner.screen_prospective_signal(
        "scalping", "BUY", 100, "MODERATE_TREND_UP", now=ny.replace(hour=16))
    assert ok


def test_streak_breaker_is_calibrated(fresh_learner):
    for _ in range(5):
        _close(fresh_learner, -1.0)
    assert fresh_learner._cooldown_until.get("scalping") is None  # 5 losses at a 52% win rate: not unusual
    for _ in range(5):
        _close(fresh_learner, -1.0)
    assert fresh_learner._cooldown_until["scalping"] > datetime.now(timezone.utc)


def test_rules_version_change_resets_record(tmp_path):
    from ai.trade_learner import TradeLearner
    store = StateStore(tmp_path / "learner.json")
    fed = SimpleNamespace(enabled=False, client_id="t", sync_url="", build_telemetry_payload=lambda **k: k,
                          push_lesson=lambda p: None, fetch_global_state=lambda: {})
    tl = TradeLearner(state=store, federated=fed)
    for _ in range(3):
        _close(tl, -1.0)
    assert len(tl._ledger("scalping")) == 3
    versions = dict(store.get("versions"))
    versions["scalping"] = "old"
    store.set("versions", versions)
    tl2 = TradeLearner(state=StateStore(tmp_path / "learner.json"), federated=fed)
    assert tl2._ledger("scalping") == []
    assert "scalping@vold" in tl2._state.get("archive", {})


def test_excursions_are_recorded_with_the_trade(fresh_learner):
    pos = {"ticket": 777, "type": "BUY", "price_open": 3000.0, "sl": 2990.0, "price_current": 3000.0}
    for price in (3004.0, 3012.0, 2995.0, 2991.0):
        fresh_learner.observe_open_positions([dict(pos, price_current=price)])
    fresh_learner.observe_open_positions([])  # closed
    fresh_learner.on_trade_closed({"ticket": 777, "strategy": "scalping", "direction": "BUY", "profit": -100.0,
                                   "volume": 0.1, "entry_price": 3000.0, "stop_loss": 2990.0, "balance": 100000.0})
    e = fresh_learner._ledger("scalping")[-1]
    assert e["mfe"] == pytest.approx(1.2) and e["mae"] == pytest.approx(-0.9)
    assert crud_lesson_category(777) == "GAVE_BACK_PROFIT"


def crud_lesson_category(ticket):
    from database import crud
    for lesson in crud.get_recent_lessons(limit=20):
        if lesson.ticket == ticket:
            return lesson.mistake_category
    return None


def test_remote_federated_values_never_change_local_sizing(fresh_learner):
    fresh_learner.federated_sync.fetch_global_state = lambda: {"strategy_multipliers": {"scalping": 0.01}}
    res = fresh_learner.sync_federated_state()
    assert res["status"] == "success"
    assert fresh_learner.get_size_multiplier("scalping") == 1.0


def test_ai_weight_moves_only_on_agreement_evidence(fresh_learner):
    base = fresh_learner.component_weights["ai_prediction"]
    for i in range(30):
        for agree, r in ((True, 1.0), (False, -1.0)):
            fresh_learner.on_trade_closed({
                "ticket": 5000 + 2 * i + agree, "strategy": "day_trading", "direction": "BUY",
                "profit": r * 100.0, "volume": 0.1, "entry_price": 3000.0, "stop_loss": 2990.0,
                "balance": 100000.0, "ai_prediction": "BUY" if agree else "SELL",
            })
    assert fresh_learner.component_weights["ai_prediction"] > base
    assert sum(fresh_learner.component_weights.values()) == pytest.approx(100.0, abs=0.5)


def test_learning_metrics_shape(fresh_learner):
    _close(fresh_learner, 1.5)
    m = fresh_learner.get_learning_metrics()
    assert m["engine"] == "evidence-v4"
    assert "scalping" in m["edge_health"] and "trend_pullback" in m["edge_health"]
    for key in ("strategy_multipliers", "adaptive_weights", "active_mistakes_memorized", "recent_lessons"):
        assert key in m
    from notifications.telegram_bot import TelegramNotifier
    text = TelegramNotifier.format_learning_message(m)
    assert "Scalping (M15)" in text and "LIVE EDGE" in text


# ── Infrastructure fixes ─────────────────────────────────────────────────


def test_closed_deal_info_sums_partial_closes(monkeypatch):
    import core.mt5_connector as mc
    deals = [
        SimpleNamespace(entry=0, position_id=42, price=3000.0, volume=0.2, profit=0.0, swap=0.0, commission=-1.0, time=100, comment=""),
        SimpleNamespace(entry=1, position_id=42, price=3012.0, volume=0.1, profit=120.0, swap=0.0, commission=-0.5, time=200, comment="tp1_partial"),
        SimpleNamespace(entry=1, position_id=42, price=3006.0, volume=0.1, profit=60.0, swap=-2.0, commission=-0.5, time=300, comment="sl"),
    ]
    monkeypatch.setattr(mc.mt5, "history_deals_get", lambda *a, **k: deals, raising=False)
    conn = mc.MT5Connector.__new__(mc.MT5Connector)
    import threading
    conn._lock = threading.RLock()
    monkeypatch.setattr(conn, "ensure_connected", lambda: True, raising=False)
    info = mc.MT5Connector.get_closed_deal_info(conn, 42)
    assert info["profit"] == pytest.approx(180.0)
    assert info["commission"] == pytest.approx(-2.0)
    assert info["swap"] == pytest.approx(-2.0)
    assert info["exit_price"] == pytest.approx(3009.0)
    assert info["exit_deals"] == 2 and info["comment"] == "sl"


def test_mode_switch_keeps_yaml_comments():
    import config.settings as cs
    s = get_settings()
    path = cs.CONFIG_DIR / "trading_params.yaml"
    original = s.active_mode
    try:
        before = path.read_text(encoding="utf-8")
        assert "# " in before
        target = "safe" if original != "safe" else "moderate"
        assert s.set_active_mode(target)
        after = path.read_text(encoding="utf-8")
        assert f"active_mode: {target}" in after
        assert after.count("#") == before.count("#")
    finally:
        s.set_active_mode(original)


# ── v5.1.1: lot cap scales with balance, simultaneous strategies ─────────


def test_lot_cap_scales_with_balance(monkeypatch):
    from execution.risk_manager import RiskManager
    s = get_settings()
    monkeypatch.setitem(s.trading_params, "active_mode", "aggressive")
    rm = RiskManager(SimpleNamespace(get_account_info=lambda: {"balance": 95000.0}))
    assert rm.max_lot == pytest.approx(0.1)
    assert rm.effective_max_lot(95000.0) == pytest.approx(0.38)
    assert rm.effective_max_lot(1000.0) == pytest.approx(0.1)   # fixed cap is the floor
    assert rm.effective_max_lot() == pytest.approx(0.38)        # reads the account when no balance given


def test_cooldown_does_not_block_a_different_strategy(monkeypatch):
    from execution.risk_manager import RiskManager
    rm = RiskManager(SimpleNamespace())
    rm.record_trade_execution(strategy="scalping")
    blocked, _ = rm.check_cooldown("scalping")
    assert blocked
    blocked, why = rm.check_cooldown("trend_pullback")
    assert not blocked, why


def test_simultaneous_signals_all_returned_trend_first(monkeypatch):
    import core.bot as cb
    from strategies.base_strategy import TradingSignal
    from strategies.decision import Decision, RuleBasedConfluence

    def fake_eval(name, strategy, df, *a, **k):
        sig = TradingSignal(direction=SignalDirection.BUY, strategy=name, timeframe="X", confidence=100)
        return Decision(signal=sig, confluence=RuleBasedConfluence(direction=SignalDirection.BUY, strategy_name=name))

    monkeypatch.setattr(cb, "evaluate_strategy", fake_eval)
    bot = cb.TradingBot.__new__(cb.TradingBot)
    bot.settings = get_settings()
    bot.strategies = {"scalping": object(), "trend_pullback": object()}
    bot._attempted_bars = {}
    bot.signal_aggregator = bot.regime_detector = bot.attention_scorer = None
    bot.trade_learner = SimpleNamespace(screen_prospective_signal=lambda **k: (True, "ok", 0.0))
    frame = pd.DataFrame({"close": np.ones(100)}, index=pd.date_range("2026-11-30", periods=100, freq="15min", tz="UTC"))
    closed = {tf: frame for tf in ("M15", "H1", "H4", "D1")}
    out = bot._evaluate_candidates(closed, None, None, None, datetime(2026, 11, 30, 12, tzinfo=timezone.utc))
    assert [s.strategy for s, _ in out] == ["trend_pullback", "scalping"]
    sig, _ = bot._evaluate_strategies(closed, None, None, None, datetime(2026, 11, 30, 12, tzinfo=timezone.utc))
    assert sig.strategy == "trend_pullback"


def test_regime_and_ai_are_computed_once_per_closed_bar():
    from core.bot import TradingBot
    bot = TradingBot.__new__(TradingBot)
    calls = []
    compute = lambda: calls.append(1) or len(calls)
    assert bot._per_bar("ai", ("2026-12-01 10:00", 1), compute) == 1
    assert bot._per_bar("ai", ("2026-12-01 10:00", 1), compute) == 1      # same bar: cached
    assert bot._per_bar("ai", ("2026-12-01 10:15", 1), compute) == 2      # new bar: recomputed
    assert bot._per_bar("ai", ("2026-12-01 10:15", 2), compute) == 3      # new model: recomputed
    assert bot._per_bar("regime", ("2026-12-01 08:00", False), compute) == 4
    assert bot._per_bar("regime", ("2026-12-01 08:00", True), compute) == 5  # news pause toggled
    assert len(calls) == 5

"""v5 — stop sizing regression, shared decision path, exposure caps, AI skill gate, backtest engine."""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest


def _frame(n=600, freq="5min", end="2026-11-25 14:00", seed=1, vol=1.5, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 3600 + np.cumsum(rng.normal(drift, vol, n))
    idx = pd.date_range(end=end, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({
        "open": close - rng.normal(0, 0.3, n), "high": close + abs(rng.normal(vol, 0.4, n)),
        "low": close - abs(rng.normal(vol, 0.4, n)), "close": close,
        "volume": rng.integers(500, 3000, n).astype(float),
    }, index=idx)


# ── Stop sizing regression ────────────────────────────────────────────────


def test_atr_of_computes_when_column_missing():
    from strategies.base_strategy import BaseStrategy
    df = _frame(vol=4.0)
    atr = BaseStrategy.atr_of(df)
    assert atr is not None and atr > 3.0  # real volatility, not the 1.0 fallback


@pytest.mark.parametrize("cls_path,fallback", [
    ("strategies.scalping.ScalpingStrategy", 1.0),
    ("strategies.day_trading.DayTradingStrategy", 2.0),
    ("strategies.swing_trading.SwingTradingStrategy", 5.0),
])
def test_sl_uses_real_atr_on_raw_frame(cls_path, fallback):
    """v4 passed the raw (indicator-less) frame to generate_signal → every stop used the fallback ATR."""
    import importlib
    from strategies.base_strategy import SignalDirection
    mod, cls = cls_path.rsplit(".", 1)
    strat = getattr(importlib.import_module(mod), cls)()
    raw = _frame(vol=6.0)
    assert "atr" not in raw.columns
    sl, _ = strat.get_sl_tp(raw, SignalDirection.BUY, 3600.0)
    expected = strat.atr_of(raw) * strat.atr_sl_multiplier
    assert abs((3600.0 - sl) - expected) < 0.02
    assert (3600.0 - sl) > fallback * strat.atr_sl_multiplier * 2


def test_scalping_uses_injected_clock():
    from strategies.scalping import ScalpingStrategy
    s = ScalpingStrategy()
    s.now_utc = datetime(2026, 11, 25, 3, 0, tzinfo=timezone.utc)
    assert s.current_time().hour == 3


# ── Exposure caps ────────────────────────────────────────────────────────


def _risk_manager(positions, balance=10_000.0):
    from core.guardian import TradingGuardian
    from execution.risk_manager import RiskManager
    mt5 = MagicMock()
    mt5.get_managed_positions.return_value = positions
    mt5.get_account_info.return_value = {"balance": balance}
    mt5.calc_loss_for_volume.return_value = None
    mt5.get_symbol_info.return_value = {"trade_contract_size": 100}
    return RiskManager(mt5, guardian=TradingGuardian(params={}))


def _pos(direction, entry=3600.0, sl=3590.0, volume=0.1):
    return {"type": direction, "price_open": entry, "sl": sl, "volume": volume}


def test_position_risk_zero_once_stop_protects_entry():
    rm = _risk_manager([])
    assert rm.position_risk_amount(_pos("BUY", sl=3590.0, volume=0.1)) == pytest.approx(100.0)
    assert rm.position_risk_amount(_pos("BUY", sl=3601.0)) == 0.0
    assert rm.position_risk_amount(_pos("SELL", entry=3600.0, sl=3599.0)) == 0.0


def test_same_direction_cap(monkeypatch):
    rm = _risk_manager([_pos("BUY", sl=3605.0), _pos("BUY", sl=3605.0)])
    monkeypatch.setattr(type(rm), "max_positions_per_direction", property(lambda self: 2))
    ok, why = rm.check_exposure("BUY", 10.0)
    assert not ok and "per direction" in why
    ok, _ = rm.check_exposure("SELL", 10.0)
    assert ok


def test_total_open_risk_cap(monkeypatch):
    rm = _risk_manager([_pos("BUY", volume=0.3)])  # $300 at risk on $10k
    monkeypatch.setattr(type(rm), "max_total_risk_pct", property(lambda self: 4.0))  # $400 budget
    monkeypatch.setattr(type(rm), "max_positions_per_direction", property(lambda self: 5))
    assert rm.check_exposure("SELL", 50.0)[0]
    ok, why = rm.check_exposure("SELL", 150.0)
    assert not ok and "budget" in why


# ── AI skill gate ────────────────────────────────────────────────────────


def test_unskilled_model_is_not_trusted():
    from ai.signal_classifier import SignalClassifier
    c = SignalClassifier()
    c.metadata = {"metrics": {"balanced_accuracy": 0.3647}}  # the deployed model at v4
    assert not c.has_skill
    c.metadata = {"metrics": {"balanced_accuracy": 0.46}}
    assert c.has_skill
    c.metadata = {}
    assert not c.has_skill


# ── Trend pullback strategy ──────────────────────────────────────────────


def _uptrend_with_pullback():
    """D1 uptrend + H4 uptrend whose last closed bar dips through EMA20 and closes above it."""
    d1 = _frame(n=400, freq="1D", end="2026-11-24", seed=5, vol=5, drift=3.0)
    h4 = _frame(n=300, freq="4h", end="2026-11-25 12:00", seed=6, vol=2, drift=1.0)
    ema20 = h4["close"].ewm(span=20, adjust=False).mean()
    last = h4.index[-1]
    h4.loc[last, "low"] = ema20.iloc[-2] - 5
    h4.loc[last, "close"] = ema20.iloc[-2] + 3
    h4.loc[last, "high"] = h4.loc[last, "close"] + 1
    return h4, d1


def test_trend_pullback_buys_dip_in_daily_uptrend():
    from strategies.base_strategy import SignalDirection
    from strategies.trend_pullback import TrendPullbackStrategy
    s = TrendPullbackStrategy()
    h4, d1 = _uptrend_with_pullback()
    assert s.daily_trend(d1) == "UP"
    a = s.analyze(h4.copy(), higher_tf_df=d1)
    sig = s.generate_signal(h4, a)
    assert sig.direction == SignalDirection.BUY
    risk = sig.entry_price - sig.stop_loss
    assert risk == pytest.approx(2.0 * s.atr_of(h4), rel=0.01)
    assert sig.take_profit > sig.entry_price + 5 * risk  # distant safety target only


def test_trend_pullback_never_trades_against_daily_trend():
    from strategies.base_strategy import SignalDirection
    from strategies.trend_pullback import TrendPullbackStrategy
    s = TrendPullbackStrategy()
    h4, d1 = _uptrend_with_pullback()
    d1_down = d1.copy()
    d1_down[["open", "high", "low", "close"]] = d1_down[["open", "high", "low", "close"]].iloc[::-1].to_numpy()
    assert s.daily_trend(d1_down) == "DOWN"
    sig = s.generate_signal(h4, s.analyze(h4.copy(), higher_tf_df=d1_down))
    assert sig.direction != SignalDirection.BUY


def test_self_contained_strategy_bypasses_confluence_gate():
    from strategies.decision import evaluate_strategy
    from strategies.signal_aggregator import SignalAggregator
    from strategies.trend_pullback import TrendPullbackStrategy
    h4, d1 = _uptrend_with_pullback()
    regime = MagicMock(should_trade=True)
    d = evaluate_strategy("trend_pullback", TrendPullbackStrategy(), h4, d1, regime,
                          ai_prediction=None, sentiment=None, aggregator=SignalAggregator(adaptive=False),
                          regime_detector=MagicMock(), session_config={}, allow_counter=False,
                          now_utc=datetime(2026, 11, 25, 12, tzinfo=timezone.utc))
    assert d.should_execute and d.signal.direction.value == "BUY"


def test_trend_pullback_trails_from_first_bar_without_partial():
    from core.state_store import StateStore
    from execution.trailing_stop import TrailingStopManager
    mt5 = MagicMock()
    mt5.get_symbol_info.return_value = {"trade_stops_level": 0, "point": 0.01}
    tm = TrailingStopManager(mt5, state=StateStore(None))
    rules = tm._rules_for("trend_pullback")
    assert rules["partial_close_pct"] == 0 and rules["trail_only_after_breakeven"] is False
    # price +1.5 ATR (would trigger the default 1.2R partial for other strategies)
    pos = {"ticket": 1, "price_open": 3600.0, "price_current": 3615.0, "sl": 3580.0, "tp": 3800.0,
           "type": "BUY", "volume": 0.1}
    tm._update_position(pos, current_atr=10.0, rules=rules)
    mt5.close_position.assert_not_called()                 # no partial close
    mt5.modify_position.assert_called_once()
    assert mt5.modify_position.call_args.kwargs["sl"] == pytest.approx(3585.0)  # 3615 - 3*10, ratcheted up


def test_learner_gating_follows_config(monkeypatch):
    from config.settings import get_settings
    from strategies.decision import learner_gating_enabled
    # v5.1: the evidence-based learner is safe for validated strategies too
    assert learner_gating_enabled("trend_pullback") is True
    assert learner_gating_enabled("scalping") is True
    tp = dict(get_settings().trading_params["trend_pullback"], learner_gating=False)
    monkeypatch.setitem(get_settings().trading_params, "trend_pullback", tp)
    assert learner_gating_enabled("trend_pullback") is False


# ── Backtest engine ──────────────────────────────────────────────────────


def test_server_time_to_utc():
    from backtesting.engine import server_to_utc
    # Winter: broker UTC+2
    assert server_to_utc(pd.Timestamp("2026-01-15 10:00", tz="UTC")).hour == 8
    # Summer (US DST): broker UTC+3
    assert server_to_utc(pd.Timestamp("2026-07-15 10:00", tz="UTC")).hour == 7


def test_engine_runs_without_lookahead_and_reports_in_r():
    from backtesting.engine import BacktestConfig, run_strategy, summarize
    end = "2026-11-25 20:00"
    frames = {
        "H1": _frame(n=1400, freq="1h", end=end, seed=2, vol=4, drift=0.4),
        "H4": _frame(n=700, freq="4h", end=end, seed=3, vol=8, drift=1.0),
    }
    trades = run_strategy("day_trading", frames, config=BacktestConfig(structural_exit=True), use_attention=False)
    for t in trades:
        assert t.entry_time > t.signal_time          # fills strictly after the signal bar
        assert t.risk > 0
        assert -3.0 < t.r_multiple < 10.0            # bounded by stop/target geometry
    s = summarize(trades)
    assert s["trades"] == len(trades)

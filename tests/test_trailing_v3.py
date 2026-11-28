"""Tests for the v3 trailing stop manager (restart-safe, trail-after-breakeven)."""

from unittest.mock import MagicMock

from core.state_store import StateStore
from execution.trailing_stop import TrailingStopManager, strategy_from_comment


def _mt5(positions, managed=True):
    m = MagicMock()
    m.get_open_positions.return_value = positions
    m.close_position.return_value = True
    m.modify_position.return_value = True
    m.get_current_tick.return_value = {"bid": 0, "ask": 0, "spread": 20}
    m.get_symbol_info.return_value = {"trade_stops_level": 0, "point": 0.01}
    m.is_managed.side_effect = lambda p: managed
    return m


def _pos(**kw):
    base = {"ticket": 1, "symbol": "XAUUSD", "type": "BUY", "volume": 0.04, "price_open": 2000.0,
            "price_current": 2000.0, "sl": 1970.0, "tp": 2090.0, "comment": "swing_trading_conf_70", "magic": 123456}
    base.update(kw)
    return base


def test_fresh_swing_trade_is_not_choked_by_tight_atr_trail():
    """Old behaviour moved a 30-pt swing SL to 8 pts on the first cycle. Never again."""
    mt5 = _mt5([_pos(price_current=2001.0)])
    ts = TrailingStopManager(mt5)
    ts.update_all_positions(current_atr=4.0)
    mt5.modify_position.assert_not_called()
    mt5.close_position.assert_not_called()


def test_breakeven_and_partial_then_trailing_locks_profit():
    mt5 = _mt5([_pos(price_current=2036.0)])  # +36 > 1.2R (risk 30)
    ts = TrailingStopManager(mt5)
    ts.breakeven_rr = 1.2
    ts.update_all_positions(current_atr=4.0)
    mt5.close_position.assert_called_once_with(1, volume=0.02, comment="tp1_partial")
    first_sl = mt5.modify_position.call_args_list[0].kwargs["sl"]
    assert first_sl == 2000.2  # entry + spread buffer
    # Same cycle: trailing may tighten further above entry (2036 - 8 = 2028)
    last_sl = mt5.modify_position.call_args_list[-1].kwargs["sl"]
    assert last_sl >= first_sl


def test_restart_does_not_repeat_partial_close(tmp_path):
    """After a restart the SL already sits above entry → treat breakeven/partial as done."""
    state = StateStore(tmp_path / "trail.json")
    mt5 = _mt5([_pos(volume=0.02, sl=2000.2, price_current=2010.0)])
    ts = TrailingStopManager(mt5, state=state)
    ts.update_all_positions(current_atr=4.0)
    mt5.close_position.assert_not_called()
    assert 1 in ts._partial_closed and 1 in ts._breakeven_applied


def test_persisted_initial_risk_survives_restart(tmp_path):
    path = tmp_path / "trail.json"
    mt5 = _mt5([_pos(price_current=2005.0)])
    TrailingStopManager(mt5, state=StateStore(path)).update_all_positions(current_atr=4.0)
    rec = StateStore(path).get("positions")["1"]
    assert rec["risk"] == 30.0 and rec["partial"] is False


def test_micro_modifications_are_skipped():
    mt5 = _mt5([_pos(sl=2020.0, price_current=2028.1)])  # proposed 2020.1 vs current 2020.0
    ts = TrailingStopManager(mt5)
    ts.update_all_positions(current_atr=4.0)  # min step = 0.4
    mt5.modify_position.assert_not_called()


def test_unmanaged_positions_are_left_alone():
    mt5 = _mt5([_pos(price_current=2050.0, magic=0)], managed=False)
    ts = TrailingStopManager(mt5)
    ts.update_all_positions(current_atr=4.0)
    mt5.modify_position.assert_not_called()
    mt5.close_position.assert_not_called()


def test_per_strategy_atr_is_used():
    mt5 = _mt5([_pos(sl=2010.0, price_current=2040.0, comment="scalping_conf_60")])
    ts = TrailingStopManager(mt5)
    ts.update_all_positions(current_atr=20.0, atr_by_strategy={"scalping": 2.0})
    # scalping ATR 2 → trail 4 → SL 2036 (H1 ATR 20 would give 2000 and never move)
    assert mt5.modify_position.call_args.kwargs["sl"] == 2036.0


def test_sell_side_symmetry():
    mt5 = _mt5([_pos(type="SELL", price_open=2000.0, sl=2030.0, tp=1910.0, price_current=1964.0)])
    ts = TrailingStopManager(mt5)
    ts.breakeven_rr = 1.2
    ts.update_all_positions(current_atr=4.0)
    sls = [c.kwargs["sl"] for c in mt5.modify_position.call_args_list]
    assert sls[0] == 1999.8
    assert all(s <= 2000.0 for s in sls)


def test_strategy_from_comment():
    assert strategy_from_comment("scalping_conf_59") == "scalping"
    assert strategy_from_comment("day_trading|conf=60") == "day_trading"
    assert strategy_from_comment("swing_trading_conf_70") == "swing_trading"
    assert strategy_from_comment("DASHBOARD_MANUAL") == "unknown"

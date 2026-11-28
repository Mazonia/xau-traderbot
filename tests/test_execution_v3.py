"""Tests for v3 execution: price re-anchoring, sizing guards, deal-sync retries."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from core.guardian import TradingGuardian
from execution.risk_manager import RiskManager
from execution.trade_executor import TradeExecutor
from strategies.base_strategy import SignalDirection, TradingSignal


def _signal(direction=SignalDirection.BUY, entry=2000.0, sl=1990.0, tp=2020.0, strategy="day_trading"):
    return TradingSignal(direction=direction, strategy=strategy, timeframe="H1", confidence=70,
                         entry_price=entry, stop_loss=sl, take_profit=tp, technical_score=70)


def _mt5():
    m = MagicMock()
    m.get_account_info.return_value = {"balance": 10_000.0, "equity": 10_000.0, "margin": 0.0,
                                       "free_margin": 10_000.0, "margin_level": 0.0, "trade_allowed": True}
    m.get_symbol_info.return_value = {"trade_contract_size": 100, "point": 0.01, "volume_step": 0.01,
                                      "volume_min": 0.01, "volume_max": 100.0, "trade_stops_level": 0}
    m.get_open_positions.return_value = []
    m.calc_loss_for_volume.return_value = None
    return m


# ── Re-anchoring ─────────────────────────────────────────────────────────

def test_reanchor_preserves_distances_at_live_price():
    ex = TradeExecutor(_mt5(), MagicMock())
    ok, _, entry, sl, tp = ex.reanchor_to_market(_signal(), {"bid": 2001.8, "ask": 2002.0})
    assert ok and entry == 2002.0 and sl == 1992.0 and tp == 2022.0


def test_reanchor_rejects_runaway_price():
    ex = TradeExecutor(_mt5(), MagicMock())
    ok, reason, *_ = ex.reanchor_to_market(_signal(), {"bid": 2005.8, "ask": 2006.0})  # 60% of SL
    assert not ok and "drifted" in reason


def test_reanchor_sell_uses_bid():
    ex = TradeExecutor(_mt5(), MagicMock())
    ok, _, entry, sl, tp = ex.reanchor_to_market(
        _signal(SignalDirection.SELL, entry=2000.0, sl=2010.0, tp=1980.0), {"bid": 1999.0, "ask": 1999.2})
    assert ok and entry == 1999.0 and sl == 2009.0 and tp == 1979.0


def test_execute_signal_sends_reanchored_levels():
    mt5 = _mt5()
    mt5.get_current_tick.return_value = {"bid": 2001.0, "ask": 2001.2, "spread": 20}
    mt5.send_market_order.return_value = {"retcode": 10009, "order": 77, "price": 2001.2, "comment": "done"}
    risk = MagicMock()
    risk.can_trade.return_value = (True, "ok")
    risk.check_conflicting_positions.return_value = False
    risk.calculate_lot_size.return_value = 0.05
    risk.validate_trade.return_value = (True, "ok")
    ex = TradeExecutor(mt5, risk)
    with patch("database.crud.create_trade"), patch("database.crud.create_signal"):
        res = ex.execute_signal(_signal(), confluence_score=70)
    kwargs = mt5.send_market_order.call_args.kwargs
    assert kwargs["sl"] == 1991.2 and kwargs["tp"] == 2021.2
    assert res["ticket"] == 77
    assert risk.calculate_lot_size.call_args.kwargs["direction"] == "BUY"


# ── Sizing ───────────────────────────────────────────────────────────────

def test_min_lot_over_risk_is_refused(monkeypatch):
    mt5 = _mt5()
    mt5.get_account_info.return_value = {"balance": 100.0, "equity": 100.0}
    rm = RiskManager(mt5)
    rm.max_risk_pct = 1.0  # $1 budget; 0.01 lot with $20 stop = $20 → 20× budget
    assert rm.calculate_lot_size(2000.0, 1980.0) == 0.0
    ok, reason = rm.validate_trade("BUY", 2000.0, 1980.0, 2040.0, 0.0)
    assert not ok and "positive" in reason.lower()


def test_lot_size_floors_to_step_never_rounds_up():
    mt5 = _mt5()
    rm = RiskManager(mt5)
    rm.max_risk_pct = 0.1  # $10 budget
    mt5.get_symbol_info.return_value["volume_min"] = 0.001
    mt5.get_symbol_info.return_value["volume_step"] = 0.001
    lot = rm.calculate_lot_size(2000.0, 1997.0)  # $10 / $300 per lot = 0.0333 lots
    assert lot <= 0.034  # floored, never rounded up past the budget
    assert lot * 300 <= 10.0 + 1e-9


def test_broker_exact_loss_used_when_available():
    mt5 = _mt5()
    mt5.calc_loss_for_volume.return_value = 2000.0  # broker says $2000 per lot at the stop
    rm = RiskManager(mt5)
    rm.max_risk_pct = 1.0  # $100 budget → 0.05 lots
    assert rm.calculate_lot_size(2000.0, 1990.0, direction="BUY") == 0.05


def test_guardian_blocks_through_risk_manager(tmp_path):
    g = TradingGuardian(data_dir=tmp_path)
    g.set_kill_switch(True)
    mt5 = _mt5()
    mt5.get_current_tick.return_value = {"bid": 2000, "ask": 2000.2, "spread": 20}
    with patch("database.crud.get_daily_pnl", return_value=0.0), patch("database.crud.get_open_trades", return_value=[]):
        ok, reason = RiskManager(mt5, guardian=g).can_trade("XAUUSD")
    assert not ok and "Kill switch" in reason


# ── Deal sync ────────────────────────────────────────────────────────────

def _db_trade(ticket=555):
    t = MagicMock()
    t.ticket, t.strategy, t.order_type, t.entry_price = ticket, "scalping", "BUY", 2000.0
    t.regime, t.confluence_score, t.sentiment_score = "RANGING", 60.0, 0.0
    return t


def test_sync_waits_for_deal_history_instead_of_recording_fake_zero():
    mt5 = _mt5()
    mt5.get_closed_deal_info.return_value = None
    mt5.get_historical_trades.return_value = []
    ex = TradeExecutor(mt5, MagicMock())
    with patch("database.crud.get_open_trades", return_value=[_db_trade()]), \
         patch("database.crud.close_trade") as close:
        assert ex.sync_positions() == []
        close.assert_not_called()
        # Deal appears on a later cycle → recorded with real numbers
        mt5.get_closed_deal_info.return_value = {"exit_price": 1990.0, "profit": -50.0, "swap": 0.0,
                                                 "commission": -1.0, "comment": "sl", "time": datetime.now(timezone.utc)}
        events = ex.sync_positions()
        assert len(events) == 1 and events[0]["profit"] == -50.0
        close.assert_called_once()


def test_closed_trades_feed_guardian_loss_streak():
    mt5 = _mt5()
    mt5.get_closed_deal_info.return_value = {"exit_price": 1990.0, "profit": -50.0, "swap": 0.0,
                                             "commission": 0.0, "comment": "sl", "time": datetime.now(timezone.utc)}
    mt5.get_historical_trades.return_value = []
    risk = MagicMock()
    ex = TradeExecutor(mt5, risk)
    with patch("database.crud.get_open_trades", return_value=[_db_trade()]), patch("database.crud.close_trade"):
        ex.sync_positions()
    risk.guardian.record_trade_result.assert_called_once_with(-50.0)

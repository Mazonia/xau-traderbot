"""v5.3 — price-action primitives and the two mechanised discretionary methods
(sr_retest = The CoffieFX, icc = Trades By Sci). Synthetic bars, no MT5."""

import numpy as np
import pandas as pd

from strategies.base_strategy import SignalDirection
from strategies.price_action import (
    cluster_levels, is_bearish_conf, is_bullish_conf, swing_points,
)


def _bars(rows, start="2026-01-05 00:00", freq="1h"):
    idx = pd.date_range(start=start, periods=len(rows), freq=freq, tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


def _from_closes(closes, start="2026-01-05 00:00", freq="1h", wick=0.5):
    rows, prev = [], closes[0]
    for c in closes:
        o = prev
        rows.append((o, max(o, c) + wick, min(o, c) - wick, c))
        prev = c
    return _bars(rows, start, freq)


# ── Primitives ───────────────────────────────────────────────────────────

def test_swing_points_never_confirm_the_last_n_bars():
    df = _from_closes([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])   # still rising: the top is unconfirmed
    hi, lo = swing_points(df, n=2)
    assert len(hi) == 0


def test_swing_points_find_a_confirmed_peak():
    df = _from_closes([1, 2, 3, 6, 3, 2, 1])
    hi, _ = swing_points(df, n=2)
    assert list(hi) == [3]


def test_cluster_levels_needs_repeat_touches():
    # two peaks near 110, one lone trough at 100
    closes = [100, 104, 110, 104, 101, 105, 110.3, 105, 102, 100.5, 103]
    df = _from_closes(closes, wick=0.2)
    levels = cluster_levels(df, n=2, tolerance=1.0, min_touches=2)
    assert len(levels) == 1 and abs(levels[0].price - 110.4) < 1.0


def test_confirmation_candles():
    bear = pd.Series({"open": 10, "high": 10.2, "low": 8.8, "close": 9})
    engulf = pd.Series({"open": 8.9, "high": 10.6, "low": 8.8, "close": 10.5})
    assert is_bullish_conf(bear, engulf) == "bullish engulfing"
    pin = pd.Series({"open": 10, "high": 10.4, "low": 7.0, "close": 10.3})
    assert is_bullish_conf(bear, pin) == "bullish rejection"
    assert is_bearish_conf(bear, engulf) == ""
    bull = pd.Series({"open": 9, "high": 10.2, "low": 8.8, "close": 10})
    bear_engulf = pd.Series({"open": 10.1, "high": 10.3, "low": 8.7, "close": 8.8})
    assert is_bearish_conf(bull, bear_engulf) == "bearish engulfing"


# ── sr_retest (TCF) ──────────────────────────────────────────────────────

def test_sr_retest_buys_a_rejection_at_support_in_an_uptrend():
    from strategies.sr_retest import SRRetestStrategy
    s = SRRetestStrategy()
    # H1: a bearish bar, then a bullish engulfing bar that wicks into 100 and closes above it
    h1 = _bars([(103, 103.5, 101.5, 102)] * 30 + [(102.5, 102.6, 100.8, 101), (100.9, 103.4, 99.9, 103.2)])
    analysis = {"current_price": 103.2, "atr": 2.0, "levels": [100.0, 110.0], "d1_trend": "UP"}
    sig = s.generate_signal(h1, analysis)
    assert sig.direction == SignalDirection.BUY
    assert sig.stop_loss < 99.9                  # below the confirmation candle
    assert sig.take_profit <= 110.0               # nearest level (or the R cap)


def test_sr_retest_respects_the_daily_trend():
    from strategies.sr_retest import SRRetestStrategy
    s = SRRetestStrategy()
    h1 = _bars([(103, 103.5, 101.5, 102)] * 30 + [(102.5, 102.6, 100.8, 101), (100.9, 103.4, 99.9, 103.2)])
    analysis = {"current_price": 103.2, "atr": 2.0, "levels": [100.0, 110.0], "d1_trend": "DOWN"}
    assert s.generate_signal(h1, analysis).direction == SignalDirection.HOLD


def test_sr_retest_skips_when_next_level_is_too_close():
    from strategies.sr_retest import SRRetestStrategy
    s = SRRetestStrategy()
    h1 = _bars([(103, 103.5, 101.5, 102)] * 30 + [(102.5, 102.6, 100.8, 101), (100.9, 103.4, 99.9, 103.2)])
    analysis = {"current_price": 103.2, "atr": 2.0, "levels": [100.0, 104.0], "d1_trend": "UP"}
    assert s.generate_signal(h1, analysis).direction == SignalDirection.HOLD


# ── ICC (Trades By Sci) ──────────────────────────────────────────────────

def _icc_frames():
    """H4: range, swing high at 110, then a close above it (indication).
    H1 after the break: run to 116, pull back ~45% of the leg to 109.5, then close back above
    the correction's lower high."""
    h4_closes = [100, 103, 106, 110, 106, 103, 101, 104, 107, 109, 112]
    h4 = _from_closes(h4_closes, start="2026-01-01 00:00", freq="4h", wick=0.3)
    break_close = h4.index[-1] + pd.Timedelta(hours=4)
    h1_closes = [113, 115, 116, 114.5, 113, 111, 109.5, 110.5, 115.0]
    h1 = _from_closes(h1_closes, start=break_close, freq="1h", wick=0.3)
    pre = _from_closes([108] * 40, start=break_close - pd.Timedelta(hours=40), freq="1h", wick=0.3)
    h1 = pd.concat([pre, h1])
    return h1, h4


def test_icc_finds_indication_correction_continuation():
    from strategies.icc import ICCStrategy
    s = ICCStrategy()
    s.swing_n = 2
    h1, h4 = _icc_frames()
    sig = s.generate_signal(h1, {"current_price": float(h1['close'].iloc[-1]), "atr": 2.0,
                                 "trend": "UP", "h4": h4})
    assert sig.direction == SignalDirection.BUY
    assert sig.stop_loss < 111.5                          # beyond the correction low
    risk = sig.entry_price - sig.stop_loss
    assert abs((sig.take_profit - sig.entry_price) - s.rr_ratio * risk) < 0.05


def test_icc_bearish_side_is_the_exact_mirror():
    from strategies.icc import ICCStrategy, _mirror
    s = ICCStrategy()
    h1, h4 = _icc_frames()
    m1, m4 = _mirror(h1), _mirror(h4)
    sig = s.generate_signal(m1, {"current_price": float(m1['close'].iloc[-1]), "atr": 2.0,
                                 "trend": "DOWN", "h4": m4})
    assert sig.direction == SignalDirection.SELL
    assert sig.stop_loss > sig.entry_price > sig.take_profit


def test_icc_no_trade_without_a_correction():
    from strategies.icc import ICCStrategy
    s = ICCStrategy()
    h1, h4 = _icc_frames()
    straight = _from_closes(list(np.linspace(108, 120, 49)), start=h1.index[0], wick=0.3)
    sig = s.generate_signal(straight, {"current_price": 120.0, "atr": 1.0, "trend": "UP", "h4": h4})
    assert sig.direction == SignalDirection.HOLD


def test_new_strategies_ship_disabled():
    from config.settings import get_settings
    tp = get_settings().trading_params
    for name in ("sr_retest", "icc"):
        assert tp[name]["enabled"] is False          # no edge found: research only
    from core.bot import TradingBot  # noqa: F401  (import only: the live registry)
    import inspect
    src = inspect.getsource(TradingBot.__init__)
    assert "SRRetestStrategy" not in src and "ICCStrategy" not in src

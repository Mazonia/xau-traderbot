"""v5.2 — the trend_pullback_fast variant: config isolation, frame wiring, risk halving.

The point of the variant is that it reuses trend_pullback's *validated* rules on
a faster frame pair. These tests pin the wiring that makes that true, so a later
edit cannot silently turn it into a second, differently-behaved strategy.
"""

import numpy as np
import pandas as pd
import pytest

from config.settings import get_settings
from strategies.base_strategy import SignalDirection
from strategies.trend_pullback import TrendPullbackStrategy


def _trending(n=700, freq="1h", end="2026-11-25 12:00", seed=3, drift=0.6, vol=1.2):
    rng = np.random.default_rng(seed)
    close = 3000 + np.cumsum(rng.normal(drift, vol, n))
    idx = pd.date_range(end=end, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({
        "open": close - rng.normal(0, 0.3, n), "high": close + abs(rng.normal(vol, 0.4, n)),
        "low": close - abs(rng.normal(vol, 0.4, n)), "close": close,
        "volume": rng.integers(500, 3000, n).astype(float),
    }, index=idx)


# ── Config isolation ──────────────────────────────────────────────────────

def test_default_name_is_the_original_strategy():
    """Constructing with no argument must stay exactly the live H4/D1 strategy."""
    s = TrendPullbackStrategy()
    assert s.name == "trend_pullback"
    assert s.timeframes[:2] == ["H4", "D1"]


def test_fast_variant_reads_its_own_config_section():
    fast = TrendPullbackStrategy("trend_pullback_fast")
    assert fast.name == "trend_pullback_fast"
    assert fast.timeframes[:2] == ["H1", "H4"]
    # distinct section, not a copy of the original's
    assert fast.params is not TrendPullbackStrategy().params


def test_fast_variant_runs_at_reduced_risk():
    """The thinner per-trade edge is paid for with a smaller position, not hope."""
    cfg = get_settings().trading_params.get("trend_pullback_fast", {})
    assert 0.0 < float(cfg["risk_multiplier"]) <= 0.5


def test_both_variants_are_registered_for_the_learner():
    from ai.trade_learner import KNOWN_STRATEGIES
    assert "trend_pullback" in KNOWN_STRATEGIES
    assert "trend_pullback_fast" in KNOWN_STRATEGIES


def test_frame_map_gives_the_variant_a_faster_pair():
    from strategies.decision import STRATEGY_FRAMES
    assert STRATEGY_FRAMES["trend_pullback"] == ("H4", "D1")
    assert STRATEGY_FRAMES["trend_pullback_fast"] == ("H1", "H4")


# ── Rules really are the same ─────────────────────────────────────────────

def test_trend_ema_keys_fall_back_to_the_original_d1_names():
    """Old configs that only set d1_ema_* must keep working."""
    s = get_settings()
    sect = s.trading_params.setdefault("_tp_probe", {})
    sect.clear()
    sect.update({"d1_ema_fast": 30, "d1_ema_trend": 120, "timeframes": ["H4", "D1"]})
    try:
        probe = TrendPullbackStrategy("_tp_probe")
        assert (probe.d1_ema_fast, probe.d1_ema_trend) == (30, 120)
    finally:
        s.trading_params.pop("_tp_probe", None)


def test_variant_produces_the_same_signal_shape_as_the_original():
    df, htf = _trending(), _trending(n=400, freq="4h")
    for name in ("trend_pullback", "trend_pullback_fast"):
        strat = TrendPullbackStrategy(name)
        analysis = strat.analyze(df.copy(), htf.copy())
        sig = strat.generate_signal(df.copy(), analysis)
        assert sig.strategy == name
        assert sig.direction in (SignalDirection.BUY, SignalDirection.SELL, SignalDirection.HOLD)
        if sig.direction != SignalDirection.HOLD:
            assert sig.stop_loss > 0 and sig.take_profit > 0
            # safety TP sits ~10R away; the chandelier trail is the real exit
            risk = abs(sig.entry_price - sig.stop_loss)
            assert abs(sig.take_profit - sig.entry_price) == pytest.approx(risk * 10.0, rel=0.02)


def test_variant_is_self_contained_like_the_original():
    """Its own trend filter is the regime filter — confluence must not gate it."""
    fast = TrendPullbackStrategy("trend_pullback_fast")
    assert fast.self_contained is True
    assert fast.min_confluence_score == 0.0

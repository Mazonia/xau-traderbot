"""
Trend Pullback Strategy (H4 entry, D1 trend) — v5, research-validated

The one setup that survived honest testing on 22 years of XAUUSD history
(2004–2026, costs included, see scripts/backtest.py):

    D1 trend:   close > EMA200 and EMA50 > EMA200   (mirror for shorts),
                read from the last CLOSED daily bar
    H4 trigger: the closed H4 bar dips to EMA20 (low <= EMA20) and closes back
                above it, while EMA20 > EMA50  (mirror for shorts)
    Risk:       initial stop 2 x ATR(14, H4)
    Exit:       chandelier trail 3 x ATR(14, H4) from the first bar — no fixed
                target (a distant safety TP only, because the broker/validator
                needs one). Winners are allowed to run; that is the edge.

Why it works on gold: gold trends persistently (central-bank/real-rate
driven) and pullbacks inside a daily trend are bought/sold by the same flows.
Fixed-target variants of every setup tested were flat — the profit comes from
the trailing exit capturing the fat right tail.

Robustness (no parameter was optimised): every combination of EMA 10/30,
20/50, 30/80 × stop 1.5/2/2.5 ATR × trail 2.5/3/4 ATR was profitable with a
t-stat ≥ 2.9; in-sample (2004–18) and out-of-sample (2019–26) expectancy are
both ≈ +0.3R per trade; it also made money in the 2012–15 gold bear market and
on both longs and shorts. Expect ~25 trades a year and losing years (e.g.
2012, 2021) — this is a trend-following profile: ~35–40% winners, small
losses, occasional large winners.

This strategy is self-contained: its D1 filter *is* the regime filter, so the
generic regime recommendation, H4-ADX counter-trend veto and confluence
threshold (none of which showed predictive value) are bypassed.
"""

from __future__ import annotations

import pandas as pd

from analysis.technical import TechnicalAnalyzer
from config.settings import get_settings
from strategies.base_strategy import BaseStrategy, SignalDirection, TradingSignal


class TrendPullbackStrategy(BaseStrategy):
    """H4 pullback-to-EMA entries in the direction of the daily trend."""

    self_contained = True

    def __init__(self, name: str = "trend_pullback"):
        """``name`` selects the config section, so the same validated rules can
        run on more than one frame pair (see trend_pullback_fast)."""
        params = dict(get_settings().trading_params.get(name, {}) or {})
        super().__init__(name=name, params=params)
        self.ema_fast = int(params.get("ema_fast", 20))
        self.ema_slow = int(params.get("ema_slow", 50))
        # Trend-frame EMAs. ``trend_ema_*`` is the frame-neutral name; the
        # original ``d1_ema_*`` keys stay valid so existing configs still load.
        self.d1_ema_fast = int(params.get("trend_ema_fast", params.get("d1_ema_fast", 50)))
        self.d1_ema_trend = int(params.get("trend_ema_trend", params.get("d1_ema_trend", 200)))
        self.atr_period = int(params.get("atr_period", 14))
        self.atr_sl_multiplier = float(params.get("atr_sl_multiplier", 2.0))
        self.safety_tp_r = float(params.get("safety_tp_r", 10.0))
        self.timeframes = params.get("timeframes", ["H4", "D1"])

    # Threshold for the (bypassed) confluence gate — kept for API compatibility
    @property
    def min_confluence_score(self) -> float:
        return 0.0

    @min_confluence_score.setter
    def min_confluence_score(self, val: float):
        self._min_confluence_score_override = val

    def daily_trend(self, d1: pd.DataFrame | None) -> str:
        """UP / DOWN / NEUTRAL from the last closed bar of the trend frame
        (D1 for trend_pullback, H4 for trend_pullback_fast)."""
        if d1 is None or len(d1) < self.d1_ema_trend + 5:
            return "NEUTRAL"
        close = d1["close"]
        e_fast = close.ewm(span=self.d1_ema_fast, adjust=False).mean().iloc[-1]
        e_trend = close.ewm(span=self.d1_ema_trend, adjust=False).mean().iloc[-1]
        last = close.iloc[-1]
        if last > e_trend and e_fast > e_trend:
            return "UP"
        if last < e_trend and e_fast < e_trend:
            return "DOWN"
        return "NEUTRAL"

    def analyze(self, df: pd.DataFrame, higher_tf_df: pd.DataFrame | None = None) -> dict:
        ta = TechnicalAnalyzer()
        df = ta.add_ema(df, [self.ema_fast, self.ema_slow])
        df = ta.add_atr(df, self.atr_period)
        last = df.iloc[-1]
        ema_f = float(last[f"ema_{self.ema_fast}"])
        ema_s = float(last[f"ema_{self.ema_slow}"])
        return {
            "current_price": float(last["close"]),
            "low": float(last["low"]),
            "high": float(last["high"]),
            "ema_fast": ema_f,
            "ema_slow": ema_s,
            "atr": float(last["atr"]) if last["atr"] == last["atr"] else 0.0,
            "d1_trend": self.daily_trend(higher_tf_df),
            "volume_intensity": 1.0,
        }

    def generate_signal(self, df: pd.DataFrame, analysis: dict) -> TradingSignal:
        price = analysis["current_price"]
        ema_f, ema_s, trend = analysis["ema_fast"], analysis["ema_slow"], analysis["d1_trend"]
        direction = SignalDirection.HOLD
        reasons = [f"D1 trend {trend}", f"H4 EMA{self.ema_fast}={ema_f:.2f} EMA{self.ema_slow}={ema_s:.2f}"]

        if trend == "UP" and ema_f > ema_s and analysis["low"] <= ema_f < price:
            direction = SignalDirection.BUY
            reasons.append(f"✅ Pullback to H4 EMA{self.ema_fast} held (low {analysis['low']:.2f}, close {price:.2f})")
        elif trend == "DOWN" and ema_f < ema_s and analysis["high"] >= ema_f > price:
            direction = SignalDirection.SELL
            reasons.append(f"✅ Rally to H4 EMA{self.ema_fast} rejected (high {analysis['high']:.2f}, close {price:.2f})")
        else:
            reasons.append("⏸ No pullback setup on this bar")

        sl, tp = self.get_sl_tp(df, direction, price)
        rr = abs(tp - price) / abs(sl - price) if direction != SignalDirection.HOLD and sl != price else 0.0
        score = 100.0 if direction != SignalDirection.HOLD else 0.0
        return TradingSignal(
            direction=direction, strategy=self.name, timeframe=self.timeframes[0],
            confidence=score, entry_price=price, stop_loss=sl, take_profit=tp,
            risk_reward_ratio=rr, technical_score=score, reasons=reasons, metadata=analysis,
        )

    def get_sl_tp(self, df: pd.DataFrame, direction: SignalDirection, entry_price: float) -> tuple[float, float]:
        atr = self.atr_of(df, self.atr_period) or 0.0
        if direction == SignalDirection.HOLD or atr <= 0:
            return 0.0, 0.0
        risk = atr * self.atr_sl_multiplier
        if direction == SignalDirection.BUY:
            return round(entry_price - risk, 2), round(entry_price + risk * self.safety_tp_r, 2)
        return round(entry_price + risk, 2), round(entry_price - risk * self.safety_tp_r, 2)

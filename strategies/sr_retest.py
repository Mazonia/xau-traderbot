"""
S/R Retest Strategy — The CoffieFX ("TCF") method, mechanised

What the TCF videos teach, reduced to rules a machine can follow:

    Levels:   "turning points" — horizontal prices the market has turned at
              more than once. Here: H4 fractal swing highs/lows within
              ``level_tolerance_atr`` x ATR(H4) of each other, 2+ touches.
              Support and resistance are pooled, so a broken resistance that
              price comes back to is a retest level (TCF's break-and-retest).
    Trend:    D1 — close and EMA50 on the same side of EMA200 (TCF reads the
              daily trend line; the EMA pair is the mechanical equivalent).
    Trigger:  the closed H1 bar trades into a level from the trend side and
              closes back beyond it with a confirmation candle — engulfing or
              rejection (pin) bar. "Never enter a trade when it just breaks,
              wait for the retest ... and confirmation."
    Stop:     "a little below your confirmation candle" — candle extreme
              plus ``sl_buffer_atr`` x ATR(H1), never tighter than
              ``min_sl_atr`` x ATR(H1) (spread would dominate otherwise).
    Target:   "only to the nearest area, don't be greedy" — the next level
              in the trade's direction. Skipped if that gives less than
              ``min_rr``; capped at ``max_rr`` when the next level is far
              or absent.

The TCF material shows hand-picked winners and publishes no statistics, so
this strategy ships DISABLED until scripts/backtest.py shows an edge after
costs. See config/trading_params.yaml for the verdict.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from config.settings import get_settings
from strategies.base_strategy import BaseStrategy, SignalDirection, TradingSignal
from strategies.price_action import atr, cluster_levels, ema_trend, is_bearish_conf, is_bullish_conf


class SRRetestStrategy(BaseStrategy):
    """H1 confirmation candles at H4 turning points, with the D1 trend."""

    self_contained = True

    def __init__(self, name: str = "sr_retest"):
        params = dict(get_settings().trading_params.get(name, {}) or {})
        super().__init__(name=name, params=params)
        self.timeframes = params.get("timeframes", ["H1", "H4"])
        self.swing_n = int(params.get("swing_n", 2))
        self.level_lookback = int(params.get("level_lookback_bars", 300))
        self.level_tol_atr = float(params.get("level_tolerance_atr", 0.5))
        self.min_touches = int(params.get("min_touches", 2))
        self.touch_tol_atr = float(params.get("touch_tolerance_atr", 0.25))
        self.sl_buffer_atr = float(params.get("sl_buffer_atr", 0.1))
        self.min_sl_atr = float(params.get("min_sl_atr", 0.5))
        self.min_rr = float(params.get("min_rr", 1.0))
        self.max_rr = float(params.get("max_rr", 3.0))
        self.trend_fast = int(params.get("trend_ema_fast", 50))
        self.trend_slow = int(params.get("trend_ema_trend", 200))
        self.require_trend = bool(params.get("require_trend", True))
        self.atr_period = int(params.get("atr_period", 14))
        self.context: dict = {}

    @property
    def min_confluence_score(self) -> float:
        return 0.0

    @min_confluence_score.setter
    def min_confluence_score(self, val: float):
        self._min_confluence_score_override = val

    @property
    def active_sessions(self) -> list[str]:
        return []

    @active_sessions.setter
    def active_sessions(self, val: list[str]):
        self._default_sessions = val

    # ── Pipeline ─────────────────────────────────────────────────────────

    def analyze(self, df: pd.DataFrame, higher_tf_df: Optional[pd.DataFrame] = None) -> dict:
        h4 = higher_tf_df.iloc[-self.level_lookback:] if higher_tf_df is not None else None
        h4_atr = atr(h4, self.atr_period) if h4 is not None else 0.0
        levels = cluster_levels(h4, self.swing_n, self.level_tol_atr * h4_atr, self.min_touches) if h4_atr > 0 else []
        return {
            "current_price": float(df["close"].iloc[-1]),
            "atr": atr(df, self.atr_period),
            "levels": [lv.price for lv in levels],
            "d1_trend": ema_trend((self.context or {}).get("D1"), self.trend_fast, self.trend_slow),
            "volume_intensity": 1.0,
        }

    def _setup(self, df: pd.DataFrame, analysis: dict):
        """(direction, level, candle_name, sl, tp) or None."""
        a = analysis["atr"]
        levels = sorted(analysis["levels"])
        if a <= 0 or not levels or len(df) < 3:
            return None
        prev, last = df.iloc[-2], df.iloc[-1]
        o, h, lo, c = (float(last[k]) for k in ("open", "high", "low", "close"))
        trend = analysis["d1_trend"]
        tol = self.touch_tol_atr * a

        if trend == "UP" or not self.require_trend:
            name = is_bullish_conf(prev, last)
            if name:
                # deepest support the bar tagged and closed back above
                touched = [lv for lv in levels if lo <= lv + tol and c > lv]
                if touched:
                    lv = max(touched)
                    sl = min(lo, lv) - self.sl_buffer_atr * a
                    sl = min(sl, c - self.min_sl_atr * a)
                    risk = c - sl
                    above = [x for x in levels if x > c + 0.1 * a]
                    tp = min(above) if above else c + self.max_rr * risk
                    tp = min(tp, c + self.max_rr * risk)
                    if (tp - c) >= self.min_rr * risk:
                        return SignalDirection.BUY, lv, name, sl, tp
        if trend == "DOWN" or not self.require_trend:
            name = is_bearish_conf(prev, last)
            if name:
                touched = [lv for lv in levels if h >= lv - tol and c < lv]
                if touched:
                    lv = min(touched)
                    sl = max(h, lv) + self.sl_buffer_atr * a
                    sl = max(sl, c + self.min_sl_atr * a)
                    risk = sl - c
                    below = [x for x in levels if x < c - 0.1 * a]
                    tp = max(below) if below else c - self.max_rr * risk
                    tp = max(tp, c - self.max_rr * risk)
                    if (c - tp) >= self.min_rr * risk:
                        return SignalDirection.SELL, lv, name, sl, tp
        return None

    def generate_signal(self, df: pd.DataFrame, analysis: dict) -> TradingSignal:
        price = analysis["current_price"]
        reasons = [f"D1 trend {analysis['d1_trend']}", f"{len(analysis['levels'])} H4 turning points"]
        setup = self._setup(df, analysis)
        direction, sl, tp = SignalDirection.HOLD, 0.0, 0.0
        if setup:
            direction, lv, candle, sl, tp = setup
            sl, tp = round(sl, 2), round(tp, 2)
            reasons.append(f"✅ {candle} at turning point {lv:.2f}; target next level {tp:.2f}")
        else:
            reasons.append("⏸ No confirmation candle at a turning point")
        rr = abs(tp - price) / abs(price - sl) if setup and sl != price else 0.0
        score = 100.0 if setup else 0.0
        return TradingSignal(
            direction=direction, strategy=self.name, timeframe=self.timeframes[0],
            confidence=score, entry_price=price, stop_loss=sl, take_profit=tp,
            risk_reward_ratio=rr, technical_score=score, reasons=reasons, metadata=analysis,
        )

    def get_sl_tp(self, df: pd.DataFrame, direction: SignalDirection, entry_price: float) -> tuple[float, float]:
        """Fallback (callers that only know a direction): ATR stop, 1.5R target."""
        a = atr(df, self.atr_period)
        if direction == SignalDirection.HOLD or a <= 0:
            return 0.0, 0.0
        risk = max(self.min_sl_atr, 1.0) * a
        if direction == SignalDirection.BUY:
            return round(entry_price - risk, 2), round(entry_price + 1.5 * risk, 2)
        return round(entry_price + risk, 2), round(entry_price - 1.5 * risk, 2)

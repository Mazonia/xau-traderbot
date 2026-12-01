"""
Scalping Strategy — v3 "trend-dip scalper" (Dec 2026, research-validated)

The v2 scalper (M5 EMA/MACD/RSI confluence) had no edge after costs
(685 trades, E[R] = +0.003). v3 replaces it with the intraday setup that held
up best on real MT5 history: M15, Oct 2024 – Nov 2026, positive in both halves
at both cost assumptions (live-path backtest: 489 trades, +0.11R, t = 2.5).
The edge is thinner in 2026 (+0.06R) than in 2025 (+0.14R), and the same rules
on M5 were roughly flat — hence half risk and the learner watching it live:

    Bias:     D1 trend  — close > EMA200 and EMA50 > EMA200   (mirror for shorts)
              H1 trend  — EMA50 > EMA200 and close > EMA50     (mirror for shorts)
              Both read from the last CLOSED bar and must agree.
    Trigger:  RSI(2) on the closed M15 bar < 10 (a short, sharp dip inside the
              uptrend) — or > 90 for shorts inside a downtrend.
    Window:   entries 07:00–20:00 UTC (London + New York liquidity).
    Risk:     stop 2.5 x ATR(14, M15), target 1.5R, no breakeven / trailing.
    Time:     closed after 6 hours at the latest, and flat by 20:00 UTC, so a
              scalp never becomes an overnight / multi-day position.

Why it works: gold's higher-timeframe trend is persistent (the same effect
the H4 ``trend_pullback`` strategy harvests), while very short-term moves
mean-revert — a 30–60 minute flush against the trend is usually bought (or
sold) back. Fading the flush *with* the trend combines the two.

This strategy is self-contained: its D1 + H1 filters replace the generic regime
recommendation, counter-trend veto and confluence score, none of which showed
predictive value in the v5 backtests.
"""

from __future__ import annotations

from datetime import time as dtime, timezone
from typing import Optional

import pandas as pd

from analysis.technical import TechnicalAnalyzer
from config.settings import get_settings
from strategies.base_strategy import BaseStrategy, SignalDirection, TradingSignal


def _parse_hhmm(raw, default: dtime) -> dtime:
    try:
        hh, mm = str(raw).split(":")[:2]
        return dtime(int(hh) % 24, int(mm) % 60)
    except Exception:
        return default


def rsi_wilder(close: pd.Series, period: int) -> pd.Series:
    """Wilder RSI (alpha = 1/period) — RSI(2) needs the exact smoothing."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.where(loss != 0)
    out = 100 - 100 / (1 + rs)
    # No losses in the window → RSI 100; no gains → 0
    return out.where(loss != 0, 100.0).where(gain != 0, 0.0)


class ScalpingStrategy(BaseStrategy):
    """Intraday RSI(2) dip/spike fades in the direction of the D1 + H1 trend."""

    self_contained = True
    version = "3"

    def __init__(self):
        params = dict(get_settings().trading_params.get("scalping", {}) or {})
        super().__init__(name="scalping", params=params)
        self.timeframes = params.get("timeframes", ["M15", "H1"])
        self.rsi_period = int(params.get("rsi_period", 2))
        self.rsi_entry = float(params.get("rsi_entry_threshold", 10))
        self.d1_ema_fast = int(params.get("d1_ema_fast", 50))
        self.d1_ema_trend = int(params.get("d1_ema_trend", 200))
        self.h1_ema_fast = int(params.get("h1_ema_fast", 50))
        self.h1_ema_trend = int(params.get("h1_ema_trend", 200))
        self.atr_period = int(params.get("atr_period", 14))
        self.atr_sl_multiplier = float(params.get("atr_sl_multiplier", 2.5))
        self.rr_ratio = float(params.get("risk_reward_ratio", 1.5))
        self.entry_start = _parse_hhmm(params.get("entry_start_utc", "07:00"), dtime(7, 0))
        self.entry_end = _parse_hhmm(params.get("entry_end_utc", "20:00"), dtime(20, 0))
        # Extra frames supplied by the caller (live bot / backtester): {"D1": df}
        self.context: dict = {}

    # The setup rules are the filter — the generic confluence threshold and
    # session list (which the mode presets would inject) do not apply.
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

    # ── Trend filters ────────────────────────────────────────────────────

    @staticmethod
    def _trend(df: Optional[pd.DataFrame], fast: int, slow: int, price_vs: str) -> str:
        """
        UP / DOWN / NEUTRAL from the last closed bar.
        price_vs="slow": close vs the slow EMA (D1 rule); "fast": close vs the fast EMA (H1 rule).
        """
        if df is None or len(df) < slow + 5:
            return "NEUTRAL"
        close = df["close"]
        e_fast = close.ewm(span=fast, adjust=False).mean().iloc[-1]
        e_slow = close.ewm(span=slow, adjust=False).mean().iloc[-1]
        last = close.iloc[-1]
        ref = e_slow if price_vs == "slow" else e_fast
        if e_fast > e_slow and last > ref:
            return "UP"
        if e_fast < e_slow and last < ref:
            return "DOWN"
        return "NEUTRAL"

    def daily_trend(self, d1: Optional[pd.DataFrame]) -> str:
        return self._trend(d1, self.d1_ema_fast, self.d1_ema_trend, price_vs="slow")

    def hourly_trend(self, h1: Optional[pd.DataFrame]) -> str:
        return self._trend(h1, self.h1_ema_fast, self.h1_ema_trend, price_vs="fast")

    def in_entry_window(self) -> bool:
        now = self.current_time().astimezone(timezone.utc).time()
        return self.entry_start <= now < self.entry_end

    # ── Pipeline ─────────────────────────────────────────────────────────

    def analyze(self, df: pd.DataFrame, higher_tf_df: Optional[pd.DataFrame] = None) -> dict:
        df = TechnicalAnalyzer.add_atr(df, self.atr_period)
        rsi = rsi_wilder(df["close"], self.rsi_period)
        last = df.iloc[-1]
        d1 = (self.context or {}).get("D1")
        return {
            "current_price": float(last["close"]),
            "rsi": float(rsi.iloc[-1]) if rsi.iloc[-1] == rsi.iloc[-1] else 50.0,
            "atr": float(last["atr"]) if last["atr"] == last["atr"] else 0.0,
            "d1_trend": self.daily_trend(d1),
            "h1_trend": self.hourly_trend(higher_tf_df),
            "in_window": self.in_entry_window(),
            "volume_intensity": 1.0,
        }

    def generate_signal(self, df: pd.DataFrame, analysis: dict) -> TradingSignal:
        price, rsi = analysis["current_price"], analysis["rsi"]
        d1, h1 = analysis["d1_trend"], analysis["h1_trend"]
        direction = SignalDirection.HOLD
        reasons = [f"D1 {d1} / H1 {h1}", f"RSI({self.rsi_period}) = {rsi:.1f}"]

        if not analysis["in_window"]:
            reasons.append(f"⏸ Outside entry window {self.entry_start:%H:%M}–{self.entry_end:%H:%M} UTC")
        elif d1 == "UP" and h1 == "UP" and rsi < self.rsi_entry:
            direction = SignalDirection.BUY
            reasons.append(f"✅ Short-term flush (RSI {rsi:.1f} < {self.rsi_entry:.0f}) inside a D1+H1 uptrend")
        elif d1 == "DOWN" and h1 == "DOWN" and rsi > 100 - self.rsi_entry:
            direction = SignalDirection.SELL
            reasons.append(f"✅ Short-term spike (RSI {rsi:.1f} > {100 - self.rsi_entry:.0f}) inside a D1+H1 downtrend")
        elif d1 != h1 or d1 == "NEUTRAL":
            reasons.append("⏸ D1 and H1 trends do not agree")
        else:
            reasons.append("⏸ No RSI extreme on this bar")

        sl, tp = self.get_sl_tp(df, direction, price)
        if direction != SignalDirection.HOLD and (sl == 0.0 or tp == 0.0):
            direction = SignalDirection.HOLD
            reasons.append("⏸ ATR unavailable — cannot size the stop")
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
            return round(entry_price - risk, 2), round(entry_price + risk * self.rr_ratio, 2)
        return round(entry_price + risk, 2), round(entry_price - risk * self.rr_ratio, 2)

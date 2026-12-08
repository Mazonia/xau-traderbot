"""
ICC Strategy — Indication, Correction, Continuation (Trades By Sci), mechanised

The ICC concept as its students describe it: the higher timeframe breaks
structure (indication), pulls back (correction), and you enter on the lower
timeframe when the move resumes (continuation). If any of the three cannot be
identified clearly, there is no trade. In rules:

    Indication:   an H4 bar closes beyond the most recent confirmed H4 fractal
                  swing high (bullish) / low (bearish) — a break of structure —
                  within the last ``max_indication_age`` H4 bars. The leg's
                  origin O is the extreme between that swing and the break.
    Correction:   on H1 after the break, price makes its peak P and then
                  retraces at least ``min_retrace`` of the O→P leg without
                  taking out O (that would invalidate the indication).
                  The correction's low is C; its last minor swing high between
                  P and C is the lower high LH (or, for a one-leg pullback, the
                  high of the last three bars into C).
    Continuation: the closed H1 bar is the first to close back above LH.
    Stop:         beyond C by ``sl_buffer_atr`` x ATR(H1) (never tighter than
                  ``min_sl_atr`` x ATR).
    Exit:         fixed ``risk_reward_ratio`` target, or a chandelier trail
                  (set in trailing_stop.per_strategy) — tested both ways.

Bearish setups are the same logic run on a price-mirrored frame, so the two
sides cannot drift apart.

No published statistics exist for ICC either: this ships DISABLED until the
backtest shows an edge after costs.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from config.settings import get_settings
from strategies.base_strategy import BaseStrategy, SignalDirection, TradingSignal
from strategies.price_action import atr, ema_trend, swing_points

TF_HOURS = {"M15": 0.25, "M30": 0.5, "H1": 1, "H4": 4, "D1": 24}


def _mirror(df: pd.DataFrame) -> pd.DataFrame:
    """Price-negated copy: a downtrend becomes an uptrend, highs become lows."""
    return pd.DataFrame({"open": -df["open"], "high": -df["low"], "low": -df["high"], "close": -df["close"]},
                        index=df.index)


class ICCStrategy(BaseStrategy):
    """H4 break of structure → H1 correction → H1 continuation entry."""

    self_contained = True

    def __init__(self, name: str = "icc"):
        params = dict(get_settings().trading_params.get(name, {}) or {})
        super().__init__(name=name, params=params)
        self.timeframes = params.get("timeframes", ["H1", "H4"])
        self.swing_n = int(params.get("swing_n", 2))
        self.max_age = int(params.get("max_indication_age", 30))
        self.min_retrace = float(params.get("min_retrace", 0.382))
        self.sl_buffer_atr = float(params.get("sl_buffer_atr", 0.2))
        self.min_sl_atr = float(params.get("min_sl_atr", 0.75))
        self.max_sl_atr = float(params.get("max_sl_atr", 6.0))
        self.rr_ratio = float(params.get("risk_reward_ratio", 2.0))
        self.require_trend = bool(params.get("require_trend", False))
        self.trend_fast = int(params.get("trend_ema_fast", 50))
        self.trend_slow = int(params.get("trend_ema_trend", 200))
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

    # ── Core (bullish orientation; bearish runs on the mirrored frames) ──

    def _indication(self, h4: pd.DataFrame):
        """(break_bar_pos, broken_level, origin) of the latest fresh bullish BOS, or None."""
        hi_idx, _ = swing_points(h4, self.swing_n)
        if len(hi_idx) == 0:
            return None
        h, lo, c = h4["high"].to_numpy(), h4["low"].to_numpy(), h4["close"].to_numpy()
        size = len(h4)
        for k in range(size - 1, max(size - 1 - self.max_age, 0), -1):
            # swing highs confirmed before bar k closed (needs n bars to its right)
            confirmed = hi_idx[hi_idx + self.swing_n < k]
            if len(confirmed) == 0:
                continue
            s = int(confirmed[-1])
            level = h[s]
            if c[k] > level and c[k - 1] <= level:
                origin = float(lo[s:k + 1].min())
                return k, float(level), origin
        return None

    def _bull_setup(self, h1: pd.DataFrame, h4: pd.DataFrame, a: float):
        ind = self._indication(h4)
        if ind is None:
            return None
        k, level, origin = ind
        tf_hours = TF_HOURS.get(self.timeframes[1], 4)
        break_close = h4.index[k] + pd.Timedelta(hours=tf_hours)
        h1_close_times = h1.index + pd.Timedelta(hours=TF_HOURS.get(self.timeframes[0], 1))
        start = int(np.searchsorted(h1_close_times, break_close, side="left"))
        post = h1.iloc[start:-1]           # completed H1 bars after the break, excluding the trigger bar
        if len(post) < 3:
            return None
        hi, lo, cl = post["high"].to_numpy(), post["low"].to_numpy(), post["close"].to_numpy()
        p_i = int(hi.argmax())
        peak = float(hi[p_i])
        seg_lo = lo[p_i + 1:]
        if len(seg_lo) < 2:
            return None
        c_rel = int(seg_lo.argmin())
        c_i = p_i + 1 + c_rel
        corr_low = float(lo[c_i])
        leg = peak - origin
        if leg <= 0 or corr_low <= origin or (peak - corr_low) < self.min_retrace * leg:
            return None
        # The correction's own structure: its last minor (1-bar fractal) swing
        # high between the peak and the low. Taking the plain max after the peak
        # would put LH at ~the peak (the bar after a top opens there), turning
        # "continuation" into "new high" — far too late.
        minor = [j for j in range(p_i + 1, c_i) if hi[j] > hi[j - 1] and hi[j] >= hi[j + 1]]
        if minor:
            lower_high = float(hi[minor[-1]])
        else:  # one-leg pullback: break of the last three bars into the low
            lower_high = float(hi[max(p_i + 1, c_i - 2):c_i + 1].max())
        # continuation must be the FIRST close back above the lower high
        if len(cl[c_i + 1:]) and (cl[c_i + 1:] > lower_high).any():
            return None
        last = h1.iloc[-1]
        if float(last["close"]) <= lower_high or float(last["low"]) < corr_low:
            return None
        entry = float(last["close"])
        sl = corr_low - self.sl_buffer_atr * a
        sl = min(sl, entry - self.min_sl_atr * a)
        if entry - sl > self.max_sl_atr * a:
            return None
        tp = entry + self.rr_ratio * (entry - sl)
        return {"entry": entry, "sl": sl, "tp": tp, "level": level, "origin": origin,
                "peak": peak, "corr_low": corr_low, "lower_high": lower_high}

    # ── Pipeline ─────────────────────────────────────────────────────────

    def analyze(self, df: pd.DataFrame, higher_tf_df: Optional[pd.DataFrame] = None) -> dict:
        return {
            "current_price": float(df["close"].iloc[-1]),
            "atr": atr(df, self.atr_period),
            "trend": ema_trend((self.context or {}).get("D1"), self.trend_fast, self.trend_slow),
            "h4": higher_tf_df,
            "volume_intensity": 1.0,
        }

    def generate_signal(self, df: pd.DataFrame, analysis: dict) -> TradingSignal:
        price, a, h4, trend = analysis["current_price"], analysis["atr"], analysis["h4"], analysis["trend"]
        direction, sl, tp = SignalDirection.HOLD, 0.0, 0.0
        reasons = [f"D1 trend {trend}"]
        setup = None
        if a > 0 and h4 is not None and len(h4) > 2 * self.swing_n + 2 and len(df) > 5:
            if not self.require_trend or trend == "UP":
                b = self._bull_setup(df, h4, a)
                if b:
                    setup, direction, sl, tp = b, SignalDirection.BUY, b["sl"], b["tp"]
            if setup is None and (not self.require_trend or trend == "DOWN"):
                b = self._bull_setup(_mirror(df), _mirror(h4), a)
                if b:
                    setup, direction = b, SignalDirection.SELL
                    sl, tp = -b["sl"], -b["tp"]
        if setup:
            sign = 1 if direction == SignalDirection.BUY else -1
            reasons.append(f"✅ Indication: H4 broke {sign * setup['level']:.2f}; correction to "
                           f"{sign * setup['corr_low']:.2f}; continuation through {sign * setup['lower_high']:.2f}")
        else:
            reasons.append("⏸ No complete indication → correction → continuation")
        sl, tp = round(sl, 2), round(tp, 2)
        rr = abs(tp - price) / abs(price - sl) if setup and sl != price else 0.0
        score = 100.0 if setup else 0.0
        meta = {k: v for k, v in analysis.items() if k != "h4"}
        return TradingSignal(
            direction=direction, strategy=self.name, timeframe=self.timeframes[0],
            confidence=score, entry_price=price, stop_loss=sl, take_profit=tp,
            risk_reward_ratio=rr, technical_score=score, reasons=reasons, metadata=meta,
        )

    def get_sl_tp(self, df: pd.DataFrame, direction: SignalDirection, entry_price: float) -> tuple[float, float]:
        a = atr(df, self.atr_period)
        if direction == SignalDirection.HOLD or a <= 0:
            return 0.0, 0.0
        risk = 2.0 * a
        if direction == SignalDirection.BUY:
            return round(entry_price - risk, 2), round(entry_price + self.rr_ratio * risk, 2)
        return round(entry_price + risk, 2), round(entry_price - self.rr_ratio * risk, 2)

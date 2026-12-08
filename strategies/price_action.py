"""
Price-action primitives shared by the discretionary-style strategies
(sr_retest = The CoffieFX method, icc = Trades By Sci's ICC concept).

Everything here works on CLOSED bars only and is deterministic, so the same
code drives the live bot and the backtester. Discretionary traders draw these
things by eye; the functions below are the mechanical stand-ins:

    swing_points      fractal swing highs / lows (n bars each side)
    cluster_levels    "turning points": prices the market reacted at 2+ times
    is_bullish_conf   engulfing or rejection (pin) candle closing up
    is_bearish_conf   mirror
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def atr(df: pd.DataFrame, period: int = 14) -> float:
    """Wilder-style ATR of the last bar (simple rolling mean of true range)."""
    if df is None or len(df) < period + 1:
        return 0.0
    h, lo, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - lo, np.maximum(abs(h - prev), abs(lo - prev)))
    return float(pd.Series(tr).ewm(alpha=1 / period, adjust=False).mean().iloc[-1])


def swing_points(df: pd.DataFrame, n: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """
    Positional indexes of confirmed fractal swing highs and lows.

    A bar is a swing high when its high is strictly the highest of the n bars on
    each side. The last n bars can never be confirmed (no right-hand side yet),
    which is exactly what avoids look-ahead.
    """
    h, lo = df["high"].to_numpy(), df["low"].to_numpy()
    size = len(df)
    if size < 2 * n + 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    idx = np.arange(n, size - n)
    is_high = np.ones(len(idx), dtype=bool)
    is_low = np.ones(len(idx), dtype=bool)
    for k in range(1, n + 1):
        is_high &= (h[idx] > h[idx - k]) & (h[idx] >= h[idx + k])
        is_low &= (lo[idx] < lo[idx - k]) & (lo[idx] <= lo[idx + k])
    return idx[is_high], idx[is_low]


@dataclass
class Level:
    price: float
    touches: int


def cluster_levels(df: pd.DataFrame, n: int = 2, tolerance: float = 1.0, min_touches: int = 2) -> list[Level]:
    """
    Horizontal "turning points": swing highs and lows (pooled — a broken
    resistance becomes support) whose prices lie within ``tolerance`` of each
    other. A level needs ``min_touches`` swings to count, i.e. the market must
    have turned there more than once, the way TCF picks them.
    """
    hi_idx, lo_idx = swing_points(df, n)
    prices = np.sort(np.r_[df["high"].to_numpy()[hi_idx], df["low"].to_numpy()[lo_idx]])
    levels: list[Level] = []
    if len(prices) == 0 or tolerance <= 0:
        return levels
    group = [prices[0]]
    for p in prices[1:]:
        if p - group[-1] <= tolerance:
            group.append(p)
        else:
            if len(group) >= min_touches:
                levels.append(Level(float(np.mean(group)), len(group)))
            group = [p]
    if len(group) >= min_touches:
        levels.append(Level(float(np.mean(group)), len(group)))
    return levels


def _body(o: float, c: float) -> float:
    return abs(c - o)


def is_bullish_conf(prev: pd.Series, last: pd.Series, pin_ratio: float = 2.0) -> str:
    """'' or the name of the bullish confirmation candle that ``last`` forms."""
    o, h, lo, c = float(last["open"]), float(last["high"]), float(last["low"]), float(last["close"])
    po, pc = float(prev["open"]), float(prev["close"])
    rng = h - lo
    if rng <= 0 or c <= o:
        return ""
    if pc < po and c >= po and o <= pc:
        return "bullish engulfing"
    lower_wick = min(o, c) - lo
    if lower_wick >= pin_ratio * max(_body(o, c), 1e-9) and (c - lo) >= 0.66 * rng:
        return "bullish rejection"
    return ""


def is_bearish_conf(prev: pd.Series, last: pd.Series, pin_ratio: float = 2.0) -> str:
    o, h, lo, c = float(last["open"]), float(last["high"]), float(last["low"]), float(last["close"])
    po, pc = float(prev["open"]), float(prev["close"])
    rng = h - lo
    if rng <= 0 or c >= o:
        return ""
    if pc > po and c <= po and o >= pc:
        return "bearish engulfing"
    upper_wick = h - max(o, c)
    if upper_wick >= pin_ratio * max(_body(o, c), 1e-9) and (h - c) >= 0.66 * rng:
        return "bearish rejection"
    return ""


def ema_trend(df: pd.DataFrame | None, fast: int = 50, slow: int = 200) -> str:
    """UP / DOWN / NEUTRAL: close and fast EMA on the same side of the slow EMA."""
    if df is None or len(df) < slow + 5:
        return "NEUTRAL"
    close = df["close"]
    ef = close.ewm(span=fast, adjust=False).mean().iloc[-1]
    es = close.ewm(span=slow, adjust=False).mean().iloc[-1]
    last = close.iloc[-1]
    if last > es and ef > es:
        return "UP"
    if last < es and ef < es:
        return "DOWN"
    return "NEUTRAL"

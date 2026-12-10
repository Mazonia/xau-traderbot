"""
Single-strategy entry decision — shared by the live bot and the backtester.

Keeping this in one place is what makes backtest results meaningful: the
backtester runs exactly the gating/scoring path the live bot runs (session
filter → regime recommendation → strategy signal → counter-trend veto →
attention → confluence). Live-only concerns (bar de-duplication, the
trade-learner mistake guard, account risk) stay in the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from loguru import logger

from core.guardian import active_sessions
from strategies.base_strategy import TradingSignal

# strategy → (signal timeframe, higher timeframe)
STRATEGY_FRAMES = {
    "scalping": ("M15", "H1"),
    "day_trading": ("H1", "H4"),
    "swing_trading": ("H4", "D1"),
    "trend_pullback": ("H4", "D1"),
    # Same validated rules, one frame down: ~4x the signals at ~45% of the
    # per-trade edge, so it runs at a reduced risk_multiplier.
    "trend_pullback_fast": ("H1", "H4"),
    # Discretionary methods, mechanised (see each module's docstring)
    "sr_retest": ("H1", "H4"),   # The CoffieFX: confirmation candles at turning points
    "icc": ("H1", "H4"),         # Trades By Sci: indication -> correction -> continuation
}

# strategy → extra closed-bar frames it reads (handed over as ``strategy.context``)
CONTEXT_FRAMES = {
    "scalping": ("D1",),
    "sr_retest": ("D1",),
    "icc": ("D1",),
}


def context_for(name: str, frames: dict) -> dict:
    """The extra frames ``name`` needs, picked from a {timeframe: df} dict."""
    return {tf: frames.get(tf) for tf in CONTEXT_FRAMES.get(name, ())}


@dataclass
class RuleBasedConfluence:
    """Confluence stand-in for self-contained strategies (their rules ARE the filter)."""
    direction: Any
    total_score: float = 100.0
    should_execute: bool = True
    effective_score: float = 100.0
    technical_score: float = 100.0
    ai_score: float = 0.0
    sentiment_score: float = 0.0
    regime_score: float = 0.0
    strategy_name: str = ""
    reasons: list = None


def learner_gating_enabled(strategy_name: str) -> bool:
    """
    Whether the self-learning mistake guard / win-rate suspension may veto this
    strategy. Off for backtest-validated strategies (``learner_gating: false``):
    their losing streaks are expected variance, and skipping trades after
    losses is not part of the tested edge.
    """
    try:
        from config.settings import get_settings
        cfg = get_settings().trading_params.get(strategy_name, {}) or {}
        return bool(cfg.get("learner_gating", True))
    except Exception:
        return True


@dataclass
class Decision:
    signal: Optional[TradingSignal] = None
    confluence: Any = None
    reason: str = ""

    @property
    def should_execute(self) -> bool:
        return bool(self.signal is not None and self.confluence is not None and self.confluence.should_execute)


def regime_context(regime, signal_direction: str, allow_counter: bool) -> tuple[dict, bool]:
    """Build the regime dict the aggregator expects; returns (context, is_aligned)."""
    trend_dir = regime.trend_direction if regime else "NEUTRAL"
    regime_name = regime.regime.value if regime else "RANGING"
    is_aligned = True
    if regime_name != "RANGING":
        if (trend_dir == "UP" and signal_direction == "SELL") or (trend_dir == "DOWN" and signal_direction == "BUY"):
            is_aligned = False
    ctx = {
        "is_recommended": is_aligned,
        "position_modifier": regime.position_size_modifier if regime else 1.0,
        "regime": regime_name,
        "trend_direction": trend_dir,
        "allow_counter_trend": allow_counter,
        "adx": getattr(regime, "adx_value", 15.0) if regime else 15.0,
        "volatility": getattr(regime, "volatility_label", "NORMAL") if regime else "NORMAL",
    }
    return ctx, is_aligned


def entry_filter_veto(name: str, df, direction: str, now_utc: datetime) -> str:
    """
    Optional per-strategy entry filters (all off unless set in the strategy's
    config section). Returns the veto reason, or "" to allow the entry.

        range_filter_hours: 24       BUY only in the lower part of the last N
        range_position_max: 0.5      hours' high-low range, SELL only in the
                                     upper part ("buy at a discount").
        entry_hours_utc: [[1, 2], [7, 8], [13, 15]]   allowed [start, end) hours
        skip_weekdays: [0]           0 = Monday ... 6 = Sunday
    """
    from config.settings import get_settings
    cfg = get_settings().trading_params.get(name, {}) or {}

    days = cfg.get("skip_weekdays") or []
    if days and now_utc.weekday() in {int(x) for x in days}:
        return f"filtered: weekday {now_utc:%a}"

    windows = cfg.get("entry_hours_utc") or []
    if windows:
        h = now_utc.hour + now_utc.minute / 60.0
        if not any(float(a) <= h < float(b) for a, b in windows):
            return f"filtered: {now_utc:%H:%M} UTC outside entry windows"

    hours = float(cfg.get("range_filter_hours", 0) or 0)
    if hours > 0 and df is not None and len(df):
        recent = df[df.index > df.index[-1] - timedelta(hours=hours)]
        hi, lo = float(recent["high"].max()), float(recent["low"].min())
        if hi > lo:
            pos = (float(df["close"].iloc[-1]) - lo) / (hi - lo)   # 0 = range low, 1 = range high
            limit = float(cfg.get("range_position_max", 0.5))
            if direction == "BUY" and pos > limit:
                return f"filtered: BUY at {pos:.0%} of the {hours:g}h range (premium)"
            if direction == "SELL" and pos < 1 - limit:
                return f"filtered: SELL at {pos:.0%} of the {hours:g}h range (discount)"
    return ""


def evaluate_strategy(
    name: str,
    strategy,
    df,
    higher_tf_df,
    regime,
    ai_prediction: Optional[dict],
    sentiment: Optional[dict],
    aggregator,
    regime_detector,
    session_config: dict,
    allow_counter: bool,
    now_utc: Optional[datetime] = None,
    attention_scorer=None,
    check_regime_recommendation: bool = True,
    context: Optional[dict] = None,
) -> Decision:
    """Run one strategy on closed bars and score it. Never raises."""
    now_utc = now_utc or datetime.now(timezone.utc)

    if not strategy.enabled:
        return Decision(reason="disabled")

    allowed_sessions = getattr(strategy, "active_sessions", [])
    if allowed_sessions:
        current = active_sessions(now_utc, session_config)
        if not any(s in current for s in allowed_sessions):
            return Decision(reason="outside session")

    self_contained = bool(getattr(strategy, "self_contained", False))

    if (check_regime_recommendation and not self_contained and regime is not None
            and not regime_detector.is_strategy_recommended(name, regime)):
        return Decision(reason="not recommended for regime")

    if df is None or len(df) < 60:
        return Decision(reason="insufficient data")

    try:
        # Strategies read the clock for time-of-day filters; give them the
        # simulated/bar clock instead of the wall clock.
        strategy.now_utc = now_utc
        if hasattr(strategy, "context"):
            strategy.context = context or {}
        work = df.copy()
        analysis = strategy.analyze(work, higher_tf_df=higher_tf_df.copy() if higher_tf_df is not None else None)
        # Pass the ANALYZED frame: SL/TP are sized from its ATR column.
        signal = strategy.generate_signal(work, analysis)
        strategy._last_signal = signal
    except Exception as e:
        logger.error(f"Strategy {name} failed: {e}")
        return Decision(reason=f"error: {e}")

    if not signal.is_actionable:
        return Decision(signal=signal, reason="no setup")

    signal.metadata = dict(signal.metadata or {})
    direction = signal.direction.value

    veto = entry_filter_veto(name, df, direction, now_utc)
    if veto:
        return Decision(signal=signal, reason=veto)

    if self_contained:
        return Decision(
            signal=signal,
            confluence=RuleBasedConfluence(direction=signal.direction, strategy_name=name,
                                           reasons=list(signal.reasons)),
            reason="rule-based setup",
        )

    ctx, is_aligned = regime_context(regime, direction, allow_counter)

    if not is_aligned and not allow_counter:
        return Decision(signal=signal, reason=f"counter-trend {direction} in {ctx['regime']}")

    attention = None
    if attention_scorer is not None:
        try:
            attention = attention_scorer.analyze_alignment(df=df, signal_direction=direction)
        except Exception as e:
            logger.debug(f"Attention scorer failed: {e}")

    confluence = aggregator.calculate_confluence(
        strategy_signal=signal,
        ai_prediction=ai_prediction,
        sentiment=sentiment,
        regime_analysis=ctx,
        attention_analysis=attention,
        min_score=strategy.min_confluence_score,
    )
    return Decision(
        signal=signal,
        confluence=confluence,
        reason="confluence met" if confluence.should_execute else "confluence not met",
    )

"""
Faithful multi-timeframe backtest engine (v5).

Unlike the legacy ``Backtester`` (one timeframe for every strategy, synthetic
data), this engine replays real MT5 history through the *same* decision path
the live bot uses (``strategies.decision.evaluate_strategy``):

* each strategy runs on its own timeframe with its own higher-timeframe gate
  (scalping M5/H1, day trading H1/H4, swing H4/D1) and the H4 regime;
* only CLOSED bars are visible at decision time (no look-ahead);
* entries fill at the NEXT bar's open; BUY pays the spread on entry, SELL on
  exit (MT5 candles are bid prices);
* SL/TP distances are re-anchored to the fill price, like the live executor;
* breakeven + partial close + ATR trail mirror ``TrailingStopManager``;
* the H1 structural-break smart exit mirrors the live bot;
* per-strategy time exits (``max_hold_minutes``, ``flatten_after_utc``) mirror
  the live bot's time-stop;
* when SL and TP fall inside the same bar the SL is assumed first.

Results are reported in R (multiples of initial risk) so strategies with
different stop sizes are comparable and position sizing can't flatter them.

MT5 timestamps are broker *server* time (UTC+2, UTC+3 during US DST for most
NY-close brokers). Frames keep that labelling (exactly what the live bot sees);
session filters get a true-UTC clock via ``server_to_utc``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from analysis.technical import TechnicalAnalyzer
from config.settings import DATA_DIR, get_settings
from strategies.decision import CONTEXT_FRAMES, STRATEGY_FRAMES, evaluate_strategy

HISTORY_DIR = DATA_DIR / "history"

TF_DURATION = {
    "M1": timedelta(minutes=1),
    "M5": timedelta(minutes=5),
    "M15": timedelta(minutes=15),
    "H1": timedelta(hours=1),
    "H4": timedelta(hours=4),
    "D1": timedelta(days=1),
}

LIVE_WINDOW = 500  # the live bot fetches 500 candles per timeframe


def server_to_utc(ts: pd.Timestamp, server_offset_hours: Optional[float] = None) -> datetime:
    """Convert a broker-server timestamp (labelled UTC) to true UTC."""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    if server_offset_hours is None:
        # NY-close brokers: UTC+2, or UTC+3 while New York observes DST
        ny = (ts - timedelta(hours=2)).tz_convert("America/New_York")
        server_offset_hours = 3 if ny.dst() and ny.dst() != timedelta(0) else 2
    return (ts - timedelta(hours=server_offset_hours)).to_pydatetime()


def server_to_utc_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Vectorised ``server_to_utc`` for a whole index."""
    idx = pd.DatetimeIndex(idx)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    ny = (idx - timedelta(hours=2)).tz_convert("America/New_York")
    std = ny.tz_localize(None) - (ny.tz_convert("UTC").tz_localize(None) - timedelta(hours=5))
    in_dst = std != timedelta(0)  # NY offset -4h (DST) instead of -5h
    offsets = np.where(in_dst, 3, 2)
    return idx - pd.to_timedelta(offsets, unit="h")


def _parse_hhmm(raw) -> Optional[int]:
    """'20:00' → minutes after midnight (None when unset/invalid)."""
    if raw in (None, "", False):
        return None
    try:
        hh, mm = str(raw).split(":")[:2]
        return (int(hh) % 24) * 60 + int(mm) % 60
    except Exception:
        return None


def load_history(symbol: str, tf: str, history_dir: Path = HISTORY_DIR) -> pd.DataFrame:
    path = history_dir / f"{symbol}_{tf}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run `python scripts/export_history.py` first")
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df[["open", "high", "low", "close", "volume"] + [c for c in ("spread",) if c in df.columns]]


@dataclass
class SimTrade:
    strategy: str
    direction: str
    signal_time: str
    entry_time: str
    entry: float
    stop: float
    target: float
    risk: float
    confluence: float
    regime: str
    exit_time: str = ""
    exit: float = 0.0
    exit_reason: str = ""
    r_multiple: float = 0.0
    bars_held: int = 0
    # management state
    remaining: float = 1.0
    realized_r: float = 0.0
    breakeven: bool = False
    partial: bool = False
    mfe_r: float = 0.0
    mae_r: float = 0.0


@dataclass
class BacktestConfig:
    spread: float = 0.30          # price units ($ on gold) — paid once per round trip
    slippage: float = 0.05        # per fill, adverse
    breakeven_rr: Optional[float] = None
    partial_close_pct: Optional[float] = None
    trail_atr_mult: Optional[float] = None
    min_step_atr_fraction: Optional[float] = None
    structural_exit: Optional[bool] = None
    structural_break_atr: Optional[float] = None
    trail_only_after_breakeven: Optional[bool] = None
    max_hold_minutes: Optional[float] = None      # 0 = no limit
    flatten_after_utc: Optional[str] = None       # "HH:MM" — close positions from this UTC time on

    def resolved(self, strategy: str = "") -> "BacktestConfig":
        """Fill unset fields from the live config, including per-strategy overrides."""
        s = get_settings()
        ts = s.trailing_params_for(strategy)
        se = s.trading_params.get("smart_exit", {}) or {}
        c = BacktestConfig(**asdict(self))
        if c.structural_exit is None:
            c.structural_exit = bool(se.get("enabled", True)) and strategy in set(
                se.get("structural_exit_strategies", ["scalping", "day_trading", "swing_trading", "unknown"]))
        if c.trail_only_after_breakeven is None:
            c.trail_only_after_breakeven = bool(ts.get("trail_only_after_breakeven", True))
        c.breakeven_rr = float(ts.get("breakeven_trigger_rr", 1.0)) if c.breakeven_rr is None else c.breakeven_rr
        c.partial_close_pct = float(ts.get("partial_close_pct", 50)) if c.partial_close_pct is None else c.partial_close_pct
        c.trail_atr_mult = float(ts.get("atr_trail_multiplier", 2.0)) if c.trail_atr_mult is None else c.trail_atr_mult
        c.min_step_atr_fraction = (float(ts.get("min_step_atr_fraction", 0.1))
                                   if c.min_step_atr_fraction is None else c.min_step_atr_fraction)
        c.structural_break_atr = (float(se.get("structural_break_atr", 1.2))
                                  if c.structural_break_atr is None else c.structural_break_atr)
        if not ts.get("enabled", True):
            c.breakeven_rr = float("inf")
        strat_cfg = s.trading_params.get(strategy, {}) or {}
        if c.max_hold_minutes is None:
            c.max_hold_minutes = float(strat_cfg.get("max_hold_minutes", 0) or 0)
        if c.flatten_after_utc is None:
            c.flatten_after_utc = strat_cfg.get("flatten_after_utc") or ""
        return c


class _Regimes:
    """Regime per closed H4 bar, from indicators computed once on the full series."""

    def __init__(self, h4: pd.DataFrame):
        from strategies.regime_detector import RegimeDetector
        self.detector = RegimeDetector()
        self.h4 = TechnicalAnalyzer.add_all_indicators(h4.copy())
        self.close_times = self.h4.index + TF_DURATION["H4"]
        self._cache: dict[int, object] = {}

    def at(self, t_close) -> object:
        k = int(self.close_times.searchsorted(t_close, side="right")) - 1
        if k < 0:
            return None
        if k not in self._cache:
            self._cache[k] = self.detector.analyze(self.h4.iloc[max(0, k - 149):k + 1])
        return self._cache[k]


def _r_of(trade: SimTrade, price: float) -> float:
    move = (price - trade.entry) if trade.direction == "BUY" else (trade.entry - price)
    return move / trade.risk if trade.risk > 0 else 0.0


def run_strategy(
    name: str,
    frames: dict[str, pd.DataFrame],
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
    config: Optional[BacktestConfig] = None,
    use_attention: bool = True,
    progress: bool = False,
) -> list[SimTrade]:
    """Simulate one strategy (one position at a time, like the live duplicate guard)."""
    from ai.attention_scorer import AttentionMarketScorer
    from strategies.day_trading import DayTradingStrategy
    from strategies.icc import ICCStrategy
    from strategies.sr_retest import SRRetestStrategy
    from strategies.scalping import ScalpingStrategy
    from strategies.signal_aggregator import SignalAggregator
    from strategies.swing_trading import SwingTradingStrategy
    from strategies.trend_pullback import TrendPullbackStrategy

    cfg = (config or BacktestConfig()).resolved(name)
    settings = get_settings()
    if name.startswith("trend_pullback"):
        strategy = TrendPullbackStrategy(name)
    elif name.startswith("sr_retest"):
        strategy = SRRetestStrategy(name)
    elif name.startswith("icc"):
        strategy = ICCStrategy(name)
    else:
        strategy = {"scalping": ScalpingStrategy, "day_trading": DayTradingStrategy,
                    "swing_trading": SwingTradingStrategy}[name]()
    strategy.enabled = True  # backtests evaluate a strategy even when it is disabled live
    aggregator = SignalAggregator(adaptive=False)
    attention = AttentionMarketScorer(window=25) if use_attention else None
    allow_counter = bool(settings.active_mode_config.get("allow_counter_trend", False))
    session_cfg = settings.session_config

    tf, htf = STRATEGY_FRAMES[name]
    base = frames[tf]
    higher = frames[htf]
    regimes = _Regimes(frames["H4"])
    h1 = TechnicalAnalyzer.add_atr(frames["H1"].copy())
    h1_close = h1.index + TF_DURATION["H1"]
    base_atr = TechnicalAnalyzer.add_atr(base[["high", "low", "close"]].copy())["atr"].to_numpy()

    base_close = base.index + TF_DURATION[tf]
    htf_close = higher.index + TF_DURATION[htf]
    ctx_frames = {ctf: (frames[ctf], frames[ctf].index + TF_DURATION[ctf]) for ctf in CONTEXT_FRAMES.get(name, ())}

    # Time-stop rules (live: TradingBot._enforce_time_exits)
    max_hold_bars = int(np.ceil(cfg.max_hold_minutes * 60 / TF_DURATION[tf].total_seconds())) if cfg.max_hold_minutes else 0
    flatten_min = _parse_hhmm(cfg.flatten_after_utc)
    if flatten_min is not None:
        utc_close = server_to_utc_index(base_close)
        minute_of_day = (utc_close.hour * 60 + utc_close.minute).to_numpy()
        flatten_now = minute_of_day >= flatten_min
    else:
        flatten_now = None

    first = max(LIVE_WINDOW, int(base.index.searchsorted(start)) if start is not None else 0)
    last = int(base.index.searchsorted(end)) if end is not None else len(base)
    last = min(last, len(base) - 1)

    o = base["open"].to_numpy()
    h = base["high"].to_numpy()
    lo = base["low"].to_numpy()
    c = base["close"].to_numpy()

    trades: list[SimTrade] = []
    pos: Optional[SimTrade] = None
    pending: Optional[dict] = None
    spread, slip = cfg.spread, cfg.slippage

    def close_pos(i: int, price: float, reason: str):
        nonlocal pos
        pos.realized_r += pos.remaining * _r_of(pos, price)
        pos.remaining = 0.0
        pos.exit = round(price, 2)
        pos.exit_time = str(base.index[i])
        pos.exit_reason = reason
        pos.r_multiple = round(pos.realized_r, 4)
        trades.append(pos)
        pos = None

    for i in range(first, last + 1):
        # ── 1. Fill a pending entry at this bar's open ───────────────────
        if pending is not None:
            sig = pending
            pending = None
            if sig["direction"] == "BUY":
                entry = o[i] + spread + slip
                stop, target = entry - sig["sl_dist"], entry + sig["tp_dist"]
            else:
                entry = o[i] - slip
                stop, target = entry + sig["sl_dist"], entry - sig["tp_dist"]
            pos = SimTrade(
                strategy=name, direction=sig["direction"], signal_time=sig["time"],
                entry_time=str(base.index[i]), entry=entry, stop=stop, target=target,
                risk=sig["sl_dist"], confluence=sig["confluence"], regime=sig["regime"],
            )

        # ── 2. Manage the open position through this bar ─────────────────
        if pos is not None:
            pos.bars_held += 1
            is_buy = pos.direction == "BUY"
            # BUY exits on bid (candle prices); SELL exits on ask (= bid + spread)
            bar_hi = h[i] if is_buy else h[i] + spread
            bar_lo = lo[i] if is_buy else lo[i] + spread
            bar_open = o[i] if is_buy else o[i] + spread
            bar_close = c[i] if is_buy else c[i] + spread
            pos.mfe_r = max(pos.mfe_r, _r_of(pos, bar_hi if is_buy else bar_lo))
            pos.mae_r = min(pos.mae_r, _r_of(pos, bar_lo if is_buy else bar_hi))

            if is_buy and bar_lo <= pos.stop:
                close_pos(i, min(bar_open, pos.stop) - slip, "SL" if not pos.breakeven else "TRAIL/BE")
            elif not is_buy and bar_hi >= pos.stop:
                close_pos(i, max(bar_open, pos.stop) + slip, "SL" if not pos.breakeven else "TRAIL/BE")
            elif is_buy and bar_hi >= pos.target:
                close_pos(i, max(bar_open, pos.target), "TP")
            elif not is_buy and bar_lo <= pos.target:
                close_pos(i, min(bar_open, pos.target), "TP")
            else:
                r_now = _r_of(pos, bar_close)
                atr = base_atr[i] if base_atr[i] == base_atr[i] else 0.0
                # Breakeven + partial (TrailingStopManager)
                if not pos.breakeven and r_now >= cfg.breakeven_rr:
                    if cfg.partial_close_pct > 0 and not pos.partial:
                        frac = pos.remaining * cfg.partial_close_pct / 100.0
                        pos.realized_r += frac * r_now
                        pos.remaining -= frac
                        pos.partial = True
                    pos.stop = pos.entry + spread if is_buy else pos.entry - spread
                    pos.breakeven = True
                elif (pos.breakeven or not cfg.trail_only_after_breakeven) and atr > 0:
                    trail = cfg.trail_atr_mult * atr
                    step = atr * cfg.min_step_atr_fraction
                    must_lock = cfg.trail_only_after_breakeven
                    if is_buy:
                        new_sl = bar_close - trail
                        if new_sl > pos.stop + step and (new_sl >= pos.entry or not must_lock):
                            pos.stop = new_sl
                    else:
                        new_sl = bar_close + trail
                        if new_sl < pos.stop - step and (new_sl <= pos.entry or not must_lock):
                            pos.stop = new_sl
                # Structural break on closed H1 bars (live smart exit)
                if cfg.structural_exit and r_now < 0:
                    t_close = base_close[i]
                    k = int(h1_close.searchsorted(t_close, side="right")) - 1
                    if k >= 1:
                        last_h1, prev_h1 = h1.iloc[k], h1.iloc[k - 1]
                        h1_atr = float(last_h1["atr"]) if last_h1["atr"] == last_h1["atr"] else 3.0
                        loss = (pos.entry - bar_close) if is_buy else (bar_close - pos.entry)
                        broke = (last_h1["close"] < prev_h1["low"]) if is_buy else (last_h1["close"] > prev_h1["high"])
                        if broke and loss > cfg.structural_break_atr * h1_atr:
                            close_pos(i, bar_close - slip if is_buy else bar_close + slip, "STRUCTURE")
                # Time stop: max holding time / end-of-day flat
                if pos is not None and ((max_hold_bars and pos.bars_held >= max_hold_bars)
                                        or (flatten_now is not None and flatten_now[i])):
                    close_pos(i, bar_close - slip if is_buy else bar_close + slip, "TIME")

        # ── 3. Decide at this bar's close (only when flat) ───────────────
        if pos is None and pending is None and i < last:
            t_close = base_close[i]
            df = base.iloc[i - LIVE_WINDOW + 1:i + 1]
            j = int(htf_close.searchsorted(t_close, side="right"))
            htf_df = higher.iloc[max(0, j - LIVE_WINDOW):j] if j > 0 else None
            regime = regimes.at(t_close)
            if regime is not None and not getattr(regime, "should_trade", True):
                continue
            context = {}
            for ctf, (cdf, cclose) in ctx_frames.items():
                k = int(cclose.searchsorted(t_close, side="right"))
                context[ctf] = cdf.iloc[max(0, k - LIVE_WINDOW):k] if k > 0 else None
            d = evaluate_strategy(
                name, strategy, df, htf_df, regime,
                ai_prediction=None, sentiment=None,
                aggregator=aggregator, regime_detector=regimes.detector,
                session_config=session_cfg, allow_counter=allow_counter,
                now_utc=server_to_utc(t_close), attention_scorer=attention,
                context=context,
            )
            if d.should_execute:
                s = d.signal
                sl_dist = abs(s.entry_price - s.stop_loss)
                tp_dist = abs(s.take_profit - s.entry_price)
                if sl_dist > 0 and tp_dist > 0:
                    pending = {
                        "direction": s.direction.value, "sl_dist": sl_dist, "tp_dist": tp_dist,
                        "time": str(base.index[i]), "confluence": round(d.confluence.total_score, 1),
                        "regime": regime.regime.value if regime else "",
                    }
        if progress and i % 2000 == 0:
            print(f"  [{name}] {base.index[i]}  trades={len(trades)}", flush=True)

    if pos is not None:
        close_pos(last, c[last], "END")
    return trades


# ── Reporting ────────────────────────────────────────────────────────────────


def summarize(trades: list[SimTrade]) -> dict:
    if not trades:
        return {"trades": 0}
    r = np.array([t.r_multiple for t in trades])
    wins = r[r > 0]
    losses = r[r <= 0]
    equity = np.cumsum(r)
    dd = equity - np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:]
    gross_loss = -losses.sum()
    return {
        "trades": int(len(r)),
        "win_rate": round(float((r > 0).mean() * 100), 1),
        "avg_win_r": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avg_loss_r": round(float(losses.mean()), 2) if len(losses) else 0.0,
        "expectancy_r": round(float(r.mean()), 3),
        "total_r": round(float(r.sum()), 1),
        "profit_factor": round(float(wins.sum() / gross_loss), 2) if gross_loss > 0 else float("inf"),
        "max_drawdown_r": round(float(dd.min()), 1),
        # t-stat of mean R: > ~2 suggests the edge is unlikely to be noise
        "t_stat": round(float(r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))), 2) if len(r) > 2 and r.std() > 0 else 0.0,
    }


def summarize_by(trades: list[SimTrade], key) -> dict:
    groups: dict = {}
    for t in trades:
        groups.setdefault(key(t), []).append(t)
    return {k: summarize(v) for k, v in sorted(groups.items())}


def split_in_out_of_sample(trades: list[SimTrade], oos_fraction: float = 0.3) -> tuple[list, list]:
    if not trades:
        return [], []
    cut = int(len(trades) * (1 - oos_fraction))
    return trades[:cut], trades[cut:]


def trades_frame(trades: list[SimTrade]) -> pd.DataFrame:
    return pd.DataFrame([asdict(t) for t in trades])

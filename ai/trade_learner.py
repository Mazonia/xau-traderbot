"""
Evidence-Based Self-Learning Engine (v4 — Dec 2026)

Why v4
------
The v2/v3 learner could not tell an edge from bad luck:

* every loss cut a strategy's multiplier by 22% while a win added ~3% x R, so
  any strategy with a normal win rate drifted to the floor whatever its edge
  (a 40%-win / 1.5R strategy lost ~13% per trade on average);
* one losing trade put its strategy/direction/regime into "mistake memory" and
  vetoed the next similar setup — for a trend strategy that is nearly every
  setup, which is why v5 had to switch the learner off for ``trend_pullback``;
* a < 30% rolling win rate over 10 trades suspended strategies whose normal
  win rate is 35–40%;
* the "lessons" were canned text picked by an if-chain, not diagnoses.

What v4 does instead
--------------------
1. **Live edge tracking in R.** Every closed trade is recorded per strategy as an
   R-multiple (net P&L / initial risk), with its direction, session, regime,
   holding time and excursions. The record resets when a strategy's ``version``
   changes, so a redesigned strategy is never judged on its predecessor's trades.
2. **Compare against the backtest, not against zero.** Each strategy has a
   prior (``expected_r`` from its backtest). Live performance is summarised as a
   recency-weighted mean and a z-score vs that prior:
       LEARNING          < 10 trades — no influence at all
       HEALTHY           z > -1.5
       UNDERPERFORMING   z <= -1.5 — size reduced in proportion to z
       BROKEN            30+ trades and live mean significantly < 0 (t <= -2):
                         new entries suspended for ``suspend_days``, then a
                         probation period at minimum size.
   Position size multiplier = clamp(1 + 0.15·z, 0.5, 1.25): a gentle, symmetric
   response that can never be driven to the floor by a normal losing streak.
3. **Context vetoes need evidence.** A context bucket (direction x session x
   regime family) is vetoed only when it has 20+ trades, a shrunk mean below
   -0.10R and t <= -2. No more single-loss vetoes.
4. **Streak breaker calibrated to the win rate.** A cooldown is triggered only by
   a losing streak with < 1% probability at the strategy's own win rate (7 in a
   row at 50%, 11 at 35%), not by every 3 losses.
5. **Exit diagnostics (MFE/MAE).** Open positions are observed every cycle; the
   maximum favourable / adverse excursion (in R) is stored with each trade, so
   the learner can report e.g. "38% of losers were +1R in profit first" — the
   evidence needed before changing breakeven/trailing rules. It reports, it
   does not auto-tune exits (that would curve-fit on a handful of trades).
6. **Confluence weights from agreement statistics.** The AI and sentiment weights
   move only when trades where that component agreed have a measurably
   different mean R from trades where it did not (shrunk, bounded ±40%).

The public API is unchanged (``on_trade_closed``, ``screen_prospective_signal``,
``is_strategy_suspended``, ``get_learning_metrics``, ...), plus
``get_size_multiplier`` and ``observe_open_positions``.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from loguru import logger

from ai.federated_sync import FederatedSync
from config.settings import DATA_DIR, get_settings
from core.state_store import StateStore
from database import crud

KNOWN_STRATEGIES = ("scalping", "day_trading", "swing_trading", "trend_pullback",
                    "trend_pullback_fast")

BASE_COMPONENT_WEIGHTS = {"technical": 40.0, "ai_prediction": 25.0, "sentiment": 20.0, "regime": 15.0}

_REGIME_FAMILY = {
    "STRONG_TREND_UP": "TREND_UP",
    "MODERATE_TREND_UP": "TREND_UP",
    "STRONG_TREND_DOWN": "TREND_DOWN",
    "MODERATE_TREND_DOWN": "TREND_DOWN",
    "RANGING": "RANGING",
    "HIGH_VOLATILITY": "HIGH_VOLATILITY",
    "LOW_VOLATILITY": "RANGING",
    "NEWS_EVENT": "NEWS_EVENT",
}

DEFAULT_LEARNING = {
    "prior_strength_trades": 20,     # how many trades the backtest prior is worth
    "half_life_trades": 60,          # recency weighting of the live record
    "ledger_max_trades": 300,
    "min_trades_to_act": 10,
    "size_sensitivity": 0.15,        # size = 1 + sensitivity * z
    "min_size_multiplier": 0.5,
    "max_size_multiplier": 1.25,
    "underperform_z": -1.5,
    "broken_min_trades": 30,
    "broken_t_stat": -2.0,
    "suspend_days": 7,
    "probation_min_trades": 10,
    "bucket_min_trades": 20,
    "bucket_max_mean_r": -0.10,
    "bucket_t_stat": -2.0,
    "streak_probability": 0.01,
    "streak_cooldown_minutes": 120,
    "default_win_rate": 0.45,
}


def _regime_family(regime: str) -> str:
    """Map a specific regime to its directional family."""
    if not regime:
        return "NEUTRAL"
    r = str(regime).upper().strip()
    if r in _REGIME_FAMILY:
        return _REGIME_FAMILY[r]
    if "DOWN" in r or "BEAR" in r:
        return "TREND_DOWN"
    if "UP" in r or "BULL" in r:
        return "TREND_UP"
    return r


def session_of(ts: Optional[datetime]) -> str:
    """Coarse UTC session label used for context buckets."""
    if ts is None:
        return "unknown"
    h = ts.astimezone(timezone.utc).hour if ts.tzinfo else ts.hour
    if h < 7:
        return "asian"
    if h < 13:
        return "london"
    if h < 20:
        return "new_york"
    return "late"


def _as_utc(value: Any) -> Optional[datetime]:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _direction_agrees(direction: str, signal: str) -> Optional[bool]:
    s = str(signal or "").upper()
    if s in ("BUY", "BULLISH", "BULL"):
        return direction == "BUY"
    if s in ("SELL", "BEARISH", "BEAR"):
        return direction == "SELL"
    return None  # HOLD / N/A / unknown: no opinion


def edge_stats(rs: list[float], prior: float, half_life: float, prior_strength: float) -> dict:
    """Recency-weighted live statistics of an R series vs a prior expectancy."""
    n = len(rs)
    if n == 0:
        return {"n": 0, "mean_r": 0.0, "weighted_mean_r": 0.0, "posterior_r": prior, "sd_r": 0.0,
                "t_stat": 0.0, "z_vs_prior": 0.0, "win_rate": None, "total_r": 0.0}
    w = [0.5 ** ((n - 1 - i) / half_life) for i in range(n)] if half_life > 0 else [1.0] * n
    sw = sum(w)
    n_eff = sw * sw / sum(x * x for x in w)
    wmean = sum(wi * r for wi, r in zip(w, rs)) / sw
    mean = sum(rs) / n
    sd = math.sqrt(sum((r - mean) ** 2 for r in rs) / (n - 1)) if n > 1 else 0.0
    # Floor the dispersion: a few identical results must not look "certain".
    sd_floor = max(sd, 0.8)
    se = sd_floor / math.sqrt(n)
    se_w = sd_floor / math.sqrt(max(n_eff, 1.0))
    posterior = (n_eff * wmean + prior_strength * prior) / (n_eff + prior_strength)
    return {
        "n": n,
        "mean_r": round(mean, 4),
        "weighted_mean_r": round(wmean, 4),
        "posterior_r": round(posterior, 4),
        "sd_r": round(sd, 4),
        "t_stat": round(mean / se, 3) if se > 0 else 0.0,
        "z_vs_prior": round((wmean - prior) / se_w, 3) if se_w > 0 else 0.0,
        "win_rate": round(sum(1 for r in rs if r > 0) / n, 4),
        "total_r": round(sum(rs), 3),
    }


class TradeLearner:
    """Evidence-based adaptation: live R record vs backtest prior, per strategy."""

    def __init__(self, state: Optional[StateStore] = None, federated: Optional[FederatedSync] = None):
        self.settings = get_settings()
        if state is None:
            path = os.getenv("LEARNER_STATE_FILE") or str(DATA_DIR / "learner_state.json")
            state = StateStore(path)
        self._state = state
        self.federated_sync = federated if federated is not None else FederatedSync(self.settings)

        # Public, read-mostly views (kept as plain attributes for API compatibility)
        self.component_weights: dict[str, float] = dict(BASE_COMPONENT_WEIGHTS)
        self.strategy_multipliers: dict[str, float] = {s: 1.0 for s in KNOWN_STRATEGIES}
        self.mistake_memory: list[dict] = []   # currently vetoed context buckets
        self._consecutive_losses: dict[str, int] = {s: 0 for s in KNOWN_STRATEGIES}
        self._cooldown_until: dict[str, Optional[datetime]] = {s: None for s in KNOWN_STRATEGIES}

        self._load_persisted_state()

    # ── Config & persistence ─────────────────────────────────────────────

    @property
    def params(self) -> dict:
        p = dict(DEFAULT_LEARNING)
        p.update(self.settings.trading_params.get("learning", {}) or {})
        return p

    def _strategy_cfg(self, strategy: str) -> dict:
        return dict(self.settings.trading_params.get(strategy, {}) or {})

    def prior_r(self, strategy: str) -> float:
        try:
            return float(self._strategy_cfg(strategy).get("expected_r", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _version(self, strategy: str) -> str:
        return str(self._strategy_cfg(strategy).get("version", "1"))

    def _ledger(self, strategy: Optional[str] = None):
        led = self._state.get("ledger", {}) or {}
        return list(led.get(strategy, []) or []) if strategy else dict(led)

    def _save_ledger(self, strategy: str, entries: list[dict]):
        led = self._ledger()
        led[strategy] = entries[-int(self.params["ledger_max_trades"]):]
        self._state.set("ledger", led)

    def _strategies(self) -> list[str]:
        names = list(KNOWN_STRATEGIES)
        for s in self._ledger():
            if s not in names:
                names.append(s)
        return names

    def _load_persisted_state(self):
        """Restore the live record; reset any strategy whose rules version changed."""
        try:
            versions = dict(self._state.get("versions", {}) or {})
            led = self._ledger()
            changed = False
            for s in KNOWN_STRATEGIES:
                v = self._version(s)
                if versions.get(s) != v:
                    if led.get(s):
                        logger.info(f"🧠 Learner: {s} rules changed (v{versions.get(s)} → v{v}) — "
                                    f"starting a fresh live record ({len(led[s])} old trades archived)")
                        archive = dict(self._state.get("archive", {}) or {})
                        archive[f"{s}@v{versions.get(s)}"] = led[s][-100:]
                        self._state.set("archive", archive)
                    led[s] = []
                    versions[s] = v
                    self._clear_strategy_flags(s)
                    changed = True
            if changed:
                self._state.update({"ledger": led, "versions": versions})

            streaks = self._state.get("consecutive_losses", {}) or {}
            for s, v in streaks.items():
                self._consecutive_losses[s] = int(v)
            for s, raw in (self._state.get("cooldown_until", {}) or {}).items():
                self._cooldown_until[s] = _as_utc(raw)
            self._refresh_views()
            logger.info(
                f"🧠 Evidence-based learner v4 ready | live trades: "
                f"{ {s: len(v) for s, v in self._ledger().items() if v} } | size multipliers: {self.strategy_multipliers}"
            )
        except Exception as e:
            logger.warning(f"Could not load learner state (starting fresh): {e}")

    def _clear_strategy_flags(self, strategy: str):
        for key in ("suspended_until", "probation_start", "cooldown_until", "consecutive_losses"):
            d = dict(self._state.get(key, {}) or {})
            if strategy in d:
                d.pop(strategy)
                self._state.set(key, d)
        self._consecutive_losses[strategy] = 0
        self._cooldown_until[strategy] = None

    # ── Risk normalisation (also used by federated telemetry) ────────────

    def _calculate_normalized_risk(self, trade_data: dict) -> dict:
        """R-multiple, account risk % and a sizing sanity tier for one closed trade."""
        profit = float(trade_data.get("profit", 0.0) or 0.0)
        swap = float(trade_data.get("swap", 0.0) or 0.0)
        commission = float(trade_data.get("commission", 0.0) or 0.0)
        net_pnl = profit + swap + commission

        volume = float(trade_data.get("volume", 0.01) or 0.01)
        entry_price = float(trade_data.get("entry_price", 0.0) or 0.0)
        stop_loss = float(trade_data.get("stop_loss", 0.0) or 0.0)
        balance = max(10.0, float(trade_data.get("balance", 0.0) or 1000.0))
        contract = float(trade_data.get("contract_size", 100.0) or 100.0)

        if stop_loss > 0 and entry_price > 0 and abs(entry_price - stop_loss) > 0.01:
            initial_risk_dollars = max(1.0, abs(entry_price - stop_loss) * contract * volume)
        else:
            initial_risk_dollars = max(1.0, balance * 0.01)

        risk_pct = initial_risk_dollars / balance * 100.0
        lot_to_balance_ratio = volume / (balance / 1000.0)
        if risk_pct > 8.0 or lot_to_balance_ratio > 0.15:
            tier, sanity = "RECKLESS", 0.20
        elif risk_pct > 4.0 or lot_to_balance_ratio > 0.08:
            tier, sanity = "AGGRESSIVE", 0.60
        elif risk_pct > 2.0:
            tier, sanity = "BALANCED", 1.00
        else:
            tier, sanity = "CONSERVATIVE", 1.00
        return {
            "net_pnl": net_pnl,
            "initial_risk_dollars": initial_risk_dollars,
            "r_multiple": net_pnl / initial_risk_dollars,
            "risk_pct": risk_pct,
            "lot_to_balance_ratio": lot_to_balance_ratio,
            "recklessness_tier": tier,
            "sanity_weight": sanity,
        }

    # ── Live position observation (MFE / MAE) ────────────────────────────

    def observe_open_positions(self, positions: list[dict]):
        """Track the best/worst excursion (in R) of every open position. Cheap; call every cycle."""
        try:
            exc = dict(self._state.get("excursions", {}) or {})
            open_keys = set()
            dirty = False
            for pos in positions or []:
                key = str(pos.get("ticket"))
                open_keys.add(key)
                entry = float(pos.get("price_open", 0.0) or 0.0)
                price = float(pos.get("price_current", entry) or entry)
                sl = float(pos.get("sl", 0.0) or 0.0)
                is_buy = pos.get("type", "BUY") == "BUY"
                rec = dict(exc.get(key, {}))
                if not rec.get("risk"):
                    on_loss_side = sl and ((sl < entry) if is_buy else (sl > entry))
                    if not on_loss_side:
                        continue  # cannot express R without the initial stop
                    rec = {"risk": abs(entry - sl), "mfe": 0.0, "mae": 0.0,
                           "first_seen": datetime.now(timezone.utc).isoformat()}
                    dirty = True
                move = (price - entry) if is_buy else (entry - price)
                r_now = move / rec["risk"] if rec["risk"] > 0 else 0.0
                if r_now > rec.get("mfe", 0.0) + 0.02:
                    rec["mfe"] = round(r_now, 3)
                    dirty = True
                if r_now < rec.get("mae", 0.0) - 0.02:
                    rec["mae"] = round(r_now, 3)
                    dirty = True
                exc[key] = rec
            # Keep records of just-closed tickets for a day so on_trade_closed can read them
            cutoff = datetime.now(timezone.utc) - timedelta(days=1)
            for key in list(exc):
                if key in open_keys:
                    continue
                rec = exc[key]
                if "closed_seen" not in rec:
                    rec["closed_seen"] = datetime.now(timezone.utc).isoformat()
                    dirty = True
                elif (_as_utc(rec["closed_seen"]) or cutoff) < cutoff:
                    exc.pop(key)
                    dirty = True
            if dirty:
                self._state.set("excursions", exc)
        except Exception as e:
            logger.debug(f"Excursion tracking note: {e}")

    def _pop_excursion(self, ticket) -> dict:
        exc = dict(self._state.get("excursions", {}) or {})
        rec = exc.pop(str(ticket), None)
        if rec is not None:
            self._state.set("excursions", exc)
        return rec or {}

    # ── Learning from a closed trade ─────────────────────────────────────

    def on_trade_closed(self, trade_data: dict, deal_info: Optional[dict] = None) -> dict:
        """Record a closed trade, update the strategy's edge assessment and persist a factual lesson."""
        ticket = trade_data.get("ticket", 0)
        strategy = str(trade_data.get("strategy") or "unknown").lower().strip()
        direction = str(trade_data.get("direction") or trade_data.get("order_type") or "BUY").upper()
        regime = trade_data.get("regime") or "RANGING"
        confluence = float(trade_data.get("confluence_score", 0.0) or 0.0)
        sentiment = float(trade_data.get("sentiment_score", 0.0) or 0.0)

        risk = self._calculate_normalized_risk(trade_data)
        r_mult, net_pnl = risk["r_multiple"], risk["net_pnl"]
        if r_mult > 0.1:
            outcome = "WIN"
        elif r_mult < -0.1:
            outcome = "LOSS"
        else:
            outcome = "SCRATCH"

        # opened_at is written by the bot in true UTC; MT5 deal times (closed_at)
        # are broker-server time labelled as UTC (+2/+3h). Closes are detected
        # within one loop (~30s), so the bot's own clock is the accurate close time.
        opened = _as_utc(trade_data.get("opened_at"))
        closed = datetime.now(timezone.utc)
        hold_min = round((closed - opened).total_seconds() / 60.0, 1) if opened else None
        exc = self._pop_excursion(ticket)

        entry = {
            "ticket": ticket,
            "t": closed.isoformat(),
            "r": round(r_mult, 4),
            "pnl": round(net_pnl, 2),
            "dir": direction,
            "session": session_of(opened),
            "regime": _regime_family(regime),
            "hold_min": hold_min,
            "mfe": exc.get("mfe"),
            "mae": exc.get("mae"),
            "reason": str(trade_data.get("reason", "") or "")[:40],
            "ai_agree": _direction_agrees(direction, trade_data.get("ai_prediction", "")),
            "sent_agree": (None if abs(sentiment) < 0.1 else (sentiment > 0) == (direction == "BUY")),
            "tier": risk["recklessness_tier"],
        }

        # Reckless sizing is a sizing problem, not information about the strategy's edge.
        learnable = risk["recklessness_tier"] != "RECKLESS"
        if learnable:
            entries = self._ledger(strategy)
            entries.append(entry)
            self._save_ledger(strategy, entries)

        # Calibrated streak breaker
        if outcome == "LOSS":
            self._consecutive_losses[strategy] = self._consecutive_losses.get(strategy, 0) + 1
        elif outcome == "WIN":
            self._consecutive_losses[strategy] = 0
            self._cooldown_until[strategy] = None
        self._check_streak(strategy)
        self._state.update({
            "consecutive_losses": dict(self._consecutive_losses),
            "cooldown_until": {k: v.isoformat() for k, v in self._cooldown_until.items() if v},
        })

        health = self._evaluate_health(strategy)
        self._update_component_weights()
        self._refresh_views()

        category, summary, action = self._diagnose(strategy, entry, outcome, health, learnable)

        try:
            crud.save_trade_lesson(
                ticket=ticket, symbol="XAUUSD", order_type=direction, strategy=strategy,
                profit=net_pnl, outcome=outcome, mistake_category=category,
                lesson_summary=summary, defensive_rule=action,
                mistake_signature=json.dumps({k: entry[k] for k in ("dir", "session", "regime", "r", "mfe", "mae")}),
            )
            crud.save_or_update_adaptive_weight(
                component=f"strat_{strategy}", weight=self.strategy_multipliers.get(strategy, 1.0),
                multiplier=self.strategy_multipliers.get(strategy, 1.0), win=(outcome == "WIN"), pnl=net_pnl,
            )
            for comp, w in self.component_weights.items():
                crud.save_or_update_adaptive_weight(component=comp, weight=w, multiplier=1.0,
                                                    win=(outcome == "WIN"), pnl=net_pnl)
        except Exception as e:
            logger.error(f"Failed to persist trade lesson #{ticket}: {e}")

        try:
            telemetry = self.federated_sync.build_telemetry_payload(
                ticket=ticket, strategy=strategy, order_type=direction, profit=net_pnl, outcome=outcome,
                mistake_category=category, lesson_summary=summary, defensive_rule=action,
                mistake_signature={"session": entry["session"], "regime": entry["regime"], "direction": direction},
                r_multiple=r_mult, risk_pct=risk["risk_pct"], lot_to_balance_ratio=risk["lot_to_balance_ratio"],
                recklessness_tier=risk["recklessness_tier"], sanity_weight=risk["sanity_weight"],
                confluence_score=confluence, sentiment_score=sentiment, regime=regime,
                user_mode=str(trade_data.get("user_mode") or self.settings.active_mode),
            )
            self.federated_sync.push_lesson(telemetry)
        except Exception as e:
            logger.debug(f"Federated learning broadcast note: {e}")

        logger.info(
            f"🎓 Learned from #{ticket} ({strategy}) | {outcome} {r_mult:+.2f}R (${net_pnl:+.2f}) | "
            f"{health['status']} n={health['n']} E={health['mean_r']:+.2f}R vs prior {health['prior_r']:+.2f}R "
            f"(z={health['z_vs_prior']:+.1f}) | size ×{self.strategy_multipliers.get(strategy, 1.0):.2f}"
        )
        return {
            "ticket": ticket,
            "outcome": outcome,
            "profit": net_pnl,
            "r_multiple": r_mult,
            "recklessness_tier": risk["recklessness_tier"],
            "sanity_weight": risk["sanity_weight"],
            "category": category,
            "summary": summary,
            "defensive_rule": action,
            "strategy_multiplier": self.strategy_multipliers.get(strategy, 1.0),
            "component_weights": dict(self.component_weights),
            "consecutive_losses": self._consecutive_losses.get(strategy, 0),
            "edge_status": health["status"],
        }

    # ── Edge assessment ──────────────────────────────────────────────────

    def _evaluate_health(self, strategy: str, now: Optional[datetime] = None) -> dict:
        """Status + size multiplier for one strategy; applies suspension/probation transitions."""
        p = self.params
        now = now or datetime.now(timezone.utc)
        entries = self._ledger(strategy)
        rs = [float(e["r"]) for e in entries]
        prior = self.prior_r(strategy)
        st = edge_stats(rs, prior, float(p["half_life_trades"]), float(p["prior_strength_trades"]))
        st["prior_r"] = prior

        suspended = dict(self._state.get("suspended_until", {}) or {})
        probation = dict(self._state.get("probation_start", {}) or {})
        until = _as_utc(suspended.get(strategy))

        if until and now < until:
            st.update(status="SUSPENDED", size_multiplier=0.0, suspended_until=until.isoformat())
            return st
        if until and now >= until:
            suspended.pop(strategy, None)
            probation[strategy] = len(entries)
            self._state.update({"suspended_until": suspended, "probation_start": probation})
            logger.info(f"🧪 {strategy}: suspension ended — trading on probation at minimum size")

        # Probation: judged only on the trades since it started
        if strategy in probation:
            since = rs[int(probation[strategy]):]
            if len(since) >= int(p["probation_min_trades"]) and sum(since) / len(since) < 0:
                return self._suspend(strategy, st, now, f"still losing on probation ({sum(since):+.1f}R over {len(since)} trades)")
            if len(since) >= 2 * int(p["probation_min_trades"]) and sum(since) > 0:
                probation.pop(strategy, None)
                self._state.set("probation_start", probation)
                logger.info(f"✅ {strategy}: probation passed ({sum(since):+.1f}R over {len(since)} trades)")
            else:
                st.update(status="PROBATION", size_multiplier=float(p["min_size_multiplier"]),
                          probation_trades=len(since))
                return st

        if st["n"] < int(p["min_trades_to_act"]):
            st.update(status="LEARNING", size_multiplier=1.0)
            return st

        # Significantly negative live edge → suspend
        window = rs[-100:]
        wst = edge_stats(window, prior, 0, 0)
        if len(window) >= int(p["broken_min_trades"]) and wst["t_stat"] <= float(p["broken_t_stat"]):
            return self._suspend(strategy, st, now,
                                 f"live edge significantly negative ({wst['mean_r']:+.2f}R, t={wst['t_stat']:.1f}, n={len(window)})")

        z = st["z_vs_prior"]
        mult = 1.0 + float(p["size_sensitivity"]) * z
        mult = max(float(p["min_size_multiplier"]), min(float(p["max_size_multiplier"]), mult))
        status = "UNDERPERFORMING" if z <= float(p["underperform_z"]) else "HEALTHY"
        st.update(status=status, size_multiplier=round(mult, 3))
        return st

    def _suspend(self, strategy: str, st: dict, now: datetime, why: str) -> dict:
        days = float(self.params["suspend_days"])
        until = now + timedelta(days=days)
        suspended = dict(self._state.get("suspended_until", {}) or {})
        probation = dict(self._state.get("probation_start", {}) or {})
        suspended[strategy] = until.isoformat()
        probation.pop(strategy, None)
        self._state.update({"suspended_until": suspended, "probation_start": probation})
        logger.warning(f"⛔ {strategy} SUSPENDED for {days:g} days — {why}")
        st.update(status="SUSPENDED", size_multiplier=0.0, suspended_until=until.isoformat(), reason=why)
        return st

    def _check_streak(self, strategy: str):
        """Cooldown only for a losing streak that is improbable at the strategy's own win rate."""
        p = self.params
        losses = self._consecutive_losses.get(strategy, 0)
        if losses < 3:
            return
        # Win rate from the record BEFORE this streak (judging the streak by a win
        # rate that already includes it would keep raising the bar), shrunk
        # toward the strategy's backtest win rate.
        rs = [float(e["r"]) for e in self._ledger(strategy)][:-losses]
        try:
            base = float(self._strategy_cfg(strategy).get("expected_win_rate", p["default_win_rate"]))
        except (TypeError, ValueError):
            base = float(p["default_win_rate"])
        k = 20.0
        wins = sum(1 for r in rs if r > 0)
        win_rate = (wins + k * base) / (len(rs) + k)
        win_rate = min(0.9, max(0.15, win_rate))
        threshold = math.ceil(math.log(float(p["streak_probability"])) / math.log(1.0 - win_rate))
        if losses >= threshold:
            mins = float(p["streak_cooldown_minutes"]) * (2 ** min(3, losses - threshold))
            self._cooldown_until[strategy] = datetime.now(timezone.utc) + timedelta(minutes=mins)
            logger.warning(
                f"🚨 {strategy}: {losses} losses in a row (< {float(p['streak_probability']):.0%} likely at a "
                f"{win_rate:.0%} win rate) — {mins:.0f} min cooldown"
            )

    def _bucket_key(self, direction: str, session: str, regime_family: str) -> str:
        return f"{direction}|{session}|{regime_family}"

    def bucket_stats(self, strategy: str) -> dict[str, dict]:
        """Live R statistics per context bucket, shrunk toward the strategy's posterior."""
        p = self.params
        entries = self._ledger(strategy)
        if not entries:
            return {}
        overall = edge_stats([float(e["r"]) for e in entries], self.prior_r(strategy),
                             float(p["half_life_trades"]), float(p["prior_strength_trades"]))
        groups: dict[str, list[float]] = {}
        for e in entries:
            groups.setdefault(self._bucket_key(e.get("dir", ""), e.get("session", ""), e.get("regime", "")), []).append(float(e["r"]))
        out = {}
        for key, rs in groups.items():
            st = edge_stats(rs, overall["posterior_r"], 0, 10.0)
            st["vetoed"] = (len(rs) >= int(p["bucket_min_trades"])
                            and st["posterior_r"] < float(p["bucket_max_mean_r"])
                            and st["t_stat"] <= float(p["bucket_t_stat"]))
            out[key] = st
        return out

    # ── Confluence component weights ─────────────────────────────────────

    def _update_component_weights(self):
        """Move AI / sentiment weights only on measurable agreement-vs-disagreement R differences."""
        entries = [e for led in self._ledger().values() for e in (led or [])]
        weights = dict(BASE_COMPONENT_WEIGHTS)
        for comp, flag in (("ai_prediction", "ai_agree"), ("sentiment", "sent_agree")):
            agree = [float(e["r"]) for e in entries if e.get(flag) is True]
            disagree = [float(e["r"]) for e in entries if e.get(flag) is False]
            if len(agree) < 10 or len(disagree) < 10:
                continue
            diff = sum(agree) / len(agree) - sum(disagree) / len(disagree)
            n = min(len(agree), len(disagree))
            shrunk = diff * n / (n + 20.0)
            weights[comp] = BASE_COMPONENT_WEIGHTS[comp] * max(0.6, min(1.4, 1.0 + shrunk))
        total = sum(weights.values())
        self.component_weights = {k: round(v / total * 100.0, 1) for k, v in weights.items()}

    # ── Views ────────────────────────────────────────────────────────────

    def _refresh_views(self):
        mults, vetoes = {}, []
        for s in self._strategies():
            h = self._evaluate_health(s)
            mults[s] = float(h["size_multiplier"])
            for key, st in self.bucket_stats(s).items():
                if st["vetoed"]:
                    d, sess, reg = (key.split("|") + ["", "", ""])[:3]
                    vetoes.append({"strategy": s, "direction": d, "session": sess, "regime_family": reg,
                                   "n": st["n"], "mean_r": st["mean_r"], "t_stat": st["t_stat"]})
        self.strategy_multipliers = mults
        self.mistake_memory = vetoes
        self._update_component_weights()

    # ── Screening (called before every entry) ────────────────────────────

    def screen_prospective_signal(
        self,
        strategy_name: str,
        direction: str,
        confluence_score: float = 0.0,
        regime_val: str = "",
        sentiment_score: float = 0.0,
        now: Optional[datetime] = None,
    ) -> tuple[bool, str, float]:
        """(approved, explanation, penalty). Vetoes only on statistical evidence."""
        strat = str(strategy_name).lower()
        now = now or datetime.now(timezone.utc)

        health = self._evaluate_health(strat, now)
        if health["status"] == "SUSPENDED":
            return (False, f"⛔ {strat} suspended until {health.get('suspended_until', '?')[:16]} — "
                           f"{health.get('reason', 'live edge significantly negative')}", 0.0)

        cooldown = self._cooldown_until.get(strat)
        if cooldown and now < cooldown:
            return (False, f"🚨 {strat}: improbable losing streak ({self._consecutive_losses.get(strat, 0)} in a row) — "
                           f"cooldown {int((cooldown - now).total_seconds() // 60)} min more", 0.0)

        key = self._bucket_key(direction.upper(), session_of(now), _regime_family(regime_val))
        b = self.bucket_stats(strat).get(key)
        if b and b["vetoed"]:
            return (False, f"🛡️ {strat} {key}: live record {b['mean_r']:+.2f}R over {b['n']} trades "
                           f"(t={b['t_stat']:.1f}) — context vetoed on evidence", 0.0)

        return (True, f"Cleared learner checks ({health['status']}, size ×{health['size_multiplier']:.2f})", 0.0)

    # ── Inspection & reporting ───────────────────────────────────────────

    def get_size_multiplier(self, strategy_name: str) -> float:
        """Position-size multiplier from the live-vs-backtest assessment (0 when suspended)."""
        return float(self._evaluate_health(str(strategy_name).lower())["size_multiplier"])

    def get_strategy_multiplier(self, strategy_name: str) -> float:
        return self.get_size_multiplier(strategy_name)

    def get_confluence_weights(self) -> dict[str, float]:
        return dict(self.component_weights)

    def is_strategy_suspended(self, strategy_name: str) -> bool:
        return self._evaluate_health(str(strategy_name).lower())["status"] == "SUSPENDED"

    def get_consecutive_losses(self, strategy_name: str) -> int:
        return self._consecutive_losses.get(str(strategy_name).lower(), 0)

    def reset_adaptive_state(self, strategy: Optional[str] = None):
        """Forget the live record (all strategies, or one) and every flag derived from it."""
        targets = [strategy] if strategy else self._strategies()
        led = self._ledger()
        for s in targets:
            led[s] = []
            self._clear_strategy_flags(s)
        self._state.set("ledger", led)
        self.component_weights = dict(BASE_COMPONENT_WEIGHTS)
        self._refresh_views()

    def exit_insights(self, strategy: str) -> dict:
        """What the excursions say about the exit rules (report only)."""
        e = [x for x in self._ledger(strategy) if x.get("mfe") is not None]
        if len(e) < 5:
            return {"n": len(e)}
        losers = [x for x in e if x["r"] < -0.1]
        winners = [x for x in e if x["r"] > 0.1]
        out = {
            "n": len(e),
            "losers_reached_1r_pct": round(100 * sum(1 for x in losers if (x["mfe"] or 0) >= 1.0) / len(losers), 1) if losers else None,
            "losers_reached_half_r_pct": round(100 * sum(1 for x in losers if (x["mfe"] or 0) >= 0.5) / len(losers), 1) if losers else None,
            "avg_winner_mae_r": round(sum((x["mae"] or 0) for x in winners) / len(winners), 2) if winners else None,
            "avg_mfe_r": round(sum((x["mfe"] or 0) for x in e) / len(e), 2),
            "avg_hold_min": round(sum((x["hold_min"] or 0) for x in e) / len(e), 1),
        }
        if out["losers_reached_1r_pct"] is not None and len(losers) >= 15 and out["losers_reached_1r_pct"] >= 40:
            out["note"] = ("Many losers were +1R first — worth backtesting an earlier breakeven/trail "
                           "for this strategy before changing it.")
        return out

    def edge_report(self) -> dict:
        report = {}
        for s in self._strategies():
            enabled = bool(self._strategy_cfg(s).get("enabled", False))
            entries = self._ledger(s)
            if not enabled and not entries:
                continue
            h = self._evaluate_health(s)
            report[s] = {
                "enabled": enabled,
                "status": h["status"],
                "trades": h["n"],
                "mean_r": h["mean_r"],
                "prior_r": h["prior_r"],
                "z_vs_prior": h["z_vs_prior"],
                "t_stat": h["t_stat"],
                "win_rate": h["win_rate"],
                "total_r": h["total_r"],
                "size_multiplier": h["size_multiplier"],
                "suspended_until": h.get("suspended_until"),
                "consecutive_losses": self._consecutive_losses.get(s, 0),
                "exits": self.exit_insights(s),
            }
        return report

    def _diagnose(self, strategy: str, e: dict, outcome: str, health: dict, learnable: bool) -> tuple[str, str, str]:
        """Factual description of the trade and of what the learner did about it."""
        r, mfe, mae = e["r"], e.get("mfe"), e.get("mae")
        hold = f" after {e['hold_min']:.0f} min" if e.get("hold_min") is not None else ""
        exc = f" (MFE {mfe:+.2f}R, MAE {mae:+.2f}R)" if mfe is not None and mae is not None else ""
        if not learnable:
            cat = "OVERSIZED_POSITION"
            summary = f"{strategy} {e['dir']} closed {r:+.2f}R{hold} with reckless position size — excluded from learning."
        elif outcome == "WIN":
            cat = "TARGET_OR_TRAIL_WIN" if r >= 0.9 else "SMALL_WIN"
            summary = f"{strategy} {e['dir']} won {r:+.2f}R{hold}{exc}."
        elif outcome == "SCRATCH":
            cat = "SCRATCH"
            summary = f"{strategy} {e['dir']} closed flat ({r:+.2f}R){hold}{exc}."
        elif mfe is not None and mfe >= 1.0:
            cat = "GAVE_BACK_PROFIT"
            summary = f"{strategy} {e['dir']} lost {r:+.2f}R{hold} after being {mfe:+.2f}R in profit{exc}."
        elif r < -1.3:
            cat = "SLIPPAGE_OR_GAP"
            summary = f"{strategy} {e['dir']} lost {r:+.2f}R{hold} — beyond the planned stop (gap, spread or slippage){exc}."
        else:
            cat = "STOPPED_OUT"
            summary = f"{strategy} {e['dir']} stopped out {r:+.2f}R{hold}{exc}."
        summary += f" Context: {e['session']} session, {e['regime']}."

        st = health["status"]
        if st == "SUSPENDED":
            action = f"Strategy suspended: {health.get('reason', 'live edge significantly negative')}."
        elif st == "LEARNING":
            action = f"No change — collecting evidence ({health['n']}/{int(self.params['min_trades_to_act'])} trades)."
        elif st == "PROBATION":
            action = f"On probation at minimum size ({health.get('probation_trades', 0)} trades since suspension)."
        elif st == "UNDERPERFORMING":
            action = (f"Live {health['mean_r']:+.2f}R/trade vs backtest {health['prior_r']:+.2f}R "
                      f"(z={health['z_vs_prior']:+.1f}) — size reduced to ×{health['size_multiplier']:.2f}.")
        else:
            action = (f"Within expected variance — live {health['mean_r']:+.2f}R/trade over {health['n']} trades "
                      f"vs backtest {health['prior_r']:+.2f}R; size ×{health['size_multiplier']:.2f}.")
        return cat, summary, action

    def sync_federated_state(self) -> dict:
        """
        Read the shared network state for reporting. Remote data never changes
        local sizing or vetoes: other accounts run other versions, sizes and
        brokers, so only this account's own live record is evidence here.
        """
        try:
            global_state = self.federated_sync.fetch_global_state()
            if not global_state:
                return {"status": "no_data"}
            return {
                "status": "success",
                "network_lessons": global_state.get("total_lessons", 0),
                "network_multipliers": {
                    k: v for k, v in (global_state.get("strategy_multipliers", {}) or {}).items()
                    if k in KNOWN_STRATEGIES and isinstance(v, (int, float))
                },
                "local_multipliers": dict(self.strategy_multipliers),
            }
        except Exception as e:
            logger.warning(f"Federated sync failed: {e}")
            return {"status": "error", "error": str(e)}

    def get_learning_metrics(self) -> dict:
        """Metrics for the dashboard and Telegram."""
        self._refresh_views()
        try:
            recent = crud.get_recent_lessons(limit=5)
        except Exception:
            recent = []
        edge = self.edge_report()
        return {
            "engine": "evidence-v4",
            "edge_health": edge,
            "adaptive_weights": dict(self.component_weights),
            "strategy_multipliers": {s: v for s, v in self.strategy_multipliers.items() if s in edge},
            "active_mistakes_memorized": len(self.mistake_memory),
            "vetoed_contexts": list(self.mistake_memory),
            "consecutive_losses": {s: v for s, v in self._consecutive_losses.items() if s in edge},
            "strategy_suspended": {s: d["status"] == "SUSPENDED" for s, d in edge.items()},
            "rolling_win_rates": {s: (round(d["win_rate"] * 100, 1) if d["win_rate"] is not None else None)
                                  for s, d in edge.items()},
            "cooldowns_active": {s: v.isoformat() if v else None for s, v in self._cooldown_until.items() if s in edge},
            "federated_sync": {
                "enabled": getattr(self.federated_sync, "enabled", False),
                "client_id": getattr(self.federated_sync, "client_id", ""),
                "sync_url": getattr(self.federated_sync, "sync_url", "") or "local_peer_pool",
                "influences_sizing": False,
            },
            "recent_lessons": [
                {
                    "ticket": l.ticket,
                    "outcome": l.outcome,
                    "profit": l.profit,
                    "category": l.mistake_category,
                    "summary": l.lesson_summary,
                    "rule": l.defensive_rule,
                    "time": l.created_at.isoformat() if l.created_at else None,
                }
                for l in recent
            ],
        }


# Global singleton instance
trade_learner = TradeLearner()

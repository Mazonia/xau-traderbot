"""
Uptime & power watch — tells the owner when the bot was NOT able to trade.

Why: from 24 Nov to 10 Dec 2026 the bot was offline ~155 of ~290 weekday
market hours. Windows' event log showed 53 of 60 sleeps came from closing the
lid / pressing the power button, 4 from a low battery, plus 5 hard power losses
(battery dead during power cuts). Nothing told the owner. A strategy cannot
earn while the PC sleeps, so this is the cheapest return improvement there is.

What it reports (via the bot's Telegram):
  * on start-up or after waking from sleep: how long the bot was offline
    (market hours only, weekends excluded) and the total for this week
  * charger disconnected / power cut: running on battery, minutes left
  * battery crossing 30% and 15% while on battery (once per discharge)
  * charger reconnected

All logic is pure and clock-injectable; the bot calls it once per cycle.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional


def market_minutes(a: datetime, b: datetime) -> float:
    """Minutes between a and b during which spot gold trades (UTC):
    closed Fri 21:00 -> Sun 22:00. Daily rollover is ignored (1 h, minor)."""
    if b <= a:
        return 0.0
    total, t, step = 0.0, a, timedelta(minutes=5)
    while t < b:
        nxt = min(t + step, b)
        wd, hr = t.weekday(), t.hour
        closed = (wd == 4 and hr >= 21) or wd == 5 or (wd == 6 and hr < 22)
        if not closed:
            total += (nxt - t).total_seconds() / 60
        t = nxt
    return total


@dataclass
class BatteryReading:
    percent: float
    plugged: bool
    secs_left: Optional[float] = None


def read_battery() -> Optional[BatteryReading]:
    """Current battery state, or None on a desktop / when unavailable."""
    try:
        import psutil
        b = psutil.sensors_battery()
    except Exception:
        return None
    if b is None:
        return None
    secs = b.secsleft if isinstance(b.secsleft, (int, float)) and b.secsleft > 0 else None
    return BatteryReading(float(b.percent), bool(b.power_plugged), secs)


class UptimeWatch:
    def __init__(self, state_path: Path, gap_minutes: float = 10.0,
                 battery_levels: tuple = (30, 15),
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        self.state_path = Path(state_path)
        self.gap_minutes = gap_minutes
        self.levels = tuple(sorted(battery_levels, reverse=True))
        self.now = now
        self._last_seen: Optional[datetime] = None
        self._plugged: Optional[bool] = None
        self._warned: set = set()
        self.state = self._load()

    # ── persistence ──────────────────────────────────────────────────────
    def _load(self) -> dict:
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return {"gaps": []}

    def _save(self):
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except Exception:
            pass

    def week_offline_hours(self, at: Optional[datetime] = None) -> float:
        at = at or self.now()
        week_start = (at - timedelta(days=at.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
        mins = 0.0
        for g in self.state.get("gaps", []):
            a, b = datetime.fromisoformat(g["from"]), datetime.fromisoformat(g["to"])
            mins += market_minutes(max(a, week_start), b)
        return mins / 60

    # ── offline gaps ─────────────────────────────────────────────────────
    def _gap(self, since: datetime, cause: str) -> Optional[str]:
        now = self.now()
        mins = market_minutes(since, now)
        if mins < self.gap_minutes:
            return None
        self.state.setdefault("gaps", []).append({"from": since.isoformat(), "to": now.isoformat(), "cause": cause})
        self.state["gaps"] = [g for g in self.state["gaps"]
                              if datetime.fromisoformat(g["to"]) > now - timedelta(days=35)]
        self._save()
        h, m = divmod(int(round(mins)), 60)
        return (f"⏰ I was offline for {h}h {m:02d}m of market time ({cause}) and missed any setups in it.\n"
                f"Offline this week: {self.week_offline_hours():.1f} market hours.\n"
                f"Tip: keep the laptop open and on the charger while I trade.")

    def on_startup(self, heartbeat_path: Path) -> Optional[str]:
        """Compare with the last heartbeat the previous run wrote."""
        self._last_seen = self.now()
        try:
            hb = json.loads(Path(heartbeat_path).read_text(encoding="utf-8"))
            last = datetime.fromisoformat(hb["time"])
        except Exception:
            return None
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        return self._gap(last, "PC off, asleep or bot stopped")

    def on_cycle(self) -> Optional[str]:
        """Detect a sleep/resume inside a running process (cycles normally 30 s apart)."""
        now = self.now()
        prev, self._last_seen = self._last_seen, now
        if prev is None:
            return None
        return self._gap(prev, "PC was asleep")

    # ── battery ──────────────────────────────────────────────────────────
    def on_battery(self, r: Optional[BatteryReading]) -> Optional[str]:
        if r is None:
            return None
        msg = None
        left = f", about {int(r.secs_left // 60)} min left" if r.secs_left else ""
        if self._plugged is not None and self._plugged and not r.plugged:
            msg = (f"🔌 Charger disconnected / power cut: running on battery ({r.percent:.0f}%{left}). "
                   f"I stop trading when the battery dies.")
        elif self._plugged is not None and not self._plugged and r.plugged:
            self._warned.clear()
            msg = f"🔋 Charger reconnected ({r.percent:.0f}%). Trading uninterrupted."
        if not r.plugged:
            for lvl in self.levels:
                if r.percent <= lvl and lvl not in self._warned:
                    # every level already passed counts as warned (one alert, not one per level)
                    self._warned.update(x for x in self.levels if r.percent <= x)
                    msg = (f"🪫 Battery {r.percent:.0f}%{left} and not charging. "
                           f"Plug in the charger or I will go offline.")
                    break
        else:
            self._warned.clear()
        self._plugged = r.plugged
        return msg

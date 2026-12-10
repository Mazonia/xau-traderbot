"""v5.4 — offline-time and battery alerts (core/uptime_watch.py)."""

import json
from datetime import datetime, timedelta, timezone

from core.uptime_watch import BatteryReading, UptimeWatch, market_minutes

UTC = timezone.utc


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def _watch(tmp_path, t):
    clock = Clock(t)
    return UptimeWatch(tmp_path / "uptime.json", now=clock), clock


# ── market hours ─────────────────────────────────────────────────────────

def test_weekend_is_not_downtime():
    fri = datetime(2026, 12, 4, 21, 0, tzinfo=UTC)        # market closes
    sun = datetime(2026, 12, 6, 22, 0, tzinfo=UTC)        # market opens
    assert market_minutes(fri, sun) == 0
    assert market_minutes(fri - timedelta(hours=1), sun + timedelta(hours=2)) == 180


# ── offline gaps ─────────────────────────────────────────────────────────

def test_startup_reports_gap_since_last_heartbeat(tmp_path):
    now = datetime(2026, 12, 9, 17, 18, tzinfo=UTC)
    w, _ = _watch(tmp_path, now)
    hb = tmp_path / "heartbeat.json"
    hb.write_text(json.dumps({"time": "2026-12-09T10:00:00+00:00"}))
    msg = w.on_startup(hb)
    assert msg and "7h 18m" in msg
    assert abs(w.week_offline_hours() - 7.3) < 0.01


def test_short_restart_is_not_reported(tmp_path):
    now = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
    w, _ = _watch(tmp_path, now)
    hb = tmp_path / "heartbeat.json"
    hb.write_text(json.dumps({"time": (now - timedelta(minutes=3)).isoformat()}))
    assert w.on_startup(hb) is None


def test_sleep_inside_a_running_process_is_detected(tmp_path):
    t0 = datetime(2026, 12, 8, 16, 16, tzinfo=UTC)
    w, clock = _watch(tmp_path, t0)
    assert w.on_cycle() is None                  # first cycle: nothing to compare
    clock.t = t0 + timedelta(seconds=30)
    assert w.on_cycle() is None                  # normal cycle
    clock.t = t0 + timedelta(minutes=34)
    assert "asleep" in w.on_cycle()


def test_gaps_persist_across_restarts(tmp_path):
    now = datetime(2026, 12, 9, 17, 18, tzinfo=UTC)
    w, _ = _watch(tmp_path, now)
    hb = tmp_path / "heartbeat.json"
    hb.write_text(json.dumps({"time": "2026-12-09T10:00:00+00:00"}))
    w.on_startup(hb)
    again, _ = _watch(tmp_path, now)
    assert abs(again.week_offline_hours() - 7.3) < 0.01


# ── battery ──────────────────────────────────────────────────────────────

def test_battery_alerts(tmp_path):
    w, _ = _watch(tmp_path, datetime(2026, 12, 10, 1, 0, tzinfo=UTC))
    assert w.on_battery(BatteryReading(90, True)) is None
    assert "Charger disconnected" in w.on_battery(BatteryReading(89, False, 3600))
    assert w.on_battery(BatteryReading(50, False)) is None
    assert "Battery 29%" in w.on_battery(BatteryReading(29, False, 900))
    assert w.on_battery(BatteryReading(25, False)) is None          # once per level
    assert "Battery 14%" in w.on_battery(BatteryReading(14, False))
    assert w.on_battery(BatteryReading(10, False)) is None
    assert "reconnected" in w.on_battery(BatteryReading(11, True))


def test_already_low_at_startup_warns_once(tmp_path):
    w, _ = _watch(tmp_path, datetime(2026, 12, 10, 1, 0, tzinfo=UTC))
    assert "Battery 7%" in w.on_battery(BatteryReading(7, False, 471))
    assert w.on_battery(BatteryReading(6, False)) is None


def test_desktop_without_battery(tmp_path):
    w, _ = _watch(tmp_path, datetime(2026, 12, 10, 1, 0, tzinfo=UTC))
    assert w.on_battery(None) is None

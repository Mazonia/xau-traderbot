"""v5.4 — optional per-strategy entry filters (strategies.decision.entry_filter_veto).

They come from the YaggaFX signal audit (buy at a discount, fixed session
windows, no Mondays). All are OFF unless configured, so the defaults must veto
nothing."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from config.settings import get_settings
from strategies.decision import entry_filter_veto

NAME = "_filter_probe"


def _frame(closes, end="2026-12-08 12:00"):
    idx = pd.date_range(end=end, periods=len(closes), freq="1h", tz="UTC")
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame({"open": c, "high": c + 0.5, "low": c - 0.5, "close": c}, index=idx)


@pytest.fixture
def cfg():
    tp = get_settings().trading_params
    tp[NAME] = {}
    yield tp[NAME]
    tp.pop(NAME, None)


TUE_10 = datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc)   # a Tuesday


def test_defaults_veto_nothing(cfg):
    df = _frame(np.linspace(100, 130, 40))
    assert entry_filter_veto(NAME, df, "BUY", TUE_10) == ""
    assert entry_filter_veto(NAME, df, "SELL", TUE_10) == ""


def test_range_filter_blocks_buying_at_a_premium(cfg):
    cfg.update(range_filter_hours=24, range_position_max=0.5)
    rising = _frame(np.linspace(100, 130, 40))            # close at the top of the range
    assert "premium" in entry_filter_veto(NAME, rising, "BUY", TUE_10)
    assert entry_filter_veto(NAME, rising, "SELL", TUE_10) == ""


def test_range_filter_allows_buying_at_a_discount(cfg):
    cfg.update(range_filter_hours=24)
    dip = _frame(list(np.linspace(100, 130, 30)) + list(np.linspace(130, 104, 10)))
    assert entry_filter_veto(NAME, dip, "BUY", TUE_10) == ""
    assert "discount" in entry_filter_veto(NAME, dip, "SELL", TUE_10)


def test_range_filter_only_looks_back_the_configured_hours(cfg):
    cfg.update(range_filter_hours=6)
    # an old spike to 200 is outside the 6h window, so the close is mid-range, not a "discount"
    closes = [200] + [110] * 30 + [100, 102, 104, 106, 108, 110]
    assert entry_filter_veto(NAME, _frame(closes), "SELL", TUE_10) == ""


def test_session_windows(cfg):
    cfg.update(entry_hours_utc=[[1, 2], [7, 8], [13, 15]])
    df = _frame([100] * 30)
    assert entry_filter_veto(NAME, df, "BUY", datetime(2026, 12, 8, 7, 30, tzinfo=timezone.utc)) == ""
    assert entry_filter_veto(NAME, df, "BUY", datetime(2026, 12, 8, 14, 59, tzinfo=timezone.utc)) == ""
    assert "outside" in entry_filter_veto(NAME, df, "BUY", datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc))
    assert "outside" in entry_filter_veto(NAME, df, "BUY", TUE_10)


def test_skip_weekdays(cfg):
    cfg.update(skip_weekdays=[0])
    df = _frame([100] * 30)
    monday = datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc)
    assert "Mon" in entry_filter_veto(NAME, df, "BUY", monday)
    assert entry_filter_veto(NAME, df, "BUY", TUE_10) == ""

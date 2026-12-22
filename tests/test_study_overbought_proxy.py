"""Reduced overbought signal (rules 1 and 4 only)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.study_overbought_proxy import (
    hot_strategy_flag,
    price_stretch_flag,
    reduced_overbought_signal,
    suppression_window,
)

DAYS = pd.bdate_range("2015-01-01", periods=400)


def test_price_stretch_needs_a_run_above_trend() -> None:
    flat = pd.Series(100.0, DAYS)
    assert not price_stretch_flag(flat).any()
    jump = flat.copy()
    jump.iloc[200:] = 106.0
    assert price_stretch_flag(jump).iloc[200]


def test_suppression_starts_with_the_drawdown_and_lasts_the_table_length() -> None:
    px = pd.Series(100.0, DAYS)
    px.iloc[100] = 89.0  # 11% drawdown -> 2.0 months = 42 trading days
    off = suppression_window(px)
    assert not off.iloc[:100].any()
    assert off.iloc[100:143].all()
    assert not off.iloc[143:].any()


def test_hot_strategy_flag_fires_after_a_strong_run() -> None:
    r = pd.Series(np.tile([0.002, -0.002], 200), DAYS)
    r.iloc[300:310] = 0.01
    flag = hot_strategy_flag(r)
    assert flag.iloc[309]
    assert not flag.iloc[250:299].any()


def test_reduced_signal_uses_no_future_data() -> None:
    rng = np.random.default_rng(0)
    px = pd.Series(100 * np.cumprod(1 + rng.normal(0.0005, 0.01, 400)), DAYS)
    r = pd.Series(rng.normal(0.0004, 0.01, 400), DAYS)
    full = reduced_overbought_signal(px, r)
    assert set(full.unique()) == {0, 1}
    cut = reduced_overbought_signal(px.iloc[:300], r.iloc[:300])
    pd.testing.assert_series_equal(full.iloc[:300], cut)

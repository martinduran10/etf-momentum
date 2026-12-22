"""The same-day toggle is look-ahead; the default does not use it (docs/AUDIT.md)."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd

from src.data import compute_simple_returns
from src.signals import compute_risk_adj_return
from src.stack_backtest import (
    SubStrategyConfig,
    run_stack_portfolio,
    run_sub_strategy,
)
from src.study_positions import base_weights

CRASH_IDX = 65  # inside the first holding window, not a rebalance day


def _crash_day_return(crash: float, signal_lag: int) -> float:
    """Sub-strategy return on a day when all held names move by ``crash``."""
    dates = pd.date_range("2020-01-01", periods=80, freq="B")
    # Alternating +0.6% / -0.5% days give a weakly positive signal. It must be
    # weak: a crash also inflates vol_10, which limits how far it moves the signal.
    pattern = np.where(np.arange(80) % 2 == 0, 0.006, -0.005)
    rets = np.outer(pattern, np.linspace(1.0, 1.2, 5))
    rets[CRASH_IDX] = crash
    closes = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=list("abcde")
    )
    cfg = SubStrategyConfig("T", str(dates[60].date()), 20)
    res = run_sub_strategy(
        cfg,
        compute_simple_returns(closes),
        compute_risk_adj_return(closes),
        signal_lag=signal_lag,
    )
    assert len(res.rosters[dates[60]]) == 5
    return float(res.returns.iloc[CRASH_IDX])


def test_same_day_toggle_avoids_a_crash_using_that_days_own_close() -> None:
    """The bug: a 20% one-day fall is recorded as already in cash."""
    assert _crash_day_return(-0.20, signal_lag=0) == 0.0


def test_previous_day_toggle_takes_the_crash() -> None:
    assert np.isclose(_crash_day_return(-0.20, signal_lag=1), -0.20)


def test_previous_day_toggle_is_the_default() -> None:
    for run in (run_sub_strategy, run_stack_portfolio, base_weights):
        assert inspect.signature(run).parameters["signal_lag"].default == 1

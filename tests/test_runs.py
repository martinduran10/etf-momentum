"""The fixed list of runs, on synthetic prices."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import compute_simple_returns
from src.metrics import sharpe_ratio
from src.overbought_filter import MissingSignalError
from src.runs import (
    DIV,
    NONE,
    OB,
    OB_DIV,
    SPY,
    USER,
    USER_DIV,
    build_weights,
    run_all,
    to_markdown,
)
from src.stack_backtest import HEADLINE_START, run_stack_portfolio
from src.study_positions import base_weights


def test_runs_are_exactly_the_reported_ones(closes) -> None:
    results = run_all(closes)
    assert list(results.index) == [NONE, DIV, OB, OB_DIV, SPY]
    assert to_markdown(results).count("\n") == 6


def test_supplied_file_adds_two_runs_and_changes_no_other(closes, overbought) -> None:
    without = run_all(closes)
    with_file = run_all(closes, overbought)
    assert set(with_file.index) - set(without.index) == {USER, USER_DIV}
    pd.testing.assert_frame_equal(with_file.loc[without.index], without)


def test_base_run_uses_previous_day_timing_and_zero_cost_matches(closes) -> None:
    expected = run_stack_portfolio(closes, signal_lag=1)["headline_returns"]
    got = run_all(closes, bps=0).loc[NONE, "sharpe_ratio"]
    assert got == pytest.approx(sharpe_ratio(expected))


def test_combined_run_is_in_cash_when_either_filter_is(closes) -> None:
    w = build_weights(closes)
    expected = w[NONE].where((w[OB] != 0) & (w[DIV] != 0), 0.0)
    pd.testing.assert_frame_equal(w[OB_DIV], expected)
    invested = w[NONE].sum(axis=1).loc[HEADLINE_START:] > 0
    for name in (OB, DIV):
        cash = w[name].sum(axis=1).loc[HEADLINE_START:] == 0
        assert (cash & invested).any(), name


def test_no_weight_depends_on_same_day_or_later_closes(closes) -> None:
    base = build_weights(closes)
    # Include days when a holding switches: that is where same-day data would show.
    gap = (base_weights(closes, signal_lag=0) - base[NONE]).abs().sum(axis=1)
    switches = np.flatnonzero(gap.to_numpy() > 0)
    assert len(switches) > 5
    for i in (*switches[:: len(switches) // 4], 700, 1100):
        shocked = closes.copy()
        shocked.iloc[i:] *= 0.9
        for name, w in build_weights(shocked).items():
            pd.testing.assert_frame_equal(w.iloc[: i + 1], base[name].iloc[: i + 1])


def test_spy_is_charged_once_on_the_first_day(closes) -> None:
    spy = compute_simple_returns(closes)["spy"].loc[HEADLINE_START:].iloc[1:]
    total = run_all(closes, bps=5).loc[SPY, "total_return"]
    assert total == pytest.approx(spy.sum() - 0.0005)


def test_file_that_starts_too_late_is_rejected(closes, overbought) -> None:
    with pytest.raises(MissingSignalError, match="on or before 2015-11-27"):
        run_all(closes, overbought.loc["2015-12-07":])


def test_file_that_ends_too_early_is_rejected(closes, overbought) -> None:
    with pytest.raises(MissingSignalError, match="file ends"):
        run_all(closes, overbought.iloc[:-1])

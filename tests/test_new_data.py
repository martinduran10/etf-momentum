"""New data test: fixed dates, earlier prices used only for state."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import compute_simple_returns
from src.runs import (
    DIV,
    END,
    NEW_END,
    NEW_START,
    NONE,
    OB,
    OB_DIV,
    SPY,
    build_weights,
    check_new_period,
    run_all,
)

START = "2018-06-20"  # a later window inside the synthetic prices


def _sessions(*missing: str) -> pd.DatetimeIndex:
    days = pd.bdate_range("2026-01-02", "2026-12-31")
    return days.drop(pd.to_datetime(list(missing)))


def test_dates_are_the_planned_ones() -> None:
    assert (END, NEW_START, NEW_END) == ("2026-01-30", "2026-06-22", "2026-12-21")


def test_first_session_must_follow_the_design_date() -> None:
    check_new_period(_sessions("2026-06-19"))  # market holiday
    with pytest.raises(ValueError, match="not the first session"):
        check_new_period(_sessions())
    with pytest.raises(ValueError, match="not the first session"):
        check_new_period(_sessions("2026-06-19", "2026-06-22"))


def test_last_session_must_be_present() -> None:
    with pytest.raises(ValueError, match="no session on 2026-12-21"):
        check_new_period(_sessions("2026-06-19", "2026-12-21"))


def test_later_prices_do_not_change_the_main_results(closes) -> None:
    end = "2017-12-29"
    alone = run_all(closes.loc[:end], end=end)
    pd.testing.assert_frame_equal(run_all(closes, end=end), alone)


def test_new_window_has_the_same_five_rows(closes) -> None:
    results = run_all(closes, start=START, end="2018-12-31")
    assert list(results.index) == [NONE, DIV, OB, OB_DIV, SPY]


def test_new_window_carries_state_in_and_counts_only_its_own_days(closes) -> None:
    returns = compute_simple_returns(closes).loc[START:]
    results = run_all(closes, start=START, end="2018-12-31", bps=0)
    for name, weights in build_weights(closes).items():
        expected = (weights.loc[START:] * returns).sum(axis=1).sum()
        assert results.loc[name, "total_return"] == pytest.approx(expected)
    # Positions are already set on the first day, so no lookback is restarted.
    assert build_weights(closes)[NONE].loc[START:].iloc[0].sum() > 0


def test_every_row_pays_to_enter_the_new_window(closes) -> None:
    day = closes.loc[START:].index[0]
    end = str(closes.loc[START:].index[1].date())
    free, paid = (run_all(closes, start=START, end=end, bps=b) for b in (0, 5))
    cost = free["total_return"] - paid["total_return"]
    first = build_weights(closes.loc[:end])[NONE].loc[day].sum()
    assert cost[SPY] == pytest.approx(0.0005)
    assert cost[NONE] >= 0.0005 * first - 1e-12


def test_spy_earns_the_first_new_session(closes) -> None:
    spy = compute_simple_returns(closes)["spy"].loc[START:]
    total = run_all(closes, start=START, end="2018-12-31").loc[SPY, "total_return"]
    assert np.isclose(total, spy.sum() - 0.0005)

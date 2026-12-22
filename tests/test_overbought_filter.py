"""Tests for the overbought-market cash filter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.overbought_filter import (
    CASH_LAG_RANGE,
    MissingSignalError,
    apply_filter,
    build_cash_mask,
    load_overbought_signal,
)


def _toy_trading_days(n: int = 30) -> pd.DatetimeIndex:
    return pd.date_range("2020-01-01", periods=n, freq="B")


def test_isolated_zero_flags_t3_through_t6() -> None:
    """A single 0-signal at T marks exactly T+3..T+6 as cash."""
    trading_days = _toy_trading_days()
    signal = pd.Series(1, index=trading_days)
    signal.iloc[5] = 0

    mask = build_cash_mask(signal, trading_days)

    expected = pd.Series(False, index=trading_days)
    expected.iloc[8:12] = True  # positions 5+3, 5+4, 5+5, 5+6
    pd.testing.assert_series_equal(mask, expected, check_names=False)


def test_overlapping_zeros_merge_into_continuous_block() -> None:
    """A run of consecutive 0s produces a continuous cash block."""
    trading_days = _toy_trading_days()
    signal = pd.Series(1, index=trading_days)
    signal.iloc[5:8] = 0  # zeros at 5, 6, 7

    mask = build_cash_mask(signal, trading_days)

    # Cash from first zero's T+3 (5+3=8) to last zero's T+6 (7+6=13), inclusive.
    expected = pd.Series(False, index=trading_days)
    expected.iloc[8:14] = True
    pd.testing.assert_series_equal(mask, expected, check_names=False)


def test_no_lookahead_mask_independent_of_recent_signals() -> None:
    """mask[t] depends only on signal at t-3 and earlier."""
    trading_days = _toy_trading_days()
    base = pd.Series(1, index=trading_days)
    base.iloc[5] = 0
    mask_base = build_cash_mask(base, trading_days)

    altered = base.copy()
    # Flipping signals at t-2, t-1, t for t=10 must not change mask[10].
    altered.iloc[8] = 0
    altered.iloc[9] = 0
    altered.iloc[10] = 0
    mask_altered = build_cash_mask(altered, trading_days)

    assert mask_base.iloc[10] == mask_altered.iloc[10]


def test_days_before_the_file_starts_are_treated_as_ok() -> None:
    """The warm-up before the first flag is not cash and is not an error."""
    trading_days = _toy_trading_days()
    signal = pd.Series(1, index=trading_days[15:])

    assert not build_cash_mask(signal, trading_days).any()


def test_date_missing_inside_the_file_raises() -> None:
    trading_days = _toy_trading_days()
    signal = pd.Series(1, index=trading_days.delete([4, 5]))

    with pytest.raises(MissingSignalError, match="2 requested.*2020-01-07"):
        build_cash_mask(signal, trading_days)


def test_date_after_the_file_ends_raises_and_names_the_last_date() -> None:
    trading_days = _toy_trading_days()
    signal = pd.Series(1, index=trading_days[:-1])

    with pytest.raises(MissingSignalError, match="file ends 2020-02-10"):
        build_cash_mask(signal, trading_days)


def test_empty_signal_raises() -> None:
    signal = pd.Series([], index=pd.DatetimeIndex([]), dtype=int)

    with pytest.raises(MissingSignalError, match="empty"):
        build_cash_mask(signal, _toy_trading_days())


def test_apply_filter_zeros_cash_days_keeps_others() -> None:
    """Filtered return = 0 on cash days, = base return otherwise."""
    idx = _toy_trading_days(5)
    base = pd.Series([0.01, -0.02, 0.005, 0.0, -0.01], index=idx)
    mask = pd.Series([False, True, False, True, False], index=idx)

    filtered = apply_filter(base, mask)

    expected = pd.Series([0.01, 0.0, 0.005, 0.0, -0.01], index=idx)
    pd.testing.assert_series_equal(filtered, expected, check_names=False)


def test_apply_filter_handles_subset_mask() -> None:
    """A mask built over the full calendar can be applied to a subset slice."""
    full = _toy_trading_days(20)
    mask_full = pd.Series(False, index=full)
    mask_full.iloc[10:12] = True
    base = pd.Series(np.arange(5, dtype=float) / 100.0, index=full[8:13])

    filtered = apply_filter(base, mask_full)

    # Positions 10 and 11 in the full index correspond to positions 2 and 3
    # in the slice (which spans positions 8..12).
    assert filtered.iloc[0] == base.iloc[0]
    assert filtered.iloc[1] == base.iloc[1]
    assert filtered.iloc[2] == 0.0
    assert filtered.iloc[3] == 0.0
    assert filtered.iloc[4] == base.iloc[4]


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "overbought.csv"
    path.write_text(text)
    return path


def test_supplied_file_loads_sorted(tmp_path) -> None:
    path = _write(tmp_path, "date,market_ok\n2020-01-03,0\n2020-01-02,1\n")
    signal = load_overbought_signal(path)
    assert signal.tolist() == [1, 0]
    assert signal.index[0] == pd.Timestamp("2020-01-02")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("date,flag\n2020-01-02,1\n", "lacks column"),
        ("date,market_ok\n2020-01-02,1\n2020-01-02,0\n", "repeats a date"),
        ("date,market_ok\n2020-01-02,2\n", "must be 0 or 1"),
        ("date,market_ok\n2020-01-02,\n", "must be 0 or 1"),
    ],
)
def test_bad_supplied_file_is_rejected(tmp_path, text, message) -> None:
    with pytest.raises(ValueError, match=message):
        load_overbought_signal(_write(tmp_path, text))


def test_cash_lag_range_matches_spec() -> None:
    """The T+3..T+6 window is exactly four trading days wide."""
    assert list(CASH_LAG_RANGE) == [3, 4, 5, 6]

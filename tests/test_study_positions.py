"""Weights reproduce the engine and use no same-day data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import compute_simple_returns
from src.divergence_filter import build_divergence_cash_mask
from src.divergence_signal import build_divergence_signal
from src.overbought_filter import MissingSignalError, build_cash_mask
from src.stack_backtest import run_stack_portfolio
from src.study_positions import apply_cash, base_weights, overbought_mask


@pytest.mark.parametrize("signal_lag", [0, 1])
def test_weights_reproduce_engine_returns(closes, signal_lag) -> None:
    engine = run_stack_portfolio(closes, signal_lag=signal_lag)["portfolio_returns"]
    w = base_weights(closes, signal_lag=signal_lag)
    rebuilt = (w * compute_simple_returns(closes)).sum(axis=1)
    np.testing.assert_allclose(rebuilt, engine, atol=1e-14)


def test_weights_never_exceed_capital(closes) -> None:
    w = base_weights(closes)
    assert (w >= 0).all().all()
    assert w.sum(axis=1).max() <= 1.0 + 1e-12


def test_default_overbought_mask_matches_the_filter(closes, overbought) -> None:
    sig = overbought
    expected = build_cash_mask(sig, closes.index)
    pd.testing.assert_series_equal(
        overbought_mask(sig, closes.index), expected, check_names=False
    )


def test_overbought_mask_window_is_configurable() -> None:
    days = pd.date_range("2020-01-01", periods=12, freq="B")
    sig = pd.Series(1, index=days)
    sig.iloc[2] = 0
    mask = overbought_mask(sig, days, first_lag=3, last_lag=5)
    assert list(np.flatnonzero(mask)) == [5, 6, 7]


def test_study_mask_also_rejects_dates_past_the_file_end() -> None:
    days = pd.date_range("2020-01-01", periods=12, freq="B")
    with pytest.raises(MissingSignalError):
        overbought_mask(pd.Series(1, index=days[:-1]), days)


def test_apply_cash_zeroes_all_weights_on_masked_days() -> None:
    w = pd.DataFrame({"a": [0.5, 0.5], "b": [0.5, 0.5]})
    out = apply_cash(w, pd.Series([False, True]))
    assert out.sum(axis=1).tolist() == [1.0, 0.0]


def _shock_from(closes: pd.DataFrame, i: int, shock: float) -> pd.DataFrame:
    out = closes.copy()
    out.iloc[i:] *= shock
    return out


def _flip_days(closes: pd.DataFrame) -> list[int]:
    """Days when the same-day and lagged toggles disagree."""
    gap = (base_weights(closes, signal_lag=0) - base_weights(closes)).abs()
    days = list(np.flatnonzero(gap.sum(axis=1).to_numpy() > 0))[::5]
    assert len(days) > 5, "the synthetic data must contain toggle switches"
    return days


def test_same_day_toggle_weights_depend_on_same_day_close(closes) -> None:
    base = base_weights(closes, signal_lag=0)
    changed = 0
    for i in _flip_days(closes):
        for shock in (0.9, 1.1):
            alt = base_weights(_shock_from(closes, i, shock), signal_lag=0)
            changed += not np.allclose(alt.iloc[i], base.iloc[i])
    assert changed > 0


def test_ranking_and_lagged_toggle_ignore_same_day_and_later_closes(closes) -> None:
    base = base_weights(closes)
    for i in _flip_days(closes):
        for shock in (0.9, 1.1):
            alt = base_weights(_shock_from(closes, i, shock))
            pd.testing.assert_frame_equal(alt.iloc[: i + 1], base.iloc[: i + 1])


def _divergence_mask(closes: pd.DataFrame) -> pd.Series:
    pctl = build_divergence_signal(closes).set_index("date")["divergence_pctl"]
    curve = run_stack_portfolio(closes, signal_lag=1)["portfolio_returns"]
    return build_divergence_cash_mask(pctl, curve.cumsum() * 100, closes.index)


def test_rebuilt_divergence_mask_ignores_same_day_and_later_closes(closes) -> None:
    base = _divergence_mask(closes)
    switches = np.flatnonzero(base.ne(base.shift()).to_numpy())[1::4]
    assert len(switches) > 2
    for i in switches:
        alt = _divergence_mask(_shock_from(closes, i, 0.9))
        assert alt.iloc[: i + 1].equals(base.iloc[: i + 1])


def test_overbought_mask_ignores_flags_from_the_last_two_days(
    closes, overbought
) -> None:
    sig = overbought
    base = overbought_mask(sig, closes.index)
    for i in range(400, 1100, 50):
        alt_sig = sig.copy()
        alt_sig.loc[closes.index[i - 2] :] = 1 - alt_sig.loc[closes.index[i - 2] :]
        alt = overbought_mask(alt_sig, closes.index)
        assert alt.iloc[: i + 1].equals(base.iloc[: i + 1])

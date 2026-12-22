"""Turnover and transaction-cost arithmetic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import compute_simple_returns
from src.metrics import sharpe_ratio, summary
from src.overbought_filter import apply_filter, build_cash_mask
from src.stack_backtest import run_stack_portfolio
from src.study_costs import (
    annual_turnover,
    break_even_bps,
    net_returns,
    traded_notional,
    weight_change_notional,
)
from src.study_positions import apply_cash, base_weights


def _hand_example() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three days, two ETFs, $100 of fixed capital.

    Day 0: buy $50 A and $50 B from cash              -> trades 50 + 50 = 100
    During day 0: A +10% -> $55, B -4% -> $48
    Day 1: target $50 A, $50 B                        -> sell 5, buy 2  =   7
    During day 1: A flat -> $50, B +2% -> $51
    Day 2: target $0 A, $50 B                         -> sell 50, sell 1 = 51
    """
    w = pd.DataFrame({"a": [0.5, 0.5, 0.0], "b": [0.5, 0.5, 0.5]})
    r = pd.DataFrame({"a": [0.10, 0.0, 0.03], "b": [-0.04, 0.02, 0.01]})
    return w, r


def test_traded_notional_matches_hand_calculation() -> None:
    w, r = _hand_example()
    np.testing.assert_allclose(traded_notional(w, r), [1.00, 0.07, 0.51])


def test_weight_change_notional_ignores_drift() -> None:
    w, _ = _hand_example()
    np.testing.assert_allclose(weight_change_notional(w), [1.0, 0.0, 0.5])


def test_net_return_matches_hand_calculation_at_10_bps() -> None:
    w, r = _hand_example()
    gross = (w * r).sum(axis=1)  # 0.03, 0.01, 0.005
    net = net_returns(gross, traded_notional(w, r), 10)
    np.testing.assert_allclose(net, [0.03 - 0.001, 0.01 - 0.00007, 0.005 - 0.00051])


def test_annual_turnover_counts_buys_and_sells() -> None:
    traded = pd.Series([1.0, 0.07, 0.51])
    assert annual_turnover(traded) == pytest.approx(1.58 / 3 * 252)


def test_zero_cost_leaves_returns_unchanged(closes, overbought) -> None:
    out = run_stack_portfolio(closes)
    mask = build_cash_mask(overbought, closes.index)
    w = base_weights(closes)
    rets = compute_simple_returns(closes)
    for gross, weights in (
        (out["portfolio_returns"], w),
        (apply_filter(out["portfolio_returns"], mask), apply_cash(w, mask)),
    ):
        net = net_returns(gross, traded_notional(weights, rets), 0)
        pd.testing.assert_series_equal(net, gross, check_exact=True)
        assert summary(net) == summary(gross)


def test_break_even_equalises_sharpe() -> None:
    rng = np.random.default_rng(1)
    base = pd.Series(rng.normal(0.0004, 0.01, 1000))
    better = base + 0.0004
    t_base, t_better = pd.Series(0.01, index=base.index), pd.Series(0.5, index=base.index)
    t_better.iloc[::2] = 0.3
    bps = break_even_bps(better, t_better, base, t_base)
    assert bps is not None and bps > 0
    assert sharpe_ratio(net_returns(better, t_better, bps)) == pytest.approx(
        sharpe_ratio(net_returns(base, t_base, bps)), abs=1e-6
    )


def test_break_even_is_none_when_there_is_no_advantage() -> None:
    base = pd.Series([0.01, -0.005, 0.01, 0.002])
    traded = pd.Series(0.1, index=base.index)
    assert break_even_bps(base - 0.002, traded, base, traded) is None

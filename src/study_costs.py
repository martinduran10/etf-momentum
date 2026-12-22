"""Turnover and transaction costs.

The strategy's return series holds each slot at a fixed dollar amount and never
compounds, which implies trimming or topping up every position daily. Trades are
therefore measured against the *drifted* position. Traded notional counts buys
plus sells (two-way) as a fraction of the fixed capital. A cost of ``c`` basis
points one-way is charged on every unit bought and on every unit sold.
"""

from __future__ import annotations

import pandas as pd
from scipy.optimize import brentq

from .data import TRADING_DAYS
from .metrics import sharpe_ratio


def traded_notional(weights: pd.DataFrame, asset_returns: pd.DataFrame) -> pd.Series:
    """Two-way traded notional needed to reach each day's target weights.

    Row ``t`` is ``sum(|w[t] - w[t-1] * (1 + r[t-1])|)``: the trade made at the
    close of ``t-1`` and charged to day ``t``, the first day it affects.
    """
    drifted = (weights * (1.0 + asset_returns.fillna(0.0))).shift(1, fill_value=0.0)
    return (weights - drifted).abs().sum(axis=1)


def weight_change_notional(weights: pd.DataFrame) -> pd.Series:
    """Two-way traded notional from target changes only, ignoring drift."""
    return (weights - weights.shift(1, fill_value=0.0)).abs().sum(axis=1)


def net_returns(gross: pd.Series, traded: pd.Series, bps: float) -> pd.Series:
    """Subtract ``bps`` basis points of traded notional from gross returns."""
    return gross - traded.reindex(gross.index) * (bps / 10_000.0)


def annual_turnover(traded: pd.Series) -> float:
    """Average daily two-way traded notional times 252 (1.0 = 100% of capital)."""
    return float(traded.mean() * TRADING_DAYS)


def break_even_bps(
    gross_a: pd.Series,
    traded_a: pd.Series,
    gross_b: pd.Series,
    traded_b: pd.Series,
    upper: float = 1_000.0,
) -> float | None:
    """One-way cost at which A's net Sharpe falls to B's.

    Returns ``None`` if A has no advantage at zero cost, or still has one at
    ``upper`` basis points.
    """

    def gap(bps: float) -> float:
        return sharpe_ratio(net_returns(gross_a, traded_a, bps)) - sharpe_ratio(
            net_returns(gross_b, traded_b, bps)
        )

    if gap(0.0) <= 0:
        return None
    # Step to the first sign change so the smallest crossing is returned.
    low = 0.0
    while low < upper:
        high = low + 5.0
        if gap(high) <= 0:
            return float(brentq(gap, low, high))
        low = high
    return None

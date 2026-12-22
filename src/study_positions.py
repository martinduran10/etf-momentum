"""Daily portfolio weights.

The engine returns daily returns, not holdings. Turnover needs holdings, so this
module rebuilds the daily target weights from the engine's own rosters.

Convention: the weight on row ``t`` earns the return from the close of ``t-1``
to the close of ``t``, so it must be set at the close of ``t-1`` at the latest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .overbought_filter import align_signal
from .signals import compute_risk_adj_return, compute_slow_signal
from .stack_backtest import N_SLOTS, SUB_STRATEGIES, run_stack_portfolio


def base_weights(
    closes: pd.DataFrame, signal_lag: int = 1, roster_lag: int = 1
) -> pd.DataFrame:
    """Daily target weights of the unfiltered portfolio, as fractions of capital.

    Parameters
    ----------
    closes : pandas.DataFrame
        Close prices (dates x tickers).
    signal_lag : int, optional
        Toggle lag passed to the engine (default ``1``).
    roster_lag : int, optional
        Roster lag passed to the engine (default ``1``).

    Returns
    -------
    pandas.DataFrame
        Weights (dates x tickers). Rows sum to at most 1; the rest is cash.
    """
    subs = run_stack_portfolio(closes, signal_lag=signal_lag, roster_lag=roster_lag)[
        "sub_results"
    ]
    risk_adj = compute_risk_adj_return(closes)
    n = len(closes)
    total = np.zeros(closes.shape)
    n_active = np.zeros(n)
    for cfg in SUB_STRATEGIES:
        res = subs[cfg.name]
        roster = np.zeros(closes.shape, dtype=bool)
        starts = [closes.index.get_loc(d) for d in res.rosters]
        ends = [s + roster_lag for s in starts[1:]] + [n]
        for start, end, names in zip(starts, ends, res.rosters.values()):
            roster[start + roster_lag : end, closes.columns.get_indexer(names)] = True
        gate = compute_slow_signal(risk_adj, cfg.lookback).shift(signal_lag) > 0
        total += (roster & gate.to_numpy()) / N_SLOTS
        n_active += np.arange(n) >= res.start_idx
    weights = total / np.maximum(n_active, 1.0)[:, None]
    return pd.DataFrame(weights, index=closes.index, columns=closes.columns)


def apply_cash(weights: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """Set every weight to zero on days where ``mask`` is ``True``."""
    return weights.mul((~mask).astype(float), axis=0)


def overbought_mask(
    signal: pd.Series,
    trading_days: pd.DatetimeIndex,
    first_lag: int = 3,
    last_lag: int = 6,
) -> pd.Series:
    """Overbought cash mask with a configurable window (``T+first``..``T+last``).

    The defaults equal :func:`src.overbought_filter.build_cash_mask`, and missing
    signal dates raise the same error.
    """
    flagged = align_signal(signal, trading_days).eq(0)
    mask = pd.Series(False, index=trading_days)
    for lag in range(first_lag, last_lag + 1):
        mask |= flagged.shift(lag, fill_value=False)
    return mask

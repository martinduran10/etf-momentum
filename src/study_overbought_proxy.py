"""Two-rule overbought rebuild: rules 1 and 4 of ``docs/OVERBOUGHT.md``.

Rules 2 and 3 need daily data for every S&P 500 and Nasdaq 100 member, which
this repo does not have. SPY closes stand in for the S&P 500 index. Where the
written rules were ambiguous, a point-in-time reading was fixed before any
result was seen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Post-drawdown suppression: (drawdown depth, months the filter is off).
SUPPRESSION_TABLE = (
    (0.05, 1.0), (0.075, 1.5), (0.10, 2.0), (0.15, 2.5),
    (0.20, 3.0), (0.25, 3.5), (0.30, 4.0), (0.35, 4.5),
)  # fmt: skip

DAYS_PER_MONTH = 21

#: Observations needed before the rule 4 mean and deviation are used.
MIN_HISTORY = 60


def price_stretch_flag(price: pd.Series) -> pd.Series:
    """Rule 1: over 3% above the 50-day SMA or over 5% above the 21-day EMA."""
    sma = price.rolling(50).mean()
    ema = price.ewm(span=21, adjust=False).mean()
    return (price > 1.03 * sma) | (price > 1.05 * ema)


def hot_strategy_flag(returns: pd.Series) -> pd.Series:
    """Rule 4: smoothed 10-day return above its mean plus a third of its deviation.

    The mean and standard deviation expand through time, so each day uses only
    history up to that day.
    """
    ten_day = returns.rolling(10).sum()
    history = ten_day.expanding(MIN_HISTORY)
    return ten_day.rolling(5).mean() > history.mean() + history.std(ddof=1) / 3.0


def suppression_window(price: pd.Series) -> pd.Series:
    """Days on which a recent drawdown switches the filter off.

    The clock restarts whenever the drawdown makes a new low, using only prices
    seen so far.
    """
    drawdown = (1.0 - price / price.cummax()).to_numpy()
    off = np.zeros(len(price), dtype=bool)
    deepest = 0.0
    until = -1
    for i, depth in enumerate(drawdown):
        if depth == 0.0:
            deepest = 0.0
        elif depth > deepest:
            deepest = depth
            months = [m for level, m in SUPPRESSION_TABLE if depth >= level]
            if months:
                until = max(until, i + round(months[-1] * DAYS_PER_MONTH))
        off[i] = i <= until
    return pd.Series(off, index=price.index)


def reduced_overbought_signal(price: pd.Series, returns: pd.Series) -> pd.Series:
    """``market_ok`` (0 or 1) from rules 1 and 4 with drawdown suppression."""
    hot = hot_strategy_flag(returns).reindex(price.index, fill_value=False)
    flagged = (price_stretch_flag(price) | hot) & ~suppression_window(price)
    return (~flagged).astype(int).rename("market_ok")

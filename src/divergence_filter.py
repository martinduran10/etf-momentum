"""Divergence cash filter.

The divergence percentile (:mod:`src.divergence_signal`) drives a market-level
IN/OUT switch. Every decision for day ``t`` uses information through the close
of ``t-1`` only.

* **Exit** fires when the percentile crosses up through the threshold
  (``pctl[t-1] >= threshold`` and ``pctl[t-2] < threshold``). Staying above the
  threshold does not fire it again.
* **Re-entry** fires when the percentile falls back below the threshold, or when
  the unfiltered strategy's cumulative return has dropped ``reentry_drop``
  points from its peak since the exit.
* A new exit needs a fresh upward cross.

Returns are added, not compounded, so ``base_curve`` is a running sum in
percentage points and ``reentry_drop = 8.0`` means eight points.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .stack_backtest import HEADLINE_START

#: Divergence percentile at/above which the market is "overbought-divergent".
DIVERGENCE_THRESHOLD = 0.85

#: Peak-to-trough correction (percentage points) of the unfiltered curve that
#: forces a re-entry while the percentile is still elevated.
REENTRY_DROP = 8.0


def build_divergence_cash_mask(
    pctl: pd.Series,
    base_curve: pd.Series,
    trading_days: pd.DatetimeIndex,
    threshold: float = DIVERGENCE_THRESHOLD,
    reentry_drop: float = REENTRY_DROP,
    start: int | None = None,
) -> pd.Series:
    """Run the divergence IN/OUT state machine and return its daily cash mask.

    Parameters
    ----------
    pctl : pandas.Series
        Divergence percentile indexed by date. Reindexed onto ``trading_days``
        with forward-fill ("prior available signal date" semantics).
    base_curve : pandas.Series
        *Unfiltered* strategy cumulative arithmetic return in **percentage
        points** (running sum of daily returns times 100), indexed over
        ``trading_days``. Used only for the ``reentry_drop`` correction test.
    trading_days : pandas.DatetimeIndex
        The strategy's full trading-day calendar. Lookbacks (``t-1``, ``t-2``)
        are positional in this calendar, so the full calendar must be passed —
        the first strategy day's lookbacks precede the headline window.
    threshold : float, optional
        Exit threshold (default :data:`DIVERGENCE_THRESHOLD`). Exit uses
        ``>= threshold`` (inclusive); signal-path re-entry uses ``< threshold``
        (strict). ``threshold`` exactly counts as overbought-divergent.
    reentry_drop : float, optional
        Correction in base-curve points that forces a re-entry (default
        :data:`REENTRY_DROP`, i.e. 8 percentage points).
    start : int, optional
        Positional index of the first strategy trading day in ``trading_days``.
        Defaults to the position of :data:`~src.stack_backtest.HEADLINE_START`.
        Days before ``start`` are IN (mask ``False``). Exposed for deterministic
        unit testing on synthetic calendars.

    Returns
    -------
    pandas.Series of bool
        ``True`` where the day is cash (OUT), indexed by ``trading_days``.

    Notes
    -----
    No look-ahead: ``mask[t]`` reads ``pctl`` and ``base_curve`` only at ``t-1``
    and earlier (the exit's upward cross inspects ``t-1`` and ``t-2``).
    """
    p = pctl.reindex(trading_days).ffill().to_numpy()
    bc = base_curve.reindex(trading_days).to_numpy()
    n = len(trading_days)

    if start is None:
        start = int(trading_days.searchsorted(pd.Timestamp(HEADLINE_START)))

    cash = np.zeros(n, dtype=bool)
    if start < 1 or start >= n:
        # No room for the t-1 init lookback (or start past the calendar):
        # nothing to do — the strategy is IN throughout the available range.
        return pd.Series(cash, index=trading_days)

    # Initialization at the first strategy trading day: level check on the prior
    # signal day. IN unless the percentile is already at/above the threshold.
    state_in = p[start - 1] < threshold
    peak = bc[start - 1] if not state_in else np.nan
    cash[start] = not state_in

    for i in range(start + 1, n):
        if state_in:
            crossed_up = p[i - 1] >= threshold and p[i - 2] < threshold
            if crossed_up:
                state_in = False
                peak = bc[i - 1]  # exit-trigger day (t-1 cross), inclusive
                cash[i] = True
            # else: stay IN, cash[i] already False
        else:
            if bc[i - 1] > peak:
                peak = bc[i - 1]
            reenter = (p[i - 1] < threshold) or (
                bc[i - 1] <= peak - reentry_drop
            )
            if reenter:
                state_in = True
            else:
                cash[i] = True

    return pd.Series(cash, index=trading_days)

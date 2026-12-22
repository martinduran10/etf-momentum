"""Overbought-market cash filter.

A daily yes/no signal marks days when the market is overbought
(``market_ok == 0``). When day ``T`` is marked, the strategy holds cash on the
four trading days ``T+3`` to ``T+6``. Overlapping windows merge.

The signal comes from :mod:`src.study_overbought_proxy` (two of the four rules)
or from a file you supply (format in ``docs/OVERBOUGHT.md``).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

#: Trading-day offsets forming the T+3..T+6 cash window.
CASH_LAG_RANGE = range(3, 7)


class MissingSignalError(ValueError):
    """A requested trading day has no value in the overbought signal."""


def load_overbought_signal(path: Path | str) -> pd.Series:
    """Load and check a user-supplied overbought file.

    Parameters
    ----------
    path : Path or str
        CSV with columns ``date`` (``YYYY-MM-DD``) and ``market_ok`` (``1`` = OK
        to trade, ``0`` = overbought).

    Returns
    -------
    pandas.Series
        ``market_ok`` indexed by date, sorted ascending.

    Raises
    ------
    ValueError
        If a column is missing, a date repeats, or a value is not 0 or 1.
    """
    df = pd.read_csv(path)
    absent = {"date", "market_ok"} - set(df.columns)
    if absent:
        raise ValueError(f"The overbought file lacks column(s): {sorted(absent)}")
    dates = pd.to_datetime(df["date"], format="%Y-%m-%d")
    signal = pd.Series(df["market_ok"].to_numpy(), index=pd.DatetimeIndex(dates))
    if signal.index.has_duplicates:
        raise ValueError("The overbought file repeats a date.")
    if not signal.isin([0, 1]).all():
        raise ValueError("market_ok must be 0 or 1 on every row.")
    return signal.sort_index().astype(int).rename("market_ok")


def align_signal(
    signal: pd.Series, trading_days: pd.DatetimeIndex
) -> pd.Series:
    """Put the signal on the trading calendar, refusing to guess missing days.

    Parameters
    ----------
    signal : pandas.Series
        ``market_ok`` (``0``/``1``) indexed by date.
    trading_days : pandas.DatetimeIndex
        The requested trading days.

    Returns
    -------
    pandas.Series
        ``market_ok`` on ``trading_days``. Days before the signal's first date
        are ``1`` (OK): they are warm-up history from before the filter existed.

    Raises
    ------
    MissingSignalError
        If the signal is empty, or any requested day on or after its first date
        has no value, including every day after its last date.
    """
    if signal.empty:
        raise MissingSignalError("The overbought signal is empty.")
    first, last = signal.index.min(), signal.index.max()
    missing = trading_days[trading_days >= first].difference(signal.index)
    if len(missing):
        shown = ", ".join(str(d.date()) for d in missing[:5])
        more = ", ..." if len(missing) > 5 else ""
        raise MissingSignalError(
            f"The overbought signal has no value for {len(missing)} requested "
            f"trading day(s): {shown}{more}. The file ends {last.date()}. "
            "Update the signal file or request fewer days."
        )
    return signal.reindex(trading_days, fill_value=1).astype(int)


def build_cash_mask(
    signal: pd.Series, trading_days: pd.DatetimeIndex
) -> pd.Series:
    """Build the daily cash mask in the strategy's trading-day calendar.

    A trading day ``t`` is a cash day when *any* of the signals
    ``signal[t-3], signal[t-4], signal[t-5], signal[t-6]`` equals 0 (offsets
    counted in ``trading_days`` space). Overlapping windows merge naturally.

    Parameters
    ----------
    signal : pandas.Series
        ``market_ok`` (``0``/``1``) indexed by date.
    trading_days : pandas.DatetimeIndex
        The strategy's trading-day calendar.

    Returns
    -------
    pandas.Series of bool
        ``True`` where the day is cash, indexed by ``trading_days``.

    Notes
    -----
    Edge handling:

    * Trading days from the filter's first date onward must have a value;
      otherwise :class:`MissingSignalError` is raised (see :func:`align_signal`).
    * Trading days and lookback offsets before the start of the filter data are
      treated as ``market_ok == 1`` (OK).

    No look-ahead: ``mask[t]`` depends only on ``signal`` values at trading
    days ``t-3`` and earlier — the 3-day minimum lag guarantees it.
    """
    aligned = align_signal(signal, trading_days)
    cash = pd.Series(False, index=trading_days)
    for k in CASH_LAG_RANGE:
        lagged = aligned.shift(k).fillna(1).astype(int)
        cash |= lagged.eq(0)
    return cash


def apply_filter(
    base_returns: pd.Series, cash_mask: pd.Series
) -> pd.Series:
    """Force strategy returns to zero on cash days.

    Parameters
    ----------
    base_returns : pandas.Series
        Combined daily strategy returns.
    cash_mask : pandas.Series of bool
        ``True`` where the day should be in cash. Aligned to
        ``base_returns`` by reindex (missing days default to non-cash).

    Returns
    -------
    pandas.Series
        Filtered returns: ``0.0`` on cash days, original return
        otherwise. Same index as ``base_returns``.
    """
    mask = cash_mask.reindex(base_returns.index, fill_value=False)
    return base_returns.where(~mask, 0.0)

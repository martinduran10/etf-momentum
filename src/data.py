"""Data loading and base return/volatility computation.

Every signal is computed from raw daily closes. ``scripts/download_prices.py``
fetches them; no price data ships with this repo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Repository root, resolved relative to this file so callers can run from
# anywhere.
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

#: Downloaded closes. The folder is git-ignored.
PRICES_FILE = ROOT / "prices" / "closes_wide.csv"

#: One-day moves above this size suggest a split that was not adjusted.
MAX_DAILY_MOVE = 0.35

#: Annualization factor for daily data.
TRADING_DAYS = 252

#: Rolling window (trading days) for the realized-volatility estimate.
VOL_WINDOW = 10


def check_closes(closes: pd.DataFrame, tickers: list[str]) -> None:
    """Raise ``ValueError`` if the closes are incomplete or look unadjusted.

    Gaps are reported, never filled.

    Parameters
    ----------
    closes : pandas.DataFrame
        Close prices (dates x tickers).
    tickers : list of str
        The tickers that must be present.
    """
    if closes.empty:
        raise ValueError("No closes were returned.")
    absent = [t for t in tickers if t not in closes or closes[t].isna().all()]
    if absent:
        raise ValueError(f"No closes for: {', '.join(absent)}")
    if not closes.index.is_unique or not closes.index.is_monotonic_increasing:
        raise ValueError("Dates must be unique and in order.")
    gaps = closes[tickers].isna().sum()
    if gaps.any():
        raise ValueError(f"Missing closes: {gaps[gaps > 0].to_dict()}")
    if not (closes[tickers] > 0).all().all():
        raise ValueError("Closes must be positive.")
    moves = closes[tickers].pct_change(fill_method=None).abs().max()
    if (moves > MAX_DAILY_MOVE).any():
        jumps = moves[moves > MAX_DAILY_MOVE].round(2).to_dict()
        raise ValueError(f"Possible unadjusted split, largest daily move: {jumps}")


def load_closes(path: Path | str | None = None) -> pd.DataFrame:
    """Load the wide-format daily close-price matrix.

    Parameters
    ----------
    path : Path or str, optional
        A CSV with a ``date`` column and one column per ticker. Defaults to the
        file written by ``scripts/download_prices.py``.

    Returns
    -------
    pandas.DataFrame
        Close prices indexed by trading date, sorted ascending, with one
        lower-case column per ticker.
    """
    path = Path(PRICES_FILE if path is None else path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} not found. Run: python scripts/download_prices.py"
        )
    closes = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    closes.columns = [c.lower() for c in closes.columns]
    return closes


def load_universe(path: Path | str | None = None) -> pd.DataFrame:
    """Load the 43-ETF universe map.

    Parameters
    ----------
    path : Path or str, optional
        Path to ``universe.csv``. Defaults to ``data/universe.csv``.

    Returns
    -------
    pandas.DataFrame
        Columns ``ticker`` and ``category``.
    """
    if path is None:
        path = DATA_DIR / "universe.csv"
    return pd.read_csv(path)


def compute_log_returns(closes: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns per ETF.

    Parameters
    ----------
    closes : pandas.DataFrame
        Close prices indexed by date, one column per ticker.

    Returns
    -------
    pandas.DataFrame
        ``ln(close_t / close_{t-1})`` per ETF. The first row is NaN.
    """
    return np.log(closes / closes.shift(1))


def compute_simple_returns(closes: pd.DataFrame) -> pd.DataFrame:
    """Compute daily simple (close-to-close) returns per ETF.

    These are the returns earned by an invested slot, used for the
    dollar-based, non-compounding P&L of the backtest.

    Parameters
    ----------
    closes : pandas.DataFrame
        Close prices indexed by date, one column per ticker.

    Returns
    -------
    pandas.DataFrame
        ``close_t / close_{t-1} - 1`` per ETF. The first row is NaN.
    """
    return closes.pct_change(fill_method=None)


def compute_vol_10(
    log_returns: pd.DataFrame, window: int = VOL_WINDOW
) -> pd.DataFrame:
    """Annualized rolling volatility of log returns.

    Parameters
    ----------
    log_returns : pandas.DataFrame
        Daily log returns per ETF.
    window : int, optional
        Rolling window length in trading days (default 10).

    Returns
    -------
    pandas.DataFrame
        ``rolling_std(log_ret, window) * sqrt(252)`` per ETF, using the
        sample standard deviation (``ddof=1``), like Excel's ``STDEV``.
        Values before the window fills are NaN.
    """
    return log_returns.rolling(window=window).std(ddof=1) * np.sqrt(TRADING_DAYS)

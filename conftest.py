"""Shared fixtures. All test data is synthetic, so the suite runs offline."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data import load_universe  # noqa: E402


@pytest.fixture(scope="session")
def closes() -> pd.DataFrame:
    """Made-up closes for the 43 tickers, 2014-07-03 to the end of 2018.

    A shared market that rises and falls plus changing per-ETF trends gives
    rankings that move, signals that change sign and a divergence filter that switches.
    """
    rng = np.random.default_rng(11)
    days = pd.bdate_range("2014-07-03", "2018-12-31", name="date")
    tickers = load_universe()["ticker"].tolist()
    n, k = len(days), len(tickers)
    drift = np.where(np.arange(n) // 200 % 2 == 0, 0.0008, -0.0010)[:, None]
    market = drift + rng.normal(0.0, 0.006, (n, 1))
    trend = np.repeat(rng.normal(0.0, 0.0005, (n // 120 + 1, k)), 120, axis=0)[:n]
    returns = market + trend + rng.normal(0.0, 0.006, (n, k))
    return pd.DataFrame(100.0 * np.cumprod(1.0 + returns, axis=0), days, tickers)


@pytest.fixture(scope="session")
def overbought(closes: pd.DataFrame) -> pd.Series:
    """A made-up ``market_ok`` signal in runs of ten days, about a third flagged."""
    rng = np.random.default_rng(5)
    flags = np.repeat(rng.random(len(closes) // 10 + 1) > 0.33, 10)[: len(closes)]
    return pd.Series(flags.astype(int), closes.index, name="market_ok")

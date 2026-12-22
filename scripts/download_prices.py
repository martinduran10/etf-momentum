"""Download daily closes for the 43 ETFs from Yahoo Finance.

Closes are adjusted for splits but not for dividends. They are saved to
``prices/closes_wide.csv``, which git ignores. Do not commit or redistribute
the file: Yahoo's terms apply to it.

Usage
-----
    python scripts/download_prices.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import PRICES_FILE, check_closes, load_universe  # noqa: E402
from src.runs import NEW_END  # noqa: E402

#: The first date gives the 320-day lookback time to fill before the backtest.
START = "2014-07-03"
END = NEW_END  # inclusive


def download_closes(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Fetch split-adjusted, dividend-unadjusted closes (dates x tickers)."""
    import yfinance as yf  # imported here so the tests never need it

    # With auto_adjust=False, Yahoo's "Close" is adjusted for splits only.
    # "Adj Close" would also include dividends. yfinance's end is exclusive.
    raw = yf.download(
        [t.upper() for t in tickers],
        start=start,
        end=str((pd.Timestamp(end) + pd.Timedelta(days=1)).date()),
        auto_adjust=False,
        progress=False,
    )
    closes = raw["Close"]
    closes.columns = [str(c).lower() for c in closes.columns]
    closes.index = pd.DatetimeIndex(closes.index).tz_localize(None).normalize()
    closes.index.name = "date"
    return closes.reindex(columns=tickers)


def main() -> None:
    tickers = load_universe()["ticker"].tolist()
    closes = download_closes(tickers, START, END)
    check_closes(closes, tickers)
    PRICES_FILE.parent.mkdir(exist_ok=True)
    closes.to_csv(PRICES_FILE)
    print(
        f"Saved {closes.shape[1]} ETFs, {len(closes):,} days "
        f"({closes.index[0].date()} to {closes.index[-1].date()}) "
        f"to {PRICES_FILE.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()

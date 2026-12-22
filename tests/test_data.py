"""Ticker list and price checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import check_closes, load_closes, load_universe


def test_universe_has_43_unique_tickers() -> None:
    universe = load_universe()
    assert list(universe.columns) == ["ticker", "category"]
    assert len(universe) == universe["ticker"].nunique() == 43


def test_closes_round_trip_through_csv(closes, tmp_path) -> None:
    path = tmp_path / "closes.csv"
    closes.to_csv(path)
    pd.testing.assert_frame_equal(load_closes(path), closes, check_freq=False)


def test_missing_price_file_says_how_to_get_it(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="download_prices.py"):
        load_closes(tmp_path / "none.csv")


def test_complete_closes_pass(closes) -> None:
    check_closes(closes, list(closes.columns))


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda c: c.drop(columns="spy"), "No closes for: spy"),
        (lambda c: c.assign(spy=np.nan), "No closes for: spy"),
        (lambda c: c.assign(spy=c["spy"].where(c.index != c.index[9])), "Missing"),
        (lambda c: c.assign(spy=c["spy"].where(c.index < c.index[9], 0.0)), "positive"),
        (lambda c: c.assign(spy=c["spy"].where(c.index < c.index[9], c["spy"] / 2)), "split"),
        (lambda c: pd.concat([c, c.iloc[[-1]]]), "unique"),
        (lambda c: c.iloc[:0], "No closes were returned"),
    ],
)
def test_bad_closes_are_rejected(closes, damage, message) -> None:
    with pytest.raises(ValueError, match=message):
        check_closes(damage(closes.copy()), list(closes.columns))

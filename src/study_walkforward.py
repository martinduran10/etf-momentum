"""Expanding-window walk-forward selection of the overlay parameters.

The grid and fold layout were committed before any walk-forward result was
computed. The grid is centred on the original values, which were themselves
chosen with the full history in view, so this is a pseudo out-of-sample test.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product
from typing import NamedTuple

import pandas as pd

from .metrics import sharpe_ratio
from .study_costs import net_returns, traded_notional


class OverlayParams(NamedTuple):
    """One point in the overlay parameter grid."""

    threshold: float  #: divergence exit percentile
    reentry_drop: float  #: base-curve fall that forces re-entry (points)
    last_lag: int  #: last day of the overbought cash window (T+3..T+last_lag)


class Fold(NamedTuple):
    """Training and test dates of one walk-forward step."""

    train: pd.DatetimeIndex
    test: pd.DatetimeIndex


#: Original overlay parameters.
DEFAULTS = OverlayParams(0.85, 8.0, 6)

#: One step either side of each original value.
GRID: tuple[OverlayParams, ...] = tuple(
    OverlayParams(*p)
    for p in product((0.80, 0.85, 0.90), (6.0, 8.0, 10.0), (5, 6, 7))
)

#: First test year; about three years of data precede it.
FIRST_TEST_YEAR = 2019


def make_folds(
    days: pd.DatetimeIndex, first_test_year: int = FIRST_TEST_YEAR
) -> list[Fold]:
    """One fold per calendar year, each trained on every earlier day."""
    return [
        Fold(train=days[days.year < year], test=days[days.year == year])
        for year in range(first_test_year, days[-1].year + 1)
    ]


def _net(weights: pd.DataFrame, asset_returns: pd.DataFrame, bps: float) -> pd.Series:
    gross = (weights * asset_returns).sum(axis=1)
    return net_returns(gross, traded_notional(weights, asset_returns), bps)


def select_params(
    candidates: Mapping[OverlayParams, pd.DataFrame],
    asset_returns: pd.DataFrame,
    train: pd.DatetimeIndex,
    bps: float,
) -> OverlayParams:
    """Return the candidate with the highest net Sharpe over ``train``.

    Ties go to the default parameters if they are among the best, then to grid
    order.
    """
    scores = {
        p: sharpe_ratio(_net(w, asset_returns, bps).loc[train])
        for p, w in candidates.items()
    }
    best = max(scores.values())
    tied = [p for p, s in scores.items() if s >= best - 1e-12]
    return DEFAULTS if DEFAULTS in tied else tied[0]


def walk_forward(
    candidates: Mapping[OverlayParams, pd.DataFrame],
    asset_returns: pd.DataFrame,
    folds: Sequence[Fold],
    bps: float,
) -> tuple[pd.DataFrame, list[OverlayParams]]:
    """Select on each training window and join the test-period weights.

    Returns the joined weights, over the test dates only, and the choice made
    in each fold. Costs on the joined weights include any trade caused by a
    parameter change.
    """
    chosen = [select_params(candidates, asset_returns, f.train, bps) for f in folds]
    weights = pd.concat([candidates[p].loc[f.test] for f, p in zip(folds, chosen)])
    return weights, chosen

"""Walk-forward selection uses past data only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.study_walkforward import (
    GRID,
    DEFAULTS,
    make_folds,
    select_params,
    walk_forward,
)

DAYS = pd.bdate_range("2015-12-07", "2021-06-30")


def _candidates(seed: int = 0) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rets = pd.DataFrame(rng.normal(0.0004, 0.01, (len(DAYS), 3)), DAYS, list("abc"))
    cands = {}
    for k, p in enumerate((DEFAULTS, GRID[0], GRID[-1])):
        w = pd.DataFrame(0.0, DAYS, list("abc"))
        w.iloc[:, k] = 1.0
        cands[p] = w
    return cands, rets


def test_grid_is_small_and_contains_the_default_parameters() -> None:
    assert len(GRID) == len(set(GRID)) == 27
    assert DEFAULTS in GRID


def test_folds_expand_and_never_overlap() -> None:
    folds = make_folds(DAYS, first_test_year=2019)
    assert [f.test[0].year for f in folds] == [2019, 2020, 2021]
    for f in folds:
        assert f.train[0] == DAYS[0]
        assert f.train[-1] < f.test[0]
    joined = folds[0].test.append([f.test for f in folds[1:]])
    assert joined.equals(DAYS[DAYS >= "2019"])


def test_select_params_picks_highest_net_sharpe() -> None:
    cands, rets = _candidates()
    rets["b"] = np.abs(rets["b"])
    assert select_params(cands, rets, DAYS[:700], bps=5) == GRID[0]


def test_ties_go_to_the_default_parameters() -> None:
    cands, rets = _candidates()
    same = {p: cands[DEFAULTS] for p in GRID}
    assert select_params(same, rets, DAYS[:700], bps=5) == DEFAULTS


def test_future_returns_cannot_change_an_earlier_choice() -> None:
    cands, rets = _candidates()
    folds = make_folds(DAYS, first_test_year=2019)
    _, before = walk_forward(cands, rets, folds, bps=5)
    altered = rets.copy()
    altered.loc["2020":] = altered.loc["2020":].to_numpy()[:, ::-1] * 3
    _, after = walk_forward(cands, altered, folds, bps=5)
    assert before[:2] == after[:2]


def test_stitched_weights_use_each_folds_choice() -> None:
    cands, rets = _candidates()
    folds = make_folds(DAYS, first_test_year=2019)
    weights, chosen = walk_forward(cands, rets, folds, bps=5)
    for f, p in zip(folds, chosen):
        pd.testing.assert_frame_equal(weights.loc[f.test], cands[p].loc[f.test])

"""Paired circular block bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.metrics import max_drawdown, sharpe_ratio
from src.study_bootstrap import block_indices, bootstrap_metrics, path_metrics


def _returns(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    a = rng.normal(0.0003, 0.01, n)
    return pd.DataFrame({"a": a, "twin": a, "b": a + 0.001})


def test_blocks_are_consecutive_and_wrap() -> None:
    idx = block_indices(10, block=5, reps=50, rng=np.random.default_rng(0))
    assert idx.shape == (50, 10)
    steps = np.diff(idx.reshape(50, 2, 5), axis=2) % 10
    assert (steps == 1).all()


def test_path_metrics_match_repo_metrics() -> None:
    r = _returns()
    sharpe, mdd = path_metrics(r["a"].to_numpy()[None, :])
    assert np.isclose(sharpe[0], sharpe_ratio(r["a"]))
    assert np.isclose(mdd[0], max_drawdown(r["a"]))


def test_series_are_resampled_together() -> None:
    sharpe, mdd = bootstrap_metrics(_returns(), block=20, reps=200, seed=1)
    np.testing.assert_array_equal(sharpe["a"], sharpe["twin"])
    np.testing.assert_array_equal(mdd["a"], mdd["twin"])
    assert (sharpe["b"] > sharpe["a"]).all()


def test_fixed_seed_is_reproducible() -> None:
    one, _ = bootstrap_metrics(_returns(), block=20, reps=100, seed=7)
    two, _ = bootstrap_metrics(_returns(), block=20, reps=100, seed=7)
    pd.testing.assert_frame_equal(one, two)

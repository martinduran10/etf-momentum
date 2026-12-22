"""Paired circular block bootstrap for differences in Sharpe and max drawdown."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TRADING_DAYS

#: Fixed seed for every reported interval.
SEED = 20261222

#: Bootstrap replications.
REPS = 10_000

#: Base block length (about one month) and the sensitivity set, in trading days.
BASE_BLOCK = 21
BLOCK_LENGTHS = (5, 10, 21, 42, 63)

_CHUNK = 500


def block_indices(
    n: int, block: int, reps: int, rng: np.random.Generator
) -> np.ndarray:
    """Row indices for ``reps`` resampled paths of length ``n``, wrapping round."""
    n_blocks = -(-n // block)
    starts = rng.integers(0, n, size=(reps, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)) % n
    return idx.reshape(reps, -1)[:, :n]


def path_metrics(paths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sharpe and max drawdown per row, using the definitions in ``metrics``."""
    sharpe = paths.mean(axis=1) / paths.std(axis=1, ddof=1) * np.sqrt(TRADING_DAYS)
    curve = paths.cumsum(axis=1)
    mdd = (curve - np.maximum.accumulate(curve, axis=1)).min(axis=1)
    return sharpe, mdd


def bootstrap_metrics(
    returns: pd.DataFrame, block: int, reps: int = REPS, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bootstrap Sharpe and max drawdown for several series together.

    Every column uses the same resampled dates in each replication, so the
    difference between two columns is a paired difference.
    """
    rng = np.random.default_rng(seed)
    values = returns.to_numpy()
    sharpe = np.empty((reps, values.shape[1]))
    mdd = np.empty_like(sharpe)
    for lo in range(0, reps, _CHUNK):
        hi = min(lo + _CHUNK, reps)
        idx = block_indices(len(values), block, hi - lo, rng)
        for j in range(values.shape[1]):
            sharpe[lo:hi, j], mdd[lo:hi, j] = path_metrics(values[idx, j])
    return (
        pd.DataFrame(sharpe, columns=returns.columns),
        pd.DataFrame(mdd, columns=returns.columns),
    )

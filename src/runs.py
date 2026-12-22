"""The reported runs: one base strategy, its cash filters and SPY.

Every run uses the previous-day toggle (``signal_lag=1``) and is charged the
same one-way cost. The list is fixed: nothing here searches for settings.
"""

from __future__ import annotations

import pandas as pd

from .data import compute_simple_returns
from .divergence_filter import build_divergence_cash_mask
from .divergence_signal import build_divergence_signal
from .metrics import summary
from .overbought_filter import MissingSignalError
from .stack_backtest import HEADLINE_START, run_stack_portfolio
from .study_costs import annual_turnover, net_returns, traded_notional
from .study_overbought_proxy import reduced_overbought_signal
from .study_positions import apply_cash, base_weights, overbought_mask

#: Last day of the main results.
END = "2026-01-30"

#: The rebuilt divergence filter was finished on this day.
DESIGN_DONE = "2026-06-18"

#: New data test (DECISIONS.md, 19): first session after ``DESIGN_DONE``, and end.
NEW_START = "2026-06-22"
NEW_END = "2026-12-21"

#: Assumed one-way trading cost in basis points.
COST_BPS = 5.0

NONE = "No overlays"
DIV = "Rebuilt divergence alone"
OB = "Two-rule overbought rebuild"
OB_DIV = "Two-rule overbought rebuild + rebuilt divergence"
SPY = "SPY buy-and-hold"
USER = "Supplied overbought file"
USER_DIV = "Supplied overbought file + rebuilt divergence"


def check_coverage(signal: pd.Series, days: pd.DatetimeIndex) -> None:
    """Require a supplied file to start early enough for the first cash window.

    The filter looks back six trading days, so the file must reach six trading
    days before the backtest starts. Later gaps raise in ``align_signal``.
    """
    needed = days[days.searchsorted(pd.Timestamp(HEADLINE_START)) - 6]
    if signal.empty or signal.index.min() > needed:
        raise MissingSignalError(
            f"The overbought file must start on or before {needed.date()}."
        )


def check_new_period(days: pd.DatetimeIndex) -> None:
    """Raise unless ``NEW_START`` is the first session after ``DESIGN_DONE``
    and ``NEW_END`` is a session."""
    later = days[days > pd.Timestamp(DESIGN_DONE)]
    if later.empty or later[0] != pd.Timestamp(NEW_START):
        raise ValueError(f"{NEW_START} is not the first session after {DESIGN_DONE}.")
    if pd.Timestamp(NEW_END) not in days:
        raise ValueError(f"The prices have no session on {NEW_END}.")


def build_weights(
    closes: pd.DataFrame, overbought: pd.Series | None = None
) -> dict[str, pd.DataFrame]:
    """Daily weights of every run (dates x tickers).

    Parameters
    ----------
    closes : pandas.DataFrame
        Close prices, including ``spy``.
    overbought : pandas.Series, optional
        A supplied ``market_ok`` signal. If given, two runs using it are added.
    """
    days = closes.index
    returns = compute_simple_returns(closes).fillna(0.0)
    base = base_weights(closes)
    curve = run_stack_portfolio(closes)["portfolio_returns"].cumsum() * 100.0
    pctl = build_divergence_signal(closes).set_index("date")["divergence_pctl"]
    div = build_divergence_cash_mask(pctl, curve, days)

    own = (base * returns).sum(axis=1).loc[HEADLINE_START:]
    rebuilt = overbought_mask(reduced_overbought_signal(closes["spy"], own), days)
    out = {
        NONE: base,
        DIV: apply_cash(base, div),
        OB: apply_cash(base, rebuilt),
        OB_DIV: apply_cash(base, rebuilt | div),
    }
    if overbought is not None:
        check_coverage(overbought, days)
        supplied = overbought_mask(overbought, days)
        out[USER] = apply_cash(base, supplied)
        out[USER_DIV] = apply_cash(base, supplied | div)
    return out


def run_all(
    closes: pd.DataFrame,
    overbought: pd.Series | None = None,
    end: str = END,
    bps: float = COST_BPS,
    start: str = HEADLINE_START,
) -> pd.DataFrame:
    """Metrics of every run after costs, one row per run.

    Prices after ``end`` are dropped before anything is computed. Prices before
    ``start`` feed the signals, rankings and filter states, but only days from
    ``start`` to ``end`` are measured. Every row starts from cash and pays to buy
    its first positions; SPY pays once. Its Sharpe ratio and drawdown use the
    same added-up returns as the strategy.
    """
    closes = closes.loc[:end]
    returns = compute_simple_returns(closes).fillna(0.0)
    window = slice(start, end)
    rows = {}
    for name, weights in build_weights(closes, overbought).items():
        # Cut to the window first, so the first day's trade starts from cash.
        weights = weights.loc[window]
        gross = (weights * returns.loc[window]).sum(axis=1)
        traded = traded_notional(weights, returns.loc[window])
        rows[name] = summary(net_returns(gross, traded, bps)) | {
            "turnover": annual_turnover(traded),
            "days_in_cash": float((weights.sum(axis=1) == 0).mean()),
        }
    spy = returns["spy"].loc[window].copy()
    if start == HEADLINE_START:
        spy.iloc[0] = 0.0  # the strategy also holds nothing on its first day
    spy.iloc[0] -= bps / 10_000.0
    rows[SPY] = summary(spy) | {
        "turnover": 252.0 / len(spy),
        "days_in_cash": 0.0,
    }
    return pd.DataFrame(rows).T


def to_markdown(results: pd.DataFrame) -> str:
    """Format :func:`run_all` output as a Markdown table."""
    lines = [
        "| Run | Sharpe | Annual return | Volatility | Max drawdown "
        "| Days fully in cash | Annual turnover |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in results.iterrows():
        lines.append(
            f"| {name} | {r['sharpe_ratio']:.2f} | {r['annualized_return']:.2%} "
            f"| {r['annualized_volatility']:.2%} | {r['max_drawdown']:.2%} "
            f"| {r['days_in_cash']:.0%} | {r['turnover']:.1f}x |"
        )
    return "\n".join(lines)

# Strategy rules

The exact rules behind the summary in the [README](../README.md).

## Universe

43 ETFs covering global regions, single countries, US sectors and styles, real estate and
US bonds. The list is in [`data/universe.csv`](../data/universe.csv).

## Signal

For each ETF on day `t`:

```
log_ret[t]   = ln(close[t] / close[t-1])
vol_10[t]    = rolling_std(log_ret, 10, ddof=1) * sqrt(252)
risk_adj[t]  = log_ret[t] / vol_10[t]          # undefined if vol_10 is 0
slow[t]      = rolling_mean(risk_adj, lookback)
```

## Four sub-strategies

| Sub-strategy | Start | Lookback (days) |
|---|---|---|
| A | 2015-12-07 | 260 |
| B | 2015-12-11 | 280 |
| C | 2015-12-18 | 300 |
| D | 2015-12-28 | 320 |

- **Choosing.** Every 20 trading days, rank all ETFs by `slow` and take the top five with
  a positive value. If fewer than five qualify, the rest stays in cash.
- **Holding.** The new list starts earning the next trading day.
- **Daily toggle.** A chosen ETF earns day `t`'s return only if `slow[t-1] > 0`.
- **Sizing.** Each slot is a fixed fifth of capital. Returns are added, not compounded.
- **Combining.** The portfolio is the simple average of the sub-strategies that have
  started.

## Overbought filter

A flag on day `T` means cash on trading days `T+3` to `T+6`. Overlapping windows merge.
The flag rules are in [OVERBOUGHT.md](OVERBOUGHT.md).

## Divergence filter

```
spread[t]     = sum(5 largest slow_300[t]) - sum(5 smallest slow_300[t])
percentile[t] = share of spread[first..t] that is <= spread[t]
```

- **Exit** to cash on day `t` when `percentile[t-1] >= 0.85` and `percentile[t-2] < 0.85`.
- **Return** when `percentile[t-1] < 0.85`, or when the unfiltered strategy's added-up
  return is at least 8 percentage points below its peak since the exit.
- After a return, another exit needs a fresh upward cross.

When both filters are on, the portfolio holds cash if either one says so.

## Costs and measures

- **Costs:** 5 bps on every unit bought and every unit sold, including the small daily
  trades that keep each slot at a fixed size. Trades are netted across sub-strategies. SPY
  pays 5 bps once.
- **Annual return:** average daily return x 252.
- **Sharpe ratio:** annual return / annualized volatility, with a zero risk-free rate.
- **Max drawdown:** the largest fall in the running sum of daily returns, in points of
  starting capital. SPY is measured the same way, so its figure differs from the usual
  compounded one.
- **Annual turnover:** average daily buys plus sells, as a multiple of capital, x 252.

# Overbought filter

## Why it exists

A momentum strategy holds whatever has risen most, which is often what is most stretched
near a short-term top. This filter steps aside when the whole market looks overheated.

## The four rules

The market is overbought on a day if **any** rule is true.

**Rule 1: price stretch.** The S&P 500 is more than 3% above its 50-day simple moving
average, or more than 5% above its 21-day exponential moving average.

**Rule 2: breadth.** More than 85% of S&P 500 members are above their own 10-day moving
average.

**Rule 3: RSI breadth.** More than 20% of Nasdaq 100 members have an RSI above 70.

**Rule 4: the strategy's own returns.**

1. Add up the last 10 daily returns.
2. Average that figure over the last five days.
3. Flag if the average exceeds `mean + (1/3) x standard deviation` of the 10-day sums.

## Switched off after a fall

Markets look overbought while they recover from a sharp fall, and leaving then would miss
the rebound. So all four rules are ignored for a while after a drawdown in the S&P 500:

| Drawdown | Filter off for |
|---|---|
| 5% | 1.0 month |
| 7.5% | 1.5 months |
| 10% | 2.0 months |
| 15% | 2.5 months |
| 20% | 3.0 months |
| 25% | 3.5 months |
| 30% | 4.0 months |
| 35% | 4.5 months |

## What this repo rebuilds

Rules 2 and 3 need daily prices for every index member, which this repo does not have.
`src/study_overbought_proxy.py` rebuilds rules 1 and 4. Where the written rules were
unclear, I fixed these choices before seeing any result:

- SPY closes stand in for the S&P 500 index.
- The mean and standard deviation in rule 4 use only data up to that day, and need 60
  observations.
- The switch-off period starts when the drawdown reaches a level and restarts at each new
  low, using only prices seen so far. One month is 21 trading days.

**This is not the original filter.** Results from two rules say little about how all four
would have done.

## The original flags

The original daily flags are not included, and no result here uses them. They were partly
entered by hand, so they can't be fully reproduced. It is also unclear whether the
averages and drawdowns behind them used only information available at the time. Hindsight
can't be ruled out.

## Using your own file

Save a CSV and pass it with `--overbought-file`. The run adds two rows: your file alone,
and your file with the divergence filter.

```
date,market_ok
2015-11-27,1
2015-11-30,1
2015-12-01,0
```

| Requirement | Detail |
|---|---|
| Columns | `date` as `YYYY-MM-DD`, and `market_ok`. Others are ignored |
| Values | `1` = fine to trade, `0` = overbought |
| First date | On or before 2015-11-27, six trading days before the backtest starts |
| Coverage | Every US trading day from the first date to 2026-01-30 |
| Duplicates | Not allowed. Extra dates, such as weekends, are ignored |

Apply the switch-off rule before saving. Use only information known at each day's close.
The program stops with an error if a date is missing, but it can't tell whether a value is
wrong. The `user_data/` folder is ignored by git.

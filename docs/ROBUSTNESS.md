# Robustness method

How I test whether a result is more than luck or a lucky setting. I first used this method
on the original data, which I can't share. **Only the cost adjustment has been applied to
the Yahoo results so far.** The other tools are here with tests, but this page reports no
results from them.

## 1. Trading costs (`src/study_costs.py`)

- Rebuild daily holdings from the strategy, then count every buy and every sell.
- Measure trades against positions that have drifted with the market, because the strategy
  holds fixed-size slots.
- Charge each trade on the first day it affects. The base case is 5 bps one-way.
- Find the break-even cost: the level at which a filter's Sharpe ratio falls to that of the
  unfiltered strategy.

## 2. Walk-forward (`src/study_walkforward.py`)

Choose settings on past data only, then test them on the next year.

| Choice | Value |
|---|---|
| Divergence threshold | 0.80, 0.85, 0.90 |
| Return after a drop of | 6, 8, 10 points |
| Last day of the overbought cash window | T+5, T+6, T+7 |
| Training data | Everything before the test year, from 2015-12-07 |
| Test years | Each calendar year from 2019 |
| Picked by | Highest Sharpe ratio after 5 bps costs. Ties go to the original values |

The grid was fixed before any walk-forward result was computed. It is centred on settings
chosen with the full history in view, so this checks sensitivity. It is not a true
out-of-sample test.

## 3. Bootstrap (`src/study_bootstrap.py`)

Redraw the return history many times to see how much a result varies by chance.

- Draw whole blocks of consecutive days, wrapping at the end, to keep short-term patterns.
- Use the same days for every series, so comparisons are like for like.
- 10,000 draws with a fixed seed. The base block is 21 days, with 5, 10, 42 and 63 as
  checks.
- Report 95% intervals for differences in Sharpe ratio and max drawdown.
- Widen the intervals for the number of versions tried. At least 11 were tried on the
  original data, and the true count is higher.

## 4. Fair comparisons

- **Same formulas for SPY** as for the strategy.
- **Compare with simply holding less.** A filter that sits in cash often will usually cut
  drawdown. The fair test is the plain strategy scaled down to the same average exposure.
- **Delay the trades.** Repeat the run with every trade one day later.
- **Check outside files for date shifts.** Compare each supplied signal with rebuilt data
  a few days earlier and later. A best match with later data would mean it knew the future.

## What none of this fixes

These tools can't correct for rules designed after seeing the outcome, for closed funds
that are missing, or for a period that contains only a few big market falls.

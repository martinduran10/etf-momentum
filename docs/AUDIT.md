# Audit

What I checked for look-ahead bias, meaning a backtest using information that was not
available at the time.

| Part | Finding |
|---|---|
| Daily toggle | **Look-ahead in the original. Fixed** |
| Original divergence percentile | **Look-ahead in its early values. Not used** |
| Choosing ETFs | No problem. Chosen at one close, held from the next day |
| Overbought cash window | No problem. Uses flags at least three days old |
| Original overbought flags | Can't be checked. Not used |
| Two-rule overbought rebuild | No problem. Uses only past and same-day data |
| Rebuilt divergence filter | No problem. Ranks against the past, acts a day later |

For every run in the results table, a test changes all prices from day `t` onward and
confirms that the position held on day `t` does not move (`tests/test_runs.py`).

## 1. The daily toggle

**The problem.** A holding moves to cash when its signal is not positive. The original
spreadsheet, and my first Python version, used day `t`'s signal to decide whether the
holding earned day `t`'s return:

```python
gate = slow_signal              # original: includes day t's own close
gate = slow_signal.shift(1)     # corrected: known before day t
```

Day `t`'s signal includes day `t`'s own price move, so it is only known once the day is
over. An ETF that fell enough to turn its signal negative was recorded as already sold,
and the loss disappeared.

**The proof.** `tests/test_lookahead.py` builds five made-up holdings with weakly positive
signals and drops them all by 20% in one day. The original timing reports a 0% return. The
corrected timing reports -20%.

**The effect.** It made the original results look better. The corrected timing,
`signal_lag=1`, is now the default and is used for every result. The old setting remains
only so the test can show the problem.

## 2. The original divergence percentile

**What it was meant to do.** Each day, average the five largest momentum signals, subtract
the average of the five smallest, and rank that gap against history. The spreadsheet used
one 210-day signal and Excel's `PERCENTRANK.INC`.

**What the formula does.** I recalculated it for every day and matched all of the
spreadsheet's values.

| Dates | What is ranked | Compared with | Uses later dates? |
|---|---|---|---|
| 2015-06-16 to 2016-03-10 | The gap on **2024-01-12** | Gaps from that day (2015-06-16 for the first) to 2016-11-15 | **Yes** |
| From 2016-03-11 | That day's gap | All gaps from 2015-06-16 to that day | No |

One day, 2016-03-24, averages the ranks of the latest five days. That uses no later data.

So for the first 186 trading days, 65 of them inside this backtest, the value is not that
day's rank at all. It takes one reading from years later and compares it with a window that
also runs into the future.

A note in the spreadsheet suggests using later rows was deliberate: the early months had
little history to rank against. That does not make the values usable in a backtest.

**What I did.** I did not run it, and there are no results for it here. Repairing only the
early dates would create a new version after seeing results, so I did not do that either.
The rebuilt version in `src/divergence_signal.py` is a different measure: it uses a 300-day
signal and ranks every day only against the past.

## 3. The original overbought flags

They were partly entered by hand, and two of the four rules need data I don't have. I can't
check when each flag was decided, so hindsight can't be ruled out. The results use only the
two rules that can be recalculated from prices.

## 4. Other points

- **Trading at the close.** A position for day `t` is set at the close of `t-1`, the same
  close that produces the signal. In practice you would trade slightly before or after it.
- **Surviving funds.** The 43 ETFs were picked knowing they still existed. Measuring the
  effect needs a list that includes closed funds.
- **Dividends.** Prices are adjusted for splits only, as in the original. This affects the
  signals as well as the returns.
- **Drawdown.** It is measured on added-up returns, not compounded wealth.
- **The rebuilt divergence was a second attempt.** I made it after seeing results from the
  original on the same years.

# ETF momentum

I built this ETF momentum strategy in Python to learn how to test an investment idea
properly. I gathered the price data, wrote the backtest, and then tried to prove myself
wrong. I found a mistake that had made my results look better than they were, fixed it, and
tested the strategy on new data. This repo has the full method, the code and the results.

**This is not investment advice.**

## Results

### Main results

December 7, 2015 to January 30, 2026, after an assumed 5 bps (0.05%) cost on every buy
and sell. Prices exclude dividends.

| Run | Sharpe | Annual return | Volatility | Max drawdown | Days fully in cash | Annual turnover |
|---|---|---|---|---|---|---|
| No overlays | 0.56 | 9.05% | 16.02% | -28.60% | 0% | 8.8x |
| Rebuilt divergence alone | 0.93 | 13.57% | 14.58% | -19.05% | 11% | 13.0x |
| Two-rule overbought rebuild | 0.61 | 8.25% | 13.47% | -24.43% | 45% | 16.1x |
| Two-rule overbought rebuild + rebuilt divergence | 0.99 | 12.02% | 12.18% | -19.05% | 51% | 18.1x |
| SPY buy-and-hold | 0.75 | 13.48% | 18.02% | -38.72% | 0% | 0.1x |

The Sharpe ratio is return divided by volatility, so higher means more return for the
risk taken.

- **Momentum alone did worse than SPY**, on both return and Sharpe ratio.
- **The divergence filter made the biggest difference.** I built this version after
  seeing results on the same years, so treat it as an idea to test, not as proof.
- **The two overbought rules I could rebuild added little on their own**, and lowered the
  annual return. Two of the four original rules are missing.
- I have not tested whether any of these differences could be luck.

### New data

I finished the rebuilt divergence filter on June 18, 2026. This table covers the **128
trading sessions** after that, from June 22 to December 21, 2026, with the same rules,
settings and costs. I [committed the plan](DECISIONS.md#new-data-test) before calculating
anything.

| Run | Sharpe | Annual return | Volatility | Max drawdown | Days fully in cash | Annual turnover |
|---|---|---|---|---|---|---|
| No overlays | -1.38 | -23.67% | 17.11% | -15.72% | 0% | 11.8x |
| Rebuilt divergence alone | -1.20 | -20.41% | 16.95% | -15.60% | 1% | 15.5x |
| Two-rule overbought rebuild | -1.29 | -18.92% | 14.69% | -15.43% | 28% | 24.0x |
| Two-rule overbought rebuild + rebuilt divergence | -1.29 | -18.92% | 14.69% | -15.43% | 28% | 24.0x |
| SPY buy-and-hold | -0.15 | -2.64% | 17.49% | -11.86% | 0% | 2.0x |

**Every version lost money and did worse than SPY.** The annual figures scale up about six
months. The actual losses were 12.0% with no overlays, 10.4% with divergence, 9.6% with
either overbought version, and 1.3% for SPY.

- **This is too short to prove anything**, for or against the strategy.
- **The divergence filter was barely tested.** It held cash on one day. The overbought
  rules were already in cash that day, so the last two strategy rows match.
- **The overbought rules reduced the loss but did not prevent it**, despite holding cash on
  28% of days.
- **January 31 to June 18, 2026 is not counted as new data.** I was still building the
  filter then.
- **The overbought rows are weaker evidence.** I wrote that rebuild, and the timing fix
  described below, in December 2026, after this period. I did not use its prices to do so.

## How the strategy works

**1. Momentum.** For each of 43 ETFs, divide the daily log return by its 10-day
volatility, then average the result over a long lookback. Four sub-strategies use
lookbacks of 260, 280, 300 and 320 days and start a few days apart. Each one:

- picks the five highest-scoring ETFs every 20 trading days, skipping any score that is
  not positive;
- gives each pick one fifth of its capital, leaving unused fifths in cash;
- moves a holding to cash on any day its score at the previous close was not positive.

The portfolio is the average of the four. Returns are added, not compounded.

**2. Overbought filter.** When the market is flagged as overbought on day T, hold cash on
trading days T+3 to T+6. The market is flagged if any of four rules is true:

1. The S&P 500 is more than 3% above its 50-day average, or more than 5% above its 21-day
   exponential average.
2. More than 85% of S&P 500 stocks are above their own 10-day average.
3. More than 20% of Nasdaq 100 stocks have an RSI above 70.
4. The strategy's own recent return is unusually high.

The rules switch off for one to 4.5 months after a market fall. Only rules 1 and 4 can be
rebuilt from ETF prices, so the results above use those two.

**3. Divergence filter.** Measure the gap between the five strongest and five weakest
momentum scores, and rank today's gap against all earlier ones. Go to cash the day after
the rank rises through 0.85. Return when it falls back, or after the unfiltered strategy
drops eight points from its peak since the exit.

Exact definitions: [strategy](docs/STRATEGY.md) | [overbought rules](docs/OVERBOUGHT.md)
| [individual-ETF screen](docs/INDIVIDUAL_OVERBOUGHT.md)

## The mistake I found

My first version decided whether to hold an ETF on a given day using **that same day's
closing price**. When an ETF fell enough to turn its score negative, the backtest recorded
it as already sold and skipped the loss. Nobody could have traded that way.

This is look-ahead bias, and it made the results look better. The code now uses the
previous day's close, and a [test](tests/test_lookahead.py) shows the difference.

The first divergence measure had a similar problem: some early values
used data from years later. I left it out and rebuilt the measure. The
[audit](docs/AUDIT.md) explains both.

## Run it

Needs Python 3.12 or later.

```bash
pip install -r requirements.txt
pytest tests/ -v                      # made-up data, works offline
python scripts/download_prices.py     # Yahoo Finance, saved to prices/
python scripts/run_backtest.py        # prints both tables above
```

No prices are included here, and git ignores the download folder. Yahoo sometimes revises
its data, so your numbers may differ slightly. Mine were downloaded on December 22, 2026.

If you have all four overbought rules, supply your own daily file:

```bash
python scripts/run_backtest.py --overbought-file user_data/overbought.csv
```

It needs two columns, `date` and `market_ok` (1 = fine, 0 = overbought), with a row for
every trading day. See the [file format](docs/OVERBOUGHT.md#using-your-own-file).

## Limitations

- **Hindsight.** The version tested here was settled after the years in the main results
  had been seen. Only the short new data test comes later.
- **The original overbought flags can't be fully reproduced.** They were partly entered
  by hand, so hindsight can't be ruled out. None of the results here use them.
- **Surviving funds only.** All 43 ETFs still existed at the end. Funds that closed are
  missing, which probably flatters the results.
- **No dividends.** This lowers returns for the strategy and for SPY.
- **Simple assumptions.** Costs are a guess, cash earns nothing, and trades happen at the
  same close that sets the signal.
- **One period.** Ten years contains only a few big market falls.

## An earlier study

Before this, I ran a separate study of simple momentum on the same 43 ETFs. It covered
trading costs, walk-forward tests, statistical significance, market regimes and a
long-short version, and **found no reliable evidence of an edge over SPY**. It matters
here for two reasons: it is a warning about the results above, and it means this was not
my first attempt on this data.

## Read more

[Audit](docs/AUDIT.md) | [Robustness method](docs/ROBUSTNESS.md) |
[Decisions](DECISIONS.md)

Code is under the [MIT License](LICENSE). It does not cover price data.

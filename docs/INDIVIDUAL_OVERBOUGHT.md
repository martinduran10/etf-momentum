# Individual-ETF overbought screen

A separate idea from the original strategy: skip single ETFs that look stretched. The code
is in `src/individual_overbought.py`. **It has not been run on Yahoo data**, because it
needs an outside input.

## Rules

- Same signal, start dates and lookbacks as the main strategy, but the ranking is redone
  **every day**.
- An ETF is overbought when its close is at least 1.05 x its 20-day simple moving average,
  or at least 1.07 x its 50-day one.
- Each sub-strategy holds the five highest-ranked ETFs that have a positive signal and are
  not overbought. The next in line fills any gap. Unfilled slots stay in cash.
- The list for day `t` is chosen at the close of `t-1`.
- An ETF can return as soon as it stops being overbought. The `cooldown_days` option keeps
  it out for a set number of extra days.
- The market-level overbought filter is applied last.

## The gate

The screen acts only on days when a yes/no input called `analyze` is 1. In the original
strategy that means the market is not flagged as overbought and the flag is not being
cancelled after a market fall. On other days the ranking is used without the screen.

`load_analyze_gate(path)` reads it from a CSV with columns `date` and `analyze`. Days that
are missing count as 0.

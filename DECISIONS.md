# Decisions

The choices behind this project, what else I could have done, and the hardest question
each one invites.

## Timing and data

**1. Use the previous day's signal.**
The original used the same day's close, which nobody could have traded on. The alternative
was to keep it and disclose it, but disclosure does not make it tradable.
*Hard question: can you really trade at the close that sets the signal?*

**2. Keep the old timing available as an option.**
`signal_lag=0` still works so a test can show the mistake. Deleting it would hide what went
wrong. *Hard question: why keep code you know is wrong?*

**3. Use Yahoo Finance prices.**
The original prices are licensed and can't be shared. Yahoo is free and anyone can repeat
the run. *Hard question: how good is free data?*

**4. Adjust for splits but not dividends.**
This matches the original strategy. Adding dividends would change the signals, so it would
be a different strategy. *Hard question: how much does that hurt SPY and the bond funds?*

**5. Stop on gaps instead of filling them.**
The price check stops the run if a close is missing or a move looks like an unadjusted
split. Filling gaps would invent data. *Hard question: what would the check miss?*

**6. End on January 30, 2026.**
The original overbought flags stopped looking reliable after that date, so my first study
ended there. These runs don't use those flags, but I kept the date so I would not be
choosing a new one after seeing results. *Hard question: what happened afterwards?*

## Filters

**7. Rebuild two of the four overbought rules.**
The other two need data on every index member. The alternatives were to drop the filter or
to publish flags nobody can check. *Hard question: what does half a filter tell you?*

**8. Leave the original overbought flags out.**
They were partly entered by hand and can't be reproduced. Users can supply their own file.
*Hard question: did the original flags look better?*

**9. Do not run the original divergence measure.**
Its early values use later dates. I set the rule before checking the formula: if any value
uses later data, it does not run. *Hard question: most of its dates are fine, so why not
start later?*

**10. Report the rebuilt divergence with a warning.**
It uses only past data, but I built it after seeing results on the same years. *Hard
question: how is that not picking a winner?*

**11. Raise an error when an overbought date is missing.**
A filter that quietly switches itself off is dangerous. The alternative was to treat
missing dates as fine. *Hard question: would this catch wrong values?* (No.)

**12. Include the individual-ETF screen without results.**
It is part of the method, but it needs an input I can't publish. *Hard question: did it
help?*

## Measuring results

**13. Charge 5 bps on every trade, including small daily ones.**
The strategy holds fixed-size slots, so daily top-ups are real trades. Ignoring them would
understate costs. *Hard question: would you really trade those?*

**14. Use the same formulas for SPY.**
Mixing compounded and added-up returns would make the comparison unfair. *Hard question:
does anyone hold SPY that way?*

**15. Report every run, whatever the result.**
The list was fixed before the Yahoo prices were downloaded. Nothing was tuned. *Hard
question: would you have published a bad result?*

**16. Do not present lower drawdown as proof of skill.**
Holding more cash also lowers drawdown. *Hard question: then what are the filters for?*

**17. Fix the walk-forward and bootstrap designs in advance.**
The grid, seed and block lengths were set before seeing their results. *Hard question: the
grid is centred on values you already liked, so what does it test?*

**18. Test on made-up data.**
Tests check the mechanics, not the performance figures, and run without a download. *Hard
question: what would catch a change in the results?*

## New data test

This plan was committed before any price after January 30, 2026 was downloaded for this
repo and before any result for the new period was calculated.

**19. Test the unchanged strategy on days after the design was finished.**

- **Period:** the first trading session after June 18, 2026, when the rebuilt divergence
  filter was finished, to December 21, 2026. June 19 is a market holiday, so the first
  session should be June 22. The script stops if the prices disagree.
- **Runs:** the same five rows, settings and 5 bps cost as the main table.
- **Earlier prices:** used for the lookbacks, the rankings and whether each filter is in
  or out on the first day. The rebalancing dates carry on from 2015.
- **Starting point:** every row starts in cash and buys at the close before the first
  session, paying the cost. SPY pays once.
- **Not counted:** January 31 to June 18, 2026. The filter was still being built then, and
  prices to May 22 had already been used in my first study.
- **Main results:** unchanged. They still end on January 30, 2026.
- **Publishing:** the result goes in the README whatever it is. Nothing will be tuned
  afterwards.

**A weakness known in advance:** only the momentum rules and the divergence filter were
finished by June 18. The previous-day timing fix and the two-rule overbought rebuild were
written on December 22, 2026, after the period ended. No prices from the period were used
to write them, but they are weaker evidence than the divergence filter.

*Hard question: what could six months of data ever show?*

"""Run the reported backtests on the downloaded prices and print the results.

Usage
-----
    python scripts/run_backtest.py
    python scripts/run_backtest.py --overbought-file user_data/overbought.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import check_closes, load_closes, load_universe  # noqa: E402
from src.overbought_filter import load_overbought_signal  # noqa: E402
from src.runs import COST_BPS, END, run_all, to_markdown  # noqa: E402
from src.stack_backtest import HEADLINE_START  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--overbought-file",
        type=Path,
        help="your own market_ok file (format: docs/OVERBOUGHT.md)",
    )
    args = parser.parse_args()

    closes = load_closes()
    check_closes(closes, load_universe()["ticker"].tolist())
    if closes.index[-1] < pd.Timestamp(END):
        raise SystemExit(f"Prices end {closes.index[-1].date()}; {END} is needed.")
    supplied = None
    if args.overbought_file:
        supplied = load_overbought_signal(args.overbought_file)

    print(f"{HEADLINE_START} to {END}, after {COST_BPS:g} bps one-way costs\n")
    print(to_markdown(run_all(closes, supplied)))


if __name__ == "__main__":
    main()

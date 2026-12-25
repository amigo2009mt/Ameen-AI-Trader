# Phase 5 — Strategy Lab

This phase stops searching hundreds of tiny threshold variations inside one
weak strategy.

It tests four genuinely different strategy families:

1. Hourly trend + 15-minute pullback.
2. Hourly trend + 15-minute breakout.
3. Hourly trend + 15-minute momentum.
4. Hourly range + 15-minute mean reversion.

Research safeguards:

- Two years of 15-minute data.
- Fully closed hourly candles only.
- Five chronological robustness blocks.
- A final untouched 90-day holdout.
- Fees and slippage.
- ATR stops and targets.
- Risk-based position sizing.
- Maximum three entries per day.
- One open position at a time.

Commands:

```bash
python3 Backend/download_15m_history.py
python3 Testing/strategy_lab_1h_15m.py
```

Possible verdicts:

- `PAPER_TEST_CANDIDATE`
- `RESEARCH_ONLY`
- `NO_ROBUST_STRATEGY_FAMILY`

The existing hourly paper system is not changed.

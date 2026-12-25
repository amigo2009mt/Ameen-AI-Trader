# Phase 3C — 512 Five-Minute Strategies

This experiment uses the existing:

`Data/btc_5m_candles.csv`

It tests exactly 512 combinations:

- SHORT only or BUY + SELL
- breakout or pullback entry
- four ADX thresholds
- four breakout windows
- two volume filters
- two cooldowns
- two stop/target structures

Scientific safeguards:

1. Strategies are selected using TRAIN and VALIDATION only.
2. Invalid low-sample strategies cannot be selected.
3. The FINAL TEST is opened only for the one strategy selected beforehand.
4. Every candidate is saved with a `development_eligible` field.
5. If none qualifies, the final test remains untouched.

Run:

```bash
python3 Testing/optimize_512_5m_strategies.py
```

Main reports:

- `Reports/btc_5m_512_candidates.csv`
- `Reports/btc_5m_512_summary.json`
- `Reports/btc_5m_512_final_test_trades.csv`

Possible verdicts:

- `PAPER_TEST_CANDIDATE`
- `RESEARCH_ONLY`
- `NO_VALID_DEVELOPMENT_STRATEGY`

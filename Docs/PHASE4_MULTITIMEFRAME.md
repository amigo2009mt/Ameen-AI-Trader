# Phase 4 — Multi-Timeframe BTC Strategy

This is a new architecture, not another five-minute-only threshold search.

It uses:

- 1-hour candles to decide whether BTC is in a strong downtrend.
- 5-minute candles only to time short entries.
- Fully closed 1-hour candles only, preventing look-ahead leakage.
- Fees, slippage, ATR stops, risk-based sizing, cooldowns, and daily limits.
- TRAIN / VALIDATION / FINAL TEST separation.

It tests exactly 256 multi-timeframe candidates.

Existing files required:

- `Data/btc_hourly_candles.csv`
- `Data/btc_5m_candles.csv`

Run:

```bash
python3 Testing/optimize_multitimeframe_1h_5m.py
```

Possible verdicts:

- `PAPER_TEST_CANDIDATE`
- `RESEARCH_ONLY`
- `NO_VALID_MULTITIMEFRAME_STRATEGY`

The working hourly paper-trading system is not modified.

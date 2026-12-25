# Phase 3B — Robust Five-Minute Optimizer

This package improves the five-minute research process without touching the
working hourly paper-trading system.

What it does:

1. Uses the existing `Data/btc_5m_candles.csv`.
2. Splits the history into:
   - 50% TRAIN
   - 25% VALIDATION
   - 25% FINAL TEST
3. Tests 128 strict, cost-aware strategy candidates.
4. Selects a candidate using TRAIN and VALIDATION only.
5. Evaluates the selected candidate once on the FINAL TEST.
6. Includes:
   - ADX trend-strength filter
   - EMA trend structure
   - breakout or pullback entry
   - volume confirmation
   - RSI and MACD confirmation
   - ATR volatility limits
   - risk-based position sizing
   - maximum three entries per day
   - cooldown after every trade
   - fees and slippage

Run:

```bash
python3 Testing/optimize_5m_strategy.py
```

The only result that matters for promotion is `FINAL TEST`.

`PAPER_TEST_CANDIDATE` means it may proceed to paper trading.
`RESEARCH_ONLY` means it must not be automated yet.

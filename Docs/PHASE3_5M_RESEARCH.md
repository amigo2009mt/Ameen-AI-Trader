# Phase 3A — Five-Minute Research

This package does not modify the hourly paper-trading system.

It:

1. Downloads 180 days of closed BTCUSDT 5-minute candles.
2. Runs a separate 5-minute research backtest.
3. Records every decision and trade.
4. Reports a development period and a separate holdout period.

Run:

```bash
python3 Backend/download_5m_history.py
python3 Testing/backtest_5m_research.py
```

Do not automate 5-minute paper trading until the HOLDOUT result is acceptable after fees and slippage.

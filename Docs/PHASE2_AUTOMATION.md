# Phase 2 — Live Market Data and Paper Monitoring

This package adds:

- Automatic download of closed BTCUSDT hourly candles.
- Safe CSV backup before each update.
- Automatic feature rebuilding.
- Monitoring of open paper short positions.
- Automatic closing at stop loss or take profit.
- One command that runs the whole pipeline.

Run manually:

```bash
python3 Backend/hourly_pipeline.py
```

No real orders are submitted. The system remains paper-trading only.

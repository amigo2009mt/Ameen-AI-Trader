# Phase 6 — Derivatives Data + Machine-Learning Lab

This phase adds information that was missing from the price-only strategies.

Historical features:

- Open interest and open-interest value.
- Top-trader account long/short ratio.
- Top-trader position long/short ratio.
- Global account long/short ratio.
- Taker buy/sell volume ratio.
- Funding rate.
- Price, return, volatility, candle, and volume features.

Data sources:

- Binance public daily USD-M futures metrics archives.
- Binance public funding-rate history API.
- Existing BTC 15-minute candle file.

Research protocol:

1. Download about two years of derivatives metrics.
2. Aggregate the native five-minute metrics to 15 minutes.
3. Merge derivatives and price data.
4. Train regularized logistic-regression models.
5. Use five chronological walk-forward development folds.
6. Leave the final 90 days untouched.
7. Include fees and slippage.
8. Do not open the final holdout unless a model is robust in development.

Commands:

```bash
python3 Backend/download_derivatives_history.py
python3 Testing/derivatives_ml_lab.py
```

Possible verdicts:

- `PAPER_TEST_CANDIDATE`
- `RESEARCH_ONLY`
- `NO_ROBUST_DERIVATIVES_MODEL`

No API key is required, and this package does not place real orders.

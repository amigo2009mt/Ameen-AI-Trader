# Phase 7 — V3 Meta-Training Dataset

This package uses the exact multi-agent and judge logic from the uploaded
`backtest_multi_agent_system_v3.py`, but does not overwrite the existing V3
backtest.

It evaluates every six-hour decision point and records:

- Every agent's signal, score, confidence, and state.
- The judge signal, confidence, agreement, regime, and risk.
- Existing V3 price/volume features.
- The future 6h, 12h, and 24h returns.
- Net BUY and SELL outcomes after fees and slippage.
- The best 24h action: BUY, SELL, or WAIT.
- Whether the judge's own 24h direction was profitable.
- Whether the judge's stop/target trade plan was profitable.
- Raw JSON for every agent and the final judge decision.

The future fields are labels only. They are not supplied to the agents.

Run:

```bash
python3 Testing/generate_v3_meta_dataset.py
```

Outputs:

- `Reports/v3_meta_training_dataset.csv`
- `Reports/v3_meta_training_summary.json`

The existing V3 files and paper-trading system are not changed.

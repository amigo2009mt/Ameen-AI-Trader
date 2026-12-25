# Phase 3D — Diagnose Why 512 Strategies Failed

This script does not optimize or change the strategy.

It reads:

`Reports/btc_5m_512_candidates.csv`

It counts exactly why the 512 strategies failed:

- too few train trades
- too few validation trades
- poor train profit factor
- poor validation profit factor
- excessive drawdown

It also prints the ten strongest near-misses.

Run:

```bash
python3 Testing/diagnose_512_optimizer.py
```

The output decides the next architecture change instead of guessing.

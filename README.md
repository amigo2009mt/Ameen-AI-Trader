# Ameen AI Trader

A learning project: ten small agents study the Bitcoin market, and a judge turns their opinions into one decision. It trades with paper money only.

## How a decision is made

1. **Ten agents** each check one thing: trend, RSI, MACD, volume, breakouts, support and resistance, candlesticks, volatility, risk and market regime.
2. **A judge** weighs their votes and explains the result: buy, sell or wait.
3. **A policy layer** can still block the trade.
4. **A paper account** records it. No real orders are sent.

The agents follow rules written in Python. They are not language models.

## What I found

- In the backtest of version 3, the system returned 0.6% while simply holding Bitcoin returned 110.8%.
- I tested 512 five-minute strategies. None passed the minimum rules.

So this is not a way to make money. It is where I practise splitting a decision between agents and testing it honestly.

## Built with

Python, scikit-learn and SQLite. I used AI-assisted coding.

## Folders

| Folder | What is inside |
|---|---|
| `AI` | The agents, the judge and the policy layer |
| `Backend` | Market data and the paper trading cycle |
| `Testing` | Backtests and strategy experiments |
| `Reports` | Saved results |
| `Docs` | Notes for each phase |

Not financial advice.

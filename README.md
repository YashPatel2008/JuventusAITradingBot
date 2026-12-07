<div align="center">

# ♦ JuventusAI

**An autonomous trading bot where the LLM can say no, but can never say yes on its own.**

Solo entry in the [Alpaca AI Trading Agents Hackathon](https://lablab.ai/ai-hackathons/alpaca-ai-trading-agents-hackathon) on lablab.ai · **24th of 3,600+ participants · Top 10 Builder**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Alpaca](https://img.shields.io/badge/Alpaca-paper%20%26%20live-FCD535?style=flat-square)
![Optuna](https://img.shields.io/badge/Optuna-tuned-2C5BB4?style=flat-square)
![Gemma 4](https://img.shields.io/badge/Gemma_4_31B-veto_filter-4285F4?style=flat-square&logo=google&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)

</div>

---

## Why it exists

LLMs are good at reading context and bad at being trusted with money. JuventusAI keeps those two things apart. A deterministic engine finds the trade and sizes it, and an LLM reviews it. The model can **veto** a trade, but it can never open one, change its size, or override a stop.

## How a trade happens

```mermaid
flowchart LR
    A[Market bars<br/>Alpaca / TickerBot] --> B[Indicators<br/>EMA 12·26·200, RSI, ATR, volume]
    B --> C[Candlestick<br/>pattern detection]
    B --> D{Chop filter<br/>ATR% · EMA spread}
    C --> E[Confluence score<br/>0 → 1]
    D -- trending --> E
    E -- "score ≥ threshold" --> F[Gemma 4 31B<br/>veto review]
    F -- "approve, confidence ≥ 0.7" --> G[Risk engine<br/>1.5% risk · ATR stop/target<br/>25% notional cap]
    G --> H[Alpaca order]
    F -- veto --> X[No trade]
```

1. **Signals.** `indicators.py` and `patterns.py` turn raw bars into EMAs, RSI, ATR, volume context and candlestick patterns.
2. **Regime.** `strategy.py` skips choppy markets (low ATR %, flat EMA spread) and only trades long when the trend regime agrees.
3. **Confluence.** `confluence_engine.py` combines every signal into one score between 0 and 1. Nothing happens below the buy threshold.
4. **AI veto.** `gemini_client.py` sends a compact market snapshot to Gemma 4 31B, which returns a bias and a confidence. Low confidence or a bearish read blocks the trade.
5. **Risk.** Position size comes from account equity and an ATR stop: 1.5% risk per trade, capped at 25% of notional, with slippage and commission modelled.
6. **Execution.** `execution_engine.py` places and manages orders through the Alpaca API, paper trading by default.

## Tuning and backtesting

`optimizer.py` runs an **Optuna** search over EMA lengths, RSI window, entry and exit thresholds, and stop multipliers. Every trial is scored by `backtester.py`, which accounts for slippage and commissions, so the parameters that go live are the ones that survived the backtest.

## Quick start

```bash
git clone https://github.com/YashPatel2008/JuventusAITradingBot.git
cd JuventusAITradingBot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your Alpaca + Gemini keys (paper trading is on by default)

python main.py --mode backtest --symbol SPY --timeframe 1h
python main.py --mode optimize
python main.py --mode live          # paper account unless you change ALPACA_PAPER
python main.py --mode export-data --output spy_history.csv
pytest
```

## Project layout

| File | Role |
|---|---|
| `main.py` | CLI entry point: backtest, optimize, live, export-data |
| `indicators.py` · `patterns.py` | Technical indicators and candlestick pattern detection |
| `strategy.py` | Regime filters, entry/exit rules, ATR stops, position sizing |
| `confluence_engine.py` | Combines signals into one score and asks the AI for a veto |
| `gemini_client.py` | Google GenAI client for the Gemma 4 31B review |
| `backtester.py` · `optimizer.py` | Backtesting and Optuna search |
| `execution_engine.py` · `alpaca_client.py` | Order placement and account state |
| `tests/` | pytest suite |

## Disclaimer

This is a research project, not financial advice. Run it on a paper account.

---

<sub>Built by <a href="https://yashpatel2008.github.io">Yash Patel</a> · CS + BBA @ University of Waterloo</sub>

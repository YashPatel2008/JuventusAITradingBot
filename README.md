# JuventusAITradingBot

An autonomous multi-agent options trading system built for the LabLab.ai Alpaca AI Trading Agents Hackathon.

## Motivation
Financial markets move faster than human analysis can keep up with, yet fully trusting generative AI models with execution introduces the risk of costly hallucinations. I built JuventusAITradingBot to demonstrate how separating research intelligence from execution logic—enforced by strict, deterministic risk controls—can harness autonomous agent reasoning while protecting against market volatility and unconstrained execution.

## What It Does
JuventusAITradingBot coordinates specialized AI agents to analyze market conditions, formulate options trading strategies, and execute orders through the Alpaca API. Rather than relying on a single prompt or continuous LLM loop, the system decouples market research from strategy execution and runs all orders through a hard-coded risk gate to validate trade parameters prior to submission.

## Key Features
* **Multi-Agent Architecture:** Utilizes specialized agents to split technical and sentiment research from execution decision-making.
* **Deterministic Risk Controls:** Implements a non-LLM risk gate layer to enforce position sizing, max loss thresholds, and prevent hallucinated trades.
* **Automated Options Execution:** Integrates directly with the Alpaca API to execute options contracts with structured exit rules using bracket orders.
* **Model Context Protocol (MCP):** Connects agent workflows and external financial data streams through structured, reproducible tool interfaces.

## Tech Stack
* **Language:** Python
* **Trading Infrastructure:** Alpaca API
* **Agent Architecture:** Model Context Protocol (MCP), Multi-Agent Framework
* **Data Streams:** WebSockets, Options & Market Data Feeds

import argparse
import asyncio
import logging
import os
from typing import Any

from alpaca.data.live import StockDataStream

from backtester import Backtester
from config import load_config
from execution_engine import ExecutionEngine
from optimizer import StrategyOptimizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    handlers=[logging.FileHandler("trading_bot.log", mode="a"), logging.StreamHandler()],
)
logger = logging.getLogger("trading_bot")


def run_backtest(data_path: str | None = None):
    if data_path is None:
        logger.warning("No data file supplied; using synthetic sample backtest data.")
        import pandas as pd

        base = pd.DataFrame(
            {
                "open": [100.0 + i * 0.4 for i in range(80)],
                "high": [101.0 + i * 0.45 for i in range(80)],
                "low": [99.0 + i * 0.35 for i in range(80)],
                "close": [100.5 + i * 0.42 for i in range(80)],
                "volume": [1200 + i * 10 for i in range(80)],
            }
        )
        result = Backtester(base).run()
    else:
        import pandas as pd

        result = Backtester(pd.read_csv(data_path)).run()

    logger.info("Backtest result: %s", result)
    return result


def run_optimize(data_path: str | None = None):
    import pandas as pd

    source = pd.read_csv(data_path) if data_path else pd.DataFrame(
        {
            "open": [100.0 + i * 0.4 for i in range(80)],
            "high": [101.0 + i * 0.45 for i in range(80)],
            "low": [99.0 + i * 0.35 for i in range(80)],
            "close": [100.5 + i * 0.42 for i in range(80)],
            "volume": [1200 + i * 10 for i in range(80)],
        }
    )
    optimizer = StrategyOptimizer(source)
    best = optimizer.optimize(n_trials=3)
    logger.info("Best parameters: %s", best)
    return best


async def live_loop(symbol: str = "NVDA"):
    config = load_config(".env")
    api_key = config["ALPACA_API_KEY"]
    secret_key = config["ALPACA_SECRET_KEY"]
    is_paper = bool(config.get("ALPACA_IS_PAPER", True))
    stream = StockDataStream(api_key, secret_key, paper=is_paper)
    engine = ExecutionEngine(".env")

    async def on_bar(bar):
        try:
            logger.info("Received bar for %s at %s", bar.symbol, bar.t)
            df = engine.client.get_latest_stock_bars(symbol, timeframe="1Min", limit=50)
            if not df:
                return
            import pandas as pd
            frame = pd.DataFrame(df)
            decision = engine.evaluate_signal(symbol, frame)
            logger.info("Decision for %s: %s", symbol, decision)
        except Exception as exc:  # pragma: no cover
            logger.exception("Error while processing live bar: %s", exc)

    stream.subscribe_bars(on_bar, symbol)
    await stream._run_forever()


def parse_args():
    parser = argparse.ArgumentParser(description="Autonomous Trading Bot")
    parser.add_argument("--mode", choices=["backtest", "optimize", "live"], default="backtest")
    parser.add_argument("--data", default=None)
    parser.add_argument("--symbol", default="NVDA")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "backtest":
        run_backtest(args.data)
    elif args.mode == "optimize":
        run_optimize(args.data)
    elif args.mode == "live":
        asyncio.run(live_loop(args.symbol))


if __name__ == "__main__":
    main()

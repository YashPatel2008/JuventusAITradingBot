from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd
from alpaca.data.live import StockDataStream

from alpaca_client import AlpacaClient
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


def run_backtest(data_path: Optional[str] = None, symbol: str = "SPY", timeframe: str = "1h"):
    config = load_config(".env")
    symbol = config.get("TRADE_SYMBOL", symbol)
    client = AlpacaClient(".env")
    starting_equity = float(client.get_equity())

    if data_path is None:
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=120)
        from tickerbot_client import TickerBotClient
        ticker_client = TickerBotClient(".env")
        interval = "1h" if timeframe in {"1h", "60m", "1H"} else "1d" if timeframe in {"1d", "1D"} else "1m"
        logger.warning("No local CSV supplied; fetching a larger-interval historical window for %s from TickerBot to reduce noise.", symbol)
        bars = ticker_client.get_historical_bars(symbol=symbol, start=start, end=end, interval=interval, limit=5000)
        if not bars:
            raise RuntimeError(f"No historical bars returned from TickerBot for {symbol}.")
        frame = pd.DataFrame(bars)
        frame = frame[["timestamp", "open", "high", "low", "close", "volume"]].dropna().reset_index(drop=True)
        result = Backtester(frame, starting_equity=starting_equity, account_client=client, config=config).run()
    else:
        result = Backtester(pd.read_csv(data_path), starting_equity=starting_equity, account_client=client, config=config).run()

    logger.info("Backtest result: %s", result)
    return result


def run_optimize(data_path: Optional[str] = None, symbol: str = "SPY", timeframe: str = "1m"):
    if data_path is None:
        config = load_config(".env")
        symbol = config.get("TRADE_SYMBOL", symbol)
        from tickerbot_client import TickerBotClient
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=7)
        logger.warning("No local CSV supplied; fetching a supported 1-minute historical window for %s from TickerBot for optimization.", symbol)
        ticker_client = TickerBotClient(".env")
        source = ticker_client.get_historical_dataframe(symbol=symbol, start=start, end=end, interval=timeframe, limit=5000)
    else:
        source = pd.read_csv(data_path)

    optimizer = StrategyOptimizer(source)
    best = optimizer.optimize(n_trials=3)
    logger.info("Best parameters: %s", best)
    return best


def export_historical_data(symbol: str = "SPY", output_path: str = "spy_history.csv", timeframe: str = "1h"):
    from tickerbot_client import TickerBotClient
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=120)
    ticker_client = TickerBotClient(".env")
    interval = "1h" if timeframe in {"1h", "60m", "1H"} else "1d" if timeframe in {"1d", "1D"} else "1m"
    frame = ticker_client.get_historical_dataframe(symbol=symbol, start=start, end=end, interval=interval, limit=5000)
    frame["timeframe"] = interval
    frame.to_csv(output_path, index=False)
    logger.info("Exported historical data to %s with timeframe=%s", output_path, interval)
    return output_path


async def live_loop():
    config = load_config(".env")
    api_key = config["ALPACA_API_KEY"]
    secret_key = config["ALPACA_SECRET_KEY"]
    engine = ExecutionEngine(".env")
    watchlist = config.get("WATCHLIST", [])
    if not watchlist:
        logger.error("No WATCHLIST configured in .env. Add WATCHLIST=SYM1,SYM2,...")
        return

    clock = engine.client.trading_client.get_clock()
    if not getattr(clock, "is_open", False):
        logger.info("Market is currently closed. Live loop is stopping without placing any orders.")
        return

    logger.info("Starting live loop for watchlist: %s", ", ".join(watchlist))
    stream = StockDataStream(api_key, secret_key)

    async def on_bar(bar):
        symbol = bar.symbol
        if symbol not in watchlist:
            return
        try:
            market_clock = engine.client.trading_client.get_clock()
            if not getattr(market_clock, "is_open", False):
                logger.info("Market closed during live loop. Stopping live stream.")
                await stream.stop()
                return

            logger.info("Received bar for %s at %s", symbol, bar.timestamp)
            df = engine.client.get_latest_stock_bars(symbol, timeframe="1Min", limit=250)
            if not df:
                return
            frame = pd.DataFrame(df)
            if engine.client.has_open_position(symbol):
                closed = engine.close_if_exit_signal(symbol, frame)
                if closed is not None:
                    logger.info("Closed position for %s: %s", symbol, closed)
                    return
            decision = engine.evaluate_signal(symbol, frame)
            logger.info("Decision for %s: %s", symbol, decision)
        except Exception as exc:  # pragma: no cover
            logger.exception("Error while processing live bar for %s: %s", symbol, exc)

    for symbol in watchlist:
        stream.subscribe_bars(on_bar, symbol)

    await stream._run_forever()


def parse_args():
    parser = argparse.ArgumentParser(description="Autonomous Trading Bot")
    parser.add_argument("--mode", choices=["backtest", "optimize", "live", "export-data"], default="backtest")
    parser.add_argument("--data", default=None)
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--output", default="spy_history.csv")
    parser.add_argument("--timeframe", default="1h")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "backtest":
        run_backtest(args.data, symbol=args.symbol, timeframe=args.timeframe)
    elif args.mode == "optimize":
        run_optimize(args.data, symbol=args.symbol, timeframe=args.timeframe)
    elif args.mode == "live":
        asyncio.run(live_loop())
    elif args.mode == "export-data":
        export_historical_data(symbol=args.symbol, output_path=args.output, timeframe=args.timeframe)


if __name__ == "__main__":
    main()

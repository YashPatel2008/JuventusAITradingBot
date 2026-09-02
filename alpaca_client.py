import logging
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, OptionBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, OrderStatus, OrderType, TimeInForce
from alpaca.trading.requests import (
    LimitOrderRequest,
    MarketOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)

from config import load_config

logger = logging.getLogger("trading_bot")


def _coerce_timeframe_minutes(timeframe: str) -> int:
    if timeframe.endswith("Min"):
        try:
            return int(timeframe[:-3])
        except ValueError:
            return 1
    if timeframe.endswith("Hour"):
        try:
            return int(timeframe[:-4]) * 60
        except ValueError:
            return 60
    return 1


def _to_timeframe(timeframe: str) -> TimeFrame:
    minutes = _coerce_timeframe_minutes(timeframe)
    if minutes <= 0:
        minutes = 1
    return TimeFrame(minutes, TimeFrameUnit.Minute)


def _bar_to_dict(bar: Any) -> Dict[str, Any]:
    if isinstance(bar, dict):
        return dict(bar)
    if hasattr(bar, "model_dump"):
        return bar.model_dump()
    if hasattr(bar, "dict"):
        return bar.dict()
    return {
        key: getattr(bar, key)
        for key in ["open", "high", "low", "close", "volume", "timestamp", "symbol", "trade_count", "vwap"]
        if hasattr(bar, key)
    }


class AlpacaClient:
    def __init__(self, config_path: str = ".env"):
        self.config = load_config(config_path)
        self.api_key = self.config["ALPACA_API_KEY"]
        self.secret_key = self.config["ALPACA_SECRET_KEY"]
        self.is_paper = bool(self.config.get("ALPACA_IS_PAPER", True))
        self.trading_client = TradingClient(self.api_key, self.secret_key, paper=self.is_paper)
        self.stock_client = StockHistoricalDataClient(self.api_key, self.secret_key)
        self.option_client = OptionHistoricalDataClient(self.api_key, self.secret_key)

    def get_account(self) -> Dict[str, Any]:
        return self.trading_client.get_account()

    def get_buying_power(self) -> float:
        account = self.get_account()
        return float(getattr(account, "buying_power", 0.0) or 0.0)

    def get_equity(self) -> float:
        account = self.get_account()
        return float(getattr(account, "equity", 0.0) or 0.0)

    def get_positions(self) -> List[Dict[str, Any]]:
        try:
            positions = self.trading_client.get_all_positions()
            return [p._asdict() if hasattr(p, "_asdict") else dict(p) for p in positions]
        except Exception:
            return []

    def get_position(self, symbol: str) -> Optional[Dict[str, Any]]:
        positions = self.get_positions()
        for pos in positions:
            if str(pos.get("symbol", "")).upper() == symbol.upper():
                return pos
        return None

    def get_latest_stock_bars(self, symbol: str, timeframe: str = "1Min", limit: int = 100) -> List[Dict[str, Any]]:
        clock = self.trading_client.get_clock()
        safe_end = clock.timestamp.astimezone(timezone.utc) - timedelta(days=1)
        request = StockBarsRequest(
            symbol_or_symbols=[symbol],
            timeframe=_to_timeframe(timeframe),
            start=safe_end - timedelta(days=7),
            end=safe_end,
            limit=limit,
        )
        bars = self.stock_client.get_stock_bars(request)
        entries = bars[symbol]
        return [
            {
                "open": float(_bar_to_dict(bar)["open"]),
                "high": float(_bar_to_dict(bar)["high"]),
                "low": float(_bar_to_dict(bar)["low"]),
                "close": float(_bar_to_dict(bar)["close"]),
                "volume": float(_bar_to_dict(bar)["volume"]),
                "timestamp": _bar_to_dict(bar).get("timestamp"),
            }
            for bar in entries
        ]

    def get_historical_stock_bars(
        self,
        symbol: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        timeframe: str = "1Min",
        limit: int = 5000,
    ) -> List[Dict[str, Any]]:
        clock = self.trading_client.get_clock()
        server_now = clock.timestamp.astimezone(timezone.utc)
        safe_end = server_now - timedelta(days=1)

        if end is not None:
            end = min(end, safe_end)
        else:
            end = safe_end

        if start is None:
            start = end - timedelta(days=30)
        elif start >= end:
            start = end - timedelta(days=1)

        tf = _to_timeframe(timeframe)

        request = StockBarsRequest(
            symbol_or_symbols=[symbol],
            timeframe=tf,
            start=start,
            end=end,
            limit=limit,
        )
        bars = self.stock_client.get_stock_bars(request)
        entries = bars[symbol]
        return [
            {
                "open": float(_bar_to_dict(bar)["open"]),
                "high": float(_bar_to_dict(bar)["high"]),
                "low": float(_bar_to_dict(bar)["low"]),
                "close": float(_bar_to_dict(bar)["close"]),
                "volume": float(_bar_to_dict(bar)["volume"]),
                "timestamp": _bar_to_dict(bar).get("timestamp"),
            }
            for bar in entries
        ]

    def export_stock_bars_to_csv(
        self,
        symbol: str,
        output_path: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        timeframe: str = "1Min",
        limit: int = 5000,
    ) -> str:
        clock = self.trading_client.get_clock()
        server_now = clock.timestamp.astimezone(timezone.utc)
        safe_end = server_now - timedelta(days=1)

        if end is None:
            end = safe_end
        else:
            end = min(end, safe_end)

        if start is None:
            start = end - timedelta(days=30)

        bars = self.get_historical_stock_bars(symbol=symbol, start=start, end=end, timeframe=timeframe, limit=limit)
        if not bars:
            raise ValueError(f"No historical bars returned for {symbol}.")

        frame = pd.DataFrame(bars)
        if "timestamp" in frame.columns:
            frame["timestamp"] = pd.to_datetime(frame["timestamp"])

        desired_columns = ["timestamp", "open", "high", "low", "close", "volume"]
        for col in desired_columns:
            if col not in frame.columns:
                raise ValueError(f"Historical bars for {symbol} are missing required column: {col}")

        frame = frame[desired_columns].sort_values("timestamp").reset_index(drop=True)
        frame.to_csv(output_path, index=False)
        logger.info("Saved %s historical bars for %s to %s", len(frame), symbol, output_path)
        return output_path

    def get_latest_option_bars(self, symbol: str, expiration: str, strike: float, option_type: str, timeframe: str = "1Min", limit: int = 50):
        tf = _to_timeframe(timeframe)
        req = OptionBarsRequest(
            symbol_or_symbols=[symbol],
            timeframe=tf,
            limit=limit,
            start=None,
            end=None,
        )
        return self.option_client.get_option_bars(req)

    def place_limit_order(self, symbol: str, side: str, qty: int, limit_price: float) -> Dict[str, Any]:
        request = LimitOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL,
            type=OrderType.LIMIT,
            time_in_force=TimeInForce.GTC,
            limit_price=limit_price,
        )
        return self.trading_client.submit_order(order_data=request)

    def place_market_order(self, symbol: str, side: str, qty: int) -> Dict[str, Any]:
        request = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL,
            type=OrderType.MARKET,
            time_in_force=TimeInForce.IOC,
        )
        return self.trading_client.submit_order(order_data=request)

    def place_bracket_order(self, symbol: str, side: str, qty: int, entry_price: float, stop_loss: float, take_profit: float) -> Dict[str, Any]:
        req = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL,
            type=OrderType.MARKET,
            time_in_force=TimeInForce.IOC,
            take_profit=TakeProfitRequest(limit_price=take_profit),
            stop_loss=StopLossRequest(stop_price=stop_loss, limit_price=stop_loss),
        )
        return self.trading_client.submit_order(order_data=req)

    def close_position(self, symbol: str) -> Dict[str, Any]:
        try:
            return self.trading_client.close_position(symbol)
        except Exception as exc:  # pragma: no cover
            logger.exception("Error closing position for %s: %s", symbol, exc)
            return {"error": str(exc)}

    def get_position_qty(self, symbol: str) -> float:
        pos = self.get_position(symbol)
        if not pos:
            return 0.0
        return float(pos.get("qty", 0.0) or 0.0)

    def has_open_position(self, symbol: str) -> bool:
        return self.get_position_qty(symbol) != 0.0

    def wait_for_market_open(self) -> bool:
        try:
            clock = self.trading_client.get_clock()
            return bool(getattr(clock, "is_open", False))
        except Exception:
            return False

    def rate_limit_sleep(self) -> None:
        time.sleep(0.5)

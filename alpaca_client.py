import logging
import os
import time
from typing import Any, Dict, List, Optional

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
        tf = TimeFrame.from_duration(int(timeframe.rstrip("Min" or "Min")), TimeFrameUnit.Minute) if timeframe.endswith("Min") else TimeFrame.Minute
        request = StockBarsRequest(symbol_or_symbols=[symbol], timeframe=tf, limit=limit)
        bars = self.stock_client.get_stock_bars(request)
        entries = bars[symbol]
        return [
            {
                "open": float(bar.o),
                "high": float(bar.h),
                "low": float(bar.l),
                "close": float(bar.c),
                "volume": float(bar.v),
                "timestamp": getattr(bar, "t", None),
            }
            for bar in entries
        ]

    def get_latest_option_bars(self, symbol: str, expiration: str, strike: float, option_type: str, timeframe: str = "1Min", limit: int = 50):
        tf = TimeFrame.Minute
        if timeframe.endswith("Min"):
            try:
                minutes = int(timeframe.rstrip("Min"))
                tf = TimeFrame.from_duration(minutes, TimeFrameUnit.Minute)
            except Exception:
                tf = TimeFrame.Minute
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

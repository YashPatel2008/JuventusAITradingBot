import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from config import load_config

logger = logging.getLogger("trading_bot")


class TickerBotClient:
    BASE_URL = "https://api.tickerbot.io/v2"

    def __init__(self, config_path: str = ".env"):
        self.config = load_config(config_path)
        self.api_key = self.config.get("TICKERBOT_API_KEY") or ""
        if not self.api_key:
            raise ValueError("TICKERBOT_API_KEY is missing from the environment configuration.")
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
        })

    def _as_iso(self, value: Optional[datetime]) -> Optional[str]:
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")

    def get_historical_bars(
        self,
        symbol: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        interval: str = "1m",
        limit: int = 5000,
    ) -> List[Dict[str, Any]]:
        params = {
            "tickers": symbol.upper(),
            "columns": "open,high,low,close,volume",
            "interval": interval,
            "limit": limit,
        }
        if start is not None:
            iso_start = self._as_iso(start)
            if iso_start:
                params["from"] = iso_start
        if end is not None:
            iso_end = self._as_iso(end)
            if iso_end:
                params["to"] = iso_end

        response = self.session.get(f"{self.BASE_URL}/series", params=params, timeout=30)
        if response.status_code != 200:
            raise RuntimeError(f"TickerBot request failed {response.status_code}: {response.text}")

        payload = response.json()
        series = payload.get("series", {}).get(symbol.upper(), [])
        rows: List[Dict[str, Any]] = []
        for row in series:
            ts = row.get("t")
            if ts is None:
                continue
            rows.append(
                {
                    "timestamp": ts,
                    "open": float(row.get("open", 0.0) or 0.0),
                    "high": float(row.get("high", 0.0) or 0.0),
                    "low": float(row.get("low", 0.0) or 0.0),
                    "close": float(row.get("close", 0.0) or 0.0),
                    "volume": float(row.get("volume", 0.0) or 0.0),
                }
            )
        return sorted(rows, key=lambda item: item["timestamp"])

    def get_historical_dataframe(
        self,
        symbol: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        interval: str = "1m",
        limit: int = 5000,
    ) -> pd.DataFrame:
        bars = self.get_historical_bars(symbol=symbol, start=start, end=end, interval=interval, limit=limit)
        if not bars:
            raise ValueError(f"No TickerBot bars returned for {symbol}.")

        frame = pd.DataFrame(bars)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        frame["timeframe"] = interval
        columns = ["timestamp", "open", "high", "low", "close", "volume", "timeframe"]
        return frame[columns].dropna().reset_index(drop=True)

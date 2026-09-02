import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd

from confluence_engine import score_confluence
from indicators import compute_indicators


@dataclass
class BacktestResult:
    total_return: float
    sharpe_ratio: float
    profit_factor: float
    win_rate: float
    max_drawdown: float
    trades: int


class Backtester:
    def __init__(self, data: List[Dict[str, Any]] | pd.DataFrame, starting_equity: Optional[float] = None, account_client: Optional[Any] = None):
        self.data = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        self.account_client = account_client
        if starting_equity is not None:
            self.starting_equity = float(starting_equity)
        elif account_client is not None:
            try:
                self.starting_equity = float(account_client.get_equity())
            except Exception:
                self.starting_equity = 10000.0
        else:
            self.starting_equity = 10000.0

        if not math.isfinite(self.starting_equity) or self.starting_equity <= 0:
            self.starting_equity = 10000.0

    def run(self) -> BacktestResult:
        if self.data.empty:
            return BacktestResult(0.0, 0.0, 0.0, 0.0, 0.0, 0)

        processed = compute_indicators(self.data)
        if processed.empty:
            return BacktestResult(0.0, 0.0, 0.0, 0.0, 0.0, 0)

        starting_equity = max(float(self.starting_equity), 1e-9)
        position = 0.0
        position_entry: Optional[float] = None
        pnl_history: List[float] = []
        trades = 0
        wins = 0
        gross_profit = 0.0
        gross_loss = 0.0

        for i in range(1, len(processed)):
            score = score_confluence(processed.iloc[: i + 1])
            current_price = float(processed.iloc[i]["close"])

            if score >= 0.72 and position == 0:
                position = 1.0
                position_entry = current_price
                trades += 1
            elif score <= 0.5 and position == 1 and position_entry is not None:
                pnl = (current_price - position_entry) * 1.0
                pnl_history.append(pnl)
                if pnl > 0:
                    wins += 1
                    gross_profit += pnl
                else:
                    gross_loss += abs(pnl)
                position = 0.0
                position_entry = None

        if position == 1 and position_entry is not None:
            final_pnl = (float(processed.iloc[-1]["close"]) - position_entry) * 1.0
            pnl_history.append(final_pnl)
            if final_pnl > 0:
                wins += 1
                gross_profit += final_pnl
            else:
                gross_loss += abs(final_pnl)

        total_return = sum(pnl_history)
        total_return_pct = (total_return / starting_equity) * 100.0
        win_rate = (wins / max(trades, 1)) if trades else 0.0
        profit_factor = gross_profit / max(gross_loss, 1e-6)
        trade_returns = pd.Series([pnl / starting_equity for pnl in pnl_history]) if pnl_history else pd.Series(dtype=float)
        mean_return = trade_returns.mean() if not trade_returns.empty else 0.0
        std_return = trade_returns.std(ddof=0) if not trade_returns.empty else 0.0
        sharpe_ratio = (mean_return / std_return) if std_return > 0 else 0.0
        if not math.isfinite(sharpe_ratio):
            sharpe_ratio = 0.0

        peak = starting_equity
        max_drawdown = 0.0
        running_balance = starting_equity
        for pnl in pnl_history:
            running_balance += pnl
            if running_balance > peak:
                peak = running_balance
            drawdown = ((peak - running_balance) / peak) if peak > 0 else 0.0
            max_drawdown = max(max_drawdown, drawdown)

        return BacktestResult(
            total_return=total_return_pct,
            sharpe_ratio=float(sharpe_ratio),
            profit_factor=float(profit_factor),
            win_rate=float(win_rate),
            max_drawdown=float(max_drawdown),
            trades=int(trades),
        )

import math
from dataclasses import dataclass
from typing import Any, Dict, List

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
    def __init__(self, data: List[Dict[str, Any]] | pd.DataFrame):
        self.data = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)

    def run(self) -> BacktestResult:
        if self.data.empty:
            return BacktestResult(0.0, 0.0, 0.0, 0.0, 0.0, 0)

        processed = compute_indicators(self.data)
        if processed.empty:
            return BacktestResult(0.0, 0.0, 0.0, 0.0, 0.0, 0)

        equity = 10000.0
        position = 0.0
        pnl_history: List[float] = []
        trades = 0
        wins = 0
        gross_profit = 0.0
        gross_loss = 0.0

        for i in range(1, len(processed)):
            score = score_confluence(processed.iloc[: i + 1])
            current_price = float(processed.iloc[i]["close"])
            prev_price = float(processed.iloc[i - 1]["close"])

            if score >= 0.72 and position == 0:
                position = 1.0
                entry = current_price
                trades += 1
            elif score <= 0.5 and position == 1:
                pnl = (current_price - entry) * 1.0
                pnl_history.append(pnl)
                if pnl > 0:
                    wins += 1
                    gross_profit += pnl
                else:
                    gross_loss += abs(pnl)
                position = 0.0

        if position == 1:
            final_pnl = (float(processed.iloc[-1]["close"]) - float(processed.iloc[0]["close"])) * 1.0
            pnl_history.append(final_pnl)
            if final_pnl > 0:
                wins += 1
                gross_profit += final_pnl
            else:
                gross_loss += abs(final_pnl)

        total_return = sum(pnl_history)
        total_return_pct = (total_return / 10000.0) * 100.0
        win_rate = (wins / max(trades, 1)) if trades else 0.0
        profit_factor = gross_profit / max(gross_loss, 1e-6)
        returns = pd.Series(pnl_history)
        mean_return = returns.mean() if not returns.empty else 0.0
        std_return = returns.std(ddof=0) if not returns.empty else 0.0
        sharpe_ratio = (mean_return / std_return) if std_return > 0 else 0.0

        peak = 10000.0
        max_drawdown = 0.0
        running_balance = 10000.0
        for value in pnl_history:
            running_balance += value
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

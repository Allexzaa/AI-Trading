"""
Backtesting Engine
Replays historical tick data and simulates trading with the same feature builder,
model, and signal engine used in live trading.
Calculates performance metrics: PnL, win rate, drawdown, Sharpe ratio.
"""

import pandas as pd
import numpy as np
import time
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from tick_buffer import Tick, TickBuffer
from feature_builder import FeatureBuilder
from model_engine import ModelEngine, PredictionSignal
from signal_engine import SignalEngine, TradingSignal, OrderAction

logger = logging.getLogger(__name__)


@dataclass
class Trade:
    """Backtest trade record"""
    entry_time: float
    exit_time: float
    entry_price: float
    exit_price: float
    quantity: int
    side: str  # "LONG" or "SHORT"
    pnl: float
    commission: float
    net_pnl: float
    duration_seconds: float


@dataclass
class BacktestResults:
    """Backtesting results and performance metrics"""
    # Basic metrics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0

    # PnL metrics
    total_pnl: float = 0.0
    total_commission: float = 0.0
    net_pnl: float = 0.0
    avg_pnl_per_trade: float = 0.0
    max_win: float = 0.0
    max_loss: float = 0.0

    # Risk metrics
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0

    # Position metrics
    avg_holding_time: float = 0.0
    max_position: int = 0

    # Other
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    duration_seconds: float = 0.0
    initial_capital: float = 100000.0
    final_capital: float = 100000.0
    return_pct: float = 0.0

    # Detailed records
    trades: List[Trade] = field(default_factory=list)
    equity_curve: List[float] = field(default_factory=list)
    timestamps: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (excluding detailed records)"""
        return {
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'win_rate': self.win_rate,
            'total_pnl': self.total_pnl,
            'total_commission': self.total_commission,
            'net_pnl': self.net_pnl,
            'avg_pnl_per_trade': self.avg_pnl_per_trade,
            'max_win': self.max_win,
            'max_loss': self.max_loss,
            'max_drawdown': self.max_drawdown,
            'max_drawdown_pct': self.max_drawdown_pct,
            'sharpe_ratio': self.sharpe_ratio,
            'sortino_ratio': self.sortino_ratio,
            'avg_holding_time': self.avg_holding_time,
            'start_time': self.start_time,
            'end_time': self.end_time,
            'duration_seconds': self.duration_seconds,
            'initial_capital': self.initial_capital,
            'final_capital': self.final_capital,
            'return_pct': self.return_pct
        }


class Backtester:
    """
    Backtesting engine that replays historical tick data.
    Uses the same components as live trading for consistency.
    """

    def __init__(self,
                 tick_buffer: TickBuffer,
                 feature_builder: FeatureBuilder,
                 model_engine: ModelEngine,
                 signal_engine: SignalEngine,
                 initial_capital: float = 100000.0,
                 commission_per_contract: float = 2.50,
                 slippage_ticks: int = 1):
        """
        Initialize backtester

        Args:
            tick_buffer: Tick buffer for data
            feature_builder: Feature builder
            model_engine: ML model engine
            signal_engine: Signal engine
            initial_capital: Starting capital
            commission_per_contract: Commission per contract
            slippage_ticks: Slippage in ticks
        """
        self.tick_buffer = tick_buffer
        self.feature_builder = feature_builder
        self.model_engine = model_engine
        self.signal_engine = signal_engine

        self.initial_capital = initial_capital
        self.commission_per_contract = commission_per_contract
        self.slippage_ticks = slippage_ticks

        # State
        self.current_capital = initial_capital
        self.results = BacktestResults(initial_capital=initial_capital)

        logger.info(f"Backtester initialized with ${initial_capital:.2f}")

    def load_tick_data(self, data_path: str, symbol: str) -> List[Tick]:
        """
        Load tick data from CSV or Parquet file.

        Expected columns: timestamp, bid, ask, bid_size, ask_size, last_price, last_size

        Args:
            data_path: Path to data file
            symbol: Symbol name

        Returns:
            List of Tick objects
        """
        logger.info(f"Loading tick data from: {data_path}")

        try:
            # Try to load as CSV first
            if data_path.endswith('.csv'):
                df = pd.read_csv(data_path)
            elif data_path.endswith('.parquet'):
                df = pd.read_parquet(data_path)
            else:
                raise ValueError(f"Unsupported file format: {data_path}")

            logger.info(f"Loaded {len(df)} rows from {data_path}")

            # Convert to Tick objects
            ticks = []
            for idx, row in df.iterrows():
                tick = Tick(
                    symbol=symbol,
                    timestamp=row['timestamp'],
                    bid=row['bid'],
                    ask=row['ask'],
                    bid_size=row['bid_size'],
                    ask_size=row['ask_size'],
                    last_price=row['last_price'],
                    last_size=row['last_size']
                )
                ticks.append(tick)

            logger.info(f"Converted to {len(ticks)} Tick objects")
            return ticks

        except Exception as e:
            logger.error(f"Error loading tick data: {e}", exc_info=True)
            raise

    def run(self, ticks: List[Tick]) -> BacktestResults:
        """
        Run backtest on tick data.

        Args:
            ticks: List of historical ticks

        Returns:
            BacktestResults with performance metrics
        """
        logger.info(f"Starting backtest with {len(ticks)} ticks")

        self.results = BacktestResults(initial_capital=self.initial_capital)
        self.results.start_time = ticks[0].timestamp if ticks else None
        self.results.end_time = ticks[-1].timestamp if ticks else None

        self.current_capital = self.initial_capital

        # Reset components
        self.tick_buffer.clear()
        self.signal_engine.reset_position()

        # Process each tick
        for i, tick in enumerate(ticks):
            self._process_tick(tick)

            # Log progress
            if i % 10000 == 0:
                logger.info(f"Processed {i}/{len(ticks)} ticks "
                           f"(PnL: ${self.signal_engine.daily_pnl:.2f})")

        # Close any open position at end
        if not self.signal_engine.position.is_flat():
            logger.info("Closing open position at end of backtest")
            self._close_position(ticks[-1].last_price)

        # Calculate final metrics
        self._calculate_metrics()

        logger.info(f"Backtest complete. Net PnL: ${self.results.net_pnl:.2f}, "
                   f"Win Rate: {self.results.win_rate:.2%}, "
                   f"Sharpe: {self.results.sharpe_ratio:.2f}")

        return self.results

    def _process_tick(self, tick: Tick) -> None:
        """
        Process a single tick through the trading pipeline.

        Args:
            tick: Tick to process
        """
        # Add tick to buffer
        self.tick_buffer.add_tick(tick)

        # Build features
        features = self.feature_builder.build_features()
        if features is None:
            return  # Not enough data yet

        # Get model prediction
        try:
            prediction = self.model_engine.predict(features)
        except Exception as e:
            logger.error(f"Model prediction error: {e}")
            return

        # Generate signal
        signal = self.signal_engine.generate_signal(
            prediction=prediction,
            current_price=tick.last_price,
            spread_bps=tick.spread_bps,
            volatility=self.feature_builder._compute_volatility_features()[0] if hasattr(self.feature_builder, '_compute_volatility_features') else 0.0
        )

        # Execute signal if generated
        if signal:
            self._execute_signal(signal, tick)

        # Track equity
        self.results.equity_curve.append(self.current_capital + self.signal_engine.position.unrealized_pnl)
        self.results.timestamps.append(tick.timestamp)

    def _execute_signal(self, signal: TradingSignal, tick: Tick) -> None:
        """
        Execute a trading signal in backtest.

        Args:
            signal: Trading signal
            tick: Current tick
        """
        # Simulate fill with slippage
        if signal.action == OrderAction.BUY:
            fill_price = tick.ask + self.slippage_ticks
            self.signal_engine.on_trade_executed(
                action=OrderAction.BUY,
                quantity=signal.quantity,
                fill_price=fill_price
            )
            self.current_capital -= self.commission_per_contract

        elif signal.action == OrderAction.SELL:
            fill_price = tick.bid - self.slippage_ticks
            self.signal_engine.on_trade_executed(
                action=OrderAction.SELL,
                quantity=signal.quantity,
                fill_price=fill_price
            )
            self.current_capital -= self.commission_per_contract

        elif signal.action == OrderAction.CLOSE_LONG:
            fill_price = tick.bid - self.slippage_ticks
            pnl = self._calculate_position_pnl(fill_price)
            self._record_trade(tick.timestamp, fill_price, pnl, "LONG")

            self.signal_engine.on_trade_executed(
                action=OrderAction.CLOSE_LONG,
                quantity=signal.quantity,
                fill_price=fill_price
            )
            self.current_capital += pnl - self.commission_per_contract

        elif signal.action == OrderAction.CLOSE_SHORT:
            fill_price = tick.ask + self.slippage_ticks
            pnl = self._calculate_position_pnl(fill_price)
            self._record_trade(tick.timestamp, fill_price, pnl, "SHORT")

            self.signal_engine.on_trade_executed(
                action=OrderAction.CLOSE_SHORT,
                quantity=signal.quantity,
                fill_price=fill_price
            )
            self.current_capital += pnl - self.commission_per_contract

    def _close_position(self, exit_price: float) -> None:
        """Close any open position at given price"""
        if self.signal_engine.position.is_flat():
            return

        position = self.signal_engine.position
        pnl = self._calculate_position_pnl(exit_price)

        side = "LONG" if position.is_long() else "SHORT"
        self._record_trade(time.time(), exit_price, pnl, side)

        self.current_capital += pnl - self.commission_per_contract
        self.signal_engine.reset_position()

    def _calculate_position_pnl(self, exit_price: float) -> float:
        """Calculate PnL for current position"""
        position = self.signal_engine.position

        if position.is_long():
            return (exit_price - position.entry_price) * position.quantity
        elif position.is_short():
            return (position.entry_price - exit_price) * abs(position.quantity)
        else:
            return 0.0

    def _record_trade(self, exit_time: float, exit_price: float, pnl: float, side: str) -> None:
        """Record a completed trade"""
        position = self.signal_engine.position

        trade = Trade(
            entry_time=position.entry_time,
            exit_time=exit_time,
            entry_price=position.entry_price,
            exit_price=exit_price,
            quantity=abs(position.quantity),
            side=side,
            pnl=pnl,
            commission=self.commission_per_contract,
            net_pnl=pnl - self.commission_per_contract,
            duration_seconds=exit_time - position.entry_time
        )

        self.results.trades.append(trade)

    def _calculate_metrics(self) -> None:
        """Calculate all performance metrics"""
        if not self.results.trades:
            logger.warning("No trades to calculate metrics")
            return

        trades = self.results.trades

        # Basic metrics
        self.results.total_trades = len(trades)
        self.results.winning_trades = sum(1 for t in trades if t.net_pnl > 0)
        self.results.losing_trades = sum(1 for t in trades if t.net_pnl < 0)
        self.results.win_rate = self.results.winning_trades / self.results.total_trades if self.results.total_trades > 0 else 0.0

        # PnL metrics
        self.results.total_pnl = sum(t.pnl for t in trades)
        self.results.total_commission = sum(t.commission for t in trades)
        self.results.net_pnl = sum(t.net_pnl for t in trades)
        self.results.avg_pnl_per_trade = self.results.net_pnl / self.results.total_trades
        self.results.max_win = max(t.net_pnl for t in trades)
        self.results.max_loss = min(t.net_pnl for t in trades)

        # Capital metrics
        self.results.final_capital = self.initial_capital + self.results.net_pnl
        self.results.return_pct = (self.results.net_pnl / self.initial_capital) * 100

        # Calculate drawdown
        if self.results.equity_curve:
            equity = np.array(self.results.equity_curve)
            running_max = np.maximum.accumulate(equity)
            drawdown = running_max - equity
            self.results.max_drawdown = np.max(drawdown)
            self.results.max_drawdown_pct = (self.results.max_drawdown / np.max(running_max)) * 100

        # Calculate Sharpe ratio
        if len(trades) > 1:
            returns = [t.net_pnl / self.initial_capital for t in trades]
            mean_return = np.mean(returns)
            std_return = np.std(returns)
            if std_return > 0:
                self.results.sharpe_ratio = (mean_return / std_return) * np.sqrt(252)  # Annualized

        # Calculate Sortino ratio (using only negative returns)
        if len(trades) > 1:
            returns = [t.net_pnl / self.initial_capital for t in trades]
            mean_return = np.mean(returns)
            negative_returns = [r for r in returns if r < 0]
            if negative_returns:
                downside_std = np.std(negative_returns)
                if downside_std > 0:
                    self.results.sortino_ratio = (mean_return / downside_std) * np.sqrt(252)

        # Average holding time
        self.results.avg_holding_time = np.mean([t.duration_seconds for t in trades])

        # Duration
        if self.results.start_time and self.results.end_time:
            self.results.duration_seconds = self.results.end_time - self.results.start_time

    def print_summary(self) -> None:
        """Print backtest summary"""
        print("\n" + "="*60)
        print("BACKTEST RESULTS")
        print("="*60)
        print(f"Total Trades:        {self.results.total_trades}")
        print(f"Winning Trades:      {self.results.winning_trades}")
        print(f"Losing Trades:       {self.results.losing_trades}")
        print(f"Win Rate:            {self.results.win_rate:.2%}")
        print(f"\nNet PnL:             ${self.results.net_pnl:,.2f}")
        print(f"Total Commission:    ${self.results.total_commission:,.2f}")
        print(f"Avg PnL/Trade:       ${self.results.avg_pnl_per_trade:,.2f}")
        print(f"Max Win:             ${self.results.max_win:,.2f}")
        print(f"Max Loss:            ${self.results.max_loss:,.2f}")
        print(f"\nInitial Capital:     ${self.results.initial_capital:,.2f}")
        print(f"Final Capital:       ${self.results.final_capital:,.2f}")
        print(f"Return:              {self.results.return_pct:.2f}%")
        print(f"\nMax Drawdown:        ${self.results.max_drawdown:,.2f} ({self.results.max_drawdown_pct:.2f}%)")
        print(f"Sharpe Ratio:        {self.results.sharpe_ratio:.2f}")
        print(f"Sortino Ratio:       {self.results.sortino_ratio:.2f}")
        print(f"\nAvg Holding Time:    {self.results.avg_holding_time:.1f} seconds")
        print("="*60 + "\n")

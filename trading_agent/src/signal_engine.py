"""
Signal Generation Engine
Converts ML model predictions into actionable trading signals with risk management.
Implements safeguards: cooldowns, max trades, loss limits, volatility filters.
"""

import time
import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from enum import Enum
from collections import deque

from model_engine import ModelPrediction, PredictionSignal

logger = logging.getLogger(__name__)


class OrderAction(Enum):
    """Order action enumeration"""
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    CLOSE_LONG = "CLOSE_LONG"
    CLOSE_SHORT = "CLOSE_SHORT"


@dataclass
class TradingSignal:
    """Trading signal with metadata"""
    action: OrderAction
    symbol: str
    quantity: int
    confidence: float
    timestamp: float
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'action': self.action.value,
            'symbol': self.symbol,
            'quantity': self.quantity,
            'confidence': self.confidence,
            'timestamp': self.timestamp,
            'reason': self.reason,
            'metadata': self.metadata
        }


@dataclass
class Position:
    """Current position state"""
    symbol: str
    quantity: int = 0  # Positive = long, negative = short
    entry_price: float = 0.0
    entry_time: float = 0.0
    unrealized_pnl: float = 0.0

    def is_long(self) -> bool:
        return self.quantity > 0

    def is_short(self) -> bool:
        return self.quantity < 0

    def is_flat(self) -> bool:
        return self.quantity == 0


class SignalEngine:
    """
    Trading signal generation engine with comprehensive risk management.
    Converts model predictions to trading signals while enforcing risk limits.
    """

    def __init__(self,
                 symbol: str,
                 max_position_size: int = 1,
                 max_trades_per_minute: int = 10,
                 max_daily_loss: float = 1000.0,
                 max_daily_trades: int = 100,
                 cooldown_after_trade: int = 5,
                 volatility_threshold: float = 0.05,
                 max_spread_bps: float = 10.0):
        """
        Initialize signal engine

        Args:
            symbol: Trading symbol
            max_position_size: Maximum position size (contracts)
            max_trades_per_minute: Maximum trades per minute
            max_daily_loss: Maximum daily loss limit
            max_daily_trades: Maximum trades per day
            cooldown_after_trade: Cooldown period after trade (seconds)
            volatility_threshold: Maximum volatility threshold
            max_spread_bps: Maximum spread in basis points
        """
        self.symbol = symbol
        self.max_position_size = max_position_size
        self.max_trades_per_minute = max_trades_per_minute
        self.max_daily_loss = max_daily_loss
        self.max_daily_trades = max_daily_trades
        self.cooldown_after_trade = cooldown_after_trade
        self.volatility_threshold = volatility_threshold
        self.max_spread_bps = max_spread_bps

        # Position tracking
        self.position = Position(symbol=symbol)

        # Trade tracking
        self.trade_times: deque = deque(maxlen=1000)
        self.last_trade_time: float = 0.0
        self.daily_pnl: float = 0.0
        self.daily_trades: int = 0
        self.total_trades: int = 0

        # Signal tracking
        self.last_signal: Optional[TradingSignal] = None
        self.signals_generated: int = 0
        self.signals_blocked: int = 0

        # Reset daily counters at start of new day
        self.last_reset_date = time.strftime("%Y-%m-%d")

        logger.info(f"SignalEngine initialized for {symbol}")

    def generate_signal(self,
                       prediction: ModelPrediction,
                       current_price: float,
                       spread_bps: float,
                       volatility: float) -> Optional[TradingSignal]:
        """
        Generate trading signal from model prediction with risk checks.

        Args:
            prediction: Model prediction
            current_price: Current market price
            spread_bps: Current spread in basis points
            volatility: Current market volatility

        Returns:
            TradingSignal if valid, None if blocked by risk checks
        """
        # Check if new day - reset daily counters
        self._check_daily_reset()

        # Update unrealized PnL
        if not self.position.is_flat():
            self._update_unrealized_pnl(current_price)

        # Run pre-trade risk checks
        risk_check = self._run_risk_checks(spread_bps, volatility)
        if not risk_check['passed']:
            self.signals_blocked += 1
            logger.debug(f"Signal blocked: {risk_check['reason']}")
            return None

        # Determine action based on prediction and current position
        action = self._determine_action(prediction)

        if action == OrderAction.HOLD:
            return None

        # Generate signal
        signal = TradingSignal(
            action=action,
            symbol=self.symbol,
            quantity=self._calculate_quantity(action),
            confidence=prediction.confidence,
            timestamp=time.time(),
            reason=f"Model signal: {prediction.signal.name}",
            metadata={
                'prediction': prediction.to_dict(),
                'current_price': current_price,
                'spread_bps': spread_bps,
                'volatility': volatility,
                'position': self.position.quantity
            }
        )

        self.last_signal = signal
        self.signals_generated += 1

        logger.info(f"Signal generated: {signal.action.value} {signal.quantity} {self.symbol} "
                   f"(confidence={signal.confidence:.3f})")

        return signal

    def _determine_action(self, prediction: ModelPrediction) -> OrderAction:
        """
        Determine order action based on prediction and current position.

        Args:
            prediction: Model prediction

        Returns:
            OrderAction
        """
        pred_signal = prediction.signal

        # Currently flat - can open new position
        if self.position.is_flat():
            if pred_signal == PredictionSignal.BUY:
                return OrderAction.BUY
            elif pred_signal == PredictionSignal.SELL:
                return OrderAction.SELL
            else:
                return OrderAction.HOLD

        # Currently long
        elif self.position.is_long():
            if pred_signal == PredictionSignal.SELL:
                # Close long position
                return OrderAction.CLOSE_LONG
            else:
                return OrderAction.HOLD

        # Currently short
        elif self.position.is_short():
            if pred_signal == PredictionSignal.BUY:
                # Close short position
                return OrderAction.CLOSE_SHORT
            else:
                return OrderAction.HOLD

        return OrderAction.HOLD

    def _calculate_quantity(self, action: OrderAction) -> int:
        """
        Calculate order quantity based on action and position.

        Args:
            action: Order action

        Returns:
            Quantity (contracts)
        """
        if action in [OrderAction.BUY, OrderAction.SELL]:
            return min(self.max_position_size, 1)
        elif action == OrderAction.CLOSE_LONG:
            return abs(self.position.quantity)
        elif action == OrderAction.CLOSE_SHORT:
            return abs(self.position.quantity)
        else:
            return 0

    def _run_risk_checks(self, spread_bps: float, volatility: float) -> Dict[str, Any]:
        """
        Run all risk management checks.

        Args:
            spread_bps: Current spread in basis points
            volatility: Current volatility

        Returns:
            Dictionary with 'passed' bool and 'reason' string
        """
        current_time = time.time()

        # Check cooldown period
        if current_time - self.last_trade_time < self.cooldown_after_trade:
            return {
                'passed': False,
                'reason': f'Cooldown active ({self.cooldown_after_trade}s)'
            }

        # Check max trades per minute
        recent_trades = [t for t in self.trade_times if current_time - t < 60]
        if len(recent_trades) >= self.max_trades_per_minute:
            return {
                'passed': False,
                'reason': f'Max trades per minute reached ({self.max_trades_per_minute})'
            }

        # Check max daily trades
        if self.daily_trades >= self.max_daily_trades:
            return {
                'passed': False,
                'reason': f'Max daily trades reached ({self.max_daily_trades})'
            }

        # Check daily loss limit
        if self.daily_pnl <= -self.max_daily_loss:
            return {
                'passed': False,
                'reason': f'Daily loss limit hit ({self.max_daily_loss})'
            }

        # Check spread
        if spread_bps > self.max_spread_bps:
            return {
                'passed': False,
                'reason': f'Spread too wide ({spread_bps:.2f} bps > {self.max_spread_bps} bps)'
            }

        # Check volatility
        if volatility > self.volatility_threshold:
            return {
                'passed': False,
                'reason': f'Volatility too high ({volatility:.4f} > {self.volatility_threshold})'
            }

        return {'passed': True, 'reason': ''}

    def on_trade_executed(self,
                         action: OrderAction,
                         quantity: int,
                         fill_price: float) -> None:
        """
        Update state after trade execution.

        Args:
            action: Executed action
            quantity: Filled quantity
            fill_price: Fill price
        """
        current_time = time.time()

        # Update position
        if action == OrderAction.BUY:
            self.position.quantity += quantity
            self.position.entry_price = fill_price
            self.position.entry_time = current_time

        elif action == OrderAction.SELL:
            self.position.quantity -= quantity
            self.position.entry_price = fill_price
            self.position.entry_time = current_time

        elif action == OrderAction.CLOSE_LONG:
            # Calculate realized PnL
            pnl = (fill_price - self.position.entry_price) * self.position.quantity
            self.daily_pnl += pnl
            logger.info(f"Closed long position: PnL = ${pnl:.2f}")
            self.position.quantity = 0
            self.position.entry_price = 0.0

        elif action == OrderAction.CLOSE_SHORT:
            # Calculate realized PnL
            pnl = (self.position.entry_price - fill_price) * abs(self.position.quantity)
            self.daily_pnl += pnl
            logger.info(f"Closed short position: PnL = ${pnl:.2f}")
            self.position.quantity = 0
            self.position.entry_price = 0.0

        # Update tracking
        self.last_trade_time = current_time
        self.trade_times.append(current_time)
        self.daily_trades += 1
        self.total_trades += 1

        logger.info(f"Trade executed: {action.value} {quantity} @ {fill_price:.2f} | "
                   f"Position: {self.position.quantity} | Daily PnL: ${self.daily_pnl:.2f}")

    def _update_unrealized_pnl(self, current_price: float) -> None:
        """
        Update unrealized PnL for current position.

        Args:
            current_price: Current market price
        """
        if self.position.is_flat():
            self.position.unrealized_pnl = 0.0
            return

        if self.position.is_long():
            self.position.unrealized_pnl = (current_price - self.position.entry_price) * self.position.quantity
        elif self.position.is_short():
            self.position.unrealized_pnl = (self.position.entry_price - current_price) * abs(self.position.quantity)

    def _check_daily_reset(self) -> None:
        """Check if it's a new day and reset daily counters"""
        current_date = time.strftime("%Y-%m-%d")

        if current_date != self.last_reset_date:
            logger.info(f"New trading day: {current_date}. Resetting daily counters. "
                       f"Previous day PnL: ${self.daily_pnl:.2f}, Trades: {self.daily_trades}")

            self.daily_pnl = 0.0
            self.daily_trades = 0
            self.last_reset_date = current_date

    def get_position(self) -> Position:
        """Get current position"""
        return self.position

    def get_stats(self) -> Dict[str, Any]:
        """Get signal engine statistics"""
        return {
            'symbol': self.symbol,
            'position': self.position.quantity,
            'entry_price': self.position.entry_price,
            'unrealized_pnl': self.position.unrealized_pnl,
            'daily_pnl': self.daily_pnl,
            'daily_trades': self.daily_trades,
            'total_trades': self.total_trades,
            'signals_generated': self.signals_generated,
            'signals_blocked': self.signals_blocked,
            'last_trade_time': self.last_trade_time,
            'max_position_size': self.max_position_size,
            'max_trades_per_minute': self.max_trades_per_minute,
            'max_daily_loss': self.max_daily_loss,
            'max_daily_trades': self.max_daily_trades
        }

    def reset_position(self) -> None:
        """Reset position (for testing/backtesting)"""
        logger.info(f"Resetting position for {self.symbol}")
        self.position = Position(symbol=self.symbol)

    def set_position(self, quantity: int, entry_price: float) -> None:
        """
        Manually set position (for recovery/synchronization).

        Args:
            quantity: Position quantity
            entry_price: Entry price
        """
        self.position.quantity = quantity
        self.position.entry_price = entry_price
        self.position.entry_time = time.time()
        logger.info(f"Position set: {quantity} @ {entry_price}")

"""
Order Execution Layer
Unified interface for executing orders across multiple brokers.
Handles order types, tracking, confirmations, and error handling.
"""

import asyncio
import time
import uuid
import logging
from typing import Optional, Dict, Any, List, Callable
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class OrderType(Enum):
    """Order type enumeration"""
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"


class OrderSide(Enum):
    """Order side enumeration"""
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(Enum):
    """Order status enumeration"""
    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    PARTIAL_FILLED = "PARTIAL_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


@dataclass
class Order:
    """Order data structure"""
    order_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: int
    price: Optional[float] = None
    stop_price: Optional[float] = None

    # Status tracking
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: int = 0
    avg_fill_price: float = 0.0

    # Timestamps
    created_time: float = field(default_factory=time.time)
    submitted_time: Optional[float] = None
    filled_time: Optional[float] = None

    # Broker tracking
    broker_order_id: Optional[str] = None
    broker_name: str = ""

    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'order_id': self.order_id,
            'symbol': self.symbol,
            'side': self.side.value,
            'order_type': self.order_type.value,
            'quantity': self.quantity,
            'price': self.price,
            'stop_price': self.stop_price,
            'status': self.status.value,
            'filled_quantity': self.filled_quantity,
            'avg_fill_price': self.avg_fill_price,
            'created_time': self.created_time,
            'submitted_time': self.submitted_time,
            'filled_time': self.filled_time,
            'broker_order_id': self.broker_order_id,
            'broker_name': self.broker_name,
            'metadata': self.metadata
        }


@dataclass
class Fill:
    """Fill/execution data structure"""
    fill_id: str
    order_id: str
    symbol: str
    side: OrderSide
    quantity: int
    price: float
    timestamp: float
    commission: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseBrokerAdapter(ABC):
    """
    Abstract base class for broker adapters.
    All broker implementations inherit from this.
    """

    def __init__(self, broker_name: str):
        """
        Initialize broker adapter

        Args:
            broker_name: Name of broker
        """
        self.broker_name = broker_name
        self.is_connected = False
        self.connection_time: Optional[float] = None

        # Order tracking
        self.active_orders: Dict[str, Order] = {}
        self.order_history: List[Order] = []
        self.fills: List[Fill] = []

        # Statistics
        self.total_orders = 0
        self.total_fills = 0
        self.total_volume = 0
        self.errors = 0

        logger.info(f"BrokerAdapter initialized: {broker_name}")

    @abstractmethod
    async def connect(self) -> bool:
        """
        Connect to broker.

        Returns:
            True if connected successfully
        """
        pass

    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect from broker"""
        pass

    @abstractmethod
    async def submit_order(self, order: Order) -> bool:
        """
        Submit order to broker.

        Args:
            order: Order to submit

        Returns:
            True if submitted successfully
        """
        pass

    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        """
        Cancel an order.

        Args:
            order_id: Order ID to cancel

        Returns:
            True if cancelled successfully
        """
        pass

    @abstractmethod
    async def get_order_status(self, order_id: str) -> Optional[OrderStatus]:
        """
        Get order status from broker.

        Args:
            order_id: Order ID

        Returns:
            OrderStatus or None if not found
        """
        pass

    def _track_order(self, order: Order) -> None:
        """Track order internally"""
        self.active_orders[order.order_id] = order
        self.total_orders += 1

    def _on_fill(self, fill: Fill) -> None:
        """Handle fill notification"""
        self.fills.append(fill)
        self.total_fills += 1
        self.total_volume += fill.quantity

        # Update order
        if fill.order_id in self.active_orders:
            order = self.active_orders[fill.order_id]
            order.filled_quantity += fill.quantity

            # Update average fill price
            if order.filled_quantity > 0:
                order.avg_fill_price = (
                    (order.avg_fill_price * (order.filled_quantity - fill.quantity) +
                     fill.price * fill.quantity) / order.filled_quantity
                )

            # Check if fully filled
            if order.filled_quantity >= order.quantity:
                order.status = OrderStatus.FILLED
                order.filled_time = time.time()
                self.order_history.append(order)
                del self.active_orders[fill.order_id]
                logger.info(f"Order {fill.order_id} fully filled @ {order.avg_fill_price:.2f}")
            else:
                order.status = OrderStatus.PARTIAL_FILLED
                logger.info(f"Order {fill.order_id} partially filled: "
                           f"{order.filled_quantity}/{order.quantity}")

    def get_active_orders(self) -> List[Order]:
        """Get list of active orders"""
        return list(self.active_orders.values())

    def get_order(self, order_id: str) -> Optional[Order]:
        """Get order by ID"""
        return self.active_orders.get(order_id)

    def get_stats(self) -> Dict[str, Any]:
        """Get broker statistics"""
        return {
            'broker_name': self.broker_name,
            'connected': self.is_connected,
            'connection_time': self.connection_time,
            'active_orders': len(self.active_orders),
            'total_orders': self.total_orders,
            'total_fills': self.total_fills,
            'total_volume': self.total_volume,
            'errors': self.errors
        }


class OrderExecutor:
    """
    Main order execution engine.
    Manages order lifecycle, broker communication, and callbacks.
    """

    def __init__(self,
                 broker_adapter: BaseBrokerAdapter,
                 on_fill_callback: Optional[Callable[[Fill], None]] = None):
        """
        Initialize order executor

        Args:
            broker_adapter: Broker adapter instance
            on_fill_callback: Optional callback for fill notifications
        """
        self.broker = broker_adapter
        self.on_fill_callback = on_fill_callback

        # Order tracking
        self.orders: Dict[str, Order] = {}

        logger.info(f"OrderExecutor initialized with broker: {broker_adapter.broker_name}")

    async def connect(self) -> bool:
        """
        Connect to broker.

        Returns:
            True if connected
        """
        logger.info("Connecting to broker...")
        success = await self.broker.connect()

        if success:
            logger.info("Successfully connected to broker")
        else:
            logger.error("Failed to connect to broker")

        return success

    async def disconnect(self) -> None:
        """Disconnect from broker"""
        logger.info("Disconnecting from broker...")
        await self.broker.disconnect()

    async def submit_market_order(self,
                                  symbol: str,
                                  side: OrderSide,
                                  quantity: int,
                                  metadata: Optional[Dict[str, Any]] = None) -> Order:
        """
        Submit a market order.

        Args:
            symbol: Trading symbol
            side: Order side (BUY/SELL)
            quantity: Order quantity
            metadata: Optional metadata

        Returns:
            Order object
        """
        order = Order(
            order_id=str(uuid.uuid4()),
            symbol=symbol,
            side=side,
            order_type=OrderType.MARKET,
            quantity=quantity,
            broker_name=self.broker.broker_name,
            metadata=metadata or {}
        )

        success = await self.broker.submit_order(order)

        if success:
            order.status = OrderStatus.SUBMITTED
            order.submitted_time = time.time()
            self.orders[order.order_id] = order
            logger.info(f"Market order submitted: {side.value} {quantity} {symbol} "
                       f"(ID: {order.order_id})")
        else:
            order.status = OrderStatus.REJECTED
            logger.error(f"Market order rejected: {side.value} {quantity} {symbol}")

        return order

    async def submit_limit_order(self,
                                 symbol: str,
                                 side: OrderSide,
                                 quantity: int,
                                 price: float,
                                 metadata: Optional[Dict[str, Any]] = None) -> Order:
        """
        Submit a limit order.

        Args:
            symbol: Trading symbol
            side: Order side (BUY/SELL)
            quantity: Order quantity
            price: Limit price
            metadata: Optional metadata

        Returns:
            Order object
        """
        order = Order(
            order_id=str(uuid.uuid4()),
            symbol=symbol,
            side=side,
            order_type=OrderType.LIMIT,
            quantity=quantity,
            price=price,
            broker_name=self.broker.broker_name,
            metadata=metadata or {}
        )

        success = await self.broker.submit_order(order)

        if success:
            order.status = OrderStatus.SUBMITTED
            order.submitted_time = time.time()
            self.orders[order.order_id] = order
            logger.info(f"Limit order submitted: {side.value} {quantity} {symbol} @ {price:.2f} "
                       f"(ID: {order.order_id})")
        else:
            order.status = OrderStatus.REJECTED
            logger.error(f"Limit order rejected: {side.value} {quantity} {symbol} @ {price:.2f}")

        return order

    async def cancel_order(self, order_id: str) -> bool:
        """
        Cancel an order.

        Args:
            order_id: Order ID to cancel

        Returns:
            True if cancelled successfully
        """
        if order_id not in self.orders:
            logger.warning(f"Order not found: {order_id}")
            return False

        success = await self.broker.cancel_order(order_id)

        if success:
            order = self.orders[order_id]
            order.status = OrderStatus.CANCELLED
            logger.info(f"Order cancelled: {order_id}")
        else:
            logger.error(f"Failed to cancel order: {order_id}")

        return success

    async def cancel_all_orders(self) -> int:
        """
        Cancel all active orders.

        Returns:
            Number of orders cancelled
        """
        active_orders = [oid for oid, order in self.orders.items()
                        if order.status in [OrderStatus.SUBMITTED, OrderStatus.PARTIAL_FILLED]]

        cancelled = 0
        for order_id in active_orders:
            if await self.cancel_order(order_id):
                cancelled += 1

        logger.info(f"Cancelled {cancelled}/{len(active_orders)} orders")
        return cancelled

    def get_order(self, order_id: str) -> Optional[Order]:
        """Get order by ID"""
        return self.orders.get(order_id)

    def get_active_orders(self) -> List[Order]:
        """Get all active orders"""
        return [order for order in self.orders.values()
                if order.status in [OrderStatus.SUBMITTED, OrderStatus.PARTIAL_FILLED]]

    def get_stats(self) -> Dict[str, Any]:
        """Get order executor statistics"""
        stats = {
            'total_orders': len(self.orders),
            'active_orders': len(self.get_active_orders()),
            'broker_stats': self.broker.get_stats()
        }
        return stats

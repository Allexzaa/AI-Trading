"""
Rithmic Broker Adapter
Mock implementation for Rithmic R Protocol+ API.
In production, this would integrate with actual Rithmic API.
"""

import asyncio
import time
import uuid
import logging
import random
from typing import Optional

from order_executor import BaseBrokerAdapter, Order, OrderStatus, OrderSide, Fill

logger = logging.getLogger(__name__)


class RithmicBrokerAdapter(BaseBrokerAdapter):
    """
    Rithmic broker adapter (mock implementation).

    In production, this would use:
    - Rithmic R Protocol+ API
    - Protobuf message serialization
    - TCP connection to Rithmic servers
    - Proper authentication and session management

    This mock version simulates order execution with realistic latencies.
    """

    def __init__(self,
                 host: str,
                 port: int,
                 username: str,
                 password: str,
                 account_id: str,
                 paper_trading: bool = True):
        """
        Initialize Rithmic adapter

        Args:
            host: Rithmic server host
            port: Rithmic server port
            username: Rithmic username
            password: Rithmic password
            account_id: Trading account ID
            paper_trading: Use paper trading account
        """
        super().__init__("Rithmic")

        self.host = host
        self.port = port
        self.username = username
        self.password = password
        self.account_id = account_id
        self.paper_trading = paper_trading

        # Mock execution settings
        self.fill_delay_ms = 50  # Simulated fill latency (milliseconds)
        self.slippage_ticks = 0.25  # Simulated slippage

        logger.warning("Using MOCK Rithmic adapter. This is for testing only.")
        logger.info(f"Rithmic config: {host}:{port}, account={account_id}, paper={paper_trading}")

    async def connect(self) -> bool:
        """
        Connect to Rithmic (mock).

        In production:
        - Establish TCP connection
        - Send login request
        - Authenticate
        - Subscribe to order updates
        """
        try:
            logger.info(f"Mock Rithmic: Connecting to {self.host}:{self.port}...")

            # Simulate connection delay
            await asyncio.sleep(0.5)

            # Simulate authentication
            logger.info(f"Mock Rithmic: Authenticating user {self.username}...")
            await asyncio.sleep(0.3)

            self.is_connected = True
            self.connection_time = time.time()

            logger.info("Mock Rithmic: Connected successfully")
            return True

        except Exception as e:
            logger.error(f"Mock Rithmic: Connection failed: {e}")
            self.errors += 1
            return False

    async def disconnect(self) -> None:
        """Disconnect from Rithmic"""
        if not self.is_connected:
            return

        logger.info("Mock Rithmic: Disconnecting...")
        await asyncio.sleep(0.1)

        self.is_connected = False
        logger.info("Mock Rithmic: Disconnected")

    async def submit_order(self, order: Order) -> bool:
        """
        Submit order to Rithmic (mock).

        In production:
        - Build Rithmic order message (protobuf)
        - Send to Rithmic order plant
        - Wait for acknowledgment
        """
        if not self.is_connected:
            logger.error("Mock Rithmic: Not connected")
            return False

        try:
            # Generate broker order ID
            broker_order_id = f"RITH-{uuid.uuid4().hex[:8].upper()}"
            order.broker_order_id = broker_order_id

            logger.info(f"Mock Rithmic: Submitting order {order.order_id} -> {broker_order_id}")

            # Simulate order acknowledgment
            await asyncio.sleep(0.02)  # 20ms latency

            # Track order
            self._track_order(order)

            # Schedule simulated fill
            asyncio.create_task(self._simulate_fill(order))

            return True

        except Exception as e:
            logger.error(f"Mock Rithmic: Order submission failed: {e}")
            self.errors += 1
            return False

    async def cancel_order(self, order_id: str) -> bool:
        """
        Cancel order (mock).

        In production:
        - Send cancel request to Rithmic
        - Wait for confirmation
        """
        if not self.is_connected:
            logger.error("Mock Rithmic: Not connected")
            return False

        if order_id not in self.active_orders:
            logger.warning(f"Mock Rithmic: Order {order_id} not found")
            return False

        try:
            order = self.active_orders[order_id]

            logger.info(f"Mock Rithmic: Cancelling order {order_id}")

            # Simulate cancel acknowledgment
            await asyncio.sleep(0.03)

            order.status = OrderStatus.CANCELLED
            self.order_history.append(order)
            del self.active_orders[order_id]

            logger.info(f"Mock Rithmic: Order {order_id} cancelled")
            return True

        except Exception as e:
            logger.error(f"Mock Rithmic: Cancel failed: {e}")
            self.errors += 1
            return False

    async def get_order_status(self, order_id: str) -> Optional[OrderStatus]:
        """Get order status"""
        if order_id in self.active_orders:
            return self.active_orders[order_id].status

        # Check history
        for order in self.order_history:
            if order.order_id == order_id:
                return order.status

        return None

    async def _simulate_fill(self, order: Order) -> None:
        """
        Simulate order fill with realistic behavior.

        In production, fills would come from Rithmic fill messages.
        """
        try:
            # Simulate fill delay
            await asyncio.sleep(self.fill_delay_ms / 1000.0)

            # Check if order was cancelled
            if order.order_id not in self.active_orders:
                return

            # Determine fill price
            if order.order_type.value == "MARKET":
                # Market order: fill at current market with slippage
                if order.side == OrderSide.BUY:
                    fill_price = 15000.0 + self.slippage_ticks  # Mock price
                else:
                    fill_price = 15000.0 - self.slippage_ticks
            else:
                # Limit order: fill at limit price (in mock)
                fill_price = order.price

            # Add some randomness
            fill_price += random.uniform(-0.5, 0.5)

            # Create fill
            fill = Fill(
                fill_id=f"FILL-{uuid.uuid4().hex[:8].upper()}",
                order_id=order.order_id,
                symbol=order.symbol,
                side=order.side,
                quantity=order.quantity,
                price=fill_price,
                timestamp=time.time(),
                commission=2.50,  # $2.50 per contract
                metadata={
                    'broker_order_id': order.broker_order_id,
                    'exchange': 'CME',
                    'simulated': True
                }
            )

            logger.info(f"Mock Rithmic: Fill for {order.order_id}: "
                       f"{order.side.value} {fill.quantity} @ {fill.price:.2f}")

            # Process fill
            self._on_fill(fill)

        except Exception as e:
            logger.error(f"Mock Rithmic: Fill simulation error: {e}")
            self.errors += 1

    def get_account_balance(self) -> float:
        """
        Get account balance (mock).

        In production, would query Rithmic account info.
        """
        return 100000.0  # Mock balance

    def get_positions(self) -> dict:
        """
        Get current positions (mock).

        In production, would query Rithmic position data.
        """
        return {}  # Mock empty positions

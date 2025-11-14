"""
Interactive Brokers (IBKR) Broker Adapter
Mock implementation for IBKR TWS API.
In production, this would integrate with actual IBKR TWS/Gateway using ib_insync or ibapi.
"""

import asyncio
import time
import uuid
import logging
import random
from typing import Optional

from order_executor import BaseBrokerAdapter, Order, OrderStatus, OrderSide, Fill

logger = logging.getLogger(__name__)


class IBKRBrokerAdapter(BaseBrokerAdapter):
    """
    Interactive Brokers broker adapter (mock implementation).

    In production, this would use:
    - IBKR TWS API or IB Gateway
    - ib_insync library for async operations
    - Contract definitions for futures/stocks
    - Real-time order status updates

    This mock version simulates IBKR order execution with realistic behavior.
    """

    def __init__(self,
                 host: str = "127.0.0.1",
                 port: int = 7497,
                 client_id: int = 1,
                 account_id: str = "",
                 paper_trading: bool = True):
        """
        Initialize IBKR adapter

        Args:
            host: TWS/Gateway host
            port: TWS/Gateway port (7497 for paper, 7496 for live TWS)
            client_id: Client ID for connection
            account_id: IBKR account ID
            paper_trading: Use paper trading account
        """
        super().__init__("IBKR")

        self.host = host
        self.port = port
        self.client_id = client_id
        self.account_id = account_id
        self.paper_trading = paper_trading

        # Mock execution settings
        self.fill_delay_ms = 100  # IBKR typical fill latency
        self.slippage_ticks = 0.5

        logger.warning("Using MOCK IBKR adapter. This is for testing only.")
        logger.info(f"IBKR config: {host}:{port}, client_id={client_id}, "
                   f"account={account_id}, paper={paper_trading}")

    async def connect(self) -> bool:
        """
        Connect to IBKR TWS/Gateway (mock).

        In production:
        - Connect to TWS API via socket
        - Authenticate and establish session
        - Request account updates
        - Subscribe to order events
        """
        try:
            logger.info(f"Mock IBKR: Connecting to TWS at {self.host}:{self.port}...")

            # Simulate connection delay
            await asyncio.sleep(0.8)

            # Simulate TWS handshake
            logger.info(f"Mock IBKR: Connecting as client {self.client_id}...")
            await asyncio.sleep(0.3)

            # Simulate account validation
            if self.account_id:
                logger.info(f"Mock IBKR: Using account {self.account_id}")
            await asyncio.sleep(0.2)

            self.is_connected = True
            self.connection_time = time.time()

            logger.info("Mock IBKR: Connected successfully to TWS")
            return True

        except Exception as e:
            logger.error(f"Mock IBKR: Connection failed: {e}")
            self.errors += 1
            return False

    async def disconnect(self) -> None:
        """Disconnect from IBKR TWS"""
        if not self.is_connected:
            return

        logger.info("Mock IBKR: Disconnecting from TWS...")
        await asyncio.sleep(0.1)

        self.is_connected = False
        logger.info("Mock IBKR: Disconnected")

    async def submit_order(self, order: Order) -> bool:
        """
        Submit order to IBKR TWS (mock).

        In production:
        - Create Contract object for the symbol
        - Create Order object with TWS specifications
        - Call placeOrder() via TWS API
        - Listen for order status callbacks
        """
        if not self.is_connected:
            logger.error("Mock IBKR: Not connected to TWS")
            return False

        try:
            # Generate broker order ID (IBKR uses sequential IDs)
            broker_order_id = f"IBKR-{self.total_orders + 1}"
            order.broker_order_id = broker_order_id

            logger.info(f"Mock IBKR: Submitting order {order.order_id} -> {broker_order_id}")
            logger.debug(f"Mock IBKR: {order.side.value} {order.quantity} {order.symbol} "
                        f"{order.order_type.value}"
                        f"{f' @ {order.price}' if order.price else ''}")

            # Simulate TWS acknowledgment
            await asyncio.sleep(0.05)  # 50ms latency

            # Track order
            self._track_order(order)

            # Schedule simulated fill
            asyncio.create_task(self._simulate_fill(order))

            logger.info(f"Mock IBKR: Order {broker_order_id} submitted successfully")
            return True

        except Exception as e:
            logger.error(f"Mock IBKR: Order submission failed: {e}")
            self.errors += 1
            return False

    async def cancel_order(self, order_id: str) -> bool:
        """
        Cancel order via TWS (mock).

        In production:
        - Call cancelOrder() via TWS API
        - Wait for cancellation confirmation
        """
        if not self.is_connected:
            logger.error("Mock IBKR: Not connected to TWS")
            return False

        if order_id not in self.active_orders:
            logger.warning(f"Mock IBKR: Order {order_id} not found")
            return False

        try:
            order = self.active_orders[order_id]

            logger.info(f"Mock IBKR: Cancelling order {order_id} "
                       f"(broker ID: {order.broker_order_id})")

            # Simulate TWS cancel acknowledgment
            await asyncio.sleep(0.05)

            # Small chance cancel is rejected (order already filled)
            if random.random() < 0.05:
                logger.warning(f"Mock IBKR: Cancel rejected - order already filled")
                return False

            order.status = OrderStatus.CANCELLED
            self.order_history.append(order)
            del self.active_orders[order_id]

            logger.info(f"Mock IBKR: Order {order_id} cancelled")
            return True

        except Exception as e:
            logger.error(f"Mock IBKR: Cancel failed: {e}")
            self.errors += 1
            return False

    async def get_order_status(self, order_id: str) -> Optional[OrderStatus]:
        """
        Get order status from TWS.

        In production, would query TWS for order state.
        """
        if order_id in self.active_orders:
            return self.active_orders[order_id].status

        # Check history
        for order in self.order_history:
            if order.order_id == order_id:
                return order.status

        return None

    async def _simulate_fill(self, order: Order) -> None:
        """
        Simulate order fill via TWS callbacks.

        In production, TWS would send:
        - orderStatus() callbacks with status updates
        - execDetails() callbacks with fill information
        """
        try:
            # Simulate fill delay (IBKR is typically slower than Rithmic)
            await asyncio.sleep(self.fill_delay_ms / 1000.0)

            # Check if order was cancelled
            if order.order_id not in self.active_orders:
                logger.debug(f"Mock IBKR: Order {order.order_id} no longer active")
                return

            # Determine fill price
            if order.order_type.value == "MARKET":
                # Market order: fill at market with slippage
                base_price = 15000.0  # Mock market price

                if order.side == OrderSide.BUY:
                    fill_price = base_price + self.slippage_ticks
                else:
                    fill_price = base_price - self.slippage_ticks
            else:
                # Limit order: fill at limit price
                fill_price = order.price

            # Add price randomness
            fill_price += random.uniform(-0.25, 0.25)

            # Determine commission (IBKR futures commission)
            commission = 0.85  # $0.85 per contract for futures

            # Create fill
            fill = Fill(
                fill_id=f"EXEC-{uuid.uuid4().hex[:8].upper()}",
                order_id=order.order_id,
                symbol=order.symbol,
                side=order.side,
                quantity=order.quantity,
                price=fill_price,
                timestamp=time.time(),
                commission=commission,
                metadata={
                    'broker_order_id': order.broker_order_id,
                    'exchange': 'CME',
                    'execId': f"0000{random.randint(1000, 9999)}.00",
                    'simulated': True
                }
            )

            logger.info(f"Mock IBKR: Execution for {order.broker_order_id}: "
                       f"{order.side.value} {fill.quantity} {order.symbol} @ {fill.price:.2f} "
                       f"(comm=${commission:.2f})")

            # Process fill
            self._on_fill(fill)

        except Exception as e:
            logger.error(f"Mock IBKR: Fill simulation error: {e}")
            self.errors += 1

    def get_account_info(self) -> dict:
        """
        Get account information (mock).

        In production, would use reqAccountSummary() and reqAccountUpdates().
        """
        return {
            'account_id': self.account_id or 'DU1234567',
            'net_liquidation': 100000.0,
            'total_cash': 100000.0,
            'buying_power': 400000.0,  # 4x margin for futures
            'unrealized_pnl': 0.0,
            'realized_pnl': 0.0,
            'currency': 'USD'
        }

    def get_positions(self) -> list:
        """
        Get current positions (mock).

        In production, would use reqPositions().
        """
        return []  # Mock empty positions

    def get_executions(self, days: int = 1) -> list:
        """
        Get recent executions (mock).

        In production, would use reqExecutions().
        """
        return [fill.metadata for fill in self.fills[-100:]]  # Last 100 fills

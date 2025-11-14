"""
Market Data Stream Listener
Connects to live data providers via WebSocket or TCP and receives real-time tick data.
Supports: Rithmic, IBKR, Polygon.io, and Mock providers.
Includes automatic reconnection, heartbeat, and error handling.
"""

import asyncio
import websockets
import json
import time
import logging
from typing import Callable, Optional, List, Dict, Any
from abc import ABC, abstractmethod
from dataclasses import dataclass

from tick_buffer import Tick

logger = logging.getLogger(__name__)


@dataclass
class StreamStats:
    """Statistics for stream connection"""
    connected: bool = False
    connection_time: Optional[float] = None
    total_messages: int = 0
    total_ticks: int = 0
    errors: int = 0
    reconnects: int = 0
    last_message_time: Optional[float] = None
    last_heartbeat_time: Optional[float] = None


class BaseStreamListener(ABC):
    """
    Abstract base class for market data stream listeners.
    All data provider implementations inherit from this.
    """

    def __init__(self,
                 symbols: List[str],
                 on_tick_callback: Callable[[Tick], None],
                 reconnect_delay: int = 5,
                 heartbeat_interval: int = 30):
        """
        Initialize stream listener

        Args:
            symbols: List of symbols to subscribe to
            on_tick_callback: Callback function to handle received ticks
            reconnect_delay: Seconds to wait before reconnecting
            heartbeat_interval: Seconds between heartbeat pings
        """
        self.symbols = symbols
        self.on_tick_callback = on_tick_callback
        self.reconnect_delay = reconnect_delay
        self.heartbeat_interval = heartbeat_interval

        self.stats = StreamStats()
        self.is_running = False
        self.websocket = None
        self.heartbeat_task = None

    @abstractmethod
    async def connect(self) -> None:
        """Establish connection to data provider"""
        pass

    @abstractmethod
    async def subscribe(self) -> None:
        """Subscribe to symbols"""
        pass

    @abstractmethod
    async def _parse_message(self, message: str) -> Optional[Tick]:
        """
        Parse incoming message and convert to Tick object

        Args:
            message: Raw message string

        Returns:
            Tick object or None if message is not a tick
        """
        pass

    async def start(self) -> None:
        """Start the stream listener with automatic reconnection"""
        self.is_running = True
        logger.info(f"Starting stream listener for symbols: {self.symbols}")

        while self.is_running:
            try:
                await self.connect()
                await self.subscribe()

                # Start heartbeat task
                self.heartbeat_task = asyncio.create_task(self._heartbeat_loop())

                # Main message processing loop
                await self._message_loop()

            except Exception as e:
                logger.error(f"Stream error: {e}", exc_info=True)
                self.stats.errors += 1
                self.stats.connected = False

                if self.is_running:
                    logger.info(f"Reconnecting in {self.reconnect_delay} seconds...")
                    self.stats.reconnects += 1
                    await asyncio.sleep(self.reconnect_delay)
                else:
                    break

            finally:
                if self.heartbeat_task:
                    self.heartbeat_task.cancel()
                if self.websocket:
                    await self.websocket.close()

    async def stop(self) -> None:
        """Stop the stream listener"""
        logger.info("Stopping stream listener...")
        self.is_running = False
        self.stats.connected = False

        if self.heartbeat_task:
            self.heartbeat_task.cancel()

        if self.websocket:
            await self.websocket.close()

    async def _message_loop(self) -> None:
        """Main loop for processing incoming messages"""
        async for message in self.websocket:
            try:
                self.stats.total_messages += 1
                self.stats.last_message_time = time.time()

                # Parse message
                tick = await self._parse_message(message)

                if tick:
                    self.stats.total_ticks += 1
                    # Call the callback with the tick
                    self.on_tick_callback(tick)

            except Exception as e:
                logger.error(f"Error processing message: {e}", exc_info=True)
                self.stats.errors += 1

    async def _heartbeat_loop(self) -> None:
        """Send periodic heartbeat/ping messages"""
        while self.is_running and self.stats.connected:
            try:
                await asyncio.sleep(self.heartbeat_interval)

                if self.websocket and self.stats.connected:
                    await self.websocket.ping()
                    self.stats.last_heartbeat_time = time.time()
                    logger.debug("Heartbeat ping sent")

            except Exception as e:
                logger.error(f"Heartbeat error: {e}")
                break

    def get_stats(self) -> Dict[str, Any]:
        """Get stream statistics"""
        return {
            'connected': self.stats.connected,
            'connection_time': self.stats.connection_time,
            'total_messages': self.stats.total_messages,
            'total_ticks': self.stats.total_ticks,
            'errors': self.stats.errors,
            'reconnects': self.stats.reconnects,
            'last_message_time': self.stats.last_message_time,
            'last_heartbeat_time': self.stats.last_heartbeat_time
        }


class PolygonStreamListener(BaseStreamListener):
    """
    Stream listener for Polygon.io
    Connects to Polygon.io WebSocket API for real-time market data.
    """

    def __init__(self,
                 api_key: str,
                 symbols: List[str],
                 on_tick_callback: Callable[[Tick], None],
                 cluster: str = "stocks",
                 **kwargs):
        """
        Initialize Polygon stream listener

        Args:
            api_key: Polygon.io API key
            symbols: List of symbols to subscribe
            on_tick_callback: Callback for tick data
            cluster: Data cluster ('stocks', 'forex', 'crypto')
        """
        super().__init__(symbols, on_tick_callback, **kwargs)
        self.api_key = api_key
        self.cluster = cluster
        self.ws_url = f"wss://socket.polygon.io/{cluster}"

    async def connect(self) -> None:
        """Connect to Polygon WebSocket"""
        logger.info(f"Connecting to Polygon.io: {self.ws_url}")

        self.websocket = await websockets.connect(self.ws_url)
        self.stats.connected = True
        self.stats.connection_time = time.time()

        # Authenticate
        auth_msg = {"action": "auth", "params": self.api_key}
        await self.websocket.send(json.dumps(auth_msg))

        # Wait for auth response
        response = await self.websocket.recv()
        logger.info(f"Polygon auth response: {response}")

    async def subscribe(self) -> None:
        """Subscribe to symbols"""
        # Subscribe to quotes and trades
        subscribe_msg = {
            "action": "subscribe",
            "params": ",".join([f"Q.{s}" for s in self.symbols] +
                              [f"T.{s}" for s in self.symbols])
        }

        await self.websocket.send(json.dumps(subscribe_msg))
        logger.info(f"Subscribed to Polygon symbols: {self.symbols}")

    async def _parse_message(self, message: str) -> Optional[Tick]:
        """
        Parse Polygon message to Tick

        Polygon message format:
        [{"ev":"Q","sym":"NQ","bx":1,"bp":15000.25,"bs":10,"ax":2,"ap":15000.50,"as":15,"t":1234567890000}]
        """
        try:
            data = json.loads(message)

            if isinstance(data, list):
                for item in data:
                    # Handle quote message
                    if item.get('ev') == 'Q':
                        return Tick(
                            symbol=item['sym'],
                            timestamp=item['t'] / 1000000.0,  # Convert to seconds with microsecond precision
                            bid=item['bp'],
                            ask=item['ap'],
                            bid_size=item['bs'],
                            ask_size=item['as'],
                            last_price=item.get('lp', (item['bp'] + item['ap']) / 2),
                            last_size=0
                        )

                    # Handle trade message
                    elif item.get('ev') == 'T':
                        # For trades, we need to combine with latest quote
                        return None  # Will be enhanced to track last quote

            return None

        except Exception as e:
            logger.error(f"Error parsing Polygon message: {e}")
            return None


class MockStreamListener(BaseStreamListener):
    """
    Mock stream listener for testing and development.
    Generates synthetic tick data without requiring real credentials.
    """

    def __init__(self,
                 symbols: List[str],
                 on_tick_callback: Callable[[Tick], None],
                 tick_rate: int = 10,  # Ticks per second
                 base_price: float = 15000.0,
                 **kwargs):
        """
        Initialize mock stream listener

        Args:
            symbols: List of symbols to simulate
            on_tick_callback: Callback for tick data
            tick_rate: Number of ticks per second to generate
            base_price: Base price for simulation
        """
        super().__init__(symbols, on_tick_callback, **kwargs)
        self.tick_rate = tick_rate
        self.base_price = base_price
        self.sequence = 0

    async def connect(self) -> None:
        """Simulate connection"""
        logger.info("Mock stream: Simulating connection...")
        await asyncio.sleep(0.5)
        self.stats.connected = True
        self.stats.connection_time = time.time()
        logger.info("Mock stream: Connected")

    async def subscribe(self) -> None:
        """Simulate subscription"""
        logger.info(f"Mock stream: Subscribed to {self.symbols}")

    async def _parse_message(self, message: str) -> Optional[Tick]:
        """Not used in mock implementation"""
        pass

    async def _message_loop(self) -> None:
        """Generate synthetic tick data"""
        import random

        logger.info(f"Mock stream: Generating ticks at {self.tick_rate} ticks/second")

        delay = 1.0 / self.tick_rate

        while self.is_running and self.stats.connected:
            try:
                for symbol in self.symbols:
                    # Generate random price movement
                    price_change = random.uniform(-0.5, 0.5)
                    current_price = self.base_price + price_change

                    spread = random.uniform(0.25, 1.0)
                    bid = current_price - spread / 2
                    ask = current_price + spread / 2

                    tick = Tick(
                        symbol=symbol,
                        timestamp=time.time(),
                        bid=bid,
                        ask=ask,
                        bid_size=random.randint(1, 50),
                        ask_size=random.randint(1, 50),
                        last_price=current_price,
                        last_size=random.randint(1, 10),
                        is_buyer_aggressor=random.choice([True, False]),
                        sequence=self.sequence
                    )

                    self.sequence += 1
                    self.stats.total_ticks += 1
                    self.stats.last_message_time = time.time()

                    # Call the callback
                    self.on_tick_callback(tick)

                await asyncio.sleep(delay)

            except Exception as e:
                logger.error(f"Mock stream error: {e}", exc_info=True)
                self.stats.errors += 1


class RithmicStreamListener(BaseStreamListener):
    """
    Stream listener for Rithmic (placeholder/mock).
    In production, this would use Rithmic's R Protocol+ or API.
    """

    def __init__(self,
                 host: str,
                 port: int,
                 username: str,
                 password: str,
                 symbols: List[str],
                 on_tick_callback: Callable[[Tick], None],
                 **kwargs):
        """Initialize Rithmic stream listener"""
        super().__init__(symbols, on_tick_callback, **kwargs)
        self.host = host
        self.port = port
        self.username = username
        self.password = password

    async def connect(self) -> None:
        """Connect to Rithmic (mock implementation)"""
        logger.warning("Rithmic adapter is a placeholder. Using mock data.")
        logger.info(f"Mock Rithmic: Connecting to {self.host}:{self.port}")
        await asyncio.sleep(0.5)
        self.stats.connected = True
        self.stats.connection_time = time.time()

    async def subscribe(self) -> None:
        """Subscribe to Rithmic symbols"""
        logger.info(f"Mock Rithmic: Subscribed to {self.symbols}")

    async def _parse_message(self, message: str) -> Optional[Tick]:
        """Parse Rithmic protocol message"""
        # This would implement actual Rithmic protocol parsing
        return None

    async def _message_loop(self) -> None:
        """Use mock data for now"""
        mock = MockStreamListener(
            self.symbols,
            self.on_tick_callback,
            tick_rate=50  # Rithmic provides high frequency data
        )
        await mock._message_loop()


class IBKRStreamListener(BaseStreamListener):
    """
    Stream listener for Interactive Brokers (placeholder/mock).
    In production, this would use IBKR's TWS API or IB Gateway.
    """

    def __init__(self,
                 host: str,
                 port: int,
                 client_id: int,
                 symbols: List[str],
                 on_tick_callback: Callable[[Tick], None],
                 **kwargs):
        """Initialize IBKR stream listener"""
        super().__init__(symbols, on_tick_callback, **kwargs)
        self.host = host
        self.port = port
        self.client_id = client_id

    async def connect(self) -> None:
        """Connect to IBKR TWS/Gateway (mock implementation)"""
        logger.warning("IBKR adapter is a placeholder. Using mock data.")
        logger.info(f"Mock IBKR: Connecting to {self.host}:{self.port}")
        await asyncio.sleep(0.5)
        self.stats.connected = True
        self.stats.connection_time = time.time()

    async def subscribe(self) -> None:
        """Subscribe to IBKR market data"""
        logger.info(f"Mock IBKR: Subscribed to {self.symbols}")

    async def _parse_message(self, message: str) -> Optional[Tick]:
        """Parse IBKR TWS message"""
        # This would implement actual IBKR TWS protocol parsing
        return None

    async def _message_loop(self) -> None:
        """Use mock data for now"""
        mock = MockStreamListener(
            self.symbols,
            self.on_tick_callback,
            tick_rate=20  # IBKR typical rate
        )
        await mock._message_loop()


def create_stream_listener(provider: str,
                           symbols: List[str],
                           on_tick_callback: Callable[[Tick], None],
                           **config) -> BaseStreamListener:
    """
    Factory function to create appropriate stream listener based on provider.

    Args:
        provider: Provider name ('polygon', 'rithmic', 'ibkr', 'mock')
        symbols: List of symbols to subscribe
        on_tick_callback: Callback function for ticks
        **config: Provider-specific configuration

    Returns:
        BaseStreamListener instance

    Raises:
        ValueError: If provider is not supported
    """
    provider = provider.lower()

    if provider == 'polygon':
        return PolygonStreamListener(
            api_key=config.get('api_key', ''),
            symbols=symbols,
            on_tick_callback=on_tick_callback,
            reconnect_delay=config.get('reconnect_delay', 5),
            heartbeat_interval=config.get('heartbeat_interval', 30)
        )

    elif provider == 'rithmic':
        return RithmicStreamListener(
            host=config.get('host', ''),
            port=config.get('port', 0),
            username=config.get('username', ''),
            password=config.get('password', ''),
            symbols=symbols,
            on_tick_callback=on_tick_callback,
            reconnect_delay=config.get('reconnect_delay', 5),
            heartbeat_interval=config.get('heartbeat_interval', 30)
        )

    elif provider == 'ibkr':
        return IBKRStreamListener(
            host=config.get('host', '127.0.0.1'),
            port=config.get('port', 7497),
            client_id=config.get('client_id', 1),
            symbols=symbols,
            on_tick_callback=on_tick_callback,
            reconnect_delay=config.get('reconnect_delay', 5),
            heartbeat_interval=config.get('heartbeat_interval', 30)
        )

    elif provider == 'mock':
        return MockStreamListener(
            symbols=symbols,
            on_tick_callback=on_tick_callback,
            tick_rate=config.get('tick_rate', 10),
            base_price=config.get('base_price', 15000.0),
            reconnect_delay=config.get('reconnect_delay', 5),
            heartbeat_interval=config.get('heartbeat_interval', 30)
        )

    else:
        raise ValueError(f"Unsupported provider: {provider}")

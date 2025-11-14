"""
High-Performance Tick Buffer
In-memory circular buffer for storing real-time tick data with microsecond timestamps.
Optimized for high-frequency data (100-500 ticks/second).
"""

from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import time
import numpy as np
import logging

logger = logging.getLogger(__name__)


@dataclass
class Tick:
    """
    Single tick data structure representing a market data update.
    All prices in decimal, volumes as integers, timestamps in microseconds.
    """
    symbol: str
    timestamp: float  # Unix timestamp with microsecond precision
    bid: float
    ask: float
    bid_size: int
    ask_size: int
    last_price: float
    last_size: int

    # Optional fields
    trade_id: Optional[str] = None
    is_buyer_aggressor: Optional[bool] = None  # True if buyer initiated (market buy)
    sequence: Optional[int] = None

    # Computed fields
    midprice: float = field(init=False)
    spread: float = field(init=False)
    spread_bps: float = field(init=False)  # Spread in basis points

    def __post_init__(self):
        """Calculate derived fields after initialization"""
        self.midprice = (self.bid + self.ask) / 2.0
        self.spread = self.ask - self.bid
        self.spread_bps = (self.spread / self.midprice) * 10000.0 if self.midprice > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert tick to dictionary for serialization"""
        return {
            'symbol': self.symbol,
            'timestamp': self.timestamp,
            'bid': self.bid,
            'ask': self.ask,
            'bid_size': self.bid_size,
            'ask_size': self.ask_size,
            'last_price': self.last_price,
            'last_size': self.last_size,
            'midprice': self.midprice,
            'spread': self.spread,
            'spread_bps': self.spread_bps,
            'trade_id': self.trade_id,
            'is_buyer_aggressor': self.is_buyer_aggressor,
            'sequence': self.sequence
        }


class TickBuffer:
    """
    High-performance circular buffer for tick data.
    Maintains a rolling window of the most recent N ticks or ticks within T seconds.
    Thread-safe for single producer, single consumer.
    """

    def __init__(self,
                 max_ticks: int = 5000,
                 max_seconds: int = 300,
                 symbol: str = ""):
        """
        Initialize tick buffer

        Args:
            max_ticks: Maximum number of ticks to store
            max_seconds: Maximum age of ticks in seconds
            symbol: Symbol this buffer is tracking
        """
        self.max_ticks = max_ticks
        self.max_seconds = max_seconds
        self.symbol = symbol

        # Use deque for O(1) append and popleft operations
        self.buffer: deque[Tick] = deque(maxlen=max_ticks)

        # Statistics
        self.total_ticks_received = 0
        self.ticks_discarded = 0
        self.last_update_time = 0.0

        logger.info(f"TickBuffer initialized for {symbol}: max_ticks={max_ticks}, max_seconds={max_seconds}")

    def add_tick(self, tick: Tick) -> None:
        """
        Add a new tick to the buffer.
        Automatically removes old ticks based on time and size constraints.

        Args:
            tick: Tick object to add
        """
        current_time = time.time()

        # Add tick to buffer
        self.buffer.append(tick)
        self.total_ticks_received += 1
        self.last_update_time = current_time

        # Remove old ticks based on time window
        if self.max_seconds > 0:
            cutoff_time = tick.timestamp - self.max_seconds
            while self.buffer and self.buffer[0].timestamp < cutoff_time:
                self.buffer.popleft()
                self.ticks_discarded += 1

    def get_ticks(self, n: Optional[int] = None) -> List[Tick]:
        """
        Get most recent N ticks.

        Args:
            n: Number of ticks to retrieve (None = all)

        Returns:
            List of Tick objects (most recent last)
        """
        if n is None or n >= len(self.buffer):
            return list(self.buffer)
        else:
            return list(self.buffer)[-n:]

    def get_ticks_in_window(self, seconds: float) -> List[Tick]:
        """
        Get all ticks within the last N seconds.

        Args:
            seconds: Time window in seconds

        Returns:
            List of Tick objects within the time window
        """
        if not self.buffer:
            return []

        latest_time = self.buffer[-1].timestamp
        cutoff_time = latest_time - seconds

        # Find first tick within window using binary search
        result = []
        for tick in self.buffer:
            if tick.timestamp >= cutoff_time:
                result.append(tick)

        return result

    def get_latest_tick(self) -> Optional[Tick]:
        """
        Get the most recent tick.

        Returns:
            Latest Tick object or None if buffer is empty
        """
        return self.buffer[-1] if self.buffer else None

    def get_tick_count(self) -> int:
        """
        Get current number of ticks in buffer.

        Returns:
            Number of ticks
        """
        return len(self.buffer)

    def get_time_range(self) -> tuple[Optional[float], Optional[float]]:
        """
        Get timestamp range of ticks in buffer.

        Returns:
            Tuple of (oldest_timestamp, newest_timestamp) or (None, None) if empty
        """
        if not self.buffer:
            return None, None
        return self.buffer[0].timestamp, self.buffer[-1].timestamp

    def to_numpy_array(self, fields: List[str]) -> np.ndarray:
        """
        Convert buffer to numpy array for fast numerical operations.

        Args:
            fields: List of field names to extract
                   (e.g., ['bid', 'ask', 'last_price', 'bid_size', 'ask_size'])

        Returns:
            2D numpy array with shape (n_ticks, n_fields)
        """
        if not self.buffer:
            return np.array([]).reshape(0, len(fields))

        data = []
        for tick in self.buffer:
            row = [getattr(tick, field) for field in fields]
            data.append(row)

        return np.array(data)

    def get_stats(self) -> Dict[str, Any]:
        """
        Get buffer statistics.

        Returns:
            Dictionary with buffer statistics
        """
        oldest, newest = self.get_time_range()

        return {
            'symbol': self.symbol,
            'tick_count': len(self.buffer),
            'max_ticks': self.max_ticks,
            'max_seconds': self.max_seconds,
            'total_received': self.total_ticks_received,
            'ticks_discarded': self.ticks_discarded,
            'oldest_timestamp': oldest,
            'newest_timestamp': newest,
            'time_span_seconds': (newest - oldest) if oldest and newest else 0.0,
            'last_update': self.last_update_time
        }

    def clear(self) -> None:
        """Clear all ticks from buffer"""
        self.buffer.clear()
        logger.info(f"TickBuffer cleared for {self.symbol}")

    def get_price_range(self) -> tuple[Optional[float], Optional[float]]:
        """
        Get min/max last_price in buffer.

        Returns:
            Tuple of (min_price, max_price) or (None, None) if empty
        """
        if not self.buffer:
            return None, None

        prices = [tick.last_price for tick in self.buffer]
        return min(prices), max(prices)

    def get_volume_total(self) -> int:
        """
        Get total volume (sum of last_size) in buffer.

        Returns:
            Total volume traded
        """
        return sum(tick.last_size for tick in self.buffer)

    def estimate_ticks_per_second(self, window: int = 60) -> float:
        """
        Estimate tick rate over recent window.

        Args:
            window: Window size in seconds

        Returns:
            Estimated ticks per second
        """
        recent_ticks = self.get_ticks_in_window(window)
        if len(recent_ticks) < 2:
            return 0.0

        time_span = recent_ticks[-1].timestamp - recent_ticks[0].timestamp
        if time_span <= 0:
            return 0.0

        return len(recent_ticks) / time_span


class MultiSymbolTickBuffer:
    """
    Manages tick buffers for multiple symbols.
    Provides unified interface for multi-symbol systems.
    """

    def __init__(self,
                 symbols: List[str],
                 max_ticks: int = 5000,
                 max_seconds: int = 300):
        """
        Initialize multi-symbol tick buffer

        Args:
            symbols: List of symbols to track
            max_ticks: Maximum ticks per symbol
            max_seconds: Maximum age of ticks in seconds
        """
        self.symbols = symbols
        self.buffers: Dict[str, TickBuffer] = {}

        for symbol in symbols:
            self.buffers[symbol] = TickBuffer(
                max_ticks=max_ticks,
                max_seconds=max_seconds,
                symbol=symbol
            )

        logger.info(f"MultiSymbolTickBuffer initialized for {len(symbols)} symbols")

    def add_tick(self, tick: Tick) -> None:
        """
        Add tick to appropriate symbol buffer.

        Args:
            tick: Tick object to add
        """
        if tick.symbol not in self.buffers:
            logger.warning(f"Received tick for untracked symbol: {tick.symbol}")
            return

        self.buffers[tick.symbol].add_tick(tick)

    def get_buffer(self, symbol: str) -> Optional[TickBuffer]:
        """
        Get buffer for specific symbol.

        Args:
            symbol: Symbol to retrieve

        Returns:
            TickBuffer for the symbol or None
        """
        return self.buffers.get(symbol)

    def get_latest_ticks(self) -> Dict[str, Optional[Tick]]:
        """
        Get latest tick for each symbol.

        Returns:
            Dictionary mapping symbol to latest Tick
        """
        return {
            symbol: buffer.get_latest_tick()
            for symbol, buffer in self.buffers.items()
        }

    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        """
        Get statistics for all symbol buffers.

        Returns:
            Dictionary mapping symbol to stats dictionary
        """
        return {
            symbol: buffer.get_stats()
            for symbol, buffer in self.buffers.items()
        }

    def clear_all(self) -> None:
        """Clear all symbol buffers"""
        for buffer in self.buffers.values():
            buffer.clear()

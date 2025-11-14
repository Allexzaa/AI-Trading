"""
Feature Engineering Layer
Extracts ML-ready features from tick buffer for model inference.
Computes microstructure features, momentum, volatility, and order book signals.
"""

import numpy as np
from typing import List, Dict, Any, Optional
import logging
from collections import deque

from tick_buffer import TickBuffer, Tick

logger = logging.getLogger(__name__)


class FeatureBuilder:
    """
    High-performance feature builder for tick data.
    Computes features used by ML models for directional prediction.
    """

    def __init__(self,
                 tick_buffer: TickBuffer,
                 rolling_windows: List[int] = None,
                 enable_all: bool = True):
        """
        Initialize feature builder

        Args:
            tick_buffer: TickBuffer instance to extract features from
            rolling_windows: List of window sizes for rolling features (e.g., [10, 30, 60, 100])
            enable_all: Enable all feature computations (set False to manually enable)
        """
        self.tick_buffer = tick_buffer
        self.rolling_windows = rolling_windows or [10, 30, 60, 100]

        # Feature enable flags
        self.enable_bid_ask_spread = enable_all
        self.enable_midprice = enable_all
        self.enable_delta = enable_all
        self.enable_imbalance = enable_all
        self.enable_microprice = enable_all
        self.enable_velocity = enable_all
        self.enable_volatility = enable_all
        self.enable_volume_pressure = enable_all

        # Feature cache
        self.last_features = None
        self.last_feature_time = 0.0

        logger.info(f"FeatureBuilder initialized with windows: {self.rolling_windows}")

    def build_features(self) -> Optional[np.ndarray]:
        """
        Build complete feature vector from current tick buffer.

        Returns:
            1D numpy array of features, or None if insufficient data
        """
        # Check if we have enough data
        if self.tick_buffer.get_tick_count() < max(self.rolling_windows):
            logger.debug("Insufficient ticks for feature computation")
            return None

        features = []

        try:
            # 1. Spread features
            if self.enable_bid_ask_spread:
                features.extend(self._compute_spread_features())

            # 2. Midprice features
            if self.enable_midprice:
                features.extend(self._compute_midprice_features())

            # 3. Delta (buy/sell aggression)
            if self.enable_delta:
                features.extend(self._compute_delta_features())

            # 4. Order book imbalance
            if self.enable_imbalance:
                features.extend(self._compute_imbalance_features())

            # 5. Microprice
            if self.enable_microprice:
                features.extend(self._compute_microprice_features())

            # 6. Price velocity
            if self.enable_velocity:
                features.extend(self._compute_velocity_features())

            # 7. Volatility
            if self.enable_volatility:
                features.extend(self._compute_volatility_features())

            # 8. Volume pressure
            if self.enable_volume_pressure:
                features.extend(self._compute_volume_features())

            # Convert to numpy array
            feature_vector = np.array(features, dtype=np.float32)

            # Handle NaN/Inf
            feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)

            self.last_features = feature_vector
            self.last_feature_time = self.tick_buffer.get_latest_tick().timestamp

            return feature_vector

        except Exception as e:
            logger.error(f"Error building features: {e}", exc_info=True)
            return None

    def _compute_spread_features(self) -> List[float]:
        """
        Compute bid-ask spread features.

        Returns:
            List of spread-related features
        """
        ticks = self.tick_buffer.get_ticks()
        spreads = [tick.spread for tick in ticks[-100:]]  # Last 100 ticks
        spread_bps = [tick.spread_bps for tick in ticks[-100:]]

        features = [
            ticks[-1].spread,  # Current spread
            ticks[-1].spread_bps,  # Current spread in bps
            np.mean(spreads),  # Average spread
            np.std(spreads),  # Spread volatility
            np.mean(spread_bps),  # Average spread bps
        ]

        return features

    def _compute_midprice_features(self) -> List[float]:
        """
        Compute midprice features and returns.

        Returns:
            List of midprice-related features
        """
        features = []

        for window in self.rolling_windows:
            ticks = self.tick_buffer.get_ticks(n=window)
            if len(ticks) < 2:
                features.extend([0.0, 0.0])
                continue

            midprices = np.array([tick.midprice for tick in ticks])

            # Log returns
            returns = np.diff(np.log(midprices))
            mean_return = np.mean(returns) if len(returns) > 0 else 0.0

            # Price change
            price_change = (midprices[-1] - midprices[0]) / midprices[0] if midprices[0] != 0 else 0.0

            features.extend([mean_return, price_change])

        return features

    def _compute_delta_features(self) -> List[float]:
        """
        Compute delta (buy-sell aggression) features.
        Delta = sum(volume * direction), where direction = +1 for buyer aggressor, -1 for seller.

        Returns:
            List of delta features
        """
        features = []

        for window in self.rolling_windows:
            ticks = self.tick_buffer.get_ticks(n=window)

            if not ticks:
                features.append(0.0)
                continue

            delta = 0.0
            for tick in ticks:
                if tick.is_buyer_aggressor is not None:
                    direction = 1.0 if tick.is_buyer_aggressor else -1.0
                    delta += tick.last_size * direction
                elif tick.last_price > tick.midprice:
                    # Infer aggressor: if last > mid, likely buyer aggressor
                    delta += tick.last_size
                elif tick.last_price < tick.midprice:
                    delta -= tick.last_size

            features.append(delta)

        return features

    def _compute_imbalance_features(self) -> List[float]:
        """
        Compute order book imbalance features.
        Imbalance = (bid_size - ask_size) / (bid_size + ask_size)

        Returns:
            List of imbalance features
        """
        features = []

        for window in self.rolling_windows:
            ticks = self.tick_buffer.get_ticks(n=window)

            if not ticks:
                features.append(0.0)
                continue

            imbalances = []
            for tick in ticks:
                total_size = tick.bid_size + tick.ask_size
                if total_size > 0:
                    imbalance = (tick.bid_size - tick.ask_size) / total_size
                    imbalances.append(imbalance)

            avg_imbalance = np.mean(imbalances) if imbalances else 0.0
            features.append(avg_imbalance)

        return features

    def _compute_microprice_features(self) -> List[float]:
        """
        Compute microprice features.
        Microprice = (bid * ask_size + ask * bid_size) / (bid_size + ask_size)
        This is a volume-weighted price that considers order book depth.

        Returns:
            List of microprice features
        """
        features = []

        for window in self.rolling_windows:
            ticks = self.tick_buffer.get_ticks(n=window)

            if len(ticks) < 2:
                features.append(0.0)
                continue

            microprices = []
            for tick in ticks:
                total_size = tick.bid_size + tick.ask_size
                if total_size > 0:
                    microprice = (tick.bid * tick.ask_size + tick.ask * tick.bid_size) / total_size
                    microprices.append(microprice)

            if len(microprices) >= 2:
                # Microprice momentum
                returns = np.diff(microprices)
                momentum = np.mean(returns)
                features.append(momentum)
            else:
                features.append(0.0)

        return features

    def _compute_velocity_features(self) -> List[float]:
        """
        Compute price velocity (rate of change).

        Returns:
            List of velocity features
        """
        features = []

        for window in self.rolling_windows:
            ticks = self.tick_buffer.get_ticks(n=window)

            if len(ticks) < 2:
                features.append(0.0)
                continue

            # Compute velocity as price change per unit time
            time_span = ticks[-1].timestamp - ticks[0].timestamp
            price_change = ticks[-1].last_price - ticks[0].last_price

            if time_span > 0:
                velocity = price_change / time_span
            else:
                velocity = 0.0

            features.append(velocity)

        return features

    def _compute_volatility_features(self) -> List[float]:
        """
        Compute short-term volatility features.

        Returns:
            List of volatility features
        """
        features = []

        for window in self.rolling_windows:
            ticks = self.tick_buffer.get_ticks(n=window)

            if len(ticks) < 2:
                features.append(0.0)
                continue

            prices = np.array([tick.last_price for tick in ticks])
            returns = np.diff(np.log(prices))

            volatility = np.std(returns) if len(returns) > 0 else 0.0
            features.append(volatility)

        return features

    def _compute_volume_features(self) -> List[float]:
        """
        Compute volume pressure and flow features.

        Returns:
            List of volume features
        """
        features = []

        for window in self.rolling_windows:
            ticks = self.tick_buffer.get_ticks(n=window)

            if not ticks:
                features.extend([0.0, 0.0])
                continue

            # Total volume
            total_volume = sum(tick.last_size for tick in ticks)

            # Volume rate (volume per second)
            time_span = ticks[-1].timestamp - ticks[0].timestamp
            volume_rate = total_volume / time_span if time_span > 0 else 0.0

            features.extend([total_volume, volume_rate])

        return features

    def compute_ohlc_bars(self, period_seconds: int = 60) -> Optional[Dict[str, float]]:
        """
        Compute OHLC (Open, High, Low, Close) bars from tick data.

        Args:
            period_seconds: Bar period in seconds

        Returns:
            Dictionary with OHLC values or None if insufficient data
        """
        ticks = self.tick_buffer.get_ticks_in_window(period_seconds)

        if not ticks:
            return None

        prices = [tick.last_price for tick in ticks]

        return {
            'open': prices[0],
            'high': max(prices),
            'low': min(prices),
            'close': prices[-1],
            'volume': sum(tick.last_size for tick in ticks),
            'tick_count': len(ticks)
        }

    def get_feature_names(self) -> List[str]:
        """
        Get names of all features in the feature vector.

        Returns:
            List of feature name strings
        """
        names = []

        if self.enable_bid_ask_spread:
            names.extend(['spread', 'spread_bps', 'spread_mean', 'spread_std', 'spread_bps_mean'])

        if self.enable_midprice:
            for w in self.rolling_windows:
                names.extend([f'return_{w}', f'price_change_{w}'])

        if self.enable_delta:
            for w in self.rolling_windows:
                names.append(f'delta_{w}')

        if self.enable_imbalance:
            for w in self.rolling_windows:
                names.append(f'imbalance_{w}')

        if self.enable_microprice:
            for w in self.rolling_windows:
                names.append(f'microprice_momentum_{w}')

        if self.enable_velocity:
            for w in self.rolling_windows:
                names.append(f'velocity_{w}')

        if self.enable_volatility:
            for w in self.rolling_windows:
                names.append(f'volatility_{w}')

        if self.enable_volume_pressure:
            for w in self.rolling_windows:
                names.extend([f'volume_{w}', f'volume_rate_{w}'])

        return names

    def get_feature_count(self) -> int:
        """
        Get the total number of features.

        Returns:
            Number of features in the feature vector
        """
        return len(self.get_feature_names())

    def get_stats(self) -> Dict[str, Any]:
        """
        Get feature builder statistics.

        Returns:
            Dictionary with statistics
        """
        return {
            'feature_count': self.get_feature_count(),
            'rolling_windows': self.rolling_windows,
            'last_feature_time': self.last_feature_time,
            'tick_buffer_size': self.tick_buffer.get_tick_count()
        }

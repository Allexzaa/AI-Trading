"""
Configuration Management System
Loads and validates YAML configuration for the trading agent.
"""

import yaml
import os
from typing import Dict, Any, List
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class DataProviderConfig:
    """Configuration for market data provider"""
    provider: str  # 'rithmic', 'ibkr', 'polygon', 'mock'
    host: str = ""
    port: int = 0
    api_key: str = ""
    api_secret: str = ""
    websocket_url: str = ""
    reconnect_delay: int = 5
    heartbeat_interval: int = 30


@dataclass
class BrokerConfig:
    """Configuration for broker/execution"""
    broker: str  # 'rithmic', 'ibkr', 'alpaca', 'mock'
    host: str = ""
    port: int = 0
    username: str = ""
    password: str = ""
    account_id: str = ""
    api_key: str = ""
    api_secret: str = ""
    paper_trading: bool = True


@dataclass
class ModelConfig:
    """Configuration for ML model"""
    model_path: str
    model_type: str = "pytorch"  # 'pytorch', 'onnx', 'sklearn'
    input_features: int = 50
    threshold_buy: float = 0.6
    threshold_sell: float = 0.6
    confidence_min: float = 0.5


@dataclass
class RiskConfig:
    """Risk management parameters"""
    max_position_size: int = 1
    max_trades_per_minute: int = 10
    max_daily_loss: float = 1000.0
    max_daily_trades: int = 100
    cooldown_after_trade: int = 5  # seconds
    volatility_threshold: float = 0.05
    max_spread_bps: float = 10.0  # basis points


@dataclass
class FeatureConfig:
    """Feature engineering configuration"""
    tick_window_size: int = 5000
    tick_window_seconds: int = 300
    enable_bid_ask_spread: bool = True
    enable_midprice: bool = True
    enable_delta: bool = True
    enable_imbalance: bool = True
    enable_microprice: bool = True
    enable_velocity: bool = True
    enable_volatility: bool = True
    enable_volume_pressure: bool = True
    rolling_windows: List[int] = field(default_factory=lambda: [10, 30, 60, 100])


@dataclass
class BacktestConfig:
    """Backtesting configuration"""
    data_path: str = ""
    start_date: str = ""
    end_date: str = ""
    initial_capital: float = 100000.0
    commission_per_contract: float = 2.50
    slippage_ticks: int = 1


@dataclass
class TradingConfig:
    """Main trading configuration"""
    mode: str = "live"  # 'live', 'paper', 'backtest'
    symbols: List[str] = field(default_factory=lambda: ["NQ", "ES"])
    data_provider: DataProviderConfig = None
    broker: BrokerConfig = None
    model: ModelConfig = None
    risk: RiskConfig = None
    features: FeatureConfig = None
    backtest: BacktestConfig = None
    log_level: str = "INFO"
    log_file: str = "trading_agent.log"


class ConfigLoader:
    """
    Loads and validates configuration from YAML file.
    Supports environment variable substitution.
    """

    def __init__(self, config_path: str):
        """
        Initialize config loader

        Args:
            config_path: Path to YAML configuration file
        """
        self.config_path = config_path
        self.raw_config = None
        self.config = None

    def load(self) -> TradingConfig:
        """
        Load configuration from file

        Returns:
            TradingConfig object
        """
        logger.info(f"Loading configuration from: {self.config_path}")

        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        with open(self.config_path, 'r') as f:
            self.raw_config = yaml.safe_load(f)

        # Substitute environment variables
        self._substitute_env_vars(self.raw_config)

        # Build configuration objects
        self.config = self._build_config(self.raw_config)

        # Validate configuration
        self._validate_config()

        logger.info("Configuration loaded successfully")
        return self.config

    def _substitute_env_vars(self, config: Dict[str, Any]) -> None:
        """
        Replace ${ENV_VAR} placeholders with environment variables

        Args:
            config: Configuration dictionary (modified in place)
        """
        for key, value in config.items():
            if isinstance(value, dict):
                self._substitute_env_vars(value)
            elif isinstance(value, str) and value.startswith("${") and value.endswith("}"):
                env_var = value[2:-1]
                config[key] = os.getenv(env_var, value)

    def _build_config(self, raw: Dict[str, Any]) -> TradingConfig:
        """
        Build TradingConfig from raw dictionary

        Args:
            raw: Raw configuration dictionary

        Returns:
            TradingConfig object
        """
        config = TradingConfig(
            mode=raw.get('mode', 'live'),
            symbols=raw.get('symbols', ['NQ', 'ES']),
            log_level=raw.get('log_level', 'INFO'),
            log_file=raw.get('log_file', 'trading_agent.log')
        )

        # Data provider config
        if 'data_provider' in raw:
            dp = raw['data_provider']
            config.data_provider = DataProviderConfig(
                provider=dp.get('provider', 'mock'),
                host=dp.get('host', ''),
                port=dp.get('port', 0),
                api_key=dp.get('api_key', ''),
                api_secret=dp.get('api_secret', ''),
                websocket_url=dp.get('websocket_url', ''),
                reconnect_delay=dp.get('reconnect_delay', 5),
                heartbeat_interval=dp.get('heartbeat_interval', 30)
            )

        # Broker config
        if 'broker' in raw:
            br = raw['broker']
            config.broker = BrokerConfig(
                broker=br.get('broker', 'mock'),
                host=br.get('host', ''),
                port=br.get('port', 0),
                username=br.get('username', ''),
                password=br.get('password', ''),
                account_id=br.get('account_id', ''),
                api_key=br.get('api_key', ''),
                api_secret=br.get('api_secret', ''),
                paper_trading=br.get('paper_trading', True)
            )

        # Model config
        if 'model' in raw:
            md = raw['model']
            config.model = ModelConfig(
                model_path=md.get('model_path', ''),
                model_type=md.get('model_type', 'pytorch'),
                input_features=md.get('input_features', 50),
                threshold_buy=md.get('threshold_buy', 0.6),
                threshold_sell=md.get('threshold_sell', 0.6),
                confidence_min=md.get('confidence_min', 0.5)
            )

        # Risk config
        if 'risk' in raw:
            rk = raw['risk']
            config.risk = RiskConfig(
                max_position_size=rk.get('max_position_size', 1),
                max_trades_per_minute=rk.get('max_trades_per_minute', 10),
                max_daily_loss=rk.get('max_daily_loss', 1000.0),
                max_daily_trades=rk.get('max_daily_trades', 100),
                cooldown_after_trade=rk.get('cooldown_after_trade', 5),
                volatility_threshold=rk.get('volatility_threshold', 0.05),
                max_spread_bps=rk.get('max_spread_bps', 10.0)
            )

        # Features config
        if 'features' in raw:
            ft = raw['features']
            config.features = FeatureConfig(
                tick_window_size=ft.get('tick_window_size', 5000),
                tick_window_seconds=ft.get('tick_window_seconds', 300),
                enable_bid_ask_spread=ft.get('enable_bid_ask_spread', True),
                enable_midprice=ft.get('enable_midprice', True),
                enable_delta=ft.get('enable_delta', True),
                enable_imbalance=ft.get('enable_imbalance', True),
                enable_microprice=ft.get('enable_microprice', True),
                enable_velocity=ft.get('enable_velocity', True),
                enable_volatility=ft.get('enable_volatility', True),
                enable_volume_pressure=ft.get('enable_volume_pressure', True),
                rolling_windows=ft.get('rolling_windows', [10, 30, 60, 100])
            )

        # Backtest config
        if 'backtest' in raw:
            bt = raw['backtest']
            config.backtest = BacktestConfig(
                data_path=bt.get('data_path', ''),
                start_date=bt.get('start_date', ''),
                end_date=bt.get('end_date', ''),
                initial_capital=bt.get('initial_capital', 100000.0),
                commission_per_contract=bt.get('commission_per_contract', 2.50),
                slippage_ticks=bt.get('slippage_ticks', 1)
            )

        return config

    def _validate_config(self) -> None:
        """
        Validate configuration values

        Raises:
            ValueError: If configuration is invalid
        """
        if not self.config.symbols:
            raise ValueError("At least one symbol must be specified")

        if self.config.mode not in ['live', 'paper', 'backtest']:
            raise ValueError(f"Invalid mode: {self.config.mode}")

        if self.config.model and self.config.model.threshold_buy < 0 or self.config.model.threshold_buy > 1:
            raise ValueError("threshold_buy must be between 0 and 1")

        if self.config.model and self.config.model.threshold_sell < 0 or self.config.model.threshold_sell > 1:
            raise ValueError("threshold_sell must be between 0 and 1")

        if self.config.mode == 'backtest' and self.config.backtest:
            if not self.config.backtest.data_path:
                raise ValueError("data_path required for backtest mode")

        logger.info("Configuration validation passed")


def load_config(config_path: str) -> TradingConfig:
    """
    Convenience function to load configuration

    Args:
        config_path: Path to YAML configuration file

    Returns:
        TradingConfig object
    """
    loader = ConfigLoader(config_path)
    return loader.load()

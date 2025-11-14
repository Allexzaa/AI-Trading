"""
Main Event Loop
Orchestrates the real-time AI trading agent.
Connects all components: data stream, features, model, signals, execution.
"""

import asyncio
import sys
import os
import time
import signal as sys_signal
import logging
from typing import Optional

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_config, TradingConfig
from tick_buffer import TickBuffer, MultiSymbolTickBuffer, Tick
from tick_stream import create_stream_listener, BaseStreamListener
from feature_builder import FeatureBuilder
from model_engine import ModelEngine, PredictionSignal
from signal_engine import SignalEngine, TradingSignal, OrderAction
from order_executor import OrderExecutor, OrderSide
from broker_rithmic import RithmicBrokerAdapter
from broker_ibkr import IBKRBrokerAdapter
from backtester import Backtester

logger = logging.getLogger(__name__)


class TradingAgent:
    """
    Main trading agent orchestrator.
    Manages the entire real-time trading pipeline.
    """

    def __init__(self, config: TradingConfig):
        """
        Initialize trading agent

        Args:
            config: Trading configuration
        """
        self.config = config
        self.is_running = False
        self.shutdown_event = asyncio.Event()

        # Components
        self.tick_buffers: Optional[MultiSymbolTickBuffer] = None
        self.feature_builders: dict = {}
        self.model_engine: Optional[ModelEngine] = None
        self.signal_engines: dict = {}
        self.order_executor: Optional[OrderExecutor] = None
        self.stream_listener: Optional[BaseStreamListener] = None

        # Statistics
        self.start_time = 0.0
        self.total_ticks = 0
        self.total_predictions = 0
        self.total_signals = 0
        self.total_orders = 0

        logger.info("TradingAgent initialized")

    async def initialize(self) -> None:
        """Initialize all components"""
        logger.info("Initializing trading agent components...")

        # 1. Initialize tick buffers
        self.tick_buffers = MultiSymbolTickBuffer(
            symbols=self.config.symbols,
            max_ticks=self.config.features.tick_window_size,
            max_seconds=self.config.features.tick_window_seconds
        )
        logger.info(f"Tick buffers initialized for {len(self.config.symbols)} symbols")

        # 2. Initialize feature builders
        for symbol in self.config.symbols:
            tick_buffer = self.tick_buffers.get_buffer(symbol)
            self.feature_builders[symbol] = FeatureBuilder(
                tick_buffer=tick_buffer,
                rolling_windows=self.config.features.rolling_windows,
                enable_all=True
            )
        logger.info(f"Feature builders initialized")

        # 3. Initialize model engine
        self.model_engine = ModelEngine(
            model_path=self.config.model.model_path,
            model_type=self.config.model.model_type,
            threshold_buy=self.config.model.threshold_buy,
            threshold_sell=self.config.model.threshold_sell,
            confidence_min=self.config.model.confidence_min
        )
        self.model_engine.load_model()
        logger.info("Model engine loaded")

        # 4. Initialize signal engines
        for symbol in self.config.symbols:
            self.signal_engines[symbol] = SignalEngine(
                symbol=symbol,
                max_position_size=self.config.risk.max_position_size,
                max_trades_per_minute=self.config.risk.max_trades_per_minute,
                max_daily_loss=self.config.risk.max_daily_loss,
                max_daily_trades=self.config.risk.max_daily_trades,
                cooldown_after_trade=self.config.risk.cooldown_after_trade,
                volatility_threshold=self.config.risk.volatility_threshold,
                max_spread_bps=self.config.risk.max_spread_bps
            )
        logger.info("Signal engines initialized")

        # 5. Initialize broker and order executor
        if self.config.mode != 'backtest':
            broker_adapter = self._create_broker_adapter()
            self.order_executor = OrderExecutor(
                broker_adapter=broker_adapter,
                on_fill_callback=self._on_fill
            )
            await self.order_executor.connect()
            logger.info("Order executor connected")

        # 6. Initialize data stream listener
        if self.config.mode != 'backtest':
            self.stream_listener = create_stream_listener(
                provider=self.config.data_provider.provider,
                symbols=self.config.symbols,
                on_tick_callback=self._on_tick,
                api_key=self.config.data_provider.api_key,
                host=self.config.data_provider.host,
                port=self.config.data_provider.port,
                reconnect_delay=self.config.data_provider.reconnect_delay,
                heartbeat_interval=self.config.data_provider.heartbeat_interval
            )
            logger.info(f"Stream listener created for {self.config.data_provider.provider}")

        logger.info("All components initialized successfully")

    def _create_broker_adapter(self):
        """Create broker adapter based on configuration"""
        broker = self.config.broker.broker.lower()

        if broker == 'rithmic':
            return RithmicBrokerAdapter(
                host=self.config.broker.host,
                port=self.config.broker.port,
                username=self.config.broker.username,
                password=self.config.broker.password,
                account_id=self.config.broker.account_id,
                paper_trading=self.config.broker.paper_trading
            )

        elif broker == 'ibkr':
            return IBKRBrokerAdapter(
                host=self.config.broker.host,
                port=self.config.broker.port,
                client_id=1,
                account_id=self.config.broker.account_id,
                paper_trading=self.config.broker.paper_trading
            )

        else:
            raise ValueError(f"Unsupported broker: {broker}")

    async def start(self) -> None:
        """Start the trading agent"""
        logger.info("Starting trading agent...")
        self.is_running = True
        self.start_time = time.time()

        # Start data stream
        if self.stream_listener:
            stream_task = asyncio.create_task(self.stream_listener.start())

        # Start monitoring task
        monitor_task = asyncio.create_task(self._monitor_loop())

        # Wait for shutdown
        await self.shutdown_event.wait()

        # Cleanup
        logger.info("Shutting down trading agent...")
        self.is_running = False

        if self.stream_listener:
            await self.stream_listener.stop()

        if self.order_executor:
            await self.order_executor.cancel_all_orders()
            await self.order_executor.disconnect()

        logger.info("Trading agent stopped")

    def _on_tick(self, tick: Tick) -> None:
        """
        Main tick processing callback.
        This is the core of the real-time trading pipeline.

        Args:
            tick: Incoming tick data
        """
        try:
            self.total_ticks += 1

            # Add tick to buffer
            self.tick_buffers.add_tick(tick)

            # Build features
            feature_builder = self.feature_builders.get(tick.symbol)
            if not feature_builder:
                return

            features = feature_builder.build_features()
            if features is None:
                return  # Not enough data yet

            # Get model prediction
            prediction = self.model_engine.predict(features)
            self.total_predictions += 1

            # Generate trading signal
            signal_engine = self.signal_engines.get(tick.symbol)
            if not signal_engine:
                return

            signal = signal_engine.generate_signal(
                prediction=prediction,
                current_price=tick.last_price,
                spread_bps=tick.spread_bps,
                volatility=features[0] if len(features) > 0 else 0.0  # Simplified
            )

            # Execute signal if generated
            if signal:
                self.total_signals += 1
                asyncio.create_task(self._execute_signal(signal, tick))

        except Exception as e:
            logger.error(f"Error processing tick: {e}", exc_info=True)

    async def _execute_signal(self, signal: TradingSignal, tick: Tick) -> None:
        """
        Execute a trading signal.

        Args:
            signal: Trading signal to execute
            tick: Current tick data
        """
        if not self.order_executor:
            logger.warning("No order executor - signal ignored")
            return

        try:
            if signal.action == OrderAction.BUY:
                order = await self.order_executor.submit_market_order(
                    symbol=signal.symbol,
                    side=OrderSide.BUY,
                    quantity=signal.quantity,
                    metadata={'signal': signal.to_dict()}
                )
                self.total_orders += 1
                logger.info(f"Order submitted: {order.order_id}")

            elif signal.action == OrderAction.SELL:
                order = await self.order_executor.submit_market_order(
                    symbol=signal.symbol,
                    side=OrderSide.SELL,
                    quantity=signal.quantity,
                    metadata={'signal': signal.to_dict()}
                )
                self.total_orders += 1
                logger.info(f"Order submitted: {order.order_id}")

            elif signal.action in [OrderAction.CLOSE_LONG, OrderAction.CLOSE_SHORT]:
                # Determine side for closing
                side = OrderSide.SELL if signal.action == OrderAction.CLOSE_LONG else OrderSide.BUY

                order = await self.order_executor.submit_market_order(
                    symbol=signal.symbol,
                    side=side,
                    quantity=signal.quantity,
                    metadata={'signal': signal.to_dict(), 'closing': True}
                )
                self.total_orders += 1
                logger.info(f"Closing order submitted: {order.order_id}")

        except Exception as e:
            logger.error(f"Error executing signal: {e}", exc_info=True)

    def _on_fill(self, fill) -> None:
        """
        Callback for order fills.

        Args:
            fill: Fill notification
        """
        logger.info(f"Fill received: {fill.symbol} {fill.side.value} "
                   f"{fill.quantity} @ {fill.price:.2f}")

        # Update signal engine
        signal_engine = self.signal_engines.get(fill.symbol)
        if signal_engine:
            # Determine action from fill metadata
            if fill.side == OrderSide.BUY:
                action = OrderAction.BUY
            else:
                action = OrderAction.SELL

            signal_engine.on_trade_executed(
                action=action,
                quantity=fill.quantity,
                fill_price=fill.price
            )

    async def _monitor_loop(self) -> None:
        """Monitoring and logging loop"""
        while self.is_running:
            await asyncio.sleep(60)  # Every minute

            uptime = time.time() - self.start_time
            logger.info(f"[STATS] Uptime: {uptime:.0f}s | "
                       f"Ticks: {self.total_ticks} | "
                       f"Predictions: {self.total_predictions} | "
                       f"Signals: {self.total_signals} | "
                       f"Orders: {self.total_orders}")

            # Log buffer stats
            for symbol in self.config.symbols:
                buffer = self.tick_buffers.get_buffer(symbol)
                if buffer:
                    stats = buffer.get_stats()
                    logger.info(f"[{symbol}] Buffer: {stats['tick_count']} ticks, "
                               f"TPS: {buffer.estimate_ticks_per_second():.1f}")

            # Log signal engine stats
            for symbol, engine in self.signal_engines.items():
                stats = engine.get_stats()
                logger.info(f"[{symbol}] Position: {stats['position']}, "
                           f"Daily PnL: ${stats['daily_pnl']:.2f}, "
                           f"Trades: {stats['daily_trades']}")

    def stop(self) -> None:
        """Stop the trading agent"""
        logger.info("Stop requested")
        self.shutdown_event.set()


async def run_live_mode(config: TradingConfig) -> None:
    """Run in live/paper trading mode"""
    logger.info(f"Starting in {config.mode.upper()} mode")

    agent = TradingAgent(config)
    await agent.initialize()

    # Setup signal handlers
    loop = asyncio.get_event_loop()

    def signal_handler():
        logger.info("Received shutdown signal")
        agent.stop()

    loop.add_signal_handler(sys_signal.SIGINT, signal_handler)
    loop.add_signal_handler(sys_signal.SIGTERM, signal_handler)

    # Start agent
    await agent.start()


async def run_backtest_mode(config: TradingConfig) -> None:
    """Run in backtest mode"""
    logger.info("Starting BACKTEST mode")

    if not config.backtest or not config.backtest.data_path:
        logger.error("Backtest configuration missing")
        return

    # Initialize components
    symbol = config.symbols[0]  # Backtest first symbol
    tick_buffer = TickBuffer(
        max_ticks=config.features.tick_window_size,
        max_seconds=config.features.tick_window_seconds,
        symbol=symbol
    )

    feature_builder = FeatureBuilder(
        tick_buffer=tick_buffer,
        rolling_windows=config.features.rolling_windows
    )

    model_engine = ModelEngine(
        model_path=config.model.model_path,
        model_type=config.model.model_type,
        threshold_buy=config.model.threshold_buy,
        threshold_sell=config.model.threshold_sell,
        confidence_min=config.model.confidence_min
    )
    model_engine.load_model()

    signal_engine = SignalEngine(
        symbol=symbol,
        max_position_size=config.risk.max_position_size,
        max_trades_per_minute=config.risk.max_trades_per_minute,
        max_daily_loss=config.risk.max_daily_loss,
        max_daily_trades=config.risk.max_daily_trades,
        cooldown_after_trade=config.risk.cooldown_after_trade,
        volatility_threshold=config.risk.volatility_threshold,
        max_spread_bps=config.risk.max_spread_bps
    )

    # Create backtester
    backtester = Backtester(
        tick_buffer=tick_buffer,
        feature_builder=feature_builder,
        model_engine=model_engine,
        signal_engine=signal_engine,
        initial_capital=config.backtest.initial_capital,
        commission_per_contract=config.backtest.commission_per_contract,
        slippage_ticks=config.backtest.slippage_ticks
    )

    # Load tick data
    ticks = backtester.load_tick_data(config.backtest.data_path, symbol)

    # Run backtest
    results = backtester.run(ticks)

    # Print results
    backtester.print_summary()


def setup_logging(config: TradingConfig) -> None:
    """Setup logging configuration"""
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter(log_format))

    # File handler
    file_handler = logging.FileHandler(config.log_file)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(log_format))

    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, config.log_level.upper()))
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)


async def main():
    """Main entry point"""
    # Load configuration
    config_path = os.getenv('CONFIG_PATH', 'config.yaml')

    try:
        config = load_config(config_path)
    except FileNotFoundError:
        print(f"Configuration file not found: {config_path}")
        print("Please create a config.yaml file or set CONFIG_PATH environment variable")
        sys.exit(1)

    # Setup logging
    setup_logging(config)

    logger.info("="*60)
    logger.info("AI TRADING AGENT")
    logger.info("="*60)
    logger.info(f"Mode: {config.mode}")
    logger.info(f"Symbols: {config.symbols}")
    logger.info(f"Model: {config.model.model_path}")
    logger.info("="*60)

    # Run appropriate mode
    if config.mode == 'backtest':
        await run_backtest_mode(config)
    else:
        await run_live_mode(config)


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)

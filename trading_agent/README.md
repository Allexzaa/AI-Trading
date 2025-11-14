# AI Trading Agent - Real-Time Tick-Level Trading System

A production-ready, real-time AI trading agent that processes tick-level market data, runs ML predictions, and executes trades through multiple broker APIs.

## Features

- **Real-Time Market Data Streaming**: WebSocket connections to live data providers (Rithmic, IBKR, Polygon.io)
- **High-Performance Tick Processing**: Handles 100-500 ticks/second with microsecond timestamps
- **Advanced Feature Engineering**: 50+ microstructure features including bid-ask spread, order book imbalance, microprice, delta, velocity, and volatility
- **ML Model Inference**: Supports PyTorch, ONNX Runtime, and scikit-learn models with sub-millisecond latency
- **Risk Management**: Comprehensive safeguards including cooldowns, max trades, loss limits, and volatility filters
- **Multi-Broker Support**: Unified interface for Rithmic, Interactive Brokers, Alpaca, and more
- **Backtesting Engine**: Replay historical tick data with identical feature engineering and model inference
- **Async Architecture**: High-performance async/await design using asyncio
- **Production Logging**: Comprehensive logging with statistics and performance metrics

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Market Data Stream                        │
│          (WebSocket: Rithmic, IBKR, Polygon.io, Mock)           │
└─────────────────────┬───────────────────────────────────────────┘
                      │ Real-time ticks
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                        Tick Buffer                               │
│         (In-memory circular buffer, 5000 ticks)                 │
└─────────────────────┬───────────────────────────────────────────┘
                      │ Rolling window
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Feature Engineering                           │
│    (Spread, Midprice, Delta, Imbalance, Microprice, etc.)      │
└─────────────────────┬───────────────────────────────────────────┘
                      │ Feature vector
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                     ML Model Inference                           │
│         (PyTorch, ONNX, sklearn - <1ms latency)                 │
└─────────────────────┬───────────────────────────────────────────┘
                      │ Prediction
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Signal Engine                                │
│        (Risk checks, position management, thresholds)           │
└─────────────────────┬───────────────────────────────────────────┘
                      │ Trading signal
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Order Executor                               │
│           (Market/Limit orders, tracking, fills)                │
└─────────────────────┬───────────────────────────────────────────┘
                      │ Orders
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Broker API                                  │
│         (Rithmic, IBKR, Alpaca - Live/Paper)                    │
└─────────────────────────────────────────────────────────────────┘
```

## Folder Structure

```
trading_agent/
├── src/
│   ├── config.py              # Configuration management
│   ├── tick_buffer.py         # High-speed tick buffer
│   ├── tick_stream.py         # Market data stream listeners
│   ├── feature_builder.py     # Feature engineering layer
│   ├── model_engine.py        # ML model inference
│   ├── signal_engine.py       # Signal generation + risk
│   ├── order_executor.py      # Order execution interface
│   ├── broker_rithmic.py      # Rithmic broker adapter
│   ├── broker_ibkr.py         # IBKR broker adapter
│   ├── backtester.py          # Backtesting engine
│   └── main.py                # Main event loop
├── models/
│   └── trading_model.pt       # Trained ML model (PyTorch)
├── data/
│   └── tick_data.csv          # Historical tick data for backtesting
├── config.yaml                # Configuration file
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd trading_agent
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure the system:
```bash
# Copy and edit the configuration file
cp config.yaml my_config.yaml
# Edit my_config.yaml with your settings
```

4. Set environment variables (optional):
```bash
export POLYGON_API_KEY="your_polygon_api_key"
export RITHMIC_USERNAME="your_username"
export RITHMIC_PASSWORD="your_password"
export ACCOUNT_ID="your_account_id"
```

## Configuration

The `config.yaml` file controls all aspects of the trading system:

### Key Configuration Sections

#### Trading Mode
```yaml
mode: paper  # Options: 'live', 'paper', 'backtest'
```

#### Symbols
```yaml
symbols:
  - NQ  # E-mini NASDAQ-100 Futures
  - ES  # E-mini S&P 500 Futures
```

#### Data Provider
```yaml
data_provider:
  provider: mock  # Options: 'mock', 'polygon', 'rithmic', 'ibkr'
  api_key: ${POLYGON_API_KEY}
  reconnect_delay: 5
  heartbeat_interval: 30
```

#### Broker
```yaml
broker:
  broker: mock  # Options: 'mock', 'rithmic', 'ibkr', 'alpaca'
  paper_trading: true
  host: 127.0.0.1
  port: 7497
```

#### ML Model
```yaml
model:
  model_path: models/trading_model.pt
  model_type: pytorch  # Options: 'pytorch', 'onnx', 'sklearn'
  threshold_buy: 0.6
  threshold_sell: 0.6
  confidence_min: 0.5
```

#### Risk Management
```yaml
risk:
  max_position_size: 1
  max_trades_per_minute: 10
  max_daily_loss: 1000.0
  max_daily_trades: 100
  cooldown_after_trade: 5
  volatility_threshold: 0.05
  max_spread_bps: 10.0
```

## Usage

### 1. Running in Live Mode

Connect to real market data and execute live trades:

```bash
cd trading_agent/src
python main.py
```

The system will:
- Connect to the configured data provider
- Connect to the configured broker
- Start processing real-time ticks
- Generate ML predictions
- Execute trades based on signals

### 2. Running in Paper Trading Mode

Test with real market data but simulated executions:

```bash
# Edit config.yaml:
# mode: paper
# broker:
#   paper_trading: true

cd trading_agent/src
python main.py
```

### 3. Running in Backtest Mode

Test strategy on historical tick data:

```bash
# Edit config.yaml:
# mode: backtest
# backtest:
#   data_path: ../data/tick_data.csv

cd trading_agent/src
python main.py
```

Output:
```
============================================================
BACKTEST RESULTS
============================================================
Total Trades:        150
Winning Trades:      85
Losing Trades:       65
Win Rate:            56.67%

Net PnL:             $5,234.50
Total Commission:    $375.00
Avg PnL/Trade:       $34.90
Max Win:             $450.25
Max Loss:            -$235.00

Initial Capital:     $100,000.00
Final Capital:       $105,234.50
Return:              5.23%

Max Drawdown:        $1,245.00 (1.24%)
Sharpe Ratio:        1.85
Sortino Ratio:       2.34

Avg Holding Time:    125.3 seconds
============================================================
```

### 4. Using Custom Configuration

```bash
export CONFIG_PATH=/path/to/custom_config.yaml
cd trading_agent/src
python main.py
```

## Features in Detail

### Market Data Processing

The system processes real-time tick data including:
- Bid/Ask prices and sizes
- Last price and volume
- Microsecond timestamps
- Trade direction (buyer/seller aggressor)

**Tick Data Structure:**
```python
Tick(
    symbol='NQ',
    timestamp=1234567890.123456,
    bid=15000.00,
    ask=15000.25,
    bid_size=25,
    ask_size=30,
    last_price=15000.25,
    last_size=5
)
```

### Feature Engineering

The system computes 50+ features including:

1. **Spread Features**
   - Current bid-ask spread
   - Spread in basis points
   - Average spread
   - Spread volatility

2. **Price Features**
   - Midprice
   - Rolling returns (multiple windows)
   - Price changes
   - Velocity (rate of change)

3. **Order Book Features**
   - Order book imbalance: (bid_size - ask_size) / (bid_size + ask_size)
   - Microprice: volume-weighted price
   - Microprice momentum

4. **Market Microstructure**
   - Delta (buy-sell aggression)
   - Volume pressure
   - Trade flow imbalance

5. **Volatility**
   - Short-term volatility (multiple windows)
   - Rolling standard deviation of returns

### ML Model Integration

The system supports multiple ML frameworks:

**PyTorch Example:**
```python
import torch
import torch.nn as nn

class TradingModel(nn.Module):
    def __init__(self, input_size=50, hidden_size=64, output_size=3):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.softmax(x)
        return x

# Save model
model = TradingModel()
torch.jit.save(torch.jit.script(model), 'models/trading_model.pt')
```

**Model Output Format:**
- 3-class classification: [SELL_probability, HOLD_probability, BUY_probability]
- 2-class classification: [DOWN_probability, UP_probability]
- Regression: Single value (converted to buy/sell signal)

### Risk Management

Comprehensive risk controls:

1. **Position Limits**: Maximum position size per symbol
2. **Rate Limiting**: Max trades per minute
3. **Daily Limits**: Max trades and max loss per day
4. **Cooldown Periods**: Mandatory wait after each trade
5. **Market Quality Filters**: Spread and volatility thresholds
6. **PnL Tracking**: Real-time unrealized and realized PnL

### Broker Integration

#### Mock Broker (Testing)
```yaml
broker:
  broker: mock
  paper_trading: true
```

#### Interactive Brokers
```yaml
broker:
  broker: ibkr
  host: 127.0.0.1
  port: 7497  # TWS paper trading
  paper_trading: true
```

#### Rithmic
```yaml
broker:
  broker: rithmic
  host: rituz00100.rithmic.com
  port: 65000
  username: ${RITHMIC_USERNAME}
  password: ${RITHMIC_PASSWORD}
  account_id: ${ACCOUNT_ID}
```

## Data Format for Backtesting

Historical tick data should be in CSV or Parquet format with the following columns:

```csv
timestamp,bid,ask,bid_size,ask_size,last_price,last_size
1234567890.123456,15000.00,15000.25,25,30,15000.25,5
1234567890.234567,15000.25,15000.50,20,35,15000.50,3
...
```

## Performance Optimization

The system is optimized for low-latency trading:

- **Tick Buffer**: O(1) append operations using deque
- **Feature Computation**: Vectorized NumPy operations
- **Model Inference**: <1ms latency with ONNX Runtime
- **Async I/O**: Non-blocking WebSocket and order execution
- **Memory Management**: Circular buffers with automatic cleanup

## Monitoring and Logging

The system provides comprehensive logging:

```
2024-01-15 10:30:00 - INFO - TradingAgent initialized
2024-01-15 10:30:01 - INFO - Connected to IBKR TWS
2024-01-15 10:30:02 - INFO - Model loaded: models/trading_model.pt
2024-01-15 10:30:03 - INFO - Stream listener started
2024-01-15 10:31:00 - INFO - [STATS] Ticks: 3450 | Predictions: 150 | Signals: 3 | Orders: 3
2024-01-15 10:31:05 - INFO - Signal generated: BUY 1 NQ (confidence=0.78)
2024-01-15 10:31:05 - INFO - Order submitted: BUY 1 NQ @ MARKET
2024-01-15 10:31:05 - INFO - Fill received: NQ BUY 1 @ 15000.50
```

## Safety Features

1. **Automatic Reconnection**: Data stream and broker connections auto-reconnect
2. **Heartbeat Monitoring**: Detects connection issues
3. **Order Tracking**: All orders tracked with unique IDs
4. **Error Handling**: Comprehensive exception handling throughout
5. **Graceful Shutdown**: Cancels all orders and closes positions on exit

## Testing

Run with mock data provider and broker for safe testing:

```yaml
# config.yaml
mode: paper
data_provider:
  provider: mock
broker:
  broker: mock
  paper_trading: true
```

This generates synthetic tick data and simulates order execution without any real market connections.

## Troubleshooting

### Model Not Found
```
Error: Model file not found: models/trading_model.pt
Solution: The system will create a dummy model for testing. Replace with your trained model.
```

### Connection Failed
```
Error: Failed to connect to TWS
Solution: Ensure TWS/IB Gateway is running and accepting connections on the configured port.
```

### Insufficient Data
```
Warning: Insufficient ticks for feature computation
Solution: Wait for tick buffer to accumulate enough data (based on rolling_windows config).
```

## Production Deployment

### Recommendations

1. **Use Paper Trading First**: Test thoroughly in paper trading mode
2. **Monitor Logs**: Set up log monitoring and alerting
3. **Start Small**: Begin with small position sizes
4. **Test Extensively**: Run backtests on multiple time periods
5. **Have Kill Switch**: Implement external monitoring with ability to shut down
6. **Check Compliance**: Ensure compliance with broker and exchange rules

### Environment Setup

```bash
# Production environment variables
export CONFIG_PATH=/opt/trading/config.yaml
export LOG_LEVEL=INFO
export MODE=live

# Run as service (systemd example)
sudo systemctl start trading-agent
```

## Extending the System

### Adding a New Data Provider

1. Create new class inheriting from `BaseStreamListener`
2. Implement `connect()`, `subscribe()`, and `_parse_message()` methods
3. Add to factory function in `tick_stream.py`

### Adding a New Broker

1. Create new class inheriting from `BaseBrokerAdapter`
2. Implement required methods: `connect()`, `submit_order()`, `cancel_order()`
3. Add to broker factory in `main.py`

### Adding New Features

1. Add feature computation method to `FeatureBuilder`
2. Update `get_feature_names()` method
3. Retrain ML model with new features

## License

Copyright 2024. All rights reserved.

## Disclaimer

This software is provided for educational and research purposes only. Trading futures and other financial instruments involves substantial risk of loss. Past performance is not indicative of future results. Use at your own risk.

## Support

For issues, questions, or contributions, please open an issue on GitHub.

---

**Built with Python, PyTorch, and ❤️ for quantitative trading**

"""
ML Model Inference Engine
Loads and runs ML models for real-time prediction.
Supports PyTorch, ONNX Runtime, and scikit-learn models.
Tracks inference latency and provides confidence scoring.
"""

import os
import time
import numpy as np
from typing import Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod
import logging
from enum import Enum

logger = logging.getLogger(__name__)


class PredictionSignal(Enum):
    """Trading signal enumeration"""
    BUY = 1
    SELL = -1
    HOLD = 0


class ModelPrediction:
    """Container for model prediction results"""

    def __init__(self,
                 signal: PredictionSignal,
                 probability: float,
                 confidence: float,
                 raw_output: np.ndarray,
                 latency_ms: float):
        """
        Initialize prediction result

        Args:
            signal: Predicted signal (BUY/SELL/HOLD)
            probability: Probability of the predicted class
            confidence: Model confidence score
            raw_output: Raw model output (logits or probabilities)
            latency_ms: Inference latency in milliseconds
        """
        self.signal = signal
        self.probability = probability
        self.confidence = confidence
        self.raw_output = raw_output
        self.latency_ms = latency_ms
        self.timestamp = time.time()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'signal': self.signal.name,
            'signal_value': self.signal.value,
            'probability': float(self.probability),
            'confidence': float(self.confidence),
            'latency_ms': float(self.latency_ms),
            'timestamp': self.timestamp
        }


class BaseModel(ABC):
    """Abstract base class for ML models"""

    def __init__(self, model_path: str):
        """
        Initialize model

        Args:
            model_path: Path to model file
        """
        self.model_path = model_path
        self.model = None
        self.is_loaded = False

        # Statistics
        self.total_inferences = 0
        self.total_latency_ms = 0.0
        self.avg_latency_ms = 0.0

    @abstractmethod
    def load(self) -> None:
        """Load model from file"""
        pass

    @abstractmethod
    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        Run inference on features

        Args:
            features: Feature vector (1D or 2D numpy array)

        Returns:
            Raw model output
        """
        pass

    def _update_stats(self, latency_ms: float) -> None:
        """Update inference statistics"""
        self.total_inferences += 1
        self.total_latency_ms += latency_ms
        self.avg_latency_ms = self.total_latency_ms / self.total_inferences


class PyTorchModel(BaseModel):
    """PyTorch model wrapper"""

    def load(self) -> None:
        """Load PyTorch model"""
        try:
            import torch

            logger.info(f"Loading PyTorch model from: {self.model_path}")

            if not os.path.exists(self.model_path):
                logger.warning(f"Model file not found: {self.model_path}")
                logger.warning("Creating a dummy model for testing")
                self._create_dummy_model()
                return

            # Load model
            self.model = torch.jit.load(self.model_path)
            self.model.eval()

            self.is_loaded = True
            logger.info("PyTorch model loaded successfully")

        except ImportError:
            logger.error("PyTorch not installed. Install with: pip install torch")
            raise
        except Exception as e:
            logger.error(f"Error loading PyTorch model: {e}", exc_info=True)
            raise

    def _create_dummy_model(self) -> None:
        """Create a dummy model for testing when real model is not available"""
        import torch
        import torch.nn as nn

        class DummyModel(nn.Module):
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

        self.model = DummyModel()
        self.model.eval()
        self.is_loaded = True

        logger.info("Dummy PyTorch model created for testing")

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Run PyTorch inference"""
        import torch

        if not self.is_loaded:
            raise RuntimeError("Model not loaded")

        # Ensure 2D shape
        if features.ndim == 1:
            features = features.reshape(1, -1)

        # Convert to tensor
        input_tensor = torch.tensor(features, dtype=torch.float32)

        # Run inference
        start_time = time.perf_counter()

        with torch.no_grad():
            output = self.model(input_tensor)

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        self._update_stats(latency_ms)

        # Convert to numpy
        return output.numpy()


class ONNXModel(BaseModel):
    """ONNX Runtime model wrapper"""

    def load(self) -> None:
        """Load ONNX model"""
        try:
            import onnxruntime as ort

            logger.info(f"Loading ONNX model from: {self.model_path}")

            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model file not found: {self.model_path}")

            # Create inference session
            self.model = ort.InferenceSession(
                self.model_path,
                providers=['CPUExecutionProvider']
            )

            # Get input/output names
            self.input_name = self.model.get_inputs()[0].name
            self.output_name = self.model.get_outputs()[0].name

            self.is_loaded = True
            logger.info("ONNX model loaded successfully")

        except ImportError:
            logger.error("ONNX Runtime not installed. Install with: pip install onnxruntime")
            raise
        except Exception as e:
            logger.error(f"Error loading ONNX model: {e}", exc_info=True)
            raise

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Run ONNX inference"""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")

        # Ensure 2D shape
        if features.ndim == 1:
            features = features.reshape(1, -1)

        # Ensure float32
        features = features.astype(np.float32)

        # Run inference
        start_time = time.perf_counter()

        output = self.model.run(
            [self.output_name],
            {self.input_name: features}
        )[0]

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        self._update_stats(latency_ms)

        return output


class SklearnModel(BaseModel):
    """Scikit-learn model wrapper"""

    def load(self) -> None:
        """Load scikit-learn model"""
        try:
            import joblib

            logger.info(f"Loading scikit-learn model from: {self.model_path}")

            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model file not found: {self.model_path}")

            # Load model
            self.model = joblib.load(self.model_path)

            self.is_loaded = True
            logger.info("Scikit-learn model loaded successfully")

        except ImportError:
            logger.error("Scikit-learn not installed. Install with: pip install scikit-learn")
            raise
        except Exception as e:
            logger.error(f"Error loading scikit-learn model: {e}", exc_info=True)
            raise

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Run scikit-learn inference"""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")

        # Ensure 2D shape
        if features.ndim == 1:
            features = features.reshape(1, -1)

        # Run inference
        start_time = time.perf_counter()

        # Try to get probabilities
        if hasattr(self.model, 'predict_proba'):
            output = self.model.predict_proba(features)
        else:
            # If no probabilities, just get predictions
            output = self.model.predict(features).reshape(-1, 1)

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        self._update_stats(latency_ms)

        return output


class ModelEngine:
    """
    Main model inference engine.
    Handles model loading, inference, and signal generation.
    """

    def __init__(self,
                 model_path: str,
                 model_type: str = 'pytorch',
                 threshold_buy: float = 0.6,
                 threshold_sell: float = 0.6,
                 confidence_min: float = 0.5):
        """
        Initialize model engine

        Args:
            model_path: Path to model file
            model_type: Type of model ('pytorch', 'onnx', 'sklearn')
            threshold_buy: Probability threshold for BUY signal
            threshold_sell: Probability threshold for SELL signal
            confidence_min: Minimum confidence to generate signal
        """
        self.model_path = model_path
        self.model_type = model_type.lower()
        self.threshold_buy = threshold_buy
        self.threshold_sell = threshold_sell
        self.confidence_min = confidence_min

        self.model: Optional[BaseModel] = None

        # Statistics
        self.total_predictions = 0
        self.buy_signals = 0
        self.sell_signals = 0
        self.hold_signals = 0

        logger.info(f"ModelEngine initialized: type={model_type}, path={model_path}")

    def load_model(self) -> None:
        """Load the ML model"""
        if self.model_type == 'pytorch':
            self.model = PyTorchModel(self.model_path)
        elif self.model_type == 'onnx':
            self.model = ONNXModel(self.model_path)
        elif self.model_type == 'sklearn':
            self.model = SklearnModel(self.model_path)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        self.model.load()
        logger.info("Model loaded successfully")

    def predict(self, features: np.ndarray) -> ModelPrediction:
        """
        Run inference and generate trading signal

        Args:
            features: Feature vector (1D numpy array)

        Returns:
            ModelPrediction object with signal and metadata
        """
        if self.model is None or not self.model.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Run model inference
        start_time = time.perf_counter()
        raw_output = self.model.predict(features)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        # Parse output (assuming 3-class: [SELL, HOLD, BUY] or [DOWN, NEUTRAL, UP])
        if raw_output.shape[1] == 3:
            probs = raw_output[0]
            prob_sell = probs[0]
            prob_hold = probs[1]
            prob_buy = probs[2]
        elif raw_output.shape[1] == 2:
            # Binary classification: [DOWN, UP]
            probs = raw_output[0]
            prob_sell = probs[0]
            prob_buy = probs[1]
            prob_hold = 0.0
        else:
            # Single output (regression or binary logit)
            value = raw_output[0][0]
            if value > 0.5:
                prob_buy = value
                prob_sell = 1.0 - value
            else:
                prob_sell = 1.0 - value
                prob_buy = value
            prob_hold = 0.0

        # Determine signal based on thresholds
        confidence = max(prob_buy, prob_sell)

        if prob_buy > self.threshold_buy and prob_buy > prob_sell and confidence >= self.confidence_min:
            signal = PredictionSignal.BUY
            probability = prob_buy
            self.buy_signals += 1
        elif prob_sell > self.threshold_sell and prob_sell > prob_buy and confidence >= self.confidence_min:
            signal = PredictionSignal.SELL
            probability = prob_sell
            self.sell_signals += 1
        else:
            signal = PredictionSignal.HOLD
            probability = prob_hold if prob_hold > 0 else max(prob_buy, prob_sell)
            self.hold_signals += 1

        self.total_predictions += 1

        prediction = ModelPrediction(
            signal=signal,
            probability=probability,
            confidence=confidence,
            raw_output=raw_output,
            latency_ms=latency_ms
        )

        logger.debug(f"Prediction: {signal.name} (prob={probability:.3f}, conf={confidence:.3f}, latency={latency_ms:.2f}ms)")

        return prediction

    def get_stats(self) -> Dict[str, Any]:
        """Get model engine statistics"""
        stats = {
            'model_path': self.model_path,
            'model_type': self.model_type,
            'is_loaded': self.model is not None and self.model.is_loaded,
            'total_predictions': self.total_predictions,
            'buy_signals': self.buy_signals,
            'sell_signals': self.sell_signals,
            'hold_signals': self.hold_signals,
            'threshold_buy': self.threshold_buy,
            'threshold_sell': self.threshold_sell,
            'confidence_min': self.confidence_min
        }

        if self.model:
            stats.update({
                'total_inferences': self.model.total_inferences,
                'avg_latency_ms': self.model.avg_latency_ms
            })

        return stats

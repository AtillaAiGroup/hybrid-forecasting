"""Hybrid ML + deep-learning forecasting, from scratch. By AtillAI (atillai.ir)."""
from .data import KINDS, load_csv, synthetic_series
from .ensemble import Conformal, HybridForecaster, Ridge
from .advanced import DeepARLite, NBEATS, PatchTSTLite, TFTLite
from .gbt import GradientBoosting
from .lstm import LSTMForecaster

__version__ = "0.1.0"
__all__ = ["KINDS", "load_csv", "synthetic_series", "Conformal", "HybridForecaster",
           "Ridge", "GradientBoosting", "LSTMForecaster", "PatchTSTLite", "NBEATS",
           "DeepARLite", "TFTLite", "__version__"]

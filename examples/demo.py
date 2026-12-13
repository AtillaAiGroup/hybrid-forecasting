"""Minimal library demo: python examples/demo.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hybrid_forecasting import HybridForecaster, synthetic_series

series = synthetic_series("trend_seasonal")  # labelled synthetic
model = HybridForecaster(fast=True).fit(series)
print("next 7:", [round(v, 1) for v in model.forecast(7)["point"]])

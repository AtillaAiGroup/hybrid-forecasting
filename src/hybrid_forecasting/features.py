"""Lag / rolling / calendar features for the tree and ridge models."""
from __future__ import annotations
import math, statistics

LAGS = (1, 2, 3, 7, 14)
WINDOWS = (7, 14)

def feature_row(series: list[float], t: int, period: int = 7) -> list[float]:
    """Features to predict series[t] using only values before t."""
    row = [series[t - lag] for lag in LAGS]
    for w in WINDOWS:
        seg = series[t - w:t]
        row += [statistics.fmean(seg), statistics.pstdev(seg) if len(seg) > 1 else 0.0]
    row += [series[t - 1] - series[t - 2], series[t - 1] - series[t - 7]]
    row += [math.sin(2 * math.pi * t / period), math.cos(2 * math.pi * t / period)]
    return row

FEATURE_NAMES = ([f"lag{lag}" for lag in LAGS]
                 + [f"{s}{w}" for w in WINDOWS for s in ("mean", "std")]
                 + ["diff1", "diff7", "sin_period", "cos_period"])

def make_xy(series: list[float], period: int = 7) -> tuple[list[list[float]], list[float], list[int]]:
    start = max(max(LAGS), max(WINDOWS))
    X = [feature_row(series, t, period) for t in range(start, len(series))]
    y = series[start:]
    return X, y, list(range(start, len(series)))

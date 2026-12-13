"""Forecast accuracy metrics."""
from __future__ import annotations
import math, statistics

def mae(a, p): return statistics.fmean(abs(x - y) for x, y in zip(a, p))
def rmse(a, p): return math.sqrt(statistics.fmean((x - y) ** 2 for x, y in zip(a, p)))
def mape(a, p):
    pairs = [(x, y) for x, y in zip(a, p) if x != 0]
    return 100 * statistics.fmean(abs(x - y) / abs(x) for x, y in pairs) if pairs else float("nan")
def mase(a, p, train, period=7):
    scale = statistics.fmean(abs(train[i] - train[i - period]) for i in range(period, len(train)))
    return mae(a, p) / scale if scale else float("nan")
def coverage(a, lo, hi): return statistics.fmean(1.0 if l <= x <= h else 0.0 for x, l, h in zip(a, lo, hi))
def width(lo, hi): return statistics.fmean(h - l for l, h in zip(lo, hi))
def summary(a, p, train=None):
    d = {"n": len(a), "MAE": round(mae(a, p), 4), "RMSE": round(rmse(a, p), 4), "MAPE%": round(mape(a, p), 2)}
    if train: d["MASE"] = round(mase(a, p, train), 4)
    return d

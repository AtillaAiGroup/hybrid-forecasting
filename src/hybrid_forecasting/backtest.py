"""Walk-forward (expanding window) one-step backtest for GBT / Ridge / seasonal-naive."""
from __future__ import annotations
from .features import feature_row, make_xy
from .gbt import GradientBoosting
from .ensemble import Ridge
from . import metrics

def walk_forward(series, period=7, min_train=None, refit_every=7):
    n = len(series); start = min_train or max(60, n // 2)
    actual, preds = [], {"gbt": [], "ridge": [], "seasonal_naive": []}
    gbt = ridge = None
    for t in range(start, n):
        if gbt is None or (t - start) % refit_every == 0:
            X, y, _ = make_xy(series[:t], period)
            gbt = GradientBoosting(n_trees=80).fit(X, y); ridge = Ridge().fit(X, y)
        row = feature_row(series, t, period)
        actual.append(series[t])
        preds["gbt"].append(gbt.predict_one(row))
        preds["ridge"].append(ridge.predict_one(row))
        preds["seasonal_naive"].append(series[t - period])
    train = series[:start]
    return {"actual": actual, "preds": preds,
            "metrics": {k: metrics.summary(actual, v, train) for k, v in preds.items()}}

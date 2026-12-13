"""Ridge baseline, stacking ensemble and split-conformal intervals."""
from __future__ import annotations
import math, statistics
from .advanced import DeepARLite, NBEATS, PatchTSTLite, TFTLite
from .features import feature_row, make_xy
from .gbt import GradientBoosting
from .lstm import LSTMForecaster

def _solve(A, b):
    n = len(b); M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col] or 1e-12
        M[col] = [v / d for v in M[col]]
        for r in range(n):
            if r != col and M[r][col]:
                factor = M[r][col]
                M[r] = [v - factor * w for v, w in zip(M[r], M[col])]
    return [M[i][n] for i in range(n)]

class Ridge:
    def __init__(self, lam=1.0): self.lam, self.w, self.mu, self.sd = lam, [], [], []
    def fit(self, X, y):
        d = len(X[0]); self.mu = [statistics.fmean(c) for c in zip(*X)]
        self.sd = [statistics.pstdev(c) or 1.0 for c in zip(*X)]; ym = statistics.fmean(y)
        Z = [[(x[j] - self.mu[j]) / self.sd[j] for j in range(d)] for x in X]
        A = [[sum(Z[i][a] * Z[i][b] for i in range(len(Z))) + (self.lam if a == b else 0) for b in range(d)] for a in range(d)]
        rhs = [sum(Z[i][a] * (y[i] - ym) for i in range(len(Z))) for a in range(d)]
        self.w, self.ym = _solve(A, rhs), ym
        return self
    def predict_one(self, x): return self.ym + sum(self.w[j] * (x[j] - self.mu[j]) / self.sd[j] for j in range(len(x)))
    def predict(self, X): return [self.predict_one(x) for x in X]

class Conformal:
    """Split-conformal interval from validation residuals."""
    def __init__(self, alpha=0.1): self.alpha, self.q = alpha, 0.0
    def fit(self, actual, pred):
        resid = sorted(abs(a - p) for a, p in zip(actual, pred))
        k = min(len(resid) - 1, math.ceil((len(resid) + 1) * (1 - self.alpha)) - 1)
        self.q = resid[max(k, 0)]
        return self
    def interval(self, pred): return [p - self.q for p in pred], [p + self.q for p in pred]

BASE_NAMES = ("gbt", "ridge", "lstm", "patchtst", "nbeats", "deepar", "tft")

class HybridForecaster:
    """Seven base models stacked by a ridge meta-learner + conformal band.

    Bases: gradient-boosted trees and ridge on lag features; LSTM,
    PatchTST-lite, N-BEATS, DeepAR-lite and TFT-lite on the raw sequence.
    Protocol: bases train on the first 80%; the last 20% (validation) fits
    only stacking weights and conformal calibration. The same bases then
    forecast forward — no silent retraining, so validation metrics describe
    exactly the models that produce the forecast.
    """
    def __init__(self, period=7, alpha=0.1, fast=False):
        self.period, self.alpha, self.fast = period, alpha, fast

    def _bases(self, series):
        X, y, _ = make_xy(series, self.period)
        e = 2 if self.fast else None
        models = {
            "gbt": GradientBoosting().fit(X, y),
            "ridge": Ridge().fit(X, y),
            "lstm": LSTMForecaster(epochs=e or 30).fit(series),
            "patchtst": PatchTSTLite(epochs=e or 16).fit(series),
            "nbeats": NBEATS(epochs=e or 20).fit(series),
            "deepar": DeepARLite(epochs=e or 16).fit(series),
            "tft": TFTLite(epochs=e or 12).fit(series),
        }
        return models

    def _base_preds(self, series, ts):
        rows = [feature_row(series, t, self.period) for t in ts]
        preds = {"gbt": self.bases["gbt"].predict(rows),
                 "ridge": self.bases["ridge"].predict(rows)}
        for name in BASE_NAMES[2:]:
            preds[name] = [self.bases[name].predict_next(series[:t]) for t in ts]
        return preds

    def fit(self, series):
        n = len(series); cut = int(n * 0.8)
        train, val_ts = series[:cut], list(range(cut, n))
        self.bases = self._bases(train)
        preds = self._base_preds(series, val_ts)
        actual = series[cut:]
        Z = [[preds[k][i] for k in BASE_NAMES] for i in range(len(actual))]
        self.meta = Ridge(lam=1.0).fit(Z, actual)
        self.val = {"actual": actual, "base": preds, "stack": self.meta.predict(Z), "train": train}
        self.conformal = Conformal(self.alpha).fit(actual, self.val["stack"])
        self.series = list(series)
        return self

    def forecast(self, horizon=14):
        hist, out = list(self.series), []
        for _ in range(horizon):
            preds = self._base_preds(hist, [len(hist)])
            z = [[preds[k][0] for k in BASE_NAMES]]
            nxt = self.meta.predict(z)[0]
            out.append(nxt); hist.append(nxt)
        lo, hi = self.conformal.interval(out)
        return {"point": out, "lo": lo, "hi": hi, "alpha": self.alpha}

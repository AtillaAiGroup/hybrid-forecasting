"""Single-layer LSTM forecaster from scratch: manual BPTT + Adam.

Univariate input (scaled), window -> next value. Pure stdlib; sized for
teaching and small series, not for large-scale training.
"""
from __future__ import annotations
import math, random, statistics

def _sig(x): return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))

class LSTMForecaster:
    def __init__(self, window=12, hidden=10, epochs=30, lr=0.01, seed=7):
        self.window, self.hidden, self.epochs, self.lr = window, hidden, epochs, lr
        rng = random.Random(seed); H = hidden
        s = lambda fan: rng.uniform(-1, 1) / math.sqrt(fan)
        self.W = [[s(1) for _ in range(4 * H)]]                    # input -> gates
        self.U = [[s(H) for _ in range(4 * H)] for _ in range(H)]  # hidden -> gates
        self.b = [0.0] * (4 * H)
        for j in range(H): self.b[H + j] = 1.0                     # forget-gate bias
        self.v = [s(H) for _ in range(H)]; self.bv = 0.0
        self.mu = self.sd = 0.0; self.loss_history: list[float] = []

    # -- forward over one window, returns (pred_scaled, cache)
    def _forward(self, xs):
        H = self.hidden; h = [0.0] * H; c = [0.0] * H; cache = []
        for x in xs:
            z = [self.W[0][j] * x + self.b[j] for j in range(4 * H)]
            for k in range(H):
                hk, uk = h[k], self.U[k]
                z = [zj + hk * uj for zj, uj in zip(z, uk)]
            i = [_sig(z[j]) for j in range(H)]; f = [_sig(z[H + j]) for j in range(H)]
            o = [_sig(z[2 * H + j]) for j in range(H)]; g = [math.tanh(z[3 * H + j]) for j in range(H)]
            c_new = [f[j] * c[j] + i[j] * g[j] for j in range(H)]
            h_new = [o[j] * math.tanh(c_new[j]) for j in range(H)]
            cache.append((x, h, c, i, f, o, g, c_new)); h, c = h_new, c_new
        return sum(self.v[j] * h[j] for j in range(H)) + self.bv, (cache, h)

    def _backward(self, cache_h, dy):
        cache, h = cache_h; H = self.hidden
        gW = [0.0] * (4 * H); gU = [[0.0] * (4 * H) for _ in range(H)]; gb = [0.0] * (4 * H)
        gv = [dy * h[j] for j in range(H)]; gbv = dy
        dh = [dy * self.v[j] for j in range(H)]; dc = [0.0] * H
        for x, h_prev, c_prev, i, f, o, g, c in reversed(cache):
            tanh_c = [math.tanh(c[j]) for j in range(H)]
            do = [dh[j] * tanh_c[j] for j in range(H)]
            dc = [dc[j] + dh[j] * o[j] * (1 - tanh_c[j] ** 2) for j in range(H)]
            df = [dc[j] * c_prev[j] for j in range(H)]
            di = [dc[j] * g[j] for j in range(H)]
            dg = [dc[j] * i[j] for j in range(H)]
            dc_prev = [dc[j] * f[j] for j in range(H)]
            dz = ([di[j] * i[j] * (1 - i[j]) for j in range(H)]
                  + [df[j] * f[j] * (1 - f[j]) for j in range(H)]
                  + [do[j] * o[j] * (1 - o[j]) for j in range(H)]
                  + [dg[j] * (1 - g[j] ** 2) for j in range(H)])
            for j in range(4 * H):
                gW[j] += dz[j] * x; gb[j] += dz[j]
                for k in range(H): gU[k][j] += dz[j] * h_prev[k]
            dh = [sum(dzj * ukj for dzj, ukj in zip(dz, self.U[k])) for k in range(H)]
            dc = dc_prev
        return gW, gU, gb, gv, gbv

    def fit(self, series):
        self.mu = statistics.fmean(series); self.sd = statistics.pstdev(series) or 1.0
        s = [(v - self.mu) / self.sd for v in series]
        samples = [(s[t - self.window:t], s[t]) for t in range(self.window, len(s))]
        # Adam state
        params = [self.W[0], self.b, self.v] + self.U
        m = [[0.0] * len(p) for p in params]; vv = [[0.0] * len(p) for p in params]
        mb = vb = 0.0; step = 0
        for _ in range(self.epochs):
            total = 0.0
            for xs, target in samples:
                pred, cache_h = self._forward(xs)
                err = pred - target; total += err * err
                grads = self._backward(cache_h, 2 * err)
                gW, gU, gb, gv, gbv = grads
                glist = [gW, gb, gv] + gU
                step += 1
                for pi, (p, gr) in enumerate(zip(params, glist)):
                    for j in range(len(p)):
                        gj = max(-5.0, min(5.0, gr[j]))
                        m[pi][j] = 0.9 * m[pi][j] + 0.1 * gj
                        vv[pi][j] = 0.999 * vv[pi][j] + 0.001 * gj * gj
                        mh = m[pi][j] / (1 - 0.9 ** step); vh = vv[pi][j] / (1 - 0.999 ** step)
                        p[j] -= self.lr * mh / (math.sqrt(vh) + 1e-8)
                mb = 0.9 * mb + 0.1 * gbv; vb = 0.999 * vb + 0.001 * gbv ** 2
                self.bv -= self.lr * (mb / (1 - 0.9 ** step)) / (math.sqrt(vb / (1 - 0.999 ** step)) + 1e-8)
            self.loss_history.append(total / max(len(samples), 1))
        return self

    def predict_next(self, history):
        xs = [(v - self.mu) / self.sd for v in history[-self.window:]]
        pred, _ = self._forward(xs)
        return pred * self.sd + self.mu

    def forecast(self, history, horizon):
        hist = list(history); out = []
        for _ in range(horizon):
            nxt = self.predict_next(hist); out.append(nxt); hist.append(nxt)
        return out

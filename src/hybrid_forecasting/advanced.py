"""Advanced forecasters from scratch, trained by the mini-autograd engine.

PatchTST-lite (patch Transformer), N-BEATS, DeepAR-lite (probabilistic GRU
with Gaussian head) and TFT-lite (gated variable selection + GRU + attention
pooling). "Lite" is honest: same architectural ideas as the papers, small
dimensions so pure-Python training finishes in seconds-to-a-minute.
"""
from __future__ import annotations
import math, random, statistics
from . import autograd as ag
from .features import feature_row

class _Base:
    window = 28
    def _scale_fit(self, series):
        self.mu = statistics.fmean(series); self.sd = statistics.pstdev(series) or 1.0
        return [(v - self.mu) / self.sd for v in series]
    def _train(self, series, epochs, lr, loss_fn, batch=16, stride=2):
        s = self._scale_fit(series)
        samples = [(s[t - self.window:t], s[t], t)
                   for t in range(self.window, len(s), stride)]
        opt = ag.Adam(self.params(), lr=lr); self.loss_history = []
        for _ in range(epochs):
            total = 0.0
            for lo in range(0, len(samples), batch):
                chunk = samples[lo:lo + batch]
                opt.zero_grad()
                loss = None
                for xs, target, t in chunk:
                    one = loss_fn(xs, target, t, series)
                    total += one.data[0][0]
                    loss = one if loss is None else ag.add(loss, one)
                ag.scale(loss, 1.0 / len(chunk)).backward(); opt.step()
            self.loss_history.append(total / max(len(samples), 1))
        return self
    def predict_next(self, history):
        xs = [(v - self.mu) / self.sd for v in history[-self.window:]]
        return self._predict_scaled(xs, len(history), history) * self.sd + self.mu
    def forecast(self, history, horizon):
        hist, out = list(history), []
        for _ in range(horizon):
            nxt = self.predict_next(hist); out.append(nxt); hist.append(nxt)
        return out
    def params(self): raise NotImplementedError
    def _predict_scaled(self, xs, t, history): raise NotImplementedError

def _linear(rng, din, dout):
    return ag.param(din, dout, rng), ag.const([[0.0] * dout])
def _apply(x, wb): return ag.add_bias(ag.matmul(x, wb[0]), wb[1])

class PatchTSTLite(_Base):
    """Patching (patch=7, stride=7) + 1 Transformer encoder layer + flatten head."""
    def __init__(self, window=56, patch=7, d=12, epochs=16, lr=0.005, seed=11):
        self.window, self.patch, self.d, self.epochs, self.lr = window, patch, d, epochs, lr
        self.n_patch = window // patch
        rng = random.Random(seed)
        self.proj = _linear(rng, patch, d)
        self.pos = ag.param(self.n_patch, d, rng, scale=0.05)
        self.wq, self.wk, self.wv, self.wo = (_linear(rng, d, d) for _ in range(4))
        self.ff1, self.ff2 = _linear(rng, d, 2 * d), _linear(rng, 2 * d, d)
        self.head = _linear(rng, self.n_patch * d, 1)
    def params(self):
        ps = [self.pos]
        for wb in (self.proj, self.wq, self.wk, self.wv, self.wo, self.ff1, self.ff2, self.head): ps += list(wb)
        return ps
    def _forward(self, xs):
        patches = ag.const([xs[i * self.patch:(i + 1) * self.patch] for i in range(self.n_patch)])
        x = ag.add(_apply(patches, self.proj), self.pos)
        q, k, v = _apply(x, self.wq), _apply(x, self.wk), _apply(x, self.wv)
        attn = ag.softmax_rows(ag.scale(ag.matmul(q, ag.transpose(k)), 1 / math.sqrt(self.d)))
        x = ag.add(x, _apply(ag.matmul(attn, v), self.wo))
        x = ag.add(x, _apply(ag.relu(_apply(x, self.ff1)), self.ff2))
        return _apply(ag.flatten(x), self.head)
    def fit(self, series):
        return self._train(series, self.epochs, self.lr, lambda xs, y, t, s: ag.mse(self._forward(xs), y))
    def _predict_scaled(self, xs, t, history): return self._forward(xs).data[0][0]

class NBEATS(_Base):
    """N-BEATS: trend (polynomial) + seasonality (Fourier) + generic blocks,
    doubly-residual stacking. Horizon-1 head; multi-step is iterative."""
    def __init__(self, window=28, hidden=24, epochs=20, lr=0.003, seed=13):
        self.window, self.hidden, self.epochs, self.lr = window, hidden, epochs, lr
        rng = random.Random(seed); self.blocks = []
        for kind, theta in (("trend", 3), ("season", 6), ("generic", window)):
            self.blocks.append((kind, _linear(rng, window, hidden), _linear(rng, hidden, hidden),
                                _linear(rng, hidden, theta), _linear(rng, hidden, theta)))
    def params(self):
        ps = []
        for _, a, b, c, d in self.blocks: ps += list(a) + list(b) + list(c) + list(d)
        return ps
    def _basis(self, kind, length):
        if kind == "trend":
            return [[(i / max(length - 1, 1)) ** p for p in range(3)] for i in range(length)]
        if kind == "season":
            return [[f(2 * math.pi * k * i / 7) for k in (1, 2, 3) for f in (math.sin, math.cos)]
                    for i in range(length)]
        return [[1.0 if i == j else 0.0 for j in range(length)] for i in range(length)]
    def _forward(self, xs):
        resid = ag.const([xs]); forecast = None
        for kind, l1, l2, theta_b, theta_f in self.blocks:
            h = ag.relu(_apply(ag.relu(_apply(resid, l1)), l2))
            basis = self._basis(kind, self.window)
            back = ag.matmul(_apply(h, theta_b),
                             ag.const([[basis[i][j] for i in range(self.window)]
                                       for j in range(len(basis[0]))]))
            resid = ag.add(resid, ag.scale(back, -1.0))
            fwd_basis = self._basis(kind, self.window + 1)[-1]
            f = ag.matmul(_apply(h, theta_f), ag.const([[v] for v in fwd_basis]))
            forecast = f if forecast is None else ag.add(forecast, f)
        return forecast
    def fit(self, series):
        return self._train(series, self.epochs, self.lr, lambda xs, y, t, s: ag.mse(self._forward(xs), y))
    def _predict_scaled(self, xs, t, history): return self._forward(xs).data[0][0]

def _gru_params(rng, din, hidden):
    return _linear(rng, din, 3 * hidden), _linear(rng, hidden, 3 * hidden)
def _gru_step(x, h, wx, wh):
    H = len(h.data[0])
    gx, gh = _apply(x, wx), _apply(h, wh)
    z = ag.sigmoid(ag.add(ag.slice_cols(gx, 0, H), ag.slice_cols(gh, 0, H)))
    r = ag.sigmoid(ag.add(ag.slice_cols(gx, H, 2 * H), ag.slice_cols(gh, H, 2 * H)))
    n = ag.tanh(ag.add(ag.slice_cols(gx, 2 * H, 3 * H),
                       ag.mul(r, ag.slice_cols(gh, 2 * H, 3 * H))))
    return ag.add(ag.mul(ag.add(ag.scale(z, -1.0), ag.const([[1.0] * H])), n), ag.mul(z, h))

class DeepARLite(_Base):
    """DeepAR-style: GRU encoder + Gaussian (mu, sigma) head, NLL training."""
    def __init__(self, window=14, hidden=10, epochs=16, lr=0.008, seed=17):
        self.window, self.hidden, self.epochs, self.lr = window, hidden, epochs, lr
        rng = random.Random(seed)
        self.wx, self.wh = _gru_params(rng, 1, hidden)
        self.head = _linear(rng, hidden, 2)
    def params(self): return list(self.wx) + list(self.wh) + list(self.head)
    def _dist(self, xs):
        h = ag.const([[0.0] * self.hidden])
        for x in xs: h = _gru_step(ag.const([[x]]), h, self.wx, self.wh)
        out = _apply(h, self.head)
        return ag.slice_cols(out, 0, 1), ag.slice_cols(out, 1, 2)
    def fit(self, series):
        def nll(xs, y, t, s):
            mu_t, ls_t = self._dist(xs)
            mu, ls = mu_t.data[0][0], max(-3.0, min(2.0, ls_t.data[0][0]))
            sig = math.exp(ls); err = (y - mu) / sig
            res = ag.Tensor([[0.5 * err * err + ls]], (mu_t, ls_t))
            def bw():
                mu_t.grad[0][0] += res.grad[0][0] * (-err / sig)
                ls_t.grad[0][0] += res.grad[0][0] * (1 - err * err)
            res._backward = bw; return res
        return self._train(series, self.epochs, self.lr, nll)
    def _predict_scaled(self, xs, t, history): return self._dist(xs)[0].data[0][0]
    def predict_distribution(self, history):
        xs = [(v - self.mu) / self.sd for v in history[-self.window:]]
        mu_t, ls_t = self._dist(xs)
        mu = mu_t.data[0][0] * self.sd + self.mu
        sigma = math.exp(max(-3.0, min(2.0, ls_t.data[0][0]))) * self.sd
        return mu, sigma  # 80% interval: mu ± 1.2816*sigma

class TFTLite(_Base):
    """TFT-lite: gated variable selection over feature groups (value / diff /
    calendar), GRU encoder, attention pooling, linear head."""
    def __init__(self, window=10, d=8, epochs=12, lr=0.008, seed=19, period=7):
        self.window, self.d, self.epochs, self.lr, self.period = window, d, epochs, lr, period
        rng = random.Random(seed)
        self.group_proj = [_linear(rng, 1, d), _linear(rng, 1, d), _linear(rng, 2, d)]
        self.gate = _linear(rng, 4, 3)  # gate net over summary features
        self.wx, self.wh = _gru_params(rng, d, d)
        self.attn = _linear(rng, d, 1); self.head = _linear(rng, d, 1)
    def params(self):
        ps = list(self.gate) + list(self.wx) + list(self.wh) + list(self.attn) + list(self.head)
        for wb in self.group_proj: ps += list(wb)
        return ps
    def _forward(self, xs, t):
        diffs = [0.0] + [xs[i] - xs[i - 1] for i in range(1, len(xs))]
        cal = [[math.sin(2 * math.pi * (t - self.window + i) / self.period),
                math.cos(2 * math.pi * (t - self.window + i) / self.period)] for i in range(self.window)]
        groups = [_apply(ag.const([[x] for x in xs]), self.group_proj[0]),
                  _apply(ag.const([[x] for x in diffs]), self.group_proj[1]),
                  _apply(ag.const(cal), self.group_proj[2])]
        summary = ag.const([[statistics.fmean(xs), statistics.pstdev(xs) if len(xs) > 1 else 0.0,
                             xs[-1], xs[-1] - xs[0]]])
        weights = ag.softmax_rows(_apply(summary, self.gate))  # (1,3) VSN weights
        self.last_gate_weights = weights.data[0][:]
        fused = None
        for g in range(3):
            w = ag.slice_cols(weights, g, g + 1)
            wmat = ag.Tensor([[w.data[0][0]] * self.d for _ in range(self.window)], (w,))
            def make_bw2(w=w, wmat=wmat):
                def bw(): w.grad[0][0] += sum(sum(r) for r in wmat.grad)
                return bw
            wmat._backward = make_bw2()
            part = ag.mul(groups[g], wmat)
            fused = part if fused is None else ag.add(fused, part)
        h = ag.const([[0.0] * self.d]); states = []
        for i in range(self.window):
            h = _gru_step(_row(fused, i), h, self.wx, self.wh)
            states.append(h)
        H = ag.concat_rows(states)
        scores = ag.softmax_rows(ag.transpose(_apply(H, self.attn)))  # (1, window)
        pooled = ag.matmul(scores, H)
        return _apply(pooled, self.head)

    def fit(self, series):
        return self._train(series, self.epochs, self.lr,
                           lambda xs, y, t, s: ag.mse(self._forward(xs, t), y))
    def _predict_scaled(self, xs, t, history): return self._forward(xs, t).data[0][0]

def _row(a: ag.Tensor, i: int) -> ag.Tensor:
    res = ag.Tensor([a.data[i][:]], (a,))
    def bw():
        for j in range(len(a.data[0])): a.grad[i][j] += res.grad[0][j]
    res._backward = bw; return res

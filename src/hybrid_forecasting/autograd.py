"""Tiny reverse-mode autograd over dense matrices (list of lists).

Enough to train the Transformer / N-BEATS / DeepAR / TFT-lite models in
``advanced.py`` with real backpropagation — no numpy, no torch, stdlib only.
"""
from __future__ import annotations
import math, random

class Tensor:
    __slots__ = ("data", "grad", "_parents", "_backward")
    def __init__(self, data, parents=(), backward=None):
        self.data = data  # list[list[float]]
        self.grad = [[0.0] * len(data[0]) for _ in data]
        self._parents, self._backward = parents, backward
    @property
    def shape(self): return len(self.data), len(self.data[0])
    def backward(self):
        topo, seen = [], set()
        def build(t):
            if id(t) in seen: return
            seen.add(id(t))
            for p in t._parents: build(p)
            topo.append(t)
        build(self)
        self.grad = [[1.0] * len(self.data[0]) for _ in self.data]
        for t in reversed(topo):
            if t._backward: t._backward()

def param(rows, cols, rng: random.Random, scale=None):
    s = scale or 1.0 / math.sqrt(cols)
    return Tensor([[rng.uniform(-s, s) for _ in range(cols)] for _ in range(rows)])

def const(data): return Tensor([row[:] for row in data])

def matmul(a: Tensor, b: Tensor) -> Tensor:
    n, k = a.shape; _, m = b.shape
    bt = list(zip(*b.data))
    out = [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a.data]
    res = Tensor(out, (a, b))
    def bw():
        g, ad, bd = res.grad, a.data, b.data
        for i in range(n):
            gi, gai = g[i], a.grad[i]
            for t in range(k):
                gai[t] += sum(gi[j] * bd[t][j] for j in range(m))
        for t in range(k):
            gbt = b.grad[t]
            for j in range(m):
                gbt[j] += sum(ad[i][t] * g[i][j] for i in range(n))
    res._backward = bw
    return res

def add_bias(a: Tensor, bias: Tensor) -> Tensor:  # bias shape (1, cols)
    n, m = a.shape
    res = Tensor([[a.data[i][j] + bias.data[0][j] for j in range(m)] for i in range(n)], (a, bias))
    def bw():
        for i in range(n):
            for j in range(m):
                a.grad[i][j] += res.grad[i][j]; bias.grad[0][j] += res.grad[i][j]
    res._backward = bw; return res

def add(a: Tensor, b: Tensor) -> Tensor:
    n, m = a.shape
    res = Tensor([[a.data[i][j] + b.data[i][j] for j in range(m)] for i in range(n)], (a, b))
    def bw():
        for i in range(n):
            for j in range(m):
                a.grad[i][j] += res.grad[i][j]; b.grad[i][j] += res.grad[i][j]
    res._backward = bw; return res

def mul(a: Tensor, b: Tensor) -> Tensor:
    n, m = a.shape
    res = Tensor([[a.data[i][j] * b.data[i][j] for j in range(m)] for i in range(n)], (a, b))
    def bw():
        for i in range(n):
            for j in range(m):
                a.grad[i][j] += res.grad[i][j] * b.data[i][j]
                b.grad[i][j] += res.grad[i][j] * a.data[i][j]
    res._backward = bw; return res

def scale(a: Tensor, s: float) -> Tensor:
    res = Tensor([[v * s for v in row] for row in a.data], (a,))
    def bw():
        for i, row in enumerate(a.grad):
            for j in range(len(row)): row[j] += res.grad[i][j] * s
    res._backward = bw; return res

def _unary(a, f, df):
    res = Tensor([[f(v) for v in row] for row in a.data], (a,))
    def bw():
        for i, row in enumerate(a.data):
            for j, v in enumerate(row): a.grad[i][j] += res.grad[i][j] * df(v, res.data[i][j])
    res._backward = bw; return res

def tanh(a): return _unary(a, math.tanh, lambda v, o: 1 - o * o)
def relu(a): return _unary(a, lambda v: v if v > 0 else 0.0, lambda v, o: 1.0 if v > 0 else 0.0)
def sigmoid(a): return _unary(a, lambda v: 1 / (1 + math.exp(-max(-30, min(30, v)))), lambda v, o: o * (1 - o))

def softmax_rows(a: Tensor) -> Tensor:
    out = []
    for row in a.data:
        mx = max(row); ex = [math.exp(v - mx) for v in row]; s = sum(ex)
        out.append([v / s for v in ex])
    res = Tensor(out, (a,))
    def bw():
        for i, row in enumerate(out):
            dot = sum(res.grad[i][j] * row[j] for j in range(len(row)))
            for j in range(len(row)): a.grad[i][j] += row[j] * (res.grad[i][j] - dot)
    res._backward = bw; return res

def transpose(a: Tensor) -> Tensor:
    n, m = a.shape
    res = Tensor([[a.data[i][j] for i in range(n)] for j in range(m)], (a,))
    def bw():
        for i in range(n):
            for j in range(m): a.grad[i][j] += res.grad[j][i]
    res._backward = bw; return res

def concat_rows(parts: list[Tensor]) -> Tensor:
    res = Tensor([row[:] for p in parts for row in p.data], tuple(parts))
    def bw():
        off = 0
        for p in parts:
            for i in range(len(p.data)):
                for j in range(len(p.data[0])): p.grad[i][j] += res.grad[off + i][j]
            off += len(p.data)
    res._backward = bw; return res

def slice_cols(a: Tensor, lo: int, hi: int) -> Tensor:
    res = Tensor([row[lo:hi] for row in a.data], (a,))
    def bw():
        for i in range(len(a.data)):
            for j in range(lo, hi): a.grad[i][j] += res.grad[i][j - lo]
    res._backward = bw; return res

def flatten(a: Tensor) -> Tensor:  # (n,m) -> (1, n*m)
    n, m = a.shape
    res = Tensor([[a.data[i][j] for i in range(n) for j in range(m)]], (a,))
    def bw():
        for i in range(n):
            for j in range(m): a.grad[i][j] += res.grad[0][i * m + j]
    res._backward = bw; return res

def mse(pred: Tensor, target: float) -> Tensor:
    err = pred.data[0][0] - target
    res = Tensor([[err * err]], (pred,))
    def bw(): pred.grad[0][0] += res.grad[0][0] * 2 * err
    res._backward = bw; return res

class Adam:
    def __init__(self, params: list[Tensor], lr=0.005):
        self.params, self.lr, self.t = params, lr, 0
        self.m = [[[0.0] * len(r) for r in p.data] for p in params]
        self.v = [[[0.0] * len(r) for r in p.data] for p in params]
    def step(self):
        self.t += 1
        for pi, p in enumerate(self.params):
            for i, row in enumerate(p.data):
                for j in range(len(row)):
                    g = max(-5.0, min(5.0, p.grad[i][j]))
                    self.m[pi][i][j] = 0.9 * self.m[pi][i][j] + 0.1 * g
                    self.v[pi][i][j] = 0.999 * self.v[pi][i][j] + 0.001 * g * g
                    mh = self.m[pi][i][j] / (1 - 0.9 ** self.t)
                    vh = self.v[pi][i][j] / (1 - 0.999 ** self.t)
                    row[j] -= self.lr * mh / (math.sqrt(vh) + 1e-8)
    def zero_grad(self):
        for p in self.params: p.grad = [[0.0] * len(r) for r in p.data]

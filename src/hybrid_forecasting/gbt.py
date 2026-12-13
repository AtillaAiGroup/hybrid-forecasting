"""Gradient-boosted regression trees, from scratch (squared-error loss)."""
from __future__ import annotations
import statistics

class _Node:
    __slots__ = ("value", "feat", "thr", "left", "right")
    def __init__(self, value): self.value, self.feat, self.thr, self.left, self.right = value, -1, 0.0, None, None

def _best_split(X, y, idx, min_leaf):
    n, best = len(idx), None
    total, total2 = sum(y[i] for i in idx), sum(y[i] ** 2 for i in idx)
    for f in range(len(X[0])):
        order = sorted(idx, key=lambda i: X[i][f])
        # candidate thresholds at deciles of the sorted feature
        cand = {order[int(q * (n - 1))] for q in (0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9)}
        ls = ls2 = 0.0; ln = 0
        for pos, i in enumerate(order[:-1]):
            ls += y[i]; ls2 += y[i] ** 2; ln += 1
            if i not in cand or ln < min_leaf or n - ln < min_leaf: continue
            if X[order[pos]][f] == X[order[pos + 1]][f]: continue
            rn, rs, rs2 = n - ln, total - ls, total2 - ls2
            sse = (ls2 - ls * ls / ln) + (rs2 - rs * rs / rn)
            if best is None or sse < best[0]:
                best = (sse, f, (X[order[pos]][f] + X[order[pos + 1]][f]) / 2)
    return best

def _build(X, y, idx, depth, max_depth, min_leaf):
    node = _Node(statistics.fmean(y[i] for i in idx))
    if depth >= max_depth or len(idx) < 2 * min_leaf: return node
    split = _best_split(X, y, idx, min_leaf)
    if split is None: return node
    _, f, thr = split
    left = [i for i in idx if X[i][f] <= thr]; right = [i for i in idx if X[i][f] > thr]
    if not left or not right: return node
    node.feat, node.thr = f, thr
    node.left = _build(X, y, left, depth + 1, max_depth, min_leaf)
    node.right = _build(X, y, right, depth + 1, max_depth, min_leaf)
    return node

def _predict(node, x):
    while node.feat >= 0:
        node = node.left if x[node.feat] <= node.thr else node.right
    return node.value

class GradientBoosting:
    """Small, deterministic GBDT. Defaults suit a few hundred rows."""
    def __init__(self, n_trees=120, lr=0.08, max_depth=3, min_leaf=5):
        self.n_trees, self.lr, self.max_depth, self.min_leaf = n_trees, lr, max_depth, min_leaf
        self.trees, self.init = [], 0.0
    def fit(self, X, y):
        self.init = statistics.fmean(y)
        pred = [self.init] * len(y); self.trees = []
        for _ in range(self.n_trees):
            resid = [y[i] - pred[i] for i in range(len(y))]
            tree = _build(X, resid, list(range(len(y))), 0, self.max_depth, self.min_leaf)
            self.trees.append(tree)
            for i in range(len(y)): pred[i] += self.lr * _predict(tree, X[i])
        return self
    def predict_one(self, x): return self.init + self.lr * sum(_predict(t, x) for t in self.trees)
    def predict(self, X): return [self.predict_one(x) for x in X]

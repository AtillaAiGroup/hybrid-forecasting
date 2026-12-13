import random
from hybrid_forecasting import autograd as ag

def test_matmul_gradient_matches_numeric():
    rng = random.Random(0)
    a = ag.param(2, 3, rng); b = ag.param(3, 2, rng)
    def loss_value():
        return sum(sum(r) for r in ag.tanh(ag.matmul(a, b)).data)
    out = ag.tanh(ag.matmul(a, b))
    # scalarise: sum of all entries via flatten + ones
    flat = ag.flatten(out)
    total = ag.matmul(flat, ag.const([[1.0]] * 4))
    total.backward()
    eps = 1e-6
    for i in range(2):
        for j in range(3):
            orig = a.data[i][j]
            a.data[i][j] = orig + eps; hi = loss_value()
            a.data[i][j] = orig - eps; lo = loss_value()
            a.data[i][j] = orig
            assert abs((hi - lo) / (2 * eps) - a.grad[i][j]) < 1e-4

def test_softmax_rows_sum_to_one():
    x = ag.const([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    out = ag.softmax_rows(x)
    for row in out.data: assert abs(sum(row) - 1.0) < 1e-9

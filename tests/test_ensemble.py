from hybrid_forecasting import Conformal, HybridForecaster, load_csv, synthetic_series
from hybrid_forecasting.backtest import walk_forward
from hybrid_forecasting.cli import main

def test_conformal_coverage_on_calibration():
    actual = [float(i) for i in range(100)]
    pred = [a + (1 if i % 2 else -1) for i, a in enumerate(actual)]
    c = Conformal(alpha=0.1).fit(actual, pred)
    lo, hi = c.interval(pred)
    cov = sum(l <= a <= h for a, l, h in zip(actual, lo, hi)) / len(actual)
    assert cov >= 0.9

def test_hybrid_fast_end_to_end():
    s = synthetic_series(n=260)
    m = HybridForecaster(fast=True).fit(s)
    assert set(m.val["base"]) == {"gbt", "ridge", "lstm", "patchtst", "nbeats", "deepar", "tft"}
    fc = m.forecast(7)
    assert len(fc["point"]) == len(fc["lo"]) == len(fc["hi"]) == 7
    assert all(l <= p <= h for l, p, h in zip(fc["lo"], fc["point"], fc["hi"]))

def test_walk_forward():
    bt = walk_forward(synthetic_series(n=200))
    assert set(bt["metrics"]) == {"gbt", "ridge", "seasonal_naive"}
    assert bt["metrics"]["gbt"]["MASE"] < 1.5

def test_csv_loader(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("date,value\n" + "\n".join(f"2026-01-{i % 28 + 1:02d},{100 + i}" for i in range(60)))
    vals = load_csv(p)
    assert len(vals) == 60 and vals[0] == 100.0

def test_cli_backtest(capsys):
    assert main(["backtest", "--kind", "regime"]) == 0
    assert "seasonal_naive" in capsys.readouterr().out

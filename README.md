# Hybrid Forecasting Lab — ML + Deep Learning, From Scratch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AtillaAiGroup/hybrid-forecasting/blob/main/notebooks/hybrid_forecasting_colab.ipynb)

![Measured results](docs/assets/results.svg)

![Architecture](docs/assets/architecture.svg)


**Seven forecasting models, one stacking ensemble, conformal intervals —
zero dependencies, pure Python.** Every gradient is computed by code in this
repo: a mini reverse-mode autograd engine trains the Transformer, N-BEATS,
DeepAR and TFT-lite; the LSTM uses hand-written BPTT; the gradient-boosted
trees are built split by split. No numpy, no torch, no sklearn.

By [AtillAI](https://atillai.ir) · MIT · Python ≥ 3.10

## Models

| Model | Family | Highlights |
|---|---|---|
| Gradient-boosted trees | ML | Lag/rolling/calendar features, variance-reduction splits |
| Ridge | ML | Closed-form linear baseline on the same features |
| LSTM | Deep | Manual BPTT + Adam, gradient clipping |
| PatchTST-lite | Deep / Transformer | Patching (patch 7) + encoder self-attention + flatten head |
| N-BEATS | Deep | Trend + seasonality + generic blocks, doubly-residual |
| DeepAR-lite | Deep / probabilistic | GRU + Gaussian (μ, σ) head, NLL training |
| TFT-lite | Deep | Gated variable selection (value/diff/calendar) + GRU + attention pooling |
| **Stack** | Ensemble | Ridge meta-learner over all seven + split-conformal band |

## Quick start

```bash
git clone https://github.com/AtillaAiGroup/hybrid-forecasting-lab
cd hybrid-forecasting-lab
PYTHONPATH=src python -m hybrid_forecasting demo          # synthetic demo + dashboard.html
PYTHONPATH=src python -m hybrid_forecasting benchmark     # all-model comparison table
PYTHONPATH=src python -m hybrid_forecasting forecast --csv sales.csv --column value --horizon 30
PYTHONPATH=src python -m hybrid_forecasting backtest --csv sales.csv
```

Add `--fast` while iterating (2 epochs per deep model). Full training is
pure Python: roughly 1–2 minutes on a normal laptop CPU for a 365-point
series; `--fast` takes seconds.

Library use:

```python
from hybrid_forecasting import HybridForecaster, load_csv
model = HybridForecaster().fit(load_csv("sales.csv", "value"))
fc = model.forecast(30)          # {"point": [...], "lo": [...], "hi": [...]}
print(model.val["base"].keys())  # per-model validation predictions
```

## Measured results (honest, reproducible)

Bundled **synthetic** series `trend_seasonal` (365 points, seed 42, labelled
synthetic), bases trained on first 80%, metrics on last 20% (73 points).
Reproduce with `python -m hybrid_forecasting benchmark`.

| Model | MAE | RMSE | MAPE % | MASE |
|---|---:|---:|---:|---:|
| GBDT | 4.265 | 5.093 | 3.34 | 0.561 |
| Ridge | 2.123 | 2.721 | 1.69 | 0.279 |
| LSTM | 3.863 | 4.778 | 3.05 | 0.508 |
| PatchTST-lite | 2.919 | 3.585 | 2.36 | 0.384 |
| N-BEATS | 3.229 | 3.879 | 2.59 | 0.424 |
| DeepAR-lite | 3.044 | 3.817 | 2.39 | 0.400 |
| TFT-lite | 4.806 | 5.726 | 3.71 | 0.632 |
| **Stack (all 7)** | **1.829** | **2.244** | **1.48** | **0.240** |

Conformal band (α=0.10): validation coverage 0.918, mean width 7.64.
Every base model beats seasonal-naive (MASE < 1); the stack beats every
single model.

Notes, honestly: the deep "lite" models are small pure-Python versions of the
paper architectures; on this smooth synthetic series the linear ridge is
hard to beat and TFT-lite is the weakest base — the stack still wins by
combining all seven. Your data will differ: run `benchmark`/`backtest` on it before
trusting any single model. Conformal coverage is measured on the same
validation window used for calibration, so treat it as a sanity check, not
an out-of-sample guarantee. Multi-step forecasts are iterative; intervals
are calibrated on one-step residuals and under-cover at long horizons.

## What's inside

```
src/hybrid_forecasting/
  autograd.py    mini reverse-mode autodiff (gradient-checked in tests)
  advanced.py    PatchTST-lite, N-BEATS, DeepAR-lite, TFT-lite
  lstm.py        LSTM with manual BPTT + Adam
  gbt.py         gradient-boosted regression trees
  ensemble.py    ridge, stacking, split-conformal
  features.py    lag / rolling / calendar features (leakage-free)
  backtest.py    expanding-window walk-forward
  dashboard.py   dependency-free HTML + SVG chart
  cli.py         demo | forecast | backtest | benchmark
docs/            methods, architecture, FAQ
tests/           autograd gradient check, model training, ensemble, CLI
```

## Production forecasting

Need demand/sales/energy forecasting in production — data pipelines,
monitoring, retraining, Persian-first support? AtillAI builds it:
**https://atillai.ir**

---

## فارسی

**آزمایشگاه پیش‌بینی هیبریدی** — هفت مدل پیش‌بینی (درخت‌های گرادیان‌بوستینگ،
رگرسیون ریج، LSTM، ترنسفورمر PatchTST، ‏N-BEATS، ‏DeepAR احتمالاتی و
TFT) به‌همراه ترکیب stacking و بازه اطمینان conformal، همه از صفر و فقط با
پایتون استاندارد، بدون هیچ کتابخانه خارجی. یک موتور autograd کوچک داخل
همین ریپو مدل‌های عمیق را آموزش می‌دهد و گرادیان‌هایش در تست‌ها با روش
عددی بررسی شده‌اند.

```bash
PYTHONPATH=src python -m hybrid_forecasting demo       # دمو + داشبورد HTML
PYTHONPATH=src python -m hybrid_forecasting benchmark  # جدول مقایسه همه مدل‌ها
PYTHONPATH=src python -m hybrid_forecasting forecast --csv sales.csv --horizon 30
```

نتایج جدول بالا روی داده **مصنوعی** برچسب‌خورده اندازه‌گیری شده‌اند و قابل
بازتولیدند؛ برای تصمیم واقعی حتماً روی داده خودتان `benchmark` و `backtest`
بگیرید. نسخه‌های «lite» مدل‌های عمیق، پیاده‌سازی کوچک معماری مقالات‌اند تا
در پایتون خالص در چند دقیقه آموزش ببینند.

برای پیش‌بینی تولیدی (تقاضا، فروش، انرژی) با پشتیبانی فارسی: **atillai.ir**

MIT License · AtillAI

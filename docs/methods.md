# Methods

| Model | Idea | Implementation notes |
|---|---|---|
| GBDT | Gradient-boosted regression trees on lag/rolling/calendar features | Variance-reduction splits at decile thresholds, depth 3, lr 0.08, 120 trees |
| Ridge | Linear model on the same features | Closed-form normal equations, standardised inputs |
| LSTM | Recurrent sequence model | Manual BPTT + Adam, forget-gate bias 1, gradient clipping |
| PatchTST-lite | Patch the series (patch 7) → Transformer encoder → flatten head | 1 layer, d=12, single-head attention, learned positional embeddings |
| N-BEATS | Trend + seasonality + generic blocks, doubly-residual | Polynomial / Fourier / identity bases, horizon-1 head, iterative multi-step |
| DeepAR-lite | Probabilistic GRU | Gaussian (μ, σ) head trained by NLL; `predict_distribution` returns μ, σ |
| TFT-lite | Gated variable selection + GRU + attention pooling | VSN weights over value/diff/calendar groups, inspectable via `last_gate_weights` |
| Stack | Ridge meta-learner over all base predictions | Fit on validation only |
| Conformal | Split-conformal interval | Quantile of validation residuals, α=0.1 default |

Deep models are trained by `autograd.py`, a tiny reverse-mode autodiff over
dense matrices (matmul, softmax, tanh/relu/sigmoid, slicing, concat…),
gradient-checked against finite differences in the tests.

## Honest scope
"Lite" means the architectural ideas of the papers at small scale, trained in
pure Python. This is for learning, prototyping and small series — not a
replacement for PyTorch-scale training on large datasets. Multi-step
forecasts are iterative (one-step model fed its own predictions), so error
compounds with horizon; the conformal band is calibrated on one-step
validation residuals and will under-cover at long horizons.

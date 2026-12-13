# Architecture

```
CSV / synthetic ──► features (lags, rolling, calendar) ──► GBDT, Ridge ─┐
        │                                                                ├─► stacking (ridge meta) ─► point forecast
        └──► raw sequence ──► LSTM, PatchTST, N-BEATS, DeepAR, TFT ─────┘            │
                                                                                     └─► split-conformal band
```

- Train/validation protocol: bases train on the first 80% of the series;
  the last 20% fits only stacking weights + conformal calibration. The same
  bases forecast forward (no silent retraining), so reported validation
  metrics describe the exact models producing the forecast.
- `backtest.py`: expanding-window walk-forward for GBDT/Ridge/seasonal-naive.
- `dashboard.py`: dependency-free HTML + inline SVG (history, forecast, band).
- Everything is deterministic (fixed seeds) and stdlib-only, Python ≥ 3.10.

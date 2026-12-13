# FAQ

**Why no numpy/torch?** So every gradient is visible and the repo runs
anywhere Python runs. The trade-off is speed: keep series to a few thousand
points and use `--fast` while iterating.

**Which model should I trust?** None by default — run `benchmark` and
`backtest` on your own data. On the bundled synthetic series the stack is
usually best, but that is synthetic data, labelled as such.

**My CSV format?** One numeric column, or `date,value` with a header;
`--column close` picks a named column. Minimum 30 rows; 200+ recommended.

**Production use?** This is a research/teaching lab. For production
forecasting (demand, sales, energy) with monitoring and retraining, see
AtillAI: https://atillai.ir

"""CLI: demo | forecast | backtest | benchmark."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from . import metrics
from .backtest import walk_forward
from .dashboard import render
from .data import KINDS, load_csv, synthetic_series
from .ensemble import BASE_NAMES, HybridForecaster

def _report(model: HybridForecaster) -> dict:
    v = model.val
    out = {k: metrics.summary(v["actual"], p, v["train"]) for k, p in v["base"].items()}
    out["stack"] = metrics.summary(v["actual"], v["stack"], v["train"])
    lo, hi = model.conformal.interval(v["stack"])
    out["conformal"] = {"alpha": model.alpha, "coverage": round(metrics.coverage(v["actual"], lo, hi), 3),
                        "mean_width": round(metrics.width(lo, hi), 3)}
    out["meta_weights"] = dict(zip(BASE_NAMES, [round(w, 3) for w in model.meta.w]))
    return out

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hybrid-forecast", description="Hybrid ML+DL forecasting lab (AtillAI)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("demo", "forecast", "backtest"):
        p = sub.add_parser(name)
        p.add_argument("--kind", default="trend_seasonal", choices=KINDS)
        p.add_argument("--csv"); p.add_argument("--column")
        p.add_argument("--horizon", type=int, default=14)
        p.add_argument("--fast", action="store_true", help="2 epochs per deep model")
        p.add_argument("--html", default="dashboard.html")
    bp = sub.add_parser("benchmark"); bp.add_argument("--kind", default="trend_seasonal", choices=KINDS); bp.add_argument("--fast", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd == "benchmark":
        s = synthetic_series(args.kind)
        model = HybridForecaster(fast=args.fast).fit(s)
        report = _report(model)
        print(f"synthetic:{args.kind} (labelled synthetic)  validation = last 20%")
        print(f"{'model':<12}{'MAE':>9}{'RMSE':>9}{'MAPE%':>9}{'MASE':>9}")
        for k in BASE_NAMES + ("stack",):
            r = report[k]
            print(f"{k:<12}{r['MAE']:>9}{r['RMSE']:>9}{r['MAPE%']:>9}{r.get('MASE', '-'):>9}")
        print("conformal:", report["conformal"], " meta weights:", report["meta_weights"])
        Path("benchmark.json").write_text(json.dumps({args.kind: report}, indent=2), encoding="utf-8")
        print("wrote benchmark.json")
        return 0

    series = load_csv(args.csv, args.column) if args.csv else synthetic_series(args.kind)
    label = f"CSV {args.csv}" if args.csv else f"synthetic:{args.kind} (labelled synthetic)"
    if args.cmd == "backtest":
        bt = walk_forward(series)
        print(label); print(json.dumps(bt["metrics"], indent=2)); return 0
    model = HybridForecaster(fast=args.fast).fit(series)
    report = _report(model); fc = model.forecast(args.horizon)
    print(label); print(json.dumps(report, indent=2))
    print("forecast:", [round(v, 2) for v in fc["point"]])
    rows = [("model", "MAE", "RMSE", "MAPE%", "MASE")] + [
        (k, report[k]["MAE"], report[k]["RMSE"], report[k]["MAPE%"], report[k].get("MASE", "-"))
        for k in BASE_NAMES + ("stack",)]
    Path(args.html).write_text(render(series, fc, f"Hybrid forecast — {label}", rows), encoding="utf-8")
    print(f"wrote {args.html}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

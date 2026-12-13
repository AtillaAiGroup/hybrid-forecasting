"""Data: labelled synthetic series + CSV loader. No external data is bundled."""
from __future__ import annotations
import csv, math, random
from pathlib import Path

def synthetic_series(kind: str = "trend_seasonal", n: int = 365, seed: int = 42) -> list[float]:
    """Deterministic synthetic series. Always label these as synthetic."""
    rng = random.Random(seed)
    out: list[float] = []
    level = 100.0
    for t in range(n):
        if kind == "trend_seasonal":
            v = 100 + 0.08 * t + 12 * math.sin(2 * math.pi * t / 7) + 6 * math.sin(2 * math.pi * t / 30 + 1)
            v += 0.35 * (out[-1] - 100 - 0.08 * (t - 1)) if out else 0.0
            v += rng.gauss(0, 2.0)
        elif kind == "regime":
            drift = 0.25 if (t // 60) % 2 == 0 else -0.18
            level += drift + rng.gauss(0, 1.6)
            v = level + 5 * math.sin(2 * math.pi * t / 7)
        elif kind == "nonlinear":
            prev = out[-1] if out else 50.0
            v = 50 + 0.55 * (prev - 50) + 8 * math.sin(prev / 9.0) + 4 * math.sin(2 * math.pi * t / 14) + rng.gauss(0, 1.5)
        elif kind == "intermittent":
            v = rng.choice([0.0, 0.0, 0.0, 5.0, 9.0, 14.0, 22.0]) + (3 if t % 7 in (5, 6) else 0)
        else:
            raise ValueError(f"unknown kind: {kind}")
        out.append(round(float(v), 4))
    return out

KINDS = ("trend_seasonal", "regime", "nonlinear", "intermittent")

def load_csv(path: str | Path, column: str | None = None) -> list[float]:
    """Load a numeric series from CSV. Accepts one column, or date,value with header."""
    rows = [r for r in csv.reader(Path(path).open(newline="", encoding="utf-8-sig")) if r]
    if not rows:
        raise ValueError("empty CSV")
    header = [c.strip().lower() for c in rows[0]]
    idx, start = 0, 0
    if column and column.lower() in header:
        idx, start = header.index(column.lower()), 1
    elif any(not _is_num(c) for c in rows[0]):
        start = 1
        idx = next((i for i, h in enumerate(header) if h in ("value", "y", "close", "sales", "demand")), len(header) - 1)
    vals = [float(r[idx]) for r in rows[start:] if len(r) > idx and _is_num(r[idx])]
    if len(vals) < 30:
        raise ValueError(f"need at least 30 numeric rows, got {len(vals)}")
    return vals

def _is_num(s: str) -> bool:
    try:
        float(s); return True
    except ValueError:
        return False

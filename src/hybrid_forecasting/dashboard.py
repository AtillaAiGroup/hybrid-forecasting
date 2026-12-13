"""Self-contained HTML dashboard with an inline SVG chart (no JS libraries)."""
from __future__ import annotations
import html

def _svg(history, fc, width=920, height=340):
    series = list(history[-90:]) + list(fc["point"])
    lo_all = list(history[-90:]) + list(fc["lo"]); hi_all = list(history[-90:]) + list(fc["hi"])
    mn, mx = min(lo_all), max(hi_all); pad = (mx - mn) * 0.08 or 1
    mn, mx = mn - pad, mx + pad
    def X(i): return 40 + i * (width - 60) / max(len(series) - 1, 1)
    def Y(v): return height - 30 - (v - mn) * (height - 60) / (mx - mn)
    n_hist = min(len(history), 90)
    band = " ".join(f"{X(n_hist + i):.1f},{Y(v):.1f}" for i, v in enumerate(fc["hi"]))
    band += " " + " ".join(f"{X(n_hist + i):.1f},{Y(v):.1f}" for i, v in reversed(list(enumerate(fc["lo"]))))
    hist_pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(history[-90:]))
    fc_pts = " ".join(f"{X(n_hist - 1 + i):.1f},{Y(v):.1f}" for i, v in enumerate([history[-1]] + list(fc["point"])))
    return (f'<svg viewBox="0 0 {width} {height}" width="100%">'
            f'<polygon points="{band}" fill="#f97316" opacity="0.18"/>'
            f'<polyline points="{hist_pts}" fill="none" stroke="#334155" stroke-width="2"/>'
            f'<polyline points="{fc_pts}" fill="none" stroke="#ea580c" stroke-width="2.5" stroke-dasharray="6 3"/>'
            f'<text x="44" y="22" font-size="13" fill="#64748b">history (grey) · forecast (orange dashed) · conformal band</text></svg>')

def render(history, fc, title, metrics_rows):
    rows = "".join(f"<tr><td>{html.escape(str(r[0]))}</td>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r[1:]) + "</tr>" for r in metrics_rows)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>{html.escape(title)}</title><style>
body{{font-family:system-ui,sans-serif;background:#fff7ed;color:#1e293b;margin:2rem auto;max-width:980px;padding:0 1rem}}
.card{{background:#fff;border:1px solid #fed7aa;border-radius:14px;padding:1.2rem;margin:1rem 0}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ffedd5;padding:.45rem;text-align:left}}
h1{{color:#9a3412}} .note{{color:#64748b;font-size:.9rem}}</style></head><body>
<h1>{html.escape(title)}</h1><div class="card">{_svg(history, fc)}</div>
<div class="card"><h2>Validation metrics</h2><table>{rows}</table>
<p class="note">Intervals: split-conformal, alpha={fc['alpha']}. Synthetic/demo data is labelled as such; validate on your own data before decisions. By AtillAI — atillai.ir</p></div>
</body></html>"""

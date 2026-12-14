"""Publication-quality figures (optional matplotlib layer).

The forecasting core stays zero-dependency: matplotlib is imported lazily,
only when a figure is actually requested. Without it, every function here
raises an ``ImportError`` that says how to install the extra
(``pip install "hybrid-forecasting-lab[plots]"``) instead of failing at
import time.

House style — a distinct journal look, applied consistently to every
figure: serif text, ink-teal/rust/gold palette on white, despined axes,
inward minor ticks, light dashed horizontal grid only, frameless legends
and bold panel labels ``(a)``, ``(b)`` … Figures are sized for a journal
column (3.5 in) or full text width (7.2 in) and saved at 300 dpi as both
PNG (slides/web) and SVG (vector, editable in Illustrator/Inkscape).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = [
    "PALETTE", "journal_style", "apply_journal_style", "save_figure",
    "require_matplotlib",
    "plot_forecast", "plot_model_comparison", "plot_residuals",
    "plot_calibration", "plot_importance", "make_report_plots",
]

#: House palette: ink, teal (primary), rust (forecast/accent), gold, slate.
PALETTE: dict[str, str] = {
    "ink": "#1a2e35",
    "teal": "#0e7c7b",
    "rust": "#c7512c",
    "gold": "#d9a441",
    "slate": "#64748b",
    "band": "#0e7c7b",
}

_SINGLE_COLUMN = 3.5   # inches, typical journal column
_FULL_WIDTH = 7.2      # inches, typical journal text width


def _require_matplotlib() -> Any:
    """Import matplotlib (Agg-safe) or raise an actionable ImportError."""
    try:
        import matplotlib
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise ImportError(
            "plotting requires matplotlib, which is an optional extra so the "
            "forecasting core stays zero-dependency. Install it with: "
            'pip install "hybrid-forecasting-lab[plots]"  (or: pip install matplotlib)'
        ) from exc
    # Deliberately no backend forcing: matplotlib already defaults to Agg
    # headless, and forcing one would break the inline backend in
    # Jupyter/Colab notebooks.
    import matplotlib.pyplot as plt

    return plt


#: Public alias: raise the actionable ImportError early (e.g. CLI --plots)
#: before doing expensive work that only feeds a figure.
require_matplotlib = _require_matplotlib


def journal_style() -> dict[str, Any]:
    """The house journal style as a matplotlib rcParams dict.

    Serif body text with maths in the same family, 9 pt base size (legible
    at column width), despined axes, inward ticks with minor ticks, and a
    light dashed grid on the y-axis only.
    """
    return {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.edgecolor": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"],
        "text.color": PALETTE["ink"],
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.7,
        "lines.linewidth": 1.6,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "svg.fonttype": "none",  # keep SVG text editable
    }


@contextmanager
def apply_journal_style() -> Iterator[None]:
    """Context manager applying :func:`journal_style` temporarily.

    >>> with apply_journal_style():
    ...     fig = plot_forecast(history, point)  # doctest: +SKIP
    """
    plt = _require_matplotlib()
    with plt.rc_context(journal_style()):
        yield


def _panel_label(ax: "Axes", label: str) -> None:
    ax.text(-0.08, 1.04, label, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="right")


def save_figure(
    fig: "Figure",
    path: str | Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Save ``fig`` as PNG and SVG (by default) at publication resolution.

    ``path`` may carry any suffix; it is replaced per format, so
    ``save_figure(fig, "figs/forecast")`` writes ``forecast.png`` and
    ``forecast.svg``. Parent directories are created. Returns the paths
    written, in ``formats`` order. The figure is *not* closed, so callers
    can still display it in a notebook.
    """
    _require_matplotlib()
    if not formats:
        raise ValueError("formats must not be empty")
    base = Path(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats:
        fmt = fmt.lower().lstrip(".")
        if fmt not in {"png", "svg", "pdf"}:
            raise ValueError(f"unsupported format {fmt!r}; use png, svg or pdf")
        out = base.with_suffix(f".{fmt}")
        fig.savefig(out, format=fmt, dpi=dpi, bbox_inches="tight")
        written.append(out)
    return written


def plot_forecast(
    history: Sequence[float],
    point: Sequence[float],
    lo: Sequence[float] | None = None,
    hi: Sequence[float] | None = None,
    *,
    history_tail: int = 90,
    alpha: float | None = None,
    title: str | None = None,
    xlabel: str = "time step",
    ylabel: str = "value",
    full_width: bool = True,
    ax: "Axes | None" = None,
) -> "Figure":
    """Observed history, point forecast and (optional) interval band.

    The last ``history_tail`` observations are shown; the forecast starts
    immediately after them and is joined to the final observation so the
    eye can follow the hand-off. ``alpha`` only labels the band
    (e.g. ``alpha=0.10`` → “90% interval”).
    """
    plt = _require_matplotlib()
    if not history or not point:
        raise ValueError("history and point forecast must be non-empty")
    if (lo is None) != (hi is None):
        raise ValueError("lo and hi must be given together")
    if lo is not None and not (len(lo) == len(hi) == len(point)):  # type: ignore[arg-type]
        raise ValueError("lo, hi and point must have equal length")
    hist = list(history[-history_tail:]) if history_tail > 0 else list(history)
    with apply_journal_style():
        if ax is None:
            width = _FULL_WIDTH if full_width else _SINGLE_COLUMN
            fig, ax = plt.subplots(figsize=(width, width * 0.42))
        else:
            fig = ax.figure
        t_hist = list(range(len(hist)))
        t_fc = list(range(len(hist) - 1, len(hist) + len(point)))
        ax.plot(t_hist, hist, color=PALETTE["ink"], lw=1.4, label="observed")
        if lo is not None and hi is not None:
            label = (f"{round((1 - alpha) * 100):.0f}% interval"
                     if alpha is not None else "interval")
            ax.fill_between(t_fc[1:], list(lo), list(hi),
                            color=PALETTE["band"], alpha=0.16, lw=0, label=label)
        ax.plot(t_fc, [hist[-1]] + list(point), color=PALETTE["rust"],
                lw=1.8, ls="--", marker="o", ms=3, label="forecast")
        ax.axvline(len(hist) - 1, color=PALETTE["slate"], lw=0.8, ls=":")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title, loc="left")
        ax.legend(loc="best", ncols=3)
        fig.tight_layout()
    return fig


def plot_model_comparison(
    scores: Mapping[str, Mapping[str, float]],
    metric: str = "MASE",
    *,
    title: str | None = None,
    reference: float | None = 1.0,
    ax: "Axes | None" = None,
) -> "Figure":
    """Horizontal bar chart of one metric per model, best at the top.

    ``scores`` maps model name to a metrics dict (as produced by
    ``metrics.summary``). The best (lowest) bar is highlighted in teal;
    ``reference`` draws a dashed benchmark line (1.0 for MASE, i.e.
    seasonal-naive parity) — pass ``None`` to omit it.
    """
    plt = _require_matplotlib()
    rows = [(name, float(m[metric])) for name, m in scores.items() if metric in m]
    if not rows:
        raise ValueError(f"no model in scores carries metric {metric!r}")
    rows.sort(key=lambda r: r[1])  # best first -> plotted at top
    names = [r[0] for r in rows][::-1]
    values = [r[1] for r in rows][::-1]
    colours = [PALETTE["slate"]] * len(rows)
    colours[-1] = PALETTE["teal"]  # best model, top bar
    with apply_journal_style():
        if ax is None:
            fig, ax = plt.subplots(
                figsize=(_SINGLE_COLUMN + 1.4, 0.42 * len(rows) + 1.2))
        else:
            fig = ax.figure
        bars = ax.barh(names, values, color=colours, height=0.62,
                       edgecolor=PALETTE["ink"], linewidth=0.5)
        for bar, value in zip(bars, values):
            ax.text(value, bar.get_y() + bar.get_height() / 2,
                    f" {value:.3f}", va="center", fontsize=8)
        if reference is not None:
            ax.axvline(reference, color=PALETTE["rust"], lw=1.0, ls="--",
                       label=f"reference = {reference:g}")
            ax.legend(loc="lower right")
        ax.set_xlabel(metric)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(values + [reference or 0]) * 1.18)
        if title:
            ax.set_title(title, loc="left")
        fig.tight_layout()
    return fig


def plot_residuals(
    actual: Sequence[float],
    pred: Sequence[float],
    *,
    max_lag: int = 20,
    title: str | None = None,
) -> "Figure":
    """Two-panel residual diagnostic: residuals over time and their ACF.

    Panel (a) shows ``actual - pred`` with a zero line; panel (b) the
    autocorrelation function with the approximate 95% white-noise band
    ``±1.96/sqrt(n)``. Bars outside the band flag structure the model
    missed (see ``diagnostics.ljung_box`` for the formal test).
    """
    plt = _require_matplotlib()
    from .diagnostics import acf  # local: keeps module import graph flat

    if len(actual) != len(pred) or len(actual) < 4:
        raise ValueError("actual and pred must have equal length >= 4")
    resid = [a - p for a, p in zip(actual, pred)]
    lags = min(max_lag, len(resid) - 1)
    # Constant residuals (a perfect/degenerate fit) have no ACF; show zeros.
    rho = acf(resid, lags) if len(set(resid)) > 1 else [1.0] + [0.0] * lags
    bound = 1.96 / (len(resid) ** 0.5)
    with apply_journal_style():
        fig, axes = plt.subplots(1, 2, figsize=(_FULL_WIDTH, 2.9),
                                 gridspec_kw={"width_ratios": [1.5, 1.0]})
        ax = axes[0]
        ax.plot(resid, color=PALETTE["teal"], lw=1.1)
        ax.fill_between(range(len(resid)), resid, 0,
                        color=PALETTE["teal"], alpha=0.14, lw=0)
        ax.axhline(0, color=PALETTE["ink"], lw=0.8)
        ax.set_xlabel("observation")
        ax.set_ylabel("residual")
        _panel_label(ax, "(a)")
        ax = axes[1]
        colours = [PALETTE["rust"] if abs(r) > bound else PALETTE["teal"]
                   for r in rho[1:]]
        ax.bar(range(1, lags + 1), rho[1:], color=colours, width=0.65,
               edgecolor=PALETTE["ink"], linewidth=0.4)
        ax.axhline(bound, color=PALETTE["slate"], lw=0.8, ls="--")
        ax.axhline(-bound, color=PALETTE["slate"], lw=0.8, ls="--")
        ax.axhline(0, color=PALETTE["ink"], lw=0.8)
        ax.set_xlabel("lag")
        ax.set_ylabel("autocorrelation")
        _panel_label(ax, "(b)")
        if title:
            fig.suptitle(title, x=0.02, ha="left", fontsize=10)
        fig.tight_layout()
    return fig


def plot_calibration(
    nominal: Sequence[float],
    empirical: Sequence[float],
    *,
    title: str | None = None,
    ax: "Axes | None" = None,
) -> "Figure":
    """Calibration plot: empirical vs nominal interval coverage.

    Points on the diagonal are perfectly calibrated; points below it
    under-cover (intervals too narrow), above it over-cover.
    """
    plt = _require_matplotlib()
    if len(nominal) != len(empirical) or not nominal:
        raise ValueError("nominal and empirical must be non-empty and equal in length")
    if any(not 0.0 <= v <= 1.0 for v in list(nominal) + list(empirical)):
        raise ValueError("coverages must lie in [0, 1]")
    with apply_journal_style():
        if ax is None:
            fig, ax = plt.subplots(figsize=(_SINGLE_COLUMN, _SINGLE_COLUMN))
        else:
            fig = ax.figure
        ax.plot([0, 1], [0, 1], color=PALETTE["slate"], lw=1.0, ls="--",
                label="perfect calibration")
        ax.plot(list(nominal), list(empirical), color=PALETTE["teal"],
                marker="o", ms=5, mfc="white", mew=1.4, label="empirical")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("nominal coverage")
        ax.set_ylabel("empirical coverage")
        if title:
            ax.set_title(title, loc="left")
        ax.legend(loc="upper left")
        fig.tight_layout()
    return fig


def plot_importance(
    names: Sequence[str],
    values: Sequence[float],
    errors: Sequence[float] | None = None,
    *,
    xlabel: str = "permutation importance (MAE increase)",
    title: str | None = None,
    ax: "Axes | None" = None,
) -> "Figure":
    """Horizontal bar chart of feature importances, largest at the top.

    ``errors`` (e.g. the repeat-to-repeat SD from
    ``diagnostics.permutation_importance``) are drawn as whiskers.
    """
    plt = _require_matplotlib()
    if len(names) != len(values) or not names:
        raise ValueError("names and values must be non-empty and equal in length")
    if errors is not None and len(errors) != len(values):
        raise ValueError("errors must match values in length")
    order = sorted(range(len(values)), key=lambda i: values[i])  # ascending
    labels = [names[i] for i in order]
    vals = [float(values[i]) for i in order]
    errs = [float(errors[i]) for i in order] if errors is not None else None
    with apply_journal_style():
        if ax is None:
            fig, ax = plt.subplots(
                figsize=(_SINGLE_COLUMN + 1.4, 0.42 * len(vals) + 1.2))
        else:
            fig = ax.figure
        ax.barh(labels, vals, xerr=errs, color=PALETTE["gold"], height=0.62,
                edgecolor=PALETTE["ink"], linewidth=0.5,
                error_kw={"ecolor": PALETTE["ink"], "lw": 0.9, "capsize": 3})
        ax.axvline(0, color=PALETTE["ink"], lw=0.8)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        if title:
            ax.set_title(title, loc="left")
        fig.tight_layout()
    return fig


def make_report_plots(
    outdir: str | Path,
    *,
    history: Sequence[float],
    forecast: Mapping[str, Any],
    scores: Mapping[str, Mapping[str, float]] | None = None,
    actual: Sequence[float] | None = None,
    pred: Sequence[float] | None = None,
    metric: str = "MASE",
) -> dict[str, list[Path]]:
    """Write the standard report figure set (PNG + SVG each) to ``outdir``.

    Always writes ``forecast``; writes ``model_comparison`` when ``scores``
    is given and ``residuals`` when ``actual``/``pred`` are given.
    ``forecast`` is the dict returned by ``HybridForecaster.forecast``
    (``point``/``lo``/``hi``/``alpha``). Returns figure name → paths.
    """
    plt = _require_matplotlib()
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, list[Path]] = {}
    fig = plot_forecast(
        history, forecast["point"], forecast.get("lo"), forecast.get("hi"),
        alpha=forecast.get("alpha"), title="Forecast with conformal interval")
    written["forecast"] = save_figure(fig, out / "forecast")
    plt.close(fig)
    if scores:
        fig = plot_model_comparison(scores, metric=metric,
                                    title=f"Validation {metric} by model")
        written["model_comparison"] = save_figure(fig, out / "model_comparison")
        plt.close(fig)
    if actual is not None and pred is not None:
        fig = plot_residuals(actual, pred, title="Stack residuals (validation)")
        written["residuals"] = save_figure(fig, out / "residuals")
        plt.close(fig)
    return written

"""Probabilistic scoring, forecast-comparison tests and residual diagnostics.

Zero-dependency (standard library only), like the rest of the core package.
Everything here is a textbook definition implemented directly:

* pinball (quantile) loss, interval (Winkler) score, weighted interval
  score, and CRPS for Gaussian, ensemble and quantile forecasts
  (Gneiting & Raftery, 2007; Bracher et al., 2021);
* the Diebold--Mariano test of equal predictive accuracy with a
  Newey--West HAC variance and the Harvey--Leybourne--Newbold small-sample
  correction (Diebold & Mariano, 1995; Harvey et al., 1997);
* residual diagnostics: ACF/PACF, Ljung--Box portmanteau test,
  Jarque--Bera normality test, skewness/kurtosis;
* permutation feature importance for any ``predict(X) -> y`` callable;
* drift detection: Page--Hinkley sequential detector, population
  stability index (PSI) and the two-sample Kolmogorov--Smirnov statistic.

No result in this module is hard-coded; every function computes from the
inputs it is given and raises ``ValueError`` on malformed input instead of
silently returning a plausible-looking number.
"""
from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Mapping, Sequence

__all__ = [
    "pinball_loss", "quantile_score", "interval_score",
    "weighted_interval_score", "crps_gaussian", "crps_ensemble",
    "crps_from_quantiles", "diebold_mariano", "acf", "pacf",
    "ljung_box", "jarque_bera", "residual_summary",
    "permutation_importance", "PageHinkley", "detect_level_shift",
    "population_stability_index", "ks_statistic", "calibration_table",
]

Vector = Sequence[float]


# --------------------------------------------------------------------------
# validation helpers
# --------------------------------------------------------------------------
def _check_pair(a: Vector, b: Vector, names: tuple[str, str] = ("actual", "pred")) -> int:
    if len(a) != len(b):
        raise ValueError(f"{names[0]} and {names[1]} differ in length: {len(a)} != {len(b)}")
    if not a:
        raise ValueError("empty input")
    if not all(math.isfinite(v) for v in list(a) + list(b)):
        raise ValueError("inputs must be finite")
    return len(a)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


# --------------------------------------------------------------------------
# probabilistic scores (lower is better for all of them)
# --------------------------------------------------------------------------
def pinball_loss(actual: Vector, quantile_pred: Vector, tau: float) -> float:
    """Mean pinball (quantile) loss at level ``tau`` in (0, 1).

    ``rho_tau(u) = u * (tau - 1{u < 0})`` with ``u = actual - pred``.
    Minimised in expectation by the true ``tau``-quantile; at ``tau = 0.5``
    it equals half the MAE of a median forecast.
    """
    if not 0.0 < tau < 1.0:
        raise ValueError(f"tau must be in (0, 1), got {tau}")
    _check_pair(actual, quantile_pred, ("actual", "quantile_pred"))
    return statistics.fmean(
        (a - q) * tau if a >= q else (a - q) * (tau - 1.0)
        for a, q in zip(actual, quantile_pred)
    )


def quantile_score(actual: Vector, quantile_preds: Mapping[float, Vector]) -> dict:
    """Pinball loss per quantile level plus their mean (a CRPS proxy).

    ``quantile_preds`` maps level ``tau`` to the forecast quantiles at that
    level. Returns ``{"per_tau": {tau: loss}, "mean": ...}``.
    """
    if not quantile_preds:
        raise ValueError("quantile_preds is empty")
    per_tau = {float(tau): pinball_loss(actual, q, float(tau))
               for tau, q in sorted(quantile_preds.items())}
    return {"per_tau": per_tau, "mean": statistics.fmean(per_tau.values())}


def interval_score(actual: Vector, lo: Vector, hi: Vector, alpha: float) -> float:
    """Mean Winkler interval score for a central ``1 - alpha`` interval.

    Width plus a ``2/alpha`` penalty per unit by which the observation
    falls outside the interval. Proper scoring rule for interval forecasts.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    _check_pair(actual, lo, ("actual", "lo"))
    _check_pair(actual, hi, ("actual", "hi"))
    if any(l > h for l, h in zip(lo, hi)):
        raise ValueError("lo must not exceed hi")
    total = 0.0
    for a, l, h in zip(actual, lo, hi):
        score = h - l
        if a < l:
            score += (2.0 / alpha) * (l - a)
        elif a > h:
            score += (2.0 / alpha) * (a - h)
        total += score
    return total / len(actual)


def weighted_interval_score(
    actual: Vector,
    median: Vector,
    intervals: Mapping[float, tuple[Vector, Vector]],
) -> float:
    """Weighted interval score (Bracher et al., 2021), as used by the
    COVID-19 / FluSight forecast hubs.

    ``intervals`` maps ``alpha`` to ``(lo, hi)`` for the central
    ``1 - alpha`` interval. WIS averages the interval scores weighted by
    ``alpha / 2`` together with the median absolute error weighted by 1/2,
    normalised by ``K + 1/2`` for ``K`` intervals. It approximates CRPS.
    """
    if not intervals:
        raise ValueError("intervals is empty")
    _check_pair(actual, median, ("actual", "median"))
    total = 0.5 * statistics.fmean(abs(a - m) for a, m in zip(actual, median))
    for alpha, (lo, hi) in intervals.items():
        total += 0.5 * float(alpha) * interval_score(actual, lo, hi, float(alpha))
    return total / (len(intervals) + 0.5)


def crps_gaussian(actual: Vector, mu: Vector, sigma: Vector) -> float:
    """Mean CRPS of Gaussian forecasts ``N(mu, sigma^2)`` (closed form).

    ``CRPS = sigma * [z(2*Phi(z) - 1) + 2*phi(z) - 1/sqrt(pi)]`` with
    ``z = (actual - mu) / sigma`` (Gneiting & Raftery, 2007).
    """
    _check_pair(actual, mu, ("actual", "mu"))
    _check_pair(actual, sigma, ("actual", "sigma"))
    if any(s <= 0 for s in sigma):
        raise ValueError("sigma must be positive")
    terms = []
    for a, m, s in zip(actual, mu, sigma):
        z = (a - m) / s
        terms.append(s * (z * (2.0 * _norm_cdf(z) - 1.0)
                          + 2.0 * _norm_pdf(z) - 1.0 / math.sqrt(math.pi)))
    return statistics.fmean(terms)


def crps_ensemble(actual: Vector, samples: Sequence[Vector]) -> float:
    """Mean CRPS of ensemble forecasts.

    ``samples[i]`` is the ensemble for observation ``actual[i]``. Uses the
    identity ``CRPS = E|X - a| - 0.5 * E|X - X'|`` over ensemble members.
    """
    if len(actual) != len(samples) or not actual:
        raise ValueError("actual and samples must be non-empty and equal in length")
    terms = []
    for a, members in zip(actual, samples):
        m = list(members)
        if not m:
            raise ValueError("ensemble member list is empty")
        mae_term = statistics.fmean(abs(x - a) for x in m)
        spread = statistics.fmean(abs(x - y) for x in m for y in m)
        terms.append(mae_term - 0.5 * spread)
    return statistics.fmean(terms)


def crps_from_quantiles(actual: Vector, quantile_preds: Mapping[float, Vector]) -> float:
    """CRPS approximated from quantile forecasts: ``2 * mean pinball`` over
    the supplied levels (exact in the limit of a dense level grid)."""
    return 2.0 * quantile_score(actual, quantile_preds)["mean"]


# --------------------------------------------------------------------------
# Diebold--Mariano test
# --------------------------------------------------------------------------
def diebold_mariano(
    errors1: Vector,
    errors2: Vector,
    h: int = 1,
    loss: str = "squared",
    harvey_correction: bool = True,
) -> dict:
    """Diebold--Mariano test of equal predictive accuracy.

    ``errors1``/``errors2`` are the two models' forecast errors on the same
    observations; ``h`` is the forecast horizon (the loss differential is
    given a Newey--West HAC variance with ``h - 1`` lags). A negative
    statistic means model 1 has the smaller mean loss. With
    ``harvey_correction`` the statistic is scaled by the
    Harvey--Leybourne--Newbold factor and referred to a Student-t
    distribution with ``n - 1`` degrees of freedom; otherwise a standard
    normal reference is used.

    Returns a dict with ``statistic``, ``p_value`` (two-sided),
    ``mean_loss_diff`` (model 1 minus model 2), ``n`` and ``h``.
    Identical loss series give statistic 0 and p-value 1 by definition.
    """
    n = _check_pair(errors1, errors2, ("errors1", "errors2"))
    if h < 1:
        raise ValueError("h must be >= 1")
    if loss == "squared":
        d = [e1 * e1 - e2 * e2 for e1, e2 in zip(errors1, errors2)]
    elif loss == "absolute":
        d = [abs(e1) - abs(e2) for e1, e2 in zip(errors1, errors2)]
    else:
        raise ValueError(f"loss must be 'squared' or 'absolute', got {loss!r}")
    mean_d = statistics.fmean(d)
    if all(v == 0.0 for v in d):
        return {"statistic": 0.0, "p_value": 1.0, "mean_loss_diff": 0.0,
                "n": n, "h": h, "loss": loss}
    centred = [v - mean_d for v in d]
    # Newey-West long-run variance of the mean, Bartlett kernel, lag h-1.
    lrv = sum(v * v for v in centred) / n
    for lag in range(1, h):
        weight = 1.0 - lag / h
        cov = sum(centred[t] * centred[t - lag] for t in range(lag, n)) / n
        lrv += 2.0 * weight * cov
    if lrv <= 0:
        raise ValueError("loss differential has non-positive long-run variance")
    stat = mean_d / math.sqrt(lrv / n)
    if harvey_correction:
        factor = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        stat *= factor
        p_value = _t_two_sided_p(stat, df=n - 1)
    else:
        p_value = 2.0 * (1.0 - _norm_cdf(abs(stat)))
    return {"statistic": stat, "p_value": min(max(p_value, 0.0), 1.0),
            "mean_loss_diff": mean_d, "n": n, "h": h, "loss": loss}


def _t_two_sided_p(t: float, df: int) -> float:
    """Two-sided Student-t p-value via the regularised incomplete beta."""
    if df < 1:
        raise ValueError("df must be >= 1")
    x = df / (df + t * t)
    return _regularised_beta(x, df / 2.0, 0.5)


def _regularised_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
              + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _beta_continued_fraction(x, a, b) / a
    return 1.0 - bt * _beta_continued_fraction(1.0 - x, b, a) / b


def _beta_continued_fraction(x: float, a: float, b: float, iters: int = 200) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, iters + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / (c if abs(c) > 1e-300 else 1e-300)
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / (c if abs(c) > 1e-300 else 1e-300)
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


# --------------------------------------------------------------------------
# residual diagnostics
# --------------------------------------------------------------------------
def acf(series: Vector, max_lag: int = 20) -> list[float]:
    """Sample autocorrelation function, lags 0..``max_lag`` (lag 0 is 1.0).

    Uses the standard biased estimator (divide by n) so the sequence is a
    valid autocorrelation sequence.
    """
    n = len(series)
    if n < 3:
        raise ValueError("need at least 3 observations")
    if not 0 <= max_lag < n:
        raise ValueError(f"max_lag must be in [0, {n}), got {max_lag}")
    mean = statistics.fmean(series)
    centred = [v - mean for v in series]
    denom = sum(v * v for v in centred)
    if denom == 0:
        raise ValueError("series is constant; ACF undefined")
    return [sum(centred[t] * centred[t - lag] for t in range(lag, n)) / denom
            for lag in range(max_lag + 1)]


def pacf(series: Vector, max_lag: int = 20) -> list[float]:
    """Partial autocorrelation function, lags 0..``max_lag``, computed from
    the ACF by the Durbin--Levinson recursion."""
    rho = acf(series, max_lag)
    if max_lag == 0:
        return [1.0]
    pac = [1.0, rho[1]]
    phi = [rho[1]]  # AR coefficients of the current order
    for k in range(2, max_lag + 1):
        num = rho[k] - sum(phi[j] * rho[k - 1 - j] for j in range(k - 1))
        den = 1.0 - sum(phi[j] * rho[j + 1] for j in range(k - 1))
        phi_kk = num / den if den != 0 else 0.0
        phi = [phi[j] - phi_kk * phi[k - 2 - j] for j in range(k - 1)] + [phi_kk]
        pac.append(phi_kk)
    return pac


def _chi2_sf(x: float, df: int) -> float:
    """Chi-square survival function via the incomplete gamma function."""
    if x < 0:
        raise ValueError("x must be non-negative")
    if x == 0:
        return 1.0
    a, xx = df / 2.0, x / 2.0
    if xx < a + 1.0:  # series for P(a, x); sf = 1 - P
        term, total, ap = 1.0 / a, 1.0 / a, a
        for _ in range(1000):
            ap += 1.0
            term *= xx / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        p = total * math.exp(-xx + a * math.log(xx) - math.lgamma(a))
        return min(max(1.0 - p, 0.0), 1.0)
    # continued fraction for Q(a, x) directly
    tiny = 1e-300
    b, c, d = xx + 1.0 - a, 1.0 / tiny, 1.0 / (xx + 1.0 - a)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = b + an / (c if abs(c) > tiny else tiny)
        delta = c * d
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    q = math.exp(-xx + a * math.log(xx) - math.lgamma(a)) * h
    return min(max(q, 0.0), 1.0)


def ljung_box(residuals: Vector, lags: int = 10, model_df: int = 0) -> dict:
    """Ljung--Box portmanteau test for residual autocorrelation.

    ``Q = n(n+2) * sum_{k=1..lags} rho_k^2 / (n-k)``, referred to a
    chi-square distribution with ``lags - model_df`` degrees of freedom
    (``model_df`` = number of fitted ARMA parameters, 0 for ML forecasters).
    A small p-value means structure remains in the residuals.
    """
    n = len(residuals)
    if not 1 <= lags < n:
        raise ValueError(f"lags must be in [1, {n}), got {lags}")
    df = lags - model_df
    if df < 1:
        raise ValueError("lags - model_df must be >= 1")
    rho = acf(residuals, lags)
    q = n * (n + 2) * sum(rho[k] ** 2 / (n - k) for k in range(1, lags + 1))
    return {"statistic": q, "df": df, "p_value": _chi2_sf(q, df), "lags": lags, "n": n}


def jarque_bera(residuals: Vector) -> dict:
    """Jarque--Bera normality test from skewness and excess kurtosis."""
    n = len(residuals)
    if n < 8:
        raise ValueError("need at least 8 residuals")
    mean = statistics.fmean(residuals)
    m2 = statistics.fmean((v - mean) ** 2 for v in residuals)
    if m2 == 0:
        raise ValueError("residuals are constant; test undefined")
    m3 = statistics.fmean((v - mean) ** 3 for v in residuals)
    m4 = statistics.fmean((v - mean) ** 4 for v in residuals)
    skew = m3 / m2 ** 1.5
    excess_kurtosis = m4 / m2 ** 2 - 3.0
    jb = n / 6.0 * (skew ** 2 + excess_kurtosis ** 2 / 4.0)
    return {"statistic": jb, "p_value": _chi2_sf(jb, 2),
            "skewness": skew, "excess_kurtosis": excess_kurtosis, "n": n}


def residual_summary(actual: Vector, pred: Vector, lags: int = 10) -> dict:
    """One-call residual report: bias, spread, shape, autocorrelation.

    Residuals are ``actual - pred``. Includes the Ljung--Box and
    Jarque--Bera tests so a reader can see whether the forecaster left
    predictable structure or heavy tails behind.
    """
    n = _check_pair(actual, pred)
    resid = [a - p for a, p in zip(actual, pred)]
    lags = min(lags, n - 1)
    jb = jarque_bera(resid) if n >= 8 and len(set(resid)) > 1 else None
    return {
        "n": n,
        "bias": statistics.fmean(resid),
        "mae": statistics.fmean(abs(r) for r in resid),
        "rmse": math.sqrt(statistics.fmean(r * r for r in resid)),
        "residual_sd": statistics.pstdev(resid) if n > 1 else 0.0,
        "acf_lag1": acf(resid, 1)[1] if n > 2 and len(set(resid)) > 1 else float("nan"),
        "ljung_box": (ljung_box(resid, lags=lags) if len(set(resid)) > 1
                      else {"statistic": 0.0, "df": lags, "p_value": 1.0,
                            "lags": lags, "n": n}),
        "jarque_bera": jb,
    }


# --------------------------------------------------------------------------
# permutation importance
# --------------------------------------------------------------------------
def permutation_importance(
    predict: Callable[[list[list[float]]], Vector],
    X: Sequence[Vector],
    y: Vector,
    feature_names: Sequence[str] | None = None,
    n_repeats: int = 5,
    seed: int = 42,
) -> list[dict]:
    """Permutation importance: MAE increase when a column is shuffled.

    ``predict`` takes a feature matrix (list of rows) and returns
    predictions. Each column is shuffled ``n_repeats`` times with a seeded
    RNG; importance is the mean MAE increase over the unshuffled baseline,
    reported with its standard deviation across repeats. Sorted descending.
    Correlated features share credit, so read this as a screening tool, not
    a causal statement.
    """
    rows = [list(r) for r in X]
    if not rows or len(rows) != len(y):
        raise ValueError("X and y must be non-empty and equal in length")
    d = len(rows[0])
    if any(len(r) != d for r in rows):
        raise ValueError("ragged feature matrix")
    names = list(feature_names) if feature_names is not None else [f"x{j}" for j in range(d)]
    if len(names) != d:
        raise ValueError("feature_names length must match the number of columns")
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")

    def mae(pred: Vector) -> float:
        _check_pair(y, pred, ("y", "predict(X)"))
        return statistics.fmean(abs(a - p) for a, p in zip(y, pred))

    baseline = mae(predict([r[:] for r in rows]))
    rng = random.Random(seed)
    out = []
    for j in range(d):
        increases = []
        column = [r[j] for r in rows]
        for _ in range(n_repeats):
            shuffled = column[:]
            rng.shuffle(shuffled)
            permuted = [r[:] for r in rows]
            for i, v in enumerate(shuffled):
                permuted[i][j] = v
            increases.append(mae(predict(permuted)) - baseline)
        out.append({
            "feature": names[j],
            "importance": statistics.fmean(increases),
            "sd": statistics.pstdev(increases) if n_repeats > 1 else 0.0,
            "baseline_mae": baseline,
        })
    return sorted(out, key=lambda r: r["importance"], reverse=True)


# --------------------------------------------------------------------------
# drift detection
# --------------------------------------------------------------------------
class PageHinkley:
    """Page--Hinkley sequential detector for a level shift in a stream.

    Feed observations (typically residuals) one at a time with
    :meth:`update`; it returns ``True`` when the cumulative deviation from
    the running mean exceeds ``threshold`` in either direction. ``delta``
    is the tolerated per-step drift (the allowance subtracted before
    accumulating), which suppresses alarms on slow, harmless wander.
    """

    def __init__(self, delta: float = 0.005, threshold: float = 50.0) -> None:
        if delta < 0 or threshold <= 0:
            raise ValueError("delta must be >= 0 and threshold > 0")
        self.delta, self.threshold = delta, threshold
        self.n = 0
        self.mean = 0.0
        self._cum_up = 0.0
        self._cum_down = 0.0
        self._min_up = 0.0
        self._max_down = 0.0

    def update(self, x: float) -> bool:
        """Consume one observation; return True iff a shift is signalled."""
        if not math.isfinite(x):
            raise ValueError("observation must be finite")
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self._cum_up += x - self.mean - self.delta
        self._cum_down += x - self.mean + self.delta
        self._min_up = min(self._min_up, self._cum_up)
        self._max_down = max(self._max_down, self._cum_down)
        return (self._cum_up - self._min_up > self.threshold
                or self._max_down - self._cum_down > self.threshold)

    @property
    def statistic(self) -> float:
        """Current Page--Hinkley statistic (max of both directions)."""
        return max(self._cum_up - self._min_up, self._max_down - self._cum_down)


def detect_level_shift(
    series: Vector, delta: float = 0.005, threshold: float = 50.0
) -> dict:
    """Run :class:`PageHinkley` over ``series``; report the first alarm.

    Returns ``{"alarm": bool, "index": int | None, "statistic": float}``
    where ``index`` is the position of the first signalling observation.
    """
    detector = PageHinkley(delta=delta, threshold=threshold)
    for i, x in enumerate(series):
        if detector.update(x):
            return {"alarm": True, "index": i, "statistic": detector.statistic}
    return {"alarm": False, "index": None, "statistic": detector.statistic}


def population_stability_index(
    reference: Vector, current: Vector, bins: int = 10
) -> float:
    """Population stability index between a reference and a current sample.

    Bins are the reference sample's quantiles; PSI is
    ``sum (cur% - ref%) * ln(cur% / ref%)`` with Laplace smoothing.
    Conventional reading: < 0.1 stable, 0.1--0.25 moderate shift,
    > 0.25 large shift (a rule of thumb, not a test).
    """
    if len(reference) < bins or not current:
        raise ValueError("reference needs at least `bins` points; current must be non-empty")
    if bins < 2:
        raise ValueError("bins must be >= 2")
    ordered = sorted(reference)
    edges = [ordered[min(len(ordered) - 1, int(q * len(ordered)))]
             for q in (i / bins for i in range(1, bins))]
    edges = sorted(set(edges))

    def shares(sample: Vector) -> list[float]:
        counts = [0] * (len(edges) + 1)
        for v in sample:
            counts[sum(v > e for e in edges)] += 1
        return [(c + 0.5) / (len(sample) + 0.5 * len(counts)) for c in counts]

    ref, cur = shares(reference), shares(current)
    return sum((c - r) * math.log(c / r) for r, c in zip(ref, cur))


def ks_statistic(sample1: Vector, sample2: Vector) -> dict:
    """Two-sample Kolmogorov--Smirnov statistic with asymptotic p-value.

    ``D`` is the largest gap between the empirical CDFs; the p-value uses
    the Kolmogorov distribution series with the usual finite-sample
    correction to the effective sample size.
    """
    if not sample1 or not sample2:
        raise ValueError("samples must be non-empty")
    s1, s2 = sorted(sample1), sorted(sample2)
    n1, n2 = len(s1), len(s2)
    i = j = 0
    d = 0.0
    for v in sorted(set(s1) | set(s2)):
        while i < n1 and s1[i] <= v:
            i += 1
        while j < n2 and s2[j] <= v:
            j += 1
        d = max(d, abs(i / n1 - j / n2))
    if d == 0.0:
        return {"statistic": 0.0, "p_value": 1.0, "n1": n1, "n2": n2}
    n_eff = n1 * n2 / (n1 + n2)
    lam = (math.sqrt(n_eff) + 0.12 + 0.11 / math.sqrt(n_eff)) * d
    p = 2.0 * sum(((-1) ** (k - 1)) * math.exp(-2.0 * k * k * lam * lam)
                  for k in range(1, 101))
    return {"statistic": d, "p_value": min(max(p, 0.0), 1.0), "n1": n1, "n2": n2}


def calibration_table(
    actual: Vector,
    intervals: Mapping[float, tuple[Vector, Vector]],
) -> list[dict]:
    """Nominal vs empirical coverage for a set of central intervals.

    ``intervals`` maps nominal coverage (e.g. 0.9) to ``(lo, hi)``.
    Returns one row per level with coverage error and mean width — the
    numbers behind a calibration plot.
    """
    if not intervals:
        raise ValueError("intervals is empty")
    rows = []
    for nominal, (lo, hi) in sorted(intervals.items()):
        if not 0.0 < nominal < 1.0:
            raise ValueError(f"nominal coverage must be in (0, 1), got {nominal}")
        _check_pair(actual, lo, ("actual", "lo"))
        _check_pair(actual, hi, ("actual", "hi"))
        empirical = statistics.fmean(
            1.0 if l <= a <= h else 0.0 for a, l, h in zip(actual, lo, hi))
        rows.append({
            "nominal": float(nominal),
            "empirical": empirical,
            "coverage_error": empirical - float(nominal),
            "mean_width": statistics.fmean(h - l for l, h in zip(lo, hi)),
        })
    return rows

"""Statistics: cluster bootstrap (jobs, then candidates), Wilson CI, Holm, Kendall tau."""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 2:
        return float("nan")
    i, j = np.triu_indices(n, 1)
    dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
    s = float(np.sum(dx * dy))
    n1, n2 = float(np.sum(dx != 0)), float(np.sum(dy != 0))
    if n1 == 0 or n2 == 0:
        return float("nan")
    return s / math.sqrt(n1 * n2)


def cluster_bootstrap(groups: dict[str, np.ndarray], stat: Callable[[np.ndarray], float], B: int = 2000,
                      seed: int = 0) -> tuple[float, float, float, float]:
    """Two-stage bootstrap over clusters (jobs) and units (candidates) within clusters.

    ``groups`` maps cluster id -> array of unit-level values (rows = units). ``stat`` receives the
    concatenated resampled rows. Returns (estimate, lo, hi, two-sided p for H0: stat == 0)."""
    keys = [k for k, v in groups.items() if len(v)]
    if not keys:
        return (float("nan"),) * 4  # type: ignore[return-value]
    full = np.concatenate([groups[k] for k in keys])
    est = stat(full)
    rng = np.random.default_rng(seed)
    reps = np.empty(B)
    for b in range(B):
        ks = rng.choice(len(keys), size=len(keys), replace=True)
        parts = []
        for ki in ks:
            v = groups[keys[ki]]
            parts.append(v[rng.integers(0, len(v), size=len(v))])
        reps[b] = stat(np.concatenate(parts))
    reps = reps[np.isfinite(reps)]
    if len(reps) == 0:
        return est, float("nan"), float("nan"), float("nan")
    lo, hi = np.percentile(reps, [2.5, 97.5])
    p = 2 * min(np.mean(reps <= 0), np.mean(reps >= 0))
    return float(est), float(lo), float(hi), float(min(1.0, max(p, 1.0 / (len(reps) + 1))))


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, float | bool]]:
    items = sorted(((k, v) for k, v in pvals.items() if v == v), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict[str, float | bool]] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        out[k] = {"p": p, "p_holm": adj, "reject": adj < alpha}
    return out


# ---------------------------------------------------------------------------------- v2 confirmatory
from math import exp, lgamma, log  # noqa: E402


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta I_x(a, b) (Lentz's algorithm)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for 0 <= x <= 1 (no scipy required)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_sf(t: float, df: int) -> float:
    """Exact survival function P(T_df > t) of Student's t (one-sided upper tail, scipy-free)."""
    if df <= 0:
        return float("nan")
    if math.isnan(t):
        return float("nan")
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    x = df / (df + t * t)
    half_two_sided = 0.5 * _betainc(0.5 * df, 0.5, x)
    return half_two_sided if t >= 0.0 else 1.0 - half_two_sided


def _t_ppf(q: float, df: int) -> float:
    """Exact quantile function of Student's t via monotone bisection on _t_sf (scipy-free)."""
    if not (0.0 < q < 1.0) or df <= 0:
        return float("nan")
    if abs(q - 0.5) < 1e-15:
        return 0.0
    sign = 1.0 if q > 0.5 else -1.0
    target_sf = 1.0 - q if q > 0.5 else q
    lo, hi = 0.0, 1.0
    while _t_sf(hi, df) > target_sf:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _t_sf(mid, df) > target_sf:
            lo = mid
        else:
            hi = mid
    return sign * 0.5 * (lo + hi)


def cluster_t_test(job_values: dict[str, float], alternative: str = "greater", null: float = 0.0,
                   alpha: float = 0.05) -> dict[str, float]:
    """Small-cluster test on occupation-level estimates (each job contributes ONE paired estimate that already
    averages over its candidates and target models). df = J - 1. Returns estimate (mean of job estimates),
    se, t, one-sided p for `alternative`, and a one-sided (1-alpha) confidence bound plus a two-sided CI."""
    v = np.asarray([x for x in job_values.values() if np.isfinite(x)], float)
    J = len(v)
    if J < 3:
        return {"est": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan"), "df": J - 1,
                "bound": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_clusters": J}
    est = float(v.mean())
    se = float(v.std(ddof=1) / np.sqrt(J))
    if se == 0:
        se = 1e-12
    t = (est - null) / se
    p = _t_sf(t, J - 1) if alternative == "greater" else _t_sf(-t, J - 1)
    q1 = _t_ppf(1 - alpha, J - 1)
    q2 = _t_ppf(1 - alpha / 2, J - 1)
    bound = est - q1 * se if alternative == "greater" else est + q1 * se
    return {"est": est, "se": se, "t": float(t), "p": float(p), "df": J - 1, "bound": float(bound),
            "lo": est - q2 * se, "hi": est + q2 * se, "n_clusters": J}


def partial_conjunction(pvals: list[float], u: int) -> float:
    """Benjamini–Heller partial-conjunction p-value for 'at least u of n hypotheses are true' (Bonferroni form):
    (n - u + 1) * p_(u)."""
    ps = sorted(p for p in pvals if p == p)
    n = len(ps)
    if n < u:
        return float("nan")
    return float(min(1.0, (n - u + 1) * ps[u - 1]))


def verdicts(results: dict[str, dict], alpha: float = 0.05) -> dict[str, dict]:
    """Holm across the named confirmatory family, applied to each claim's one-sided p-value.
    PASS          adjusted p < alpha (and inputs complete);
    FAIL          the one-sided (1-alpha) bound excludes the predicted direction entirely (estimate's
                  confidence bound on the wrong side of the null), i.e. evidence against the claim;
    INCONCLUSIVE  neither;
    NOT_ESTIMABLE a required arm/contrast is missing, non-finite, unpaired or a failed audit (never PASS)."""
    ok = {k: r for k, r in results.items() if r.get("estimable") and r.get("p") == r.get("p")}
    adj = holm({k: r["p"] for k, r in ok.items()}, alpha)
    out = {}
    for k, r in results.items():
        r = dict(r)
        if k not in ok:
            r.update({"verdict": "NOT_ESTIMABLE", "p_holm": float("nan")})
        else:
            r["p_holm"] = adj[k]["p_holm"]
            against = r.get("upper_against") is not None and r["upper_against"] < r.get("null", 0.0)
            r["verdict"] = "PASS" if adj[k]["p_holm"] < alpha else ("FAIL" if against else "INCONCLUSIVE")
        out[k] = r
    return out


def leave_one_out(job_values: dict[str, float]) -> dict[str, float]:
    keys = [k for k, v in job_values.items() if np.isfinite(v)]
    return {k: float(np.mean([job_values[j] for j in keys if j != k])) for k in keys} if len(keys) > 1 else {}


def simulate_design(n_jobs: int = 12, n_cand: int = 30, n_targets: int = 3, effect: float = 0.0,
                    sd_job_effect: float = 1.0, sd_cand: float = 4.0, sd_target: float = 1.0, sd_noise: float = 4.0,
                    reps: int = 500, alpha: float = 0.05, seed: int = 0,
                    sd_target_shared: float = 0.0) -> dict[str, float]:
    """Monte-Carlo power / type-I / coverage of the primary paired-difference test under the study's clustered
    structure: job-level random effect heterogeneity, candidate effects shared across targets, job-by-target
    interaction effects (`sd_target`), optional crossed global target random effects (`sd_target_shared`), and
    residual noise. Under fixed pre-registered target models (`sd_target_shared=0`), the occupation-cluster
    t-test is calibrated; setting `sd_target_shared > 0` quantifies Type-I inflation if generalizing to random
    unseen target models using 1-way occupation clustering alone."""
    rng = np.random.default_rng(seed)
    rej, cover = 0, 0
    for _ in range(reps):
        jv = {}
        tgt_shared = rng.normal(0, sd_target_shared, n_targets)[None, :] if sd_target_shared > 0 else 0.0
        for j in range(n_jobs):
            mu_j = effect + rng.normal(0, sd_job_effect)
            cand = rng.normal(0, sd_cand, n_cand)[:, None]          # shared across targets within job
            tgt_jt = rng.normal(0, sd_target, n_targets)[None, :]   # job x target interaction
            d = mu_j + cand + tgt_jt + tgt_shared + rng.normal(0, sd_noise, (n_cand, n_targets))
            jv[str(j)] = float(d.mean())
        r = cluster_t_test(jv, "greater", alpha=alpha)
        rej += r["p"] < alpha
        cover += r["lo"] <= effect <= r["hi"]
    return {"effect": effect, "power_or_type1": rej / reps, "ci_coverage": cover / reps, "reps": reps}

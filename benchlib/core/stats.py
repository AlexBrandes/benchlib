"""benchlib core.stats — descriptive stats, paired A/B comparison, bootstrap.

Pure stdlib. The paired comparison reports the paired mean delta, sample SE, |Δ|/SE ratio, exact
two-sided binomial sign test, first-match counts, cumulative drift.

Conventions
-----------
* ``paired_stats(a, b)`` compares arm ``b`` against arm ``a`` positionally
  (paired by index — reps must already be interleaved/matched by the caller).
* ``wins`` counts pairs where ``b`` is better: ``b_i > a_i`` when
  ``higher_is_better`` (default; e.g. tokens/s), ``b_i < a_i`` otherwise
  (e.g. ms, NLL). Ties never count as wins or losses.
* ``drift`` summarizes the running cumulative sum of the paired deltas:
  ``{"final": sum(deltas), "max_abs": max |running cumsum|}`` — the generic
  form of compare_1k's cumulative-drift check (deviation from the zero line).
"""
from __future__ import annotations

import math
import random

__all__ = [
    "median", "p95", "p99", "min_of_n", "percentile",
    "paired_stats", "binom_two_sided", "bootstrap_ci",
]


def _sorted(values) -> list[float]:
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("empty value list")
    vals.sort()
    return vals


def percentile(values, q: float) -> float:
    """Linear-interpolation percentile (numpy default method), q in [0, 100]."""
    vals = _sorted(values)
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"q must be in [0, 100], got {q}")
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * (q / 100.0)
    lo = math.floor(pos)
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def median(values) -> float:
    return percentile(values, 50.0)


def p95(values) -> float:
    return percentile(values, 95.0)


def p99(values) -> float:
    return percentile(values, 99.0)


def min_of_n(rows, key):
    """Min row over an iterable by ``key``.

    ``key`` is a field name (str, works on dicts and objects) or a callable.
    Rows whose key value is None are skipped (fail-closed on missing data
    rather than comparing None). Raises ValueError when no row qualifies.
    """
    if isinstance(key, str):
        name = key

        def key(row):  # noqa: F811
            if isinstance(row, dict):
                return row.get(name)
            return getattr(row, name, None)

    best = None
    best_k = None
    for row in rows:
        k = key(row)
        if k is None:
            continue
        try:
            k = float(k)
        except (TypeError, ValueError):
            continue
        if best_k is None or k < best_k:
            best, best_k = row, k
    if best is None:
        raise ValueError("min_of_n: no row has a numeric value for key")
    return best


def binom_two_sided(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test p-value (compare_1k method).

    Under H0 (no treatment effect, each non-tied pair equally likely either
    way), p = 2 * P(X <= min(w, l)) for X ~ Binomial(w + l, 1/2), capped at 1.
    Ties are excluded by the caller. n == 0 -> 1.0.
    """
    n = int(wins) + int(losses)
    if n == 0:
        return 1.0
    k = min(int(wins), int(losses))
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired_stats(a, b, higher_is_better: bool = True) -> dict:
    """Paired comparison of equal-length sequences b vs a (compare_1k method).

    Returns dict with:
      n, mean_delta (mean of b_i - a_i), se (sample SE of the mean delta),
      z (|mean_delta|/se; None when se == 0), wins, losses, ties,
      binomial_p (exact two-sided sign test over wins/losses),
      first_match (count of pairs with a_i == b_i),
      drift {"final", "max_abs"} over the running cumulative delta.
    """
    a = list(a)
    b = list(b)
    if len(a) != len(b):
        raise ValueError(f"paired_stats: length mismatch ({len(a)} vs {len(b)})")
    n = len(a)
    if n == 0:
        raise ValueError("paired_stats: empty input")
    deltas = [float(bi) - float(ai) for ai, bi in zip(a, b)]
    mean = sum(deltas) / n
    if n > 1:
        sd = math.sqrt(sum((d - mean) ** 2 for d in deltas) / (n - 1))
        se = sd / math.sqrt(n)
    else:
        se = float("nan")
    if se > 0:
        z = abs(mean) / se
    elif se == 0.0:
        z = None  # compare_1k prints "n/a": an exact uniform shift
    else:
        z = float("nan")  # n == 1: SE undefined
    sign = 1.0 if higher_is_better else -1.0
    wins = sum(1 for d in deltas if sign * d > 0)
    losses = sum(1 for d in deltas if sign * d < 0)
    ties = n - wins - losses
    first_match = sum(1 for ai, bi in zip(a, b) if ai == bi)
    run = 0.0
    max_abs = 0.0
    for d in deltas:
        run += d
        max_abs = max(max_abs, abs(run))
    return {
        "n": n,
        "mean_delta": mean,
        "se": se,
        "z": z,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "binomial_p": binom_two_sided(wins, losses),
        "first_match": first_match,
        "drift": {"final": run, "max_abs": max_abs},
    }


def bootstrap_ci(deltas, seed: int, n: int = 10000,
                 confidence: float = 95.0) -> tuple[float, float]:
    """Resample-mean bootstrap CI (fixed seed => fully reproducible).

    Resamples the paired deltas with replacement ``n`` times and returns the
    equal-tailed percentile CI of the mean. No third-party RNG: uses
    ``random.Random(seed)``.
    """
    d = [float(x) for x in deltas]
    if not d:
        raise ValueError("bootstrap_ci: empty deltas")
    if not 0.0 < confidence < 100.0:
        raise ValueError(f"confidence must be in (0, 100), got {confidence}")
    rng = random.Random(seed)
    m = len(d)
    means = [0.0] * n
    for i in range(n):
        total = 0.0
        for _ in range(m):
            total += d[rng.randrange(m)]
        means[i] = total / m
    alpha = (100.0 - confidence) / 2.0
    return percentile(means, alpha), percentile(means, 100.0 - alpha)

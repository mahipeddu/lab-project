"""The five sampling strategies of the project brief (plus "mixed"), and the theory baseline.

The order of the returned wells is the order in which the agent processes them, which matters when the run stops at the
first failure: anomaly and mixed process the riskiest wells first; random, stratified, systematic and boundary process
their chosen wells in random order (their rule decides *which* wells, not *when*).

All samplers share one signature ``sampler(rng, n, ctx, score) -> indices``
where ``ctx`` is a :class:`SamplingContext` built from the cheap profiles of
the population (no LLM) and ``score`` is the anomaly score of each well in
the current world (it changes when faults are planted).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from . import config as C


@dataclass
class SamplingContext:
    profiles: pd.DataFrame
    strata: dict                      # name -> np.ndarray of indices
    labels: np.ndarray                # stratum label per well
    order_key: np.ndarray             # for systematic sampling (well total depth)
    boundary_feats: np.ndarray        # standardised features whose extremes are "boundaries"
    categories: dict                  # dimension -> category per well (for coverage)

    @property
    def N(self) -> int:
        return len(self.profiles)


def build_context(profiles: pd.DataFrame, n_areas: int = 3, seed: int = C.RANDOM_SEED) -> SamplingContext:
    p = profiles.reset_index(drop=True)
    xy = p[["x_utm", "y_utm"]].astype(float)
    xy = xy.fillna(xy.median())
    labels = KMeans(n_clusters=n_areas, n_init=10, random_state=seed).fit_predict(xy.values)
    strata = {f"area {a}": np.where(labels == a)[0] for a in range(n_areas)}
    bf = np.column_stack([xy["x_utm"], xy["y_utm"], p["idx_bottom_ft"], p["idx_top_ft"]])
    bf = (bf - bf.mean(0)) / (bf.std(0) + 1e-9)
    depth_bin = pd.qcut(p["idx_bottom_ft"], 3, labels=["shallow", "medium", "deep"]).astype(str).to_numpy()
    header = np.where(p["hdr_reversed"], "reversed", np.where(p["hdr_placeholder"], "placeholder", "regular"))
    cats = {"area": labels.astype(str), "depth": depth_bin, "header": header,
            "null_code": p["hdr_null"].astype(str).str.replace(r"0+$", "", regex=True).to_numpy(),
            "curve_set": p["curve_set"].to_numpy()}
    return SamplingContext(p, strata, labels, p["idx_bottom_ft"].to_numpy(), bf, cats)


# --------------------------------------------------------------------------- samplers
def sample_random(rng, n, ctx, score):
    return rng.choice(ctx.N, size=n, replace=False)


def sample_stratified(rng, n, ctx, score):
    """Proportional allocation over geographic areas (largest remainder)."""
    quota = {s: n * len(ix) / ctx.N for s, ix in ctx.strata.items()}
    take = {s: int(math.floor(q)) for s, q in quota.items()}
    left = n - sum(take.values())
    for s in sorted(quota, key=lambda s: (-(quota[s] - take[s]), rng.random()))[:left]:
        take[s] += 1
    S = np.concatenate([rng.choice(ctx.strata[s], size=take[s], replace=False) for s in ctx.strata if take[s] > 0])
    return rng.permutation(S)                                         # processing order: random, not area by area


def sample_systematic(rng, n, ctx, score):
    """Interval-based: wells sorted by total depth, every (N/n)-th well from a random start."""
    order = np.argsort(ctx.order_key + rng.random(ctx.N) * 1e-6)
    step = ctx.N / n
    start = rng.random() * step
    return rng.permutation(order[np.minimum((start + step * np.arange(n)).astype(int), ctx.N - 1)])   # random processing order


def sample_boundary(rng, n, ctx, score):
    """Boundary-focused: extremes of location and depth range, taken in turn (random feature order)."""
    chosen, taken = [], np.zeros(ctx.N, bool)
    ends = [(j, sgn) for j in range(ctx.boundary_feats.shape[1]) for sgn in (-1, 1)]
    rng.shuffle(ends)
    orders = {(j, s): np.argsort(s * ctx.boundary_feats[:, j] + rng.random(ctx.N) * 1e-6)[::-1] for j, s in ends}
    ptr = dict.fromkeys(orders, 0)
    while len(chosen) < n:
        for key in ends:
            o, p = orders[key], ptr[key]
            while taken[o[p]]:
                p += 1
            ptr[key] = p
            taken[o[p]] = True
            chosen.append(o[p])
            if len(chosen) == n:
                break
    return rng.permutation(np.asarray(chosen))                         # random processing order


def sample_anomaly(rng, n, ctx, score):
    """Anomaly-aware: the n wells with the highest cheap oddness score (random tie-break)."""
    return np.lexsort((rng.random(ctx.N), -score))[:n]


def sample_mixed(rng, n, ctx, score):
    """Anomaly + random: half of the sample (rounded up) from the top anomaly scores, the rest uniformly at random.
    The random half keeps a chance of catching agent errors on files that look normal."""
    k = (n + 1) // 2
    top = np.lexsort((rng.random(ctx.N), -score))[:k]
    rest = np.setdiff1d(np.arange(ctx.N), top)
    return np.concatenate([top, rng.choice(rest, size=n - k, replace=False)])


SAMPLERS = {
    "random": sample_random,
    "stratified": sample_stratified,
    "systematic": sample_systematic,
    "boundary": sample_boundary,
    "anomaly": sample_anomaly,
    "mixed": sample_mixed,
}


def hyper_baseline(N: int, K: int, n: int) -> float:
    """P(a random sample of n wells contains at least one of K bad wells)."""
    if K <= 0:
        return 0.0
    return 1 - math.comb(N - K, n) / math.comb(N, n)


def coverage(ctx: SamplingContext, idx) -> float:
    """Mean share of population categories (area, depth class, header type, null code, curve set) present in the sample."""
    shares = []
    for dim, vals in ctx.categories.items():
        pop = set(vals)
        shares.append(len(set(vals[np.asarray(idx)])) / len(pop))
    return float(np.mean(shares))


def wilson(k: float, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)

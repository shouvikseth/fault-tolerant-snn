"""Robustness manipulations from proposal Table 2, applied to binned counts.

All three act on each event independently, so applying them to per-cell,
per-bin counts is exactly equivalent to applying them to the raw stream:
  * subsampling with keep-prob p   -> Binomial(count, p) thinning
  * duplication factor k           -> count * k
  * uniform noise at r ev/px/s     -> + Poisson(r * px_per_cell * dt) per cell,
                                      split evenly between polarities
Speed is not a manipulation: it is a subset of positive sequences binned by
the `vel` metadata (negatives are shared across speed levels).
"""
import numpy as np
from .data import WIDTH, HEIGHT, GX, GY

# Levels (low / normal / high). Noise rates follow Schubert et al.'s noise
# sweep units (events per pixel per second).
DENSITY_LEVELS = {"low": ("thin", 0.4), "normal": ("thin", 1.0), "high": ("dup", 2)}
NOISE_LEVELS = {"low": 0.0, "medium": 2.0, "high": 8.0}   # Schubert et al. noise sweep spans 2-8
SPEED_LEVELS = ("slow", "medium", "fast")


def apply_density(counts, level, rng):
    kind, v = DENSITY_LEVELS[level]
    c = counts.astype(np.int64)
    if kind == "thin":
        return c if v >= 1.0 else rng.binomial(c, v)
    return c * int(v)


def apply_noise(counts, rate, dt_ms, rng):
    c = counts.astype(np.int64)
    if rate <= 0:
        return c
    px_per_cell = (WIDTH / GX) * (HEIGHT / GY)
    lam = rate * px_per_cell * dt_ms / 1000.0 / 2.0  # per polarity
    return c + rng.poisson(lam, size=c.shape)


def make_condition(counts, dim, level, dt_ms, seed=0):
    """Return manipulated counts for one (dimension, level). Default = normal."""
    rng = np.random.default_rng(seed)
    if dim == "density":
        return apply_density(counts, level, rng)
    if dim == "noise":
        return apply_noise(counts, NOISE_LEVELS[level], dt_ms, rng)
    return counts.astype(np.int64)


def speed_bins(vel, label, edges=None):
    """Tertile edges over positive sequences' |vel| (computed on given set)."""
    v = np.abs(vel)
    if edges is None:
        pv = v[(label == 1) & np.isfinite(v)]
        edges = np.quantile(pv, [1 / 3, 2 / 3])
    lvl = np.full(len(v), "", dtype=object)
    pos = (label == 1) & np.isfinite(v)
    lvl[pos & (v <= edges[0])] = "slow"
    lvl[pos & (v > edges[0]) & (v <= edges[1])] = "medium"
    lvl[pos & (v > edges[1])] = "fast"
    return lvl, edges


def apply_burst_dropout(counts, frac, burst_ms, dt_ms, rng):
    """Whole-sensor blackouts: time is cut into slots of burst_ms (random phase
    per sequence) and each slot is dropped with probability frac (all events
    in it removed). Models a sensor/link stalling for short bursts."""
    c = counts.astype(np.int64)
    S, T = c.shape[:2]
    k = max(1, int(round(burst_ms / dt_ms)))
    for i in range(S):
        phase = rng.integers(0, k)
        slots = (np.arange(T) + phase) // k
        drop = rng.random(slots.max() + 1) < frac
        c[i, drop[slots]] = 0
    return c


def corrupt(counts, spec, dt_ms, seed):
    """Apply a list of (kind, value) corruptions in order: ('keep', p),
    ('dup', k), ('noise', rate), ('burst', (frac, ms)). Same seed -> same
    corrupted sequences for every model."""
    rng = np.random.default_rng(seed)
    c = counts.astype(np.int64)
    for kind, v in spec:
        if kind == "keep":
            c = c if v >= 1 else rng.binomial(c, v)
        elif kind == "dup":
            c = c * int(v)
        elif kind == "noise":
            c = apply_noise(c, v, dt_ms, rng)
        elif kind == "burst":
            c = apply_burst_dropout(c, v[0], v[1], dt_ms, rng)
    return c

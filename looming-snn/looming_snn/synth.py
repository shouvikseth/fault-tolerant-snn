"""SYNTHETIC stand-in for CARLA-DVS (for pipeline testing only).

Writes sequence folders in exactly the CARLA-DVS layout (events.npy with
[t,x,y,p] + sim_data.npz) so the same loader runs on both. Nothing produced
here should be reported as a CARLA-DVS result.

Scene model (deliberately simple):
  * ego-motion background: events spread over the frame, denser at the
    left/right/bottom periphery, with a per-sequence contrast factor and slow
    random fluctuations (turns, texture changes)
  * none_with_traffic: 1-3 objects translating across the view at constant
    apparent size (lots of events, no expansion)
  * cars / pedestrian: one object on a collision course. Angular radius
    r(t) = f*D / (2 v (t_end - t)); edge events ~ perimeter * dr/dt.
"""
import os
import numpy as np
from .data import WIDTH, HEIGHT

EVENTS_DTYPE = [("t", "<u4"), ("x", "<u2"), ("y", "<u2"), ("p", "<u2")]
F_PX = 320.0  # focal length in px (90 deg horizontal FOV at 640 px)


def _bg_events(rng, t0, dt, rate, n_steps):
    n = rng.poisson(rate * dt / 1000.0, size=n_steps)
    tot = n.sum()
    t = np.repeat(t0 + np.arange(n_steps) * dt, n) + rng.integers(0, dt, tot)
    # periphery-weighted positions
    side = rng.random(tot)
    x = np.where(side < 0.35, rng.beta(0.6, 2.0, tot) * WIDTH,
         np.where(side < 0.7, WIDTH - rng.beta(0.6, 2.0, tot) * WIDTH,
                  rng.random(tot) * WIDTH))
    y = np.where(rng.random(tot) < 0.6, HEIGHT - rng.beta(0.7, 2.0, tot) * HEIGHT * 0.6,
                 rng.random(tot) * HEIGHT)
    return t, x, y


def _disc_edge(rng, t, cx, cy, r, n):
    a = rng.random(n) * 2 * np.pi
    rr = r + rng.normal(0, 1.5 + 0.03 * r, n)
    return t, cx + rr * np.cos(a), cy + rr * np.sin(a)


def gen_sequence(rng, coll_type, dt=10):
    is_pos = coll_type in ("cars", "pedestrian")
    t_end = float(rng.integers(2500, 4001)) if is_pos else float(rng.integers(3000, 7001))
    n_steps = int(t_end // dt)
    contrast = rng.lognormal(0, 0.5)
    base = 1.5e5 * contrast * rng.lognormal(0, 0.3)       # ev/s background
    mod = 1 + 0.6 * np.sin(2 * np.pi * rng.random() + np.arange(n_steps) * dt / 1000 * rng.uniform(0.2, 1.5))
    ts, xs, ys = [], [], []
    for k in range(0, n_steps, 20):  # 100 ms chunks of background
        m = min(20, n_steps - k)
        t, x, y = _bg_events(rng, k * dt, dt, base * mod[k], m)
        ts.append(t); xs.append(x); ys.append(y)
    vel, diam = np.nan, np.nan
    tgrid = np.arange(n_steps) * dt
    if coll_type == "none_with_traffic":
        for _ in range(rng.integers(1, 4)):
            r = rng.uniform(15, 90); y0 = rng.uniform(0.35, 0.75) * HEIGHT
            vx = rng.choice([-1, 1]) * rng.uniform(80, 400)          # px/s
            x0 = rng.uniform(0, WIDTH); k_ev = rng.uniform(3, 10) * contrast
            for t in tgrid[::1]:
                cx = (x0 + vx * t / 1000) % (WIDTH + 200) - 100
                n = rng.poisson(k_ev * 2 * np.pi * r * abs(vx) / 1000 * dt * 0.2)
                if n:
                    a, b, c = _disc_edge(rng, t + rng.integers(0, dt, n), cx, y0, r, n)
                    ts.append(a); xs.append(b); ys.append(c)
    if is_pos:
        diam = rng.normal(1.8, 0.2) if coll_type == "cars" else rng.normal(0.5, 0.08)
        vel = rng.uniform(3, 15)
        cx = WIDTH / 2 + rng.normal(0, 0.25) * WIDTH
        cy = HEIGHT * rng.uniform(0.45, 0.65)
        k_ev = rng.uniform(3, 10) * contrast
        tti = (t_end - tgrid) / 1000.0
        r = np.minimum(F_PX * diam / (2 * vel * np.maximum(tti, 1e-3)), 500)
        drdt = np.gradient(r) / (dt / 1000)
        for t, ri, dri in zip(tgrid, r, drdt):
            n = rng.poisson(k_ev * 2 * np.pi * ri * abs(dri) / 1000 * dt * 0.2)
            if n:
                a, b, c = _disc_edge(rng, t + rng.integers(0, dt, n), cx, cy, ri, n)
                ts.append(a); xs.append(b); ys.append(c)
    t = np.concatenate(ts); x = np.concatenate(xs); y = np.concatenate(ys)
    ok = (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT) & (t < t_end)
    t, x, y = t[ok], x[ok], y[ok]
    o = np.argsort(t, kind="stable")
    ev = np.zeros(len(o), dtype=EVENTS_DTYPE)
    ev["t"], ev["x"], ev["y"] = t[o], x[o], y[o]
    ev["p"] = rng.integers(0, 2, len(o))
    meta = dict(coll_type=coll_type, t_end=t_end, dt=float(dt), vel=vel,
                diameter_object=diam)
    return ev, meta


def write_dataset(root, n_per_type=(60, 40, 50, 60), seed=0):
    """n_per_type for (cars, pedestrian, none, none_with_traffic)."""
    rng = np.random.default_rng(seed)
    types = ("cars", "pedestrian", "none", "none_with_traffic")
    i = 0
    for ct, n in zip(types, n_per_type):
        for _ in range(n):
            ev, meta = gen_sequence(rng, ct)
            d = os.path.join(root, f"synth_{i:04d}")
            os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, "events.npy"), ev)
            np.savez(os.path.join(d, "sim_data.npz"), **meta)
            i += 1
    return root

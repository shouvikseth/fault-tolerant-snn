"""Review step 4: can weak (event-loss) signals be recovered without giving
back the false-alarm gains?

Variants, each run with A (fixed), B (up-only) and C (two-way) dynamics:
  base   unchanged round-2 network
  pool   each neuron integrates its own cell + 0.5 x its 8 neighbouring cells
         (3x3 spatial summation, zero padding). V_th0 is scaled by the gain
         for uniform input (1 + 8*0.5 = 5) so uniform activity drives every
         variant equally; only the SPATIAL integration differs.
  long   tau_m 20 -> 80 ms. V_th0 scaled by the steady-state gain ratio
         (1-b20)/(1-b80) = 3.35 so a constant input gives the same V_ss; only
         the TEMPORAL integration differs.
Plus the cheap fix for C's blackout+noise false alarms:
  C floor 1/4, 1/2   the homeostatic baseline may drop to V_th0/4 or V_th0/2
                     instead of V_th0/16.
Neuron settings (alpha/V_th0, lambda, kappa, h*, lambda_h) are frozen from
round 2 at matched V_th0 in {1024, 2048}. Every readout theta is set on CLEAN
validation to 0.5 and 1.0 false alarms/min before any test data are touched.
Test corruptions are generated once per seed and shared by every model.
usage: python scripts/step4_variants.py data/carla_binned.npz results/sweep_abc/sweep_abc.csv results/step4
"""
import os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from looming_snn.data import load_binned, stratified_split, GX, GY
from looming_snn.model import SNNParams, simulate
from looming_snn.conditions import corrupt
from looming_snn.timely import score_timely, T_S
from run_experiments import to_input

data, src, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
W = 1500.0; VTH0 = [1024, 2048]; FA = [0.5, 1.0]
W_NB = 0.5
G_POOL = 1 + 8 * W_NB
b20, b80 = np.exp(-10 / 20), np.exp(-10 / 80)
G_LONG = (1 - b20) / (1 - b80)
CONDS = {
    "keep 1.0": [], "keep 0.8": [("keep", 0.8)], "keep 0.6": [("keep", 0.6)],
    "keep 0.4": [("keep", 0.4)], "keep 0.3": [("keep", 0.3)], "keep 0.2": [("keep", 0.2)],
    "noise 8": [("noise", 8.0)], "noise 16": [("noise", 16.0)],
    "burst 0.25": [("burst", (0.25, 100.0))], "burst 0.5": [("burst", (0.5, 100.0))],
    "burst 0.25 + noise 8": [("burst", (0.25, 100.0)), ("noise", 8.0)],
    "keep 0.4 + noise 8": [("keep", 0.4), ("noise", 8.0)],
    "dup 2 + noise 8": [("dup", 2), ("noise", 8.0)],
}


def pool(x):
    """x [S,T,N] -> own cell + W_NB * 8 neighbours (zero padded)."""
    S, T, N = x.shape
    g = x.reshape(S, T, GY, GX)
    p = np.pad(g, ((0, 0), (0, 0), (1, 1), (1, 1)))
    nb = sum(p[:, :, 1 + dy:1 + dy + GY, 1 + dx:1 + dx + GX]
             for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))
    return (g + W_NB * nb).reshape(S, T, N).astype(np.float32)


d = load_binned(data); dt = float(d["dt_ms"]); X = d["counts"]
lab = d["label"]; t_end = d["t_end"]; t_eff = d["t_eff"]
scorable = (lab == 0) | (t_end > T_S + 100.0)
tab = pd.read_csv(src); tab = tab[(tab.window == W) & (tab.cond == "default")]


def variants(r, v, mdl):
    base = SNNParams(vth0=v, dt_ms=dt, alpha=r.alpha_rel * v, lam=r.lam, kappa=r.kappa,
                     h_target=r.h_target, lam_h=r.lam_h)
    vs = {"base": (base, False)}
    vs["pool"] = (SNNParams(**{**base.__dict__, "vth0": v * G_POOL, "alpha": r.alpha_rel * v * G_POOL}), True)
    vs["long"] = (SNNParams(**{**base.__dict__, "vth0": v * G_LONG, "alpha": r.alpha_rel * v * G_LONG,
                               "tau_m_ms": 80.0}), False)
    if mdl == "C":
        for fl in (0.25, 0.5):
            vs[f"floor {fl:g}"] = (SNNParams(**{**base.__dict__, "base_min": fl}), False)
    return vs


def fa_theta(score, idx, target):
    vm = np.arange(score.shape[1])[None] * dt < t_eff[idx][:, None]
    mx = np.where(vm, score, 0).max(1)
    pos = mx[mx > 0]
    if not len(pos):
        return 1e9
    grid = np.geomspace(max(np.percentile(pos, 1) * 0.5, 1e-4), mx.max() * 1.01 + 1e-6, 200)
    ok = [th for th in grid
          if score_timely(score, th, lab[idx], t_end[idx], t_eff[idx], W, dt)["fa_per_min"] <= target]
    return min(ok) if ok else grid[-1]


rows, thetas = [], []; t0 = time.time()
for seed in range(5):
    _, va, te = stratified_split(d["coll_type"], seed=seed)
    va = va[scorable[va]]; te = te[scorable[te]]
    xv = to_input(X[va]); xv_p = pool(xv)
    frozen = {}
    for v in VTH0:
        for mdl in "ABC":
            r = tab[(tab.seed == seed) & (tab.vth0 == v) & (tab.model == mdl)].iloc[0]
            for name, (p, pooled) in variants(r, v, mdl).items():
                sc = simulate(xv_p if pooled else xv, p)["score"]
                th = {f"fa{t}": fa_theta(sc, va, t) for t in FA}
                frozen[(v, mdl, name)] = (p, pooled, th)
                thetas.append(dict(seed=seed, vth0=v, model=mdl, variant=name, **th))
    print(f"[{time.time()-t0:4.0f}s] seed {seed} thetas frozen", flush=True)
    json.dump(thetas, open(os.path.join(out, "thetas.json"), "w"), indent=1, default=float)
    for j, (cname, spec) in enumerate(CONDS.items()):
        x = to_input(corrupt(X[te], spec, dt, seed=20_000 * seed + j).astype(np.float32))
        xp = pool(x)
        for (v, mdl, name), (p, pooled, th) in frozen.items():
            sc = simulate(xp if pooled else x, p)["score"]
            for scheme, t in th.items():
                m = score_timely(sc, t, lab[te], t_end[te], t_eff[te], W, dt)
                rows.append(dict(seed=seed, vth0=v, model=mdl, variant=name, scheme=scheme,
                                 cond=cname, theta=t, **m))
        print(f"[{time.time()-t0:4.0f}s] seed {seed} {cname}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "step4.csv"), index=False)

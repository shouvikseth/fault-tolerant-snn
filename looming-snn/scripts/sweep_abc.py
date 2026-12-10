"""A vs B vs C at matched Vth0, over split seeds and hit windows.

A: fixed threshold. B: + fast spike-triggered adaptation (alpha, lambda).
C: B + slow homeostatic baseline that can drop below Vth0 (kappa, h*, lam_h).
For each (seed, Vth0, window) every model's free parameters and its decision
threshold theta are tuned on val (default condition) by F1 under that
window; ties -> longer median warning, then fewer spikes. Test on every
condition.
usage: python scripts/sweep_abc.py data/carla_binned.npz results/sweep_abc
"""
import os, sys, itertools, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from dataclasses import replace
from looming_snn.data import load_binned, stratified_split
from looming_snn.model import SNNParams, simulate
from looming_snn.conditions import make_condition, speed_bins
from looming_snn import evaluate as E
from run_experiments import to_input

data, out = sys.argv[1], sys.argv[2]
WIDE = "--wide" in sys.argv
os.makedirs(out, exist_ok=True)
WINDOWS = [1000.0, 1500.0]
VTH0 = [256, 512, 1024, 2048, 4096]
ALPHA_REL = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
LAM = [0.9, 0.97, 0.99]
KAPPA = [0.5, 1.0, 2.0]
HSTAR = [0.003, 0.01, 0.03, 0.1]
LAMH = [0.98, 0.995]
BMIN = [1 / 16]
if WIDE:  # round 3: kappa and h* hit the top of the round-2 grid
    KAPPA = [0.5, 1.0, 2.0, 4.0, 8.0]
    HSTAR = [0.03, 0.1, 0.3]
    BMIN = [1 / 16, 1 / 64]
CONDS = [("default", "normal"), ("density", "low"), ("density", "high"), ("noise", "medium"),
         ("noise", "high"), ("speed", "slow"), ("speed", "medium"), ("speed", "fast")]
d = load_binned(data); dt = float(d["dt_ms"]); X = d["counts"]


def score_val(o, va, W):
    lab = d["label"][va]
    mp, ma = E.seq_stats(o["score"], dt, d["t_end"][va], lab, W)
    th, f1 = E.best_theta(mp, ma, lab)
    m = E.metrics(o, th, d, va, dt, W)
    w = m["warn_ms_median"]
    return dict(theta=th, f1=f1, warn=0.0 if np.isnan(w) else w, spikes=m["spikes_per_seq"])


def pick(c):
    return sorted(c, key=lambda r: (-round(r["f1"], 4), -r["warn"], r["spikes"]))[0]


rows = []; t0 = time.time()
for seed in range(5):
    tr, va, te = stratified_split(d["coll_type"], seed=seed)
    xv = to_input(X[va])
    _, edges = speed_bins(d["vel"][tr], d["label"][tr])
    lvl_speed, _ = speed_bins(d["vel"], d["label"], edges)
    test_in = {}
    for k, (dim, lvl) in enumerate(CONDS):
        if dim == "speed":
            idx = te[(d["label"][te] == 0) | (lvl_speed[te] == lvl)]; xin = to_input(X[idx])
        elif dim == "default":
            idx = te; xin = to_input(X[te])
        else:
            idx = te; xin = to_input(make_condition(X[te], dim, lvl, dt, seed=1000 + k).astype(np.float32))
        test_in[(dim, lvl)] = (idx, xin)
    for v in VTH0:
        pA = SNNParams(vth0=v, dt_ms=dt)
        oA = simulate(xv, pA)
        cacheC = {}
        oB = {(a, l): simulate(xv, replace(pA, alpha=a * v, lam=l)) for a in ALPHA_REL for l in LAM}
        for W in WINDOWS:
            ra = score_val(oA, va, W)
            cb = [dict(alpha_rel=a, lam=l, **score_val(o, va, W)) for (a, l), o in oB.items()]
            rb = pick(cb)
            pB = replace(pA, alpha=rb["alpha_rel"] * v, lam=rb["lam"])
            cc = []
            for kap, h, lh, bm in itertools.product(KAPPA, HSTAR, LAMH, BMIN):
                p = replace(pB, kappa=kap, h_target=h, lam_h=lh, base_min=bm)
                key = (p.alpha, p.lam, kap, h, lh, bm)
                if key not in cacheC:
                    cacheC[key] = simulate(xv, p)
                cc.append(dict(kappa=kap, h_target=h, lam_h=lh, base_min=bm, **score_val(cacheC[key], va, W)))
            rc = pick(cc)
            pC = replace(pB, kappa=rc["kappa"], h_target=rc["h_target"], lam_h=rc["lam_h"], base_min=rc["base_min"])
            models = {"A": (pA, ra), "B": (pB, rb), "C": (pC, rc)}
            for (dim, lvl), (idx, xin) in test_in.items():
                for name, (p, r) in models.items():
                    m = E.metrics(simulate(xin, p), r["theta"], d, idx, dt, W)
                    rows.append(dict(seed=seed, vth0=v, window=W, cond=dim, level=lvl, model=name,
                                     val_f1=r["f1"], alpha_rel=p.alpha / v, lam=p.lam, kappa=p.kappa,
                                     h_target=p.h_target, lam_h=p.lam_h, base_min=p.base_min, theta=r["theta"],
                                     **{k: x for k, x in m.items() if not k.startswith("_")}))
            print(f"[{time.time()-t0:5.0f}s] seed {seed} vth0 {v} W {W:.0f}: val F1 A={ra['f1']:.3f} "
                  f"B={rb['f1']:.3f} C={rc['f1']:.3f} (C: kappa={rc['kappa']} h*={rc['h_target']} lam_h={rc['lam_h']} bmin={rc['base_min']:.4f})",
                  flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, "sweep_abc.csv"), index=False)
        del cacheC

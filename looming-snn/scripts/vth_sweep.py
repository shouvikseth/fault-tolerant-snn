"""Controlled A-vs-B comparison at fixed baseline thresholds, over split seeds.

Motivation: Model A's val F1 is nearly flat in Vth0, so the tuned Vth0 swings
between 1024 and 4096 across seeds, and the A-vs-B gap depends strongly on it.
Here Vth0 is held fixed; for each (seed, Vth0): theta_A tuned on val for A;
alpha, lambda, theta_B tuned on val for B. Test metrics on every condition.
usage: python scripts/vth_sweep.py data/carla_binned.npz results/vth_sweep
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from dataclasses import replace
from looming_snn.data import load_binned, stratified_split
from looming_snn.model import SNNParams, simulate
from looming_snn.conditions import make_condition, speed_bins
from looming_snn import evaluate as E
from run_experiments import to_input, tune_theta, pick, ALPHA_REL, LAM_GRID

data, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
d = load_binned(data); dt = float(d["dt_ms"]); X = d["counts"]
CONDS = [("default", "normal"), ("density", "low"), ("density", "high"),
         ("noise", "medium"), ("noise", "high"),
         ("speed", "slow"), ("speed", "medium"), ("speed", "fast")]
rows = []
for seed in range(5):
    tr, va, te = stratified_split(d["coll_type"], seed=seed)
    xv = to_input(X[va])
    _, edges = speed_bins(d["vel"][tr], d["label"][tr])
    lvl_speed, _ = speed_bins(d["vel"], d["label"], edges)
    test_in = {}
    for k, (dim, lvl) in enumerate(CONDS):
        if dim == "speed":
            idx = te[(d["label"][te] == 0) | (lvl_speed[te] == lvl)]
            test_in[(dim, lvl)] = (idx, to_input(X[idx]))
        elif dim == "default":
            test_in[(dim, lvl)] = (te, to_input(X[te]))
        else:
            test_in[(dim, lvl)] = (te, to_input(make_condition(X[te], dim, lvl, dt, seed=1000 + k).astype(np.float32)))
    for v in [256, 512, 1024, 2048, 4096]:
        pA = SNNParams(vth0=v, dt_ms=dt)
        thA, f1A, wA = tune_theta(simulate(xv, pA), d, va, dt)
        cands = []
        for ar in ALPHA_REL[1:]:
            for lam in LAM_GRID:
                p = replace(pA, alpha=ar * v, lam=lam)
                o = simulate(xv, p)
                th, f1, w = tune_theta(o, d, va, dt)
                cands.append(dict(alpha_rel=ar, lam=lam, theta=th, f1=f1, warn=w,
                                  spikes=float(o["spikes"].sum(1).mean())))
        b = pick(cands)
        pB = replace(pA, alpha=b["alpha_rel"] * v, lam=b["lam"])
        for (dim, lvl), (idx, xin) in test_in.items():
            for name, p, th in (("A", pA, thA), ("B", pB, b["theta"])):
                m = E.metrics(simulate(xin, p), th, d, idx, dt)
                rows.append(dict(seed=seed, vth0=v, cond=dim, level=lvl, model=name,
                                 alpha_rel=b["alpha_rel"] if name == "B" else 0.0,
                                 lam=b["lam"] if name == "B" else np.nan,
                                 val_f1=f1A if name == "A" else b["f1"],
                                 **{k: x for k, x in m.items() if not k.startswith("_")}))
        print(f"seed {seed} vth0 {v}: valF1 A={f1A:.3f} B={b['f1']:.3f} (a={b['alpha_rel']}, lam={b['lam']})", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "vth_sweep.csv"), index=False)

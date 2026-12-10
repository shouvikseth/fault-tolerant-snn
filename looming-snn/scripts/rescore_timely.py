"""Re-score the frozen round-2 matched-threshold models with timely-warning metrics.

No re-tuning: every model's parameters and decision threshold theta are read
from results/sweep_abc/sweep_abc.csv (rows tuned with the 1.5 s hit window on
clean validation data). Test inputs per condition are rebuilt exactly as in
sweep_abc.py (same corruption seeds), shared by A, B and C.
usage: python scripts/rescore_timely.py data/carla_binned.npz results/sweep_abc/sweep_abc.csv results/timely
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from looming_snn.data import load_binned, stratified_split
from looming_snn.model import SNNParams, simulate
from looming_snn.conditions import make_condition, speed_bins
from looming_snn.timely import score_timely
from run_experiments import to_input

data, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
WINDOWS = [1000.0, 1500.0, 2000.0, "vis"]
TUNED_W = 1500.0
CONDS = [("default", "normal"), ("density", "low"), ("density", "high"), ("noise", "medium"),
         ("noise", "high"), ("speed", "slow"), ("speed", "medium"), ("speed", "fast")]
d = load_binned(data); dt = float(d["dt_ms"]); X = d["counts"]
lab = d["label"]; t_end = d["t_end"]; t_eff = d["t_eff"]
# per-sequence visibility window: time-to-contact at which the object is one
# grid cell wide (640/12 px) for a 90 deg FOV camera (f = 320 px)
tau_vis = 1000.0 * 320.0 * d["diameter"] / ((640 / 12) * np.abs(d["vel"]))
# positives whose collision falls inside the startup period cannot be scored
scorable = (lab == 0) | (t_end > 300.0 + 100.0)
print("excluded positives (t_end <= 400 ms):", int((~scorable).sum()))
tab = pd.read_csv(src); tab = tab[(tab.window == TUNED_W) & (tab.cond == "default")]
rows = []; t0 = time.time()
for seed in range(5):
    tr, va, te = stratified_split(d["coll_type"], seed=seed)
    te = te[scorable[te]]
    _, edges = speed_bins(d["vel"][tr], lab[tr])
    lvl_speed, _ = speed_bins(d["vel"], lab, edges)
    for k, (dim, lvl) in enumerate(CONDS):
        if dim == "speed":
            idx = te[(lab[te] == 0) | (lvl_speed[te] == lvl)]; xin = to_input(X[idx])
        elif dim == "default":
            idx = te; xin = to_input(X[te])
        else:
            idx = te; xin = to_input(make_condition(X[te], dim, lvl, dt, seed=1000 + k).astype(np.float32))
        for v in sorted(tab.vth0.unique()):
            for mdl in "ABC":
                r = tab[(tab.seed == seed) & (tab.vth0 == v) & (tab.model == mdl)].iloc[0]
                p = SNNParams(vth0=v, dt_ms=dt, alpha=r.alpha_rel * v, lam=r.lam, kappa=r.kappa,
                              h_target=r.h_target, lam_h=r.lam_h)
                o = simulate(xin, p)
                spikes = float((o["spikes"] * (np.arange(o["spikes"].shape[1])[None] * dt < t_eff[idx][:, None])).sum(1).mean())
                for W in WINDOWS:
                    win = np.where(np.isfinite(tau_vis[idx]), tau_vis[idx], 1500.0) if W == "vis" else W
                    m = score_timely(o["score"], r.theta, lab[idx], t_end[idx], t_eff[idx], win, dt)
                    rows.append(dict(seed=seed, vth0=v, cond=dim, level=lvl, model=mdl,
                                     window=W, spikes_per_seq=spikes, **m))
        print(f"[{time.time()-t0:4.0f}s] seed {seed} {dim}/{lvl}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "timely.csv"), index=False)

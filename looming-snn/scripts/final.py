"""Final results: A (fixed) / B (adaptive, proposal's rule) / C (two-way) / C+gate (final C).

Frozen protocol from rounds 4-9, nothing tuned on test:
  * neurons frozen from round 2 (results/sweep_abc, W = 1.5 s rows) at matched V_th0 1024, 2048
  * C+gate = round-2 C plus the round-9 blackout gate, FIXED at r 0.8, tau 300 ms, max 300 ms
    (the round-9 validation favourite; no per-seed picking here)
  * readout theta per model set on CLEAN validation to 0.5 and 1.0 false alarms/min
  * every test condition generated once per seed and shared by all models
  * scored with looming_snn/timely.py (W = 1.5 s, startup 300 ms separate, 1 s hold)
  * spikes/s = network spikes per second of recorded sequence (test, valid range)
usage: python scripts/final.py data/carla_binned.npz results/sweep_abc/sweep_abc.csv results/final SEED
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from looming_snn.data import load_binned, stratified_split
from looming_snn.model import SNNParams, simulate
from looming_snn.conditions import corrupt, make_condition, speed_bins
from looming_snn.timely import score_timely, T_S
from run_experiments import to_input

data, src, out, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
os.makedirs(out, exist_ok=True)
W = 1500.0; VTH0 = [1024, 2048]; FA = [0.5, 1.0]
GATE = dict(gate_ratio=0.8, gate_tau_ms=300.0, gate_max_ms=300.0)
MODELS = ["A", "B", "C", "C+gate"]
# (name, family, level, kind, spec)
CONDS = [("clean", "clean", np.nan, "clean", None),
         ("density low", "proposal", np.nan, "mk", ("density", "low")),
         ("density high", "proposal", np.nan, "mk", ("density", "high")),
         ("noise medium", "proposal", np.nan, "mk", ("noise", "medium")),
         ("noise high", "proposal", np.nan, "mk", ("noise", "high")),
         ("speed slow", "speed", np.nan, "speed", "slow"),
         ("speed medium", "speed", np.nan, "speed", "medium"),
         ("speed fast", "speed", np.nan, "speed", "fast")]
for p in [0.8, 0.6, 0.4, 0.3, 0.2, 0.1]:
    CONDS.append((f"keep {p}", "retention", p, "corrupt", [("keep", p)]))
for r in [1.0, 2.0, 4.0, 8.0, 16.0]:
    CONDS.append((f"noise {r:g}", "noise", r, "corrupt", [("noise", r)]))
for f in [0.1, 0.25, 0.5]:
    CONDS.append((f"burst {f}", "burst", f, "corrupt", [("burst", (f, 100.0))]))
CONDS.append(("burst 0.25 x300ms", "burst", np.nan, "corrupt", [("burst", (0.25, 300.0))]))
COMBOS = {
    "keep 0.4 + noise 8": [("keep", 0.4), ("noise", 8.0)],
    "keep 0.6 + noise 8": [("keep", 0.6), ("noise", 8.0)],
    "keep 0.4 + burst 0.25": [("keep", 0.4), ("burst", (0.25, 100.0))],
    "burst 0.25 + noise 8": [("burst", (0.25, 100.0)), ("noise", 8.0)],
    "burst 0.5 + noise 8": [("burst", (0.5, 100.0)), ("noise", 8.0)],
    "dup 2 + noise 8": [("dup", 2), ("noise", 8.0)],
    "keep 0.4 + burst 0.25 + noise 8": [("keep", 0.4), ("burst", (0.25, 100.0)), ("noise", 8.0)],
}
CONDS += [(k, "combo", np.nan, "corrupt", v) for k, v in COMBOS.items()]

d = load_binned(data); dt = float(d["dt_ms"]); X = d["counts"]
lab = d["label"]; t_end = d["t_end"]; t_eff = d["t_eff"]
scorable = (lab == 0) | (t_end > T_S + 100.0)
tab = pd.read_csv(src); tab = tab[(tab.window == W) & (tab.cond == "default")]


def fa_thetas(score, idx):
    vm = np.arange(score.shape[1])[None] * dt < t_eff[idx][:, None]
    mx = np.where(vm, score, 0).max(1); pos = mx[mx > 0]
    grid = np.geomspace(max(np.percentile(pos, 1) * 0.5, 1e-4), mx.max() * 1.01 + 1e-6, 200)
    fa = np.array([score_timely(score, th, lab[idx], t_end[idx], t_eff[idx], W, dt)["fa_per_min"] for th in grid])
    return {f"fa{t}": float(grid[fa <= t].min()) if (fa <= t).any() else float(grid[-1]) for t in FA}


def params(seed, v, mdl):
    r = tab[(tab.seed == seed) & (tab.vth0 == v) & (tab.model == ("C" if mdl == "C+gate" else mdl))].iloc[0]
    kw = GATE if mdl == "C+gate" else {}
    return SNNParams(vth0=v, dt_ms=dt, alpha=r.alpha_rel * v, lam=r.lam, kappa=r.kappa,
                     h_target=r.h_target, lam_h=r.lam_h, **kw)


t0 = time.time(); rows = []; thetas = []
tr, va, te = stratified_split(d["coll_type"], seed=seed)
va = va[scorable[va]]; te = te[scorable[te]]
xv = to_input(X[va])
P = {(v, m): params(seed, v, m) for v in VTH0 for m in MODELS}
TH = {}
for k, p in P.items():
    TH[k] = fa_thetas(simulate(xv, p)["score"], va)
    thetas.append(dict(seed=seed, vth0=k[0], model=k[1], **TH[k]))
pd.DataFrame(thetas).to_csv(os.path.join(out, f"thetas_s{seed}.csv"), index=False)
print(f"[{time.time()-t0:4.0f}s] seed {seed} thetas done", flush=True)
_, edges = speed_bins(d["vel"][tr], lab[tr]); lvl_speed, _ = speed_bins(d["vel"], lab, edges)
for j, (name, fam, level, kind, spec) in enumerate(CONDS):
    idx = te
    if kind == "clean":
        cnt = X[te]
    elif kind == "speed":
        idx = te[(lab[te] == 0) | (lvl_speed[te] == spec)]; cnt = X[idx]
    elif kind == "mk":
        cnt = make_condition(X[te], spec[0], spec[1], dt, seed=1000 + 100 * seed + j)
    else:
        cnt = corrupt(X[te], spec, dt, seed=50_000 * seed + j)
    xin = to_input(cnt.astype(np.float32))
    valid = np.arange(xin.shape[1])[None] * dt < t_eff[idx][:, None]
    secs = valid.sum() * dt / 1000.0
    for (v, mdl), p in P.items():
        o = simulate(xin, p)
        sps = float((o["spikes"] * valid).sum() / secs)
        for sch, th in TH[(v, mdl)].items():
            m = score_timely(o["score"], th, lab[idx], t_end[idx], t_eff[idx], W, dt)
            rows.append(dict(seed=seed, vth0=v, model=mdl, scheme=sch, cond=name, family=fam,
                             level=level, theta=th, spikes_per_s=sps,
                             gated_frac=float(np.mean(o.get("gated_frac", 0.0))), **m))
    print(f"[{time.time()-t0:4.0f}s] seed {seed} {name}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, f"final_s{seed}.csv"), index=False)

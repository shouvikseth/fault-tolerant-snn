"""Review step 2: is the gain adaptive dynamics or a looser decision threshold?

Neuron settings are frozen from round 2 (results/sweep_abc, 1.5 s window rows):
matched V_th0 for A, B and C; B's alpha/lambda and C's kappa/h*/lambda_h as
tuned there. Only the READOUT threshold theta changes, and every theta is set
on CLEAN VALIDATION data before any test sequence is simulated:

  own      each model's theta maximizes its own val timely-F1 (round-4 style)
  shared   one theta for all three models = A's own val-optimal theta
           (score units are the same for every model: mean spikes per neuron
           per 10 ms bin, smoothed)
  fa0.5    each model's theta = most sensitive theta whose val false alarms
  fa1.0    per minute (after startup, 1 s hold) are <= 0.5 / 1.0

Then the frozen models + thetas run on every test condition (same corrupted
sequences for all models), scored with looming_snn/timely.py, W = 1.5 s.
usage: python scripts/threshold_controls.py data/carla_binned.npz results/sweep_abc/sweep_abc.csv results/threshold_controls
"""
import os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from looming_snn.data import load_binned, stratified_split
from looming_snn.model import SNNParams, simulate
from looming_snn.conditions import make_condition, speed_bins
from looming_snn.timely import score_timely, T_S
from run_experiments import to_input

data, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
W = 1500.0
FA_TARGETS = [0.5, 1.0]
CONDS = [("default", "normal"), ("density", "low"), ("density", "high"), ("noise", "medium"),
         ("noise", "high"), ("speed", "slow"), ("speed", "medium"), ("speed", "fast")]
d = load_binned(data); dt = float(d["dt_ms"]); X = d["counts"]
lab = d["label"]; t_end = d["t_end"]; t_eff = d["t_eff"]
scorable = (lab == 0) | (t_end > T_S + 100.0)
tab = pd.read_csv(src); tab = tab[(tab.window == W) & (tab.cond == "default")]


def params(r, v):
    return SNNParams(vth0=v, dt_ms=dt, alpha=r.alpha_rel * v, lam=r.lam, kappa=r.kappa,
                     h_target=r.h_target, lam_h=r.lam_h)


def candidates(score, idx):
    """theta grid: 200 log-spaced values spanning the val score range."""
    vm = np.arange(score.shape[1])[None] * dt < t_eff[idx][:, None]
    mx = np.where(vm, score, 0).max(1)
    lo = max(np.percentile(mx[mx > 0], 1) * 0.5, 1e-4) if (mx > 0).any() else 1e-4
    hi = mx.max() * 1.01 + 1e-6
    return np.geomspace(lo, hi, 200)


def tune(score, idx):
    """Return own-F1 theta and FA-target thetas from clean val."""
    res = []
    for th in candidates(score, idx):
        m = score_timely(score, th, lab[idx], t_end[idx], t_eff[idx], W, dt)
        res.append((th, m["f1_timely"], m["fa_per_min"]))
    res = np.array(res)
    best = res[np.lexsort((-res[:, 0], -res[:, 1]))][0]  # max F1, ties -> higher theta
    out = {"own": float(best[0]), "own_val_f1": float(best[1]), "own_val_fa": float(best[2])}
    for tgt in FA_TARGETS:
        ok = res[res[:, 2] <= tgt]
        th = ok[:, 0].min() if len(ok) else res[:, 0].max()
        out[f"fa{tgt}"] = float(th)
        out[f"fa{tgt}_val_f1"] = float(ok[ok[:, 0] == th][0, 1]) if len(ok) else np.nan
        out[f"fa{tgt}_val_fa"] = float(ok[ok[:, 0] == th][0, 2]) if len(ok) else np.nan
    return out


rows, thetas = [], []
t0 = time.time()
for seed in range(5):
    tr, va, te = stratified_split(d["coll_type"], seed=seed)
    va = va[scorable[va]]; te = te[scorable[te]]
    xv = to_input(X[va])
    # ---- 1. freeze: tune every readout threshold on clean val ----
    frozen = {}
    for v in sorted(tab.vth0.unique()):
        th = {}
        for mdl in "ABC":
            r = tab[(tab.seed == seed) & (tab.vth0 == v) & (tab.model == mdl)].iloc[0]
            th[mdl] = tune(simulate(xv, params(r, v))["score"], va)
        for mdl in "ABC":
            th[mdl]["shared"] = th["A"]["own"]
            thetas.append(dict(seed=int(seed), vth0=int(v), model=mdl, **th[mdl]))
        frozen[v] = th
    json.dump(thetas, open(os.path.join(out, "thetas.json"), "w"), indent=1, default=float)
    # ---- 2. test: frozen neurons + frozen thetas ----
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
                sc = simulate(xin, params(r, v))["score"]
                for scheme in ["own", "shared"] + [f"fa{t}" for t in FA_TARGETS]:
                    th = frozen[v][mdl][scheme]
                    m = score_timely(sc, th, lab[idx], t_end[idx], t_eff[idx], W, dt)
                    rows.append(dict(seed=seed, vth0=v, cond=dim, level=lvl, model=mdl,
                                     scheme=scheme, theta=th, **m))
        print(f"[{time.time()-t0:4.0f}s] seed {seed} {dim}/{lvl}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "threshold_controls.csv"), index=False)

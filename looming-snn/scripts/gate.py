"""Blackout gate for Model C's homeostasis (round 9), vs floor and rate limit.

Gate: pause C's slow trace H and hold its baseline while whole-sensor input is
below gate_ratio x its recent average (see SNNParams.gate_*).
Round-8 notes follow (protocol identical; gate settings picked on validation
exactly like the floor and the fall rate).

Rate-limited downward homeostasis for Model C (round 8).

C's baseline may fall by at most a fraction rho per 10 ms bin (rises freely).
Compared with plain C, with C + a floor, and with A, all under the frozen
protocol of rounds 5-7:
  * neurons frozen from round 2 (matched V_th0 1024, 2048)
  * every readout theta set on CLEAN validation to 0.5 false alarms/min
  * rho and the floor are each PICKED ON VALIDATION: the value with the best
    mean timely F1 over a validation corruption set (clean, kept 40%, kept 20%,
    burst 50%, burst 25% + noise 8, noise 16; validation sequences, their own
    corruption seeds). Test sequences are not used for any choice.
  * test corruptions generated once per seed and shared by every model
usage: python scripts/gate.py data/carla_binned.npz results/sweep_abc/sweep_abc.csv results/gate
"""
import os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from looming_snn.data import load_binned, stratified_split
from looming_snn.model import SNNParams, simulate
from looming_snn.conditions import corrupt
from looming_snn.timely import score_timely, T_S
from run_experiments import to_input

data, src, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
W = 1500.0; VTH0 = [1024, 2048]; FA = 0.5
RATES = [0.002, 0.005, 0.01, 0.02]
FLOORS = [0.25, 0.5]
GATES = [(r, tau, mx) for r in (0.5, 0.7, 0.8, 0.9) for tau in (100.0, 300.0) for mx in (300.0, 1000.0)]
VAL_CONDS = {"keep 1.0": [], "keep 0.4": [("keep", 0.4)], "keep 0.2": [("keep", 0.2)],
             "burst 0.5": [("burst", (0.5, 100.0))],
             "burst 0.25 + noise 8": [("burst", (0.25, 100.0)), ("noise", 8.0)],
             "noise 16": [("noise", 16.0)]}
TEST_CONDS = {
    "keep 1.0": [], "keep 0.8": [("keep", 0.8)], "keep 0.6": [("keep", 0.6)],
    "keep 0.4": [("keep", 0.4)], "keep 0.3": [("keep", 0.3)], "keep 0.2": [("keep", 0.2)],
    "noise 8": [("noise", 8.0)], "noise 16": [("noise", 16.0)],
    "burst 0.25": [("burst", (0.25, 100.0))], "burst 0.5": [("burst", (0.5, 100.0))],
    "burst 0.25 x300ms": [("burst", (0.25, 300.0))],
    "burst 0.25 + noise 8": [("burst", (0.25, 100.0)), ("noise", 8.0)],
    "burst 0.5 + noise 8": [("burst", (0.5, 100.0)), ("noise", 8.0)],
    "keep 0.4 + noise 8": [("keep", 0.4), ("noise", 8.0)],
    "keep 0.4 + burst 0.25": [("keep", 0.4), ("burst", (0.25, 100.0))],
    "dup 2 + noise 8": [("dup", 2), ("noise", 8.0)],
}
d = load_binned(data); dt = float(d["dt_ms"]); X = d["counts"]
lab = d["label"]; t_end = d["t_end"]; t_eff = d["t_eff"]
scorable = (lab == 0) | (t_end > T_S + 100.0)
tab = pd.read_csv(src); tab = tab[(tab.window == W) & (tab.cond == "default")]


def fa_theta(score, idx):
    vm = np.arange(score.shape[1])[None] * dt < t_eff[idx][:, None]
    mx = np.where(vm, score, 0).max(1); pos = mx[mx > 0]
    if not len(pos):
        return 1e9
    grid = np.geomspace(max(np.percentile(pos, 1) * 0.5, 1e-4), mx.max() * 1.01 + 1e-6, 200)
    ok = [th for th in grid if score_timely(score, th, lab[idx], t_end[idx], t_eff[idx], W, dt)["fa_per_min"] <= FA]
    return min(ok) if ok else grid[-1]


def p_of(r, v, **kw):
    return SNNParams(vth0=v, dt_ms=dt, alpha=r.alpha_rel * v, lam=r.lam, kappa=r.kappa,
                     h_target=r.h_target, lam_h=r.lam_h, **kw)


rows, picks = [], []; t0 = time.time()
for seed in range(5):
    _, va, te = stratified_split(d["coll_type"], seed=seed)
    va = va[scorable[va]]; te = te[scorable[te]]
    xval = {c: to_input(corrupt(X[va], sp, dt, seed=30_000 * seed + j).astype(np.float32))
            for j, (c, sp) in enumerate(VAL_CONDS.items())}
    models = {}
    for v in VTH0:
        rA = tab[(tab.seed == seed) & (tab.vth0 == v) & (tab.model == "A")].iloc[0]
        rC = tab[(tab.seed == seed) & (tab.vth0 == v) & (tab.model == "C")].iloc[0]
        cands = {"C": p_of(rC, v)}
        cands.update({f"C floor {f:g}": p_of(rC, v, base_min=f) for f in FLOORS})
        cands.update({f"C rate {q:g}": p_of(rC, v, down_rate=q) for q in RATES})
        cands.update({f"C gate {r:g}/{tau:g}/{mx:g}": p_of(rC, v, gate_ratio=r, gate_tau_ms=tau, gate_max_ms=mx)
                      for r, tau, mx in GATES})
        pA = p_of(rA, v)
        models[(v, "A")] = (pA, fa_theta(simulate(xval["keep 1.0"], pA)["score"], va))
        valf1 = {}
        for name, p in cands.items():
            th = fa_theta(simulate(xval["keep 1.0"], p)["score"], va)
            models[(v, name)] = (p, th)
            f1s = {c: score_timely(simulate(x, p)["score"], th, lab[va], t_end[va], t_eff[va], W, dt)["f1_timely"]
                   for c, x in xval.items()}
            valf1[name] = f1s
            picks.append(dict(seed=seed, vth0=v, variant=name, theta=th, mean_val_f1=np.mean(list(f1s.values())), **f1s))
        best_floor = max(["C"] + [f"C floor {f:g}" for f in FLOORS], key=lambda n: np.mean(list(valf1[n].values())))
        best_rate = max([f"C rate {q:g}" for q in RATES], key=lambda n: np.mean(list(valf1[n].values())))
        best_gate = max([n for n in cands if n.startswith("C gate")], key=lambda n: np.mean(list(valf1[n].values())))
        models[(v, "C gate (val-picked)")] = models[(v, best_gate)]
        models[(v, "C floor (val-picked)")] = models[(v, best_floor)]
        models[(v, "C rate (val-picked)")] = models[(v, best_rate)]
        picks.append(dict(seed=seed, vth0=v, variant="PICKED", floor=best_floor, rate=best_rate, gate=best_gate))
        print(f"[{time.time()-t0:4.0f}s] seed {seed} vth0 {v}: picked {best_floor} / {best_rate} / {best_gate}", flush=True)
        # only the picked variants (plus A and plain C) go to test
        keep_names = {"A", "C", best_floor, best_rate, best_gate, "C floor (val-picked)",
                      "C rate (val-picked)", "C gate (val-picked)"}
        for k in [k for k in models if k[0] == v and k[1] not in keep_names]:
            del models[k]
    json.dump(picks, open(os.path.join(out, "val_picks.json"), "w"), indent=1, default=float)
    for j, (cname, spec) in enumerate(TEST_CONDS.items()):
        x = to_input(corrupt(X[te], spec, dt, seed=40_000 * seed + j).astype(np.float32))
        cache = {}
        for (v, name), (p, th) in models.items():
            key = (v, repr(p))
            if key not in cache:
                cache[key] = simulate(x, p)["score"]
            m = score_timely(cache[key], th, lab[te], t_end[te], t_eff[te], W, dt)
            rows.append(dict(seed=seed, vth0=v, variant=name, cond=cname, theta=th, **m))
        print(f"[{time.time()-t0:4.0f}s] seed {seed} {cname}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "gate.csv"), index=False)

"""Review step 3: where does each model break?

Frozen round-2 neurons (matched V_th0 1024, 2048) + frozen round-5 readouts
(theta at 0.5 and 1.0 false alarms/min on CLEAN validation). Nothing is tuned
here. For each seed and corruption, the corrupted test sequences are generated
once and shared by A, B and C. Scored with the round-4 timely metric (W=1.5 s).
usage: python scripts/stress_test.py data/carla_binned.npz results/sweep_abc/sweep_abc.csv results/threshold_controls/thetas.json results/stress
"""
import os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from looming_snn.data import load_binned, stratified_split
from looming_snn.model import SNNParams, simulate
from looming_snn.conditions import corrupt
from looming_snn.timely import score_timely, T_S
from run_experiments import to_input

data, src, thf, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
W = 1500.0; VTH0 = [1024, 2048]; SCHEMES = ["fa0.5", "fa1.0"]
SPECS = {}
for p in [1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1]:
    SPECS[f"keep {p}"] = ("retention", p, [("keep", p)])
for r in [1.0, 2.0, 4.0, 8.0, 16.0]:
    SPECS[f"noise {r:g}"] = ("noise", r, [("noise", r)])
for f in [0.1, 0.25, 0.5]:
    SPECS[f"burst {f} x100ms"] = ("burst", f, [("burst", (f, 100.0))])
SPECS["burst 0.25 x300ms"] = ("burst_long", 0.25, [("burst", (0.25, 300.0))])
COMBOS = {
    "keep 0.4 + noise 2": [("keep", 0.4), ("noise", 2.0)],
    "keep 0.4 + noise 8": [("keep", 0.4), ("noise", 8.0)],
    "keep 0.6 + noise 8": [("keep", 0.6), ("noise", 8.0)],
    "keep 0.4 + burst 0.25": [("keep", 0.4), ("burst", (0.25, 100.0))],
    "burst 0.25 + noise 8": [("burst", (0.25, 100.0)), ("noise", 8.0)],
    "dup 2 + noise 8": [("dup", 2), ("noise", 8.0)],
    "keep 0.4 + burst 0.25 + noise 8": [("keep", 0.4), ("burst", (0.25, 100.0)), ("noise", 8.0)],
}
for k, v in COMBOS.items():
    SPECS[k] = ("combo", np.nan, v)

d = load_binned(data); dt = float(d["dt_ms"]); X = d["counts"]
lab = d["label"]; t_end = d["t_end"]; t_eff = d["t_eff"]
scorable = (lab == 0) | (t_end > T_S + 100.0)
tab = pd.read_csv(src); tab = tab[(tab.window == W) & (tab.cond == "default")]
ths = pd.DataFrame(json.load(open(thf)))
rows = []; t0 = time.time()
for seed in range(5):
    _, _, te = stratified_split(d["coll_type"], seed=seed)
    te = te[scorable[te]]
    for j, (name, (family, level, spec)) in enumerate(SPECS.items()):
        xin = to_input(corrupt(X[te], spec, dt, seed=10_000 * seed + j).astype(np.float32))
        for v in VTH0:
            for mdl in "ABC":
                r = tab[(tab.seed == seed) & (tab.vth0 == v) & (tab.model == mdl)].iloc[0]
                p = SNNParams(vth0=v, dt_ms=dt, alpha=r.alpha_rel * v, lam=r.lam, kappa=r.kappa,
                              h_target=r.h_target, lam_h=r.lam_h)
                sc = simulate(xin, p)["score"]
                th_row = ths[(ths.seed == seed) & (ths.vth0 == v) & (ths.model == mdl)].iloc[0]
                for scheme in SCHEMES:
                    m = score_timely(sc, th_row[scheme], lab[te], t_end[te], t_eff[te], W, dt)
                    rows.append(dict(seed=seed, vth0=v, model=mdl, scheme=scheme, cond=name,
                                     family=family, level=level, **m))
        print(f"[{time.time()-t0:4.0f}s] seed {seed} {name}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "stress.csv"), index=False)

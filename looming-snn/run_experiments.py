"""End-to-end experiment: tune on val, evaluate Model A vs B on test under
robustness conditions, alpha sweep, plots.

usage: python run_experiments.py --data binned.npz --out results/<name> [--label SYNTHETIC]
"""
import argparse, json, os
import numpy as np
from dataclasses import replace, asdict

from looming_snn.data import load_binned, stratified_split
from looming_snn.model import SNNParams, simulate
from looming_snn.conditions import make_condition, speed_bins, DENSITY_LEVELS, NOISE_LEVELS
from looming_snn import evaluate as E

VTH0_GRID = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
ALPHA_REL = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
LAM_GRID = [0.9, 0.97, 0.99]


def to_input(counts):
    """[S,T,2,GY,GX] -> [S,T,N] float32 (polarities merged)."""
    c = counts.sum(2)
    return c.reshape(c.shape[0], c.shape[1], -1).astype(np.float32)


def run(x, p):
    return simulate(x, p)


WINDOW = None  # hit window in ms (set from --window)


def tune_theta(out, d, idx, dt):
    lab = d["label"][idx]
    mp, ma = E.seq_stats(out["score"], dt, d["t_end"][idx], lab, WINDOW)
    th, f1 = E.best_theta(mp, ma, lab)
    m = E.metrics(out, th, d, idx, dt, WINDOW)
    w = m["warn_ms_median"]
    return th, f1, (0.0 if np.isnan(w) else w)


def pick(cands):
    # max val F1; ties -> longer median warning time, then fewer spikes
    return sorted(cands, key=lambda c: (-round(c["f1"], 4), -c.get("warn", 0), c["spikes"]))[0]


def boot_diff(detA, detB, label, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    dif = []
    for _ in range(n):
        i = rng.integers(0, len(label), len(label))
        fa = E.f1_from(detA[i], label[i])["f1"]; fb = E.f1_from(detB[i], label[i])["f1"]
        dif.append(fb - fa)
    return [float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=float, default=1500.0,
                    help="hit window before collision in ms; <=0 for no window")
    a = ap.parse_args()
    global WINDOW
    WINDOW = a.window if a.window > 0 else None
    os.makedirs(a.out, exist_ok=True)
    d = load_binned(a.data)
    dt = float(d["dt_ms"])
    X = d["counts"]
    tr, va, te = stratified_split(d["coll_type"], seed=a.seed)
    print(f"[{a.label}] n={len(X)} train={len(tr)} val={len(va)} test={len(te)}",
          dict(zip(*np.unique(d['coll_type'], return_counts=True))))
    # Training split is unused by this hand-designed model except for speed
    # bin edges; val is used for all tuning (train+val merged would also be ok).
    xv = to_input(X[va])

    # ---- Model A: tune vth0 and theta on val (default condition) ----
    candsA = []
    for v in VTH0_GRID:
        p = SNNParams(vth0=v, dt_ms=dt)
        o = run(xv, p)
        th, f1, w = tune_theta(o, d, va, dt)
        candsA.append(dict(vth0=v, theta=float(th), f1=f1, warn=w, spikes=float(o["spikes"].sum(1).mean())))
        print(f"  A vth0={v:<4} val F1={f1:.3f} theta={th:.4f}")
    bestA = pick(candsA)
    pA = SNNParams(vth0=bestA["vth0"], dt_ms=dt)
    print("Model A:", bestA)

    # ---- Model B: same vth0, tune alpha (rel) and lam; theta retuned (P2)
    # and also evaluated with Model A's theta (P1) ----
    sweep = {}
    for ar in ALPHA_REL:
        best = None
        for lam in (LAM_GRID if ar > 0 else [0.95]):
            p = replace(pA, alpha=ar * pA.vth0, lam=lam)
            o = run(xv, p)
            th, f1, w = tune_theta(o, d, va, dt)
            c = dict(alpha_rel=ar, lam=lam, theta=float(th), f1=f1, warn=w,
                     spikes=float(o["spikes"].sum(1).mean()))
            if best is None or pick([best, c]) is c:
                best = c
        sweep[ar] = best
        print(f"  B alpha={ar:<5} lam={best['lam']} val F1={best['f1']:.3f} theta={best['theta']:.4f}")
    bestB = pick([sweep[ar] for ar in ALPHA_REL if ar > 0])
    pB = replace(pA, alpha=bestB["alpha_rel"] * pA.vth0, lam=bestB["lam"])
    print("Model B:", bestB)

    # ---- Test conditions ----
    lvl_speed, edges = speed_bins(d["vel"][tr], d["label"][tr])
    lvl_speed_all, _ = speed_bins(d["vel"], d["label"], edges)
    conds = [("default", "normal")] + [("density", l) for l in DENSITY_LEVELS if l != "normal"] \
        + [("noise", l) for l in NOISE_LEVELS if l != "low"] + [("speed", l) for l in ("slow", "medium", "fast")]
    models = {"A": (pA, bestA["theta"]), "B": (pB, bestB["theta"]),
              "B_thetaA": (pB, bestA["theta"])}
    for ar in ALPHA_REL:
        s = sweep[ar]
        models[f"sweep_a{ar}"] = (replace(pA, alpha=ar * pA.vth0, lam=s["lam"]), s["theta"])
    rows = []; keep = {}
    for dim, lvl in conds:
        if dim == "speed":
            idx = te[(d["label"][te] == 0) | (lvl_speed_all[te] == lvl)]
            xin = to_input(X[idx])
        else:
            idx = te
            xin = to_input(make_condition(X[idx], dim, lvl, dt, seed=1000 + len(rows)).astype(np.float32)) \
                if dim != "default" else to_input(X[idx])
        for name, (p, th) in models.items():
            o = run(xin, p)
            m = E.metrics(o, th, d, idx, dt, WINDOW)
            keep[(dim, lvl, name)] = m
            if dim == "default" and name in ("A", "B"):
                sel = np.concatenate([np.where(d["coll_type"][idx] == c)[0][:8]
                                      for c in np.unique(d["coll_type"][idx])])
                np.savez_compressed(os.path.join(a.out, f"traces_{name}.npz"),
                                    idx=idx[sel], score=o["score"][sel], region_rate=o["region_rate"][sel],
                                    theta=th)
            rows.append(dict(cond=dim, level=lvl, model=name,
                             **{k: v for k, v in m.items() if not k.startswith("_")}))
        mA, mB = keep[(dim, lvl, "A")], keep[(dim, lvl, "B")]
        ci = boot_diff(mA["_det"], mB["_det"], d["label"][idx])
        rows.append(dict(cond=dim, level=lvl, model="B-A dF1 95%CI", f1=ci))
        print(f"{dim:8s} {lvl:7s} A F1={mA['f1']:.3f} FAR={mA['far']:.3f} warn={mA['warn_ms_median']:.0f} spk={mA['spikes_per_seq']:.0f} | "
              f"B F1={mB['f1']:.3f} FAR={mB['far']:.3f} warn={mB['warn_ms_median']:.0f} spk={mB['spikes_per_seq']:.0f} | dF1 CI {ci[0]:+.3f},{ci[1]:+.3f}")

    json.dump(dict(label=a.label, n=int(len(X)), split=[len(tr), len(va), len(te)],
                   tuneA=candsA, bestA=bestA, sweep={str(k): v for k, v in sweep.items()},
                   bestB=bestB, paramsA=asdict(pA), paramsB=asdict(pB),
                   speed_edges=[float(e) for e in edges], rows=rows),
              open(os.path.join(a.out, "results.json"), "w"), indent=1, default=float)
    import pandas as pd
    pd.DataFrame([r for r in rows if not isinstance(r.get("f1"), list)]).to_csv(
        os.path.join(a.out, "results.csv"), index=False)
    from looming_snn.plots import make_plots
    make_plots(a.out, d, a.label)


if __name__ == "__main__":
    main()

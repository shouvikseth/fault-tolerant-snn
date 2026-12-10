"""Section 11 sensitivity check: vary eta_th / eta_w and compare AUDC, p90 and
healthy cost. Runs the experiment once per value (few seeds) then summarizes.

    python -m ftsnn.sweep --run runs/shd --data data/shd --param eta_th --values 0.05 0.1 0.25 0.5 1.0
"""
import argparse
import json
import os

import numpy as np

from .analysis import crossing, load
from .experiment import parser as exp_parser, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--param", choices=["eta_th", "eta_w"], required=True)
    ap.add_argument("--values", type=float, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--extra", default="", help="extra args passed to the experiment")
    a = ap.parse_args()
    cond = "B" if a.param == "eta_th" else "C"
    out = []
    for v in a.values:
        tag = f"sweep_{a.param}_{v:g}"
        flag = "--eta-th" if a.param == "eta_th" else "--eta-w"
        args = exp_parser().parse_args(
            ["--run", a.run, "--data", a.data, "--tag", tag, "--conditions", "A", cond,
             flag, str(v), "--seeds", *map(str, a.seeds)] + a.extra.split())
        rows = load(run(args))
        levels = sorted({r["p"] for r in rows})
        res = {}
        for c in ("A", cond):
            audc, p90, cost = [], [], []
            for s in a.seeds:
                ys = [next(r["anorm"] for r in rows if r["seed"] == s and r["condition"] == c and r["p"] == p) for p in levels]
                audc.append(np.mean(ys)); p90.append(crossing(levels, ys, 0.9)); cost.append(ys[0] - 1)
            res[c] = dict(audc=float(np.mean(audc)), p90=float(np.mean(p90)), healthy_cost=float(np.mean(cost)))
        out.append(dict(value=v, **res))
        print(f"{a.param}={v:g}: {res}", flush=True)
    path = os.path.join(a.run, f"sweep_{a.param}.json")
    json.dump(out, open(path, "w"), indent=1)
    print("| value | AUDC (A) | AUDC (rule) | p90 (A) | p90 (rule) | healthy cost (rule) |\n|---|---|---|---|---|---|")
    for o in out:
        print(f"| {o['value']:g} | {o['A']['audc']:.3f} | {o[cond]['audc']:.3f} | {o['A']['p90']:.2f} | {o[cond]['p90']:.2f} | {o[cond]['healthy_cost']:+.3f} |")


if __name__ == "__main__":
    main()

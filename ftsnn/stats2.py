"""v2 analysis: network-level statistics and figures.

    python -m ftsnn.stats2 runs/v2/test runs/v2/report

Unit of analysis = trained network (5 folds). Damage seeds are averaged
within a network first. Primary metric: AUDC = mean A_norm over damage levels
10-80%. Primary tests: paired t-test on per-network AUDC differences (n=5),
with an exact sign-flip permutation p (min 1/16 two-sided for n=5), plus a
pooled McNemar test over all 3,000 test recordings (5 folds x 600) at 80%
damage, per damage seed.
"""
from __future__ import annotations

import glob
import itertools
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAMES = {
    "A": "A  none", "B": "B  threshold", "C": "C  synaptic scaling", "D": "D  threshold+scaling",
    "R": "R  oracle 1/(1-p) rescale", "M": "M  mean+variance match", "E": "E  covariance redistribution",
    "EM": "EM redistribution + mean/var", "F": "F  self-distillation",
    "P": "P  readout-only fine-tune (labels)", "FT": "FT full fine-tune (labels)",
}
ORDER = ["A", "B", "C", "D", "R", "M", "E", "EM", "F", "P", "FT"]
STORES = {"A": "nothing", "B": "rate r* (1/neuron)", "C": "rate r* (1/neuron)",
          "D": "rate r* (1/neuron)", "R": "damage fraction p (oracle)",
          "M": "drive mean+std (2/neuron)", "E": "H1 correlation (H1xH1)",
          "EM": "H1 corr. + mean/std", "F": "whole healthy net (teacher)",
          "P": "labels", "FT": "labels"}
COL = {"A": "#6b6b6b", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "R": "#9b59b6",
       "M": "#257de0", "E": "#c0392b", "EM": "#8e1b10", "F": "#16a085", "P": "#95a5a6",
       "FT": "#ee7fac"}
LS = {"A": "-", "B": "--", "C": "-.", "D": ":", "R": ":", "M": "-", "E": "-", "EM": "--",
      "F": "-.", "P": ":", "FT": ":"}
MK = {"A": "o", "B": "s", "C": "^", "D": "D", "R": "x", "M": "P", "E": "*", "EM": "h",
      "F": "v", "P": "1", "FT": "<"}


def load(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    return rows


def group(rows, family, damage):
    """-> {cond: {net: {p: [rows over seeds]}}}"""
    g = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        if r["damage"] == damage and r["net"].startswith(family):
            g[r["condition"]][r["net"]][r["p"]].append(r)
    return g


def net_curve(g, cond, key="anorm"):
    """{net: {p: mean over seeds}}"""
    return {n: {p: float(np.mean([r[key] for r in rs])) for p, rs in d.items()}
            for n, d in g[cond].items()}


def audc(curve):
    ps = sorted(p for p in curve if p > 0)
    return float(np.mean([curve[p] for p in ps]))


def ci95(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return float(v.mean()), float("nan")
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))


def signflip_p(d):
    d = np.asarray(d, float)
    obs = abs(d.mean())
    vals = [abs((d * np.array(s)).mean()) for s in itertools.product([1, -1], repeat=len(d))]
    return float(np.mean([v >= obs - 1e-12 for v in vals]))


def mcnemar(bits_a, bits_b):
    a = np.array([c == "1" for c in bits_a]); b = np.array([c == "1" for c in bits_b])
    n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
    n = n01 + n10
    if n == 0:
        return 1.0, n01, n10
    return float(stats.binomtest(n10, n, 0.5).pvalue), n01, n10


def pooled_mcnemar(g, c1, c2, p, seed):
    a, b, per = "", "", []
    for net in sorted(g[c1]):
        r1 = [r for r in g[c1][net].get(p, []) if r["seed"] == seed]
        r2 = [r for r in g[c2].get(net, {}).get(p, []) if r["seed"] == seed]
        if r1 and r2:
            a += r1[0]["bits"]; b += r2[0]["bits"]
            per.append(mcnemar(r1[0]["bits"], r2[0]["bits"]))
    if not a:
        return None
    pv, n01, n10 = mcnemar(a, b)
    return dict(p=pv, n=len(a), only_first=n01, only_second=n10, per_net=per)


# SHD: all networks share one test set, so pooling recordings across networks
# would count each recording several times. Report McNemar per network instead.
SHARED_TEST = os.environ.get("V2_SHARED_TEST", "") == "1"


def summarize(g, conds, A_key="A", FT_key="FT"):
    out = {}
    curves = {c: net_curve(g, c) for c in conds}
    acc_curves = {c: net_curve(g, c, "acc") for c in conds}
    nets = sorted(curves[A_key])
    for c in conds:
        nn = sorted(set(curves[c]) & set(curves[A_key]))
        au = [audc(curves[c][n]) for n in nn]
        a80 = [curves[c][n].get(0.8, np.nan) for n in nn]
        healthy = [acc_curves[c][n][0.0] - acc_curves[A_key][n][0.0] for n in nn]
        er = net_curve(g, c, "e_rate"); ck = net_curve(g, c, "cka_h2")
        row = dict(nets=len(nn), seeds=len({r["seed"] for d in g[c].values() for rs in d.values() for r in rs}),
                   audc=ci95(au), anorm80=ci95(a80), healthy_cost=ci95(healthy),
                   e_rate80=ci95([er[n][0.8] for n in nn]), cka80=ci95([ck[n][0.8] for n in nn]))
        common = [n for n in nn if n in curves[A_key]]
        if c != A_key:
            d = [audc(curves[c][n]) - audc(curves[A_key][n]) for n in common]
            row["vs_A"] = dict(diff=ci95(d), t_p=float(stats.ttest_rel(
                [audc(curves[c][n]) for n in common], [audc(curves[A_key][n]) for n in common]).pvalue),
                signflip_p=signflip_p(d))
            # fraction of lost accuracy recovered at 80%
            rec = [(curves[c][n][0.8] - curves[A_key][n][0.8]) / (1 - curves[A_key][n][0.8]) for n in common]
            row["recovered_frac80"] = ci95(rec)
            if FT_key in curves and c != FT_key:
                cf = [n for n in common if n in curves[FT_key]]
                ftg = [(audc(curves[c][n]) - audc(curves[A_key][n])) /
                       (audc(curves[FT_key][n]) - audc(curves[A_key][n])) for n in cf]
                row["share_of_FT_gain"] = ci95(ftg)
        out[c] = row
    return out, curves, nets


def fmt(m, pct=False, sign=False):
    mu, h = m
    if pct:
        s = f"{100*mu:+.1f}" if sign else f"{100*mu:.1f}"
        return s + ("" if math.isnan(h) else f" ± {100*h:.1f}")
    s = f"{mu:+.3f}" if sign else f"{mu:.3f}"
    return s + ("" if math.isnan(h) else f" ± {h:.3f}")


def table(summ, conds):
    L = ["| Rule | Stores | AUDC | A_norm @80% | Lost acc. recovered @80% | Share of FT gain | ΔAUDC vs A (t-test p / sign-flip p) | Healthy cost (pp) | H2 rate error @80% | H2 CKA @80% |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        if c not in summ:
            continue
        s = summ[c]
        va = s.get("vs_A")
        L.append("| " + " | ".join([
            NAMES[c], STORES[c], fmt(s["audc"]), fmt(s["anorm80"]),
            fmt(s["recovered_frac80"], pct=True) + "%" if "recovered_frac80" in s else "—",
            fmt(s["share_of_FT_gain"], pct=True) + "%" if "share_of_FT_gain" in s else "—",
            (fmt(va["diff"], sign=True) + f" ({va['t_p']:.3g} / {va['signflip_p']:.3g})") if va else "—",
            fmt(s["healthy_cost"], pct=True, sign=True),
            fmt(s["e_rate80"]), fmt(s["cka80"])]) + " |")
    return "\n".join(L)


def plot_curves(curves, conds, path, title):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for c in conds:
        if c not in curves:
            continue
        nets = sorted(curves[c])
        ps = sorted(curves[c][nets[0]])
        M = np.array([[curves[c][n][p] for p in ps] for n in nets])
        m = M.mean(0)
        h = stats.t.ppf(0.975, len(nets) - 1) * M.std(0, ddof=1) / np.sqrt(len(nets)) if len(nets) > 1 else 0 * m
        x = 100 * np.array(ps)
        ax.plot(x, m, LS[c], marker=MK[c], color=COL[c], label=NAMES[c], lw=1.6, ms=5)
        ax.fill_between(x, m - h, m + h, color=COL[c], alpha=0.12, lw=0)
    ax.set_xlabel("Damage (% of H1 neurons or H1→H2 synapses removed)")
    ax.set_ylabel("Normalized accuracy  A / A0")
    ax.set_title(title, fontsize=11)
    ax.grid(color="#e6e6e6"); ax.set_ylim(0, 1.08)
    ax.legend(fontsize=7.5, loc="lower left", frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_ladder(g, conds, path):
    """Rate error vs accuracy at 80% damage: matching rates != restoring function."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for c in conds:
        if c not in g:
            continue
        a = net_curve(g, c); e = net_curve(g, c, "e_rate"); k = net_curve(g, c, "cka_h2")
        nets = sorted(a)
        xs = [e[n][0.8] for n in nets]; ks = [k[n][0.8] for n in nets]; ys = [a[n][0.8] for n in nets]
        axs[0].scatter(xs, ys, color=COL[c], marker=MK[c], label=c, s=36)
        axs[1].scatter(ks, ys, color=COL[c], marker=MK[c], label=c, s=36)
    axs[0].set_xlabel("H2 relative rate error at 80% damage"); axs[0].set_ylabel("A_norm at 80% damage")
    axs[1].set_xlabel("H2 representation similarity to healthy (linear CKA)")
    for ax in axs:
        ax.grid(color="#e6e6e6")
    axs[0].set_title("Firing-rate error does not predict accuracy", fontsize=10)
    axs[1].set_title("Representation similarity does", fontsize=10)
    axs[1].legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def corr(g, conds, key):
    xs, ys = [], []
    for c in conds:
        if c not in g:
            continue
        a = net_curve(g, c); e = net_curve(g, c, key)
        for n in a:
            for p in a[n]:
                if p > 0:
                    xs.append(e[n][p]); ys.append(a[n][p])
    r = stats.spearmanr(xs, ys)
    return float(r.statistic), float(r.pvalue), len(xs)


def main(argv=None):
    argv = argv or sys.argv[1:]
    src, out = argv[0], argv[1]
    os.makedirs(out, exist_ok=True)
    rows = load(src)
    md = ["# v2 study results\n"]
    res = {}
    for fam, dmg, title in [("std", "neuron", "Neuron loss (H1), standard-trained networks"),
                            ("std", "synapse", "Synapse loss (H1→H2), standard-trained networks"),
                            ("drop", "neuron", "Neuron loss (H1), dropout-trained networks (p=0.3)")]:
        g = group(rows, fam, dmg)
        if "A" not in g:
            continue
        conds = [c for c in ORDER if c in g]
        summ, curves, nets = summarize(g, conds)
        A0 = {n: np.mean([r["A0"] for r in g["A"][n][0.0]]) for n in g["A"]}
        md.append(f"## {title}\n")
        md.append(f"Networks: {len(nets)} (A0 test = " + ", ".join(f"{100*A0[n]:.1f}%" for n in sorted(A0))
                  + f"; mean {100*np.mean(list(A0.values())):.1f}%). Mean ± 95% CI over networks; "
                  "damage seeds averaged within a network.\n")
        md.append(table(summ, conds) + "\n")
        tests = {}
        pairs = [("M", "D"), ("E", "D"), ("EM", "D"), ("EM", "E"), ("F", "D"), ("F", "EM"), ("FT", "F"), ("R", "D"), ("D", "B")]
        lines = []
        for c1, c2 in pairs:
            if c1 in g and c2 in g:
                cu1, cu2 = net_curve(g, c1), net_curve(g, c2)
                common = sorted(set(cu1) & set(cu2))
                d = [audc(cu1[n]) - audc(cu2[n]) for n in common]
                tp = float(stats.ttest_rel([audc(cu1[n]) for n in common], [audc(cu2[n]) for n in common]).pvalue)
                mc = [pooled_mcnemar(g, c1, c2, 0.8, s) for s in sorted({r["seed"] for d_ in g[c1].values() for rs in d_.values() for r in rs})]
                mc = [m for m in mc if m]
                tests[f"{c1}-{c2}"] = dict(diff=ci95(d), t_p=tp, signflip_p=signflip_p(d), mcnemar80=mc)
                if SHARED_TEST and mc:
                    allp = [q[0] for m in mc for q in m["per_net"]]
                    k = sum(q[0] < 0.05 and q[2] > q[1] for m in mc for q in m["per_net"])
                    kk = sum(q[0] < 0.05 and q[1] > q[2] for m in mc for q in m["per_net"])
                    mcs = (f"Per-network McNemar at 80% damage ({mc[0]['n'] // len(mc[0]['per_net'])} "
                           f"test recordings each), over {len(allp)} network x seed pairs: first significantly better in {kk}, "
                           f"second significantly better in {k} (p < 0.05); median p = {np.median(allp):.2g}.")
                else:
                  mcs = (f"Pooled McNemar at 80% damage over {mc[0]['n']} test recordings, per damage seed: "
                       + ", ".join(f"{m['only_first']}:{m['only_second']} (p={m['p']:.2g})" for m in mc)
                       + " [recordings only the first / only the second got right]" if mc else "")
                lines.append(f"- **{c1} vs {c2}**: ΔAUDC {fmt(ci95(d), sign=True)} (paired t p = {tp:.3g}, "
                             f"sign-flip p = {signflip_p(d):.3g}). {mcs}")
        md.append("Pairwise comparisons (positive = first is better):\n")
        md.append("\n".join(lines) + "\n")
        lf = [c for c in conds if c not in ("P", "FT")]
        cr = corr(g, lf, "e_rate"); ck = corr(g, lf, "cka_h2")
        md.append(f"Across label-free rules, networks and levels (n = {cr[2]}), Spearman correlation of A_norm with "
                  f"H2 rate error is {cr[0]:+.2f} (p = {cr[1]:.2g}); with H2 CKA it is {ck[0]:+.2f} (p = {ck[1]:.2g}).\n")
        tag = f"{fam}_{dmg}"
        main_c = [c for c in ["A", "D", "R", "M", "E", "EM", "F", "P", "FT"] if c in g]
        plot_curves(curves, main_c, os.path.join(out, f"curves_{tag}.png"), title)
        plot_curves(curves, [c for c in ["A", "B", "C", "D"] if c in g], os.path.join(out, f"curves_{tag}_ABCD.png"), title + " (v1 rules)")
        plot_ladder(g, lf, os.path.join(out, f"rate_vs_cka_{tag}.png"))
        md.append(f"![]({'curves_' + tag + '.png'})\n\n![]({'rate_vs_cka_' + tag + '.png'})\n")
        res[tag] = dict(summary=summ, tests=tests, spearman_rate=cr, spearman_cka=ck)
    # dropout vs standard
    gs, gd = group(rows, "std", "neuron"), group(rows, "drop", "neuron")
    if "A" in gd:
        md.append("## Does robust training make homeostasis unnecessary?\n")
        md.append("| Rule | AUDC standard nets | AUDC dropout nets | A0 standard | A0 dropout |\n|---|---|---|---|---|")
        a0s = np.mean([np.mean([r["A0"] for r in gs["A"][n][0.0]]) for n in gs["A"]])
        a0d = np.mean([np.mean([r["A0"] for r in gd["A"][n][0.0]]) for n in gd["A"]])
        for c in ["A", "B", "D", "R", "M", "E", "EM"]:
            if c in gs and c in gd:
                s1 = ci95([audc(v) for v in net_curve(gs, c).values()])
                s2 = ci95([audc(v) for v in net_curve(gd, c).values()])
                md.append(f"| {NAMES[c]} | {fmt(s1)} | {fmt(s2)} | {100*a0s:.1f}% | {100*a0d:.1f}% |")
        md.append("")
        plot_curves({**{c + "": net_curve(gd, c) for c in ["A", "D", "M", "E", "EM"] if c in gd}},
                    [c for c in ["A", "D", "M", "E", "EM"] if c in gd],
                    os.path.join(out, "curves_drop_neuron_main.png"), "Dropout-trained networks")
    open(os.path.join(out, "results.md"), "w").write("\n".join(md))
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1, default=str)
    print("\n".join(md))


if __name__ == "__main__":
    main()

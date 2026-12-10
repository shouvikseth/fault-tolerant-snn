"""Tables + figures for results/stress/stress.csv (review step 3)."""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500)
f = sys.argv[1]; out = os.path.dirname(f)
df = pd.read_csv(f)
COL = {"A": "#4C6A92", "B": "#D1773B", "C": "#3B7D5B"}


def paired(sub, met, a, b):
    q = sub.pivot_table(index=["vth0", "seed"], columns="model", values=met)
    dlt = (q[a] - q[b]).values; n = len(dlt); m = dlt.mean()
    h = stats.t.ppf(0.975, n - 1) * dlt.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    good = (dlt > 0) if met != "fa_per_min" else (dlt < 0)
    return m, m - h, m + h, int(good.sum()), n


txt = []
for scheme in ["fa0.5", "fa1.0"]:
    s = df[df.scheme == scheme]
    order = list(dict.fromkeys(s.cond))
    rows = []
    for c in order:
        sub = s[s.cond == c]
        mean = sub.groupby("model")[["f1_timely", "timely", "early", "fa_per_min"]].mean()
        r = dict(cond=c)
        for mdl in "ABC":
            r[f"F1_{mdl}"] = round(mean.loc[mdl, "f1_timely"], 3)
        for mdl in "ABC":
            r[f"FA/min_{mdl}"] = round(mean.loc[mdl, "fa_per_min"], 2)
        for a, b in (("B", "A"), ("C", "A"), ("C", "B")):
            m, lo, hi, g, n = paired(sub, "f1_timely", a, b)
            r[f"{a}-{b}"] = f"{m:+.3f} [{lo:+.3f},{hi:+.3f}] {g}/{n}"
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, f"table_{scheme}.csv"), index=False)
    txt.append(f"=== readout theta at {scheme} false alarms/min (clean val), n = 5 seeds x Vth0 {{1024, 2048}} ===\n"
               + t.to_string(index=False))
    # breaking point: lowest retention where mean timely F1 >= 0.5 (and AUC over retention)
    ret = s[s.family == "retention"].groupby(["level", "model"]).f1_timely.mean().unstack()
    bp = {m: (ret.index[ret[m] >= 0.5].min() if (ret[m] >= 0.5).any() else np.nan) for m in "ABC"}
    lv = np.sort(ret.index.values)
    auc = {m: np.trapezoid(ret.loc[lv, m].values, lv) / (lv.max() - lv.min()) for m in "ABC"}
    nz = s[s.family == "noise"].groupby(["level", "model"]).f1_timely.mean().unstack()
    nbp = {m: (nz.index[nz[m] >= 0.8].max() if (nz[m] >= 0.8).any() else np.nan) for m in "ABC"}
    txt.append(f"[{scheme}] lowest retention with timely F1 >= 0.5: {bp}; mean F1 over retention 0.1-1.0: "
               + str({k: round(v, 3) for k, v in auc.items()})
               + f"; highest noise (ev/px/s) with F1 >= 0.8: {nbp}")
open(os.path.join(out, "summary.txt"), "w").write("\n\n".join(txt))
print("\n\n".join(txt))

s = df[df.scheme == "fa0.5"]
fig, axs = plt.subplots(1, 4, figsize=(18, 4.2), constrained_layout=True)
for ax, fam, xl in ((axs[0], "retention", "fraction of events kept"), (axs[1], "noise", "noise (events / px / s)"),
                    (axs[2], "burst", "fraction of time blacked out (100 ms bursts)")):
    sub = s[s.family == fam]
    g = sub.groupby(["level", "model", "vth0", "seed"]).f1_timely.mean().groupby(["level", "model"]).agg(["mean", "std"]).unstack()
    for m in "ABC":
        ax.errorbar(g.index, g[("mean", m)], yerr=g[("std", m)], marker="o", ms=4, capsize=2, color=COL[m], label=m)
    ax.set_xlabel(xl); ax.set_ylim(0, 1); ax.spines[["top", "right"]].set_visible(False)
    if fam == "retention": ax.invert_xaxis()
    if fam == "noise": ax.set_xscale("log", base=2)
axs[0].set_ylabel("timely F1 (test)"); axs[0].legend(frameon=False)
ax = axs[3]
combos = [c for c in dict.fromkeys(s.cond) if s[s.cond == c].family.iloc[0] == "combo"]
for k, m in enumerate("ABC"):
    v = [s[(s.cond == c) & (s.model == m)].f1_timely.mean() for c in combos]
    e = [s[(s.cond == c) & (s.model == m)].f1_timely.std() for c in combos]
    ax.barh(np.arange(len(combos)) + (k - 1) * 0.27, v, 0.27, xerr=e, color=COL[m], capsize=2)
ax.set_yticks(range(len(combos))); ax.set_yticklabels(combos, fontsize=8); ax.invert_yaxis()
ax.set_xlim(0, 1); ax.set_xlabel("timely F1"); ax.set_title("combined corruptions", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Stress test: frozen models, readout θ at 0.5 false alarms/min on clean val (mean ± sd, 5 seeds × Vth0 ∈ {1024, 2048})")
fig.savefig(os.path.join(out, "fig_stress.png"), dpi=120)

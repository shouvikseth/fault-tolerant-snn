"""Tables + figure for results/step4/step4.csv (review step 4)."""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
pd.set_option("display.width", 280); pd.set_option("display.max_rows", 500)
f = sys.argv[1]; out = os.path.dirname(f)
df = pd.read_csv(f)
df["mv"] = df.model + ":" + df.variant
ORDER = list(dict.fromkeys(df.cond))


def paired(s, met, a, b):
    q = s.pivot_table(index=["vth0", "seed"], columns="mv", values=met)
    if a not in q or b not in q:
        return ""
    dl = (q[a] - q[b]).values; n = len(dl); m = dl.mean()
    h = stats.t.ppf(0.975, n - 1) * dl.std(ddof=1) / np.sqrt(n)
    good = (dl > 0) if met != "fa_per_min" else (dl < 0)
    return f"{m:+.3f} [{m-h:+.3f},{m+h:+.3f}] {int(good.sum())}/{n}"


txt = []
for scheme in ["fa0.5", "fa1.0"]:
    s = df[df.scheme == scheme]
    f1 = s.groupby(["cond", "mv"]).f1_timely.mean().unstack().loc[ORDER].round(3)
    fa = s.groupby(["cond", "mv"]).fa_per_min.mean().unstack().loc[ORDER].round(2)
    txt.append(f"=== {scheme}: mean timely F1 ===\n{f1.to_string()}\n\n=== {scheme}: false alarms / min ===\n{fa.to_string()}")
    rows = []
    for c in ORDER:
        sc = s[s.cond == c]
        r = dict(cond=c)
        for lab_, a, b in [("A pool - A", "A:pool", "A:base"), ("A long - A", "A:long", "A:base"),
                           ("B pool - B", "B:pool", "B:base"), ("C pool - C", "C:pool", "C:base"),
                           ("C long - C", "C:long", "C:base"), ("C pool - A pool", "C:pool", "A:pool"),
                           ("A pool - C", "A:pool", "C:base"), ("C fl.25 - C", "C:floor 0.25", "C:base"),
                           ("C fl.5 - C", "C:floor 0.5", "C:base")]:
            r[lab_] = paired(sc, "f1_timely", a, b)
        r["FA: C fl.25 - C"] = paired(sc, "fa_per_min", "C:floor 0.25", "C:base")
        r["FA: A pool - A"] = paired(sc, "fa_per_min", "A:pool", "A:base")
        rows.append(r)
    pdf = pd.DataFrame(rows); pdf.to_csv(os.path.join(out, f"paired_{scheme}.csv"), index=False)
    txt.append(f"=== {scheme}: paired differences in timely F1 (mean [95% CI] better/n) ===\n" + pdf.to_string(index=False))
open(os.path.join(out, "summary.txt"), "w").write("\n\n".join(txt))
print("\n\n".join(txt[:2]))

s = df[df.scheme == "fa0.5"]
keep = [c for c in ORDER if c.startswith("keep") and "+" not in c]
lv = [float(c.split()[1]) for c in keep]
fig, axs = plt.subplots(1, 3, figsize=(17, 4.4), constrained_layout=True)
sty = {"base": "-", "pool": "--", "long": ":"}
col = {"A": "#4C6A92", "B": "#D1773B", "C": "#3B7D5B"}
for m in "ABC":
    for vname in ("base", "pool", "long"):
        y = [s[(s.cond == c) & (s.model == m) & (s.variant == vname)].f1_timely.mean() for c in keep]
        axs[0].plot(lv, y, sty[vname], marker="o", ms=3, color=col[m], label=f"{m} {vname}")
axs[0].invert_xaxis(); axs[0].set_xlabel("fraction of events kept"); axs[0].set_ylabel("timely F1")
axs[0].set_ylim(0, 1); axs[0].legend(fontsize=7, ncol=3, frameon=False); axs[0].set_title("event loss: base vs pooled vs long τ", fontsize=10)
for ax, met, ttl in ((axs[1], "fa_per_min", "false alarms / min"), (axs[2], "f1_timely", "timely F1")):
    cs = ["keep 1.0", "noise 16", "burst 0.5", "burst 0.25 + noise 8", "dup 2 + noise 8", "keep 0.4 + noise 8"]
    mvs = ["A:base", "A:pool", "C:base", "C:pool", "C:floor 0.25", "C:floor 0.5"]
    cc = ["#4C6A92", "#8FA8C8", "#3B7D5B", "#8CC4A3", "#B8860B", "#7A4E9C"]
    for k, (mv, c_) in enumerate(zip(mvs, cc)):
        v = [s[(s.cond == c) & (s.mv == mv)][met].mean() for c in cs]
        ax.bar(np.arange(len(cs)) + (k - 2.5) * 0.14, v, 0.14, color=c_, label=mv)
    ax.set_xticks(range(len(cs))); ax.set_xticklabels(cs, fontsize=7, rotation=15); ax.set_title(ttl, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axs[1].legend(fontsize=7, frameon=False)
fig.suptitle("Step 4: pooling / longer integration / C threshold floor (θ at 0.5 false alarms/min on clean val; 5 seeds × Vth0 ∈ {1024, 2048})")
fig.savefig(os.path.join(out, "fig_step4.png"), dpi=120)

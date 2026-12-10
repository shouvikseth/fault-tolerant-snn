"""Tables + figure for sweep_abc.csv."""
import sys, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
pd.set_option("display.width", 250)
f = sys.argv[1]; out = os.path.dirname(f)
df = pd.read_csv(f)
CONDS = [("default", "normal"), ("density", "low"), ("density", "high"), ("noise", "medium"),
         ("noise", "high"), ("speed", "slow"), ("speed", "medium"), ("speed", "fast")]
lines = []
for W in sorted(df.window.unique()):
    s = df[df.window == W]
    g = s.groupby(["cond", "level", "vth0", "model"])[["f1", "far", "premature", "recall", "warn_ms_median", "spikes_per_seq"]].mean()
    p = s.pivot_table(index=["cond", "level", "vth0", "seed"], columns="model", values="f1")
    win = pd.DataFrame({"C>A": (p.C > p.A).groupby(level=[0, 1, 2]).sum(),
                        "C>B": (p.C > p.B).groupby(level=[0, 1, 2]).sum(),
                        "B>A": (p.B > p.A).groupby(level=[0, 1, 2]).sum()})
    t = g.unstack("model").round(3)
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    t = t.join(win)
    lines.append(f"=== window {W:.0f} ms ===\n" + t.to_string())
open(os.path.join(out, "summary.txt"), "w").write("\n\n".join(lines))
print("\n\n".join(lines))

for W in sorted(df.window.unique()):
    s = df[df.window == W]
    fig, axs = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True, sharex=True)
    for ax, (c, l) in zip(axs.flat, CONDS):
        q = s[(s.cond == c) & (s.level == l)].groupby(["vth0", "model"]).f1.agg(["mean", "std"]).unstack("model")
        for mdl, col in (("A", "#4C6A92"), ("B", "#D1773B"), ("C", "#3B7D5B")):
            ax.errorbar(np.log2(q.index), q[("mean", mdl)], yerr=q[("std", mdl)], marker="o", ms=4,
                        capsize=2, color=col, label={"A": "A fixed", "B": "B adaptive (up only)", "C": "C two-way (homeostatic)"}[mdl])
        ax.set_title(f"{c} / {l}", fontsize=10); ax.set_ylim(0, 1)
        ax.set_xticks(np.log2([256, 512, 1024, 2048, 4096])); ax.set_xticklabels([256, 512, 1024, 2048, 4096], fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0, 0].legend(fontsize=8, frameon=False); axs[0, 0].set_ylabel("test F1"); axs[1, 0].set_ylabel("test F1")
    for ax in axs[1]: ax.set_xlabel("baseline threshold Vth0")
    fig.suptitle(f"CARLA-DVS test F1, hits only in last {W/1000:g} s before collision (mean ± sd, 5 split seeds)")
    fig.savefig(os.path.join(out, f"fig_abc_w{int(W)}.png"), dpi=120); plt.close(fig)

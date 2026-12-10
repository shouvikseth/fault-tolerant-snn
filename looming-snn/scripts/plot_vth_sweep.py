import sys, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
df = pd.read_csv(sys.argv[1]); out = os.path.dirname(sys.argv[1])
p = df.pivot_table(index=["cond", "level", "vth0", "seed"], columns="model", values=["f1", "far", "spikes_per_seq"])
CONDS = [("default", "normal"), ("density", "low"), ("density", "high"), ("noise", "medium"),
         ("noise", "high"), ("speed", "slow"), ("speed", "medium"), ("speed", "fast")]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
cmap = plt.get_cmap("tab10")
for i, (c, l) in enumerate(CONDS):
    s = p.loc[(c, l)]
    for ax, met, sign in ((axs[0], "f1", 1), (axs[1], "far", 1)):
        dlt = (s[(met, "B")] - s[(met, "A")]).groupby("vth0")
        m, sd = dlt.mean(), dlt.std()
        ax.errorbar(np.log2(m.index), m.values, yerr=sd.values, marker="o", ms=4, capsize=2,
                    color=cmap(i), label=f"{c}/{l}", lw=1.2)
    r = (s[("spikes_per_seq", "B")] / s[("spikes_per_seq", "A")].replace(0, np.nan)).groupby("vth0").mean()
    axs[2].plot(np.log2(r.index), r.values, marker="o", ms=4, color=cmap(i), lw=1.2)
for ax, t in zip(axs, ("F1(B) - F1(A)  (>0: adaptation helps)", "FAR(B) - FAR(A)  (<0: fewer false alarms)",
                       "Spikes(B) / Spikes(A)")):
    ax.axhline(0 if "Spikes" not in t else 1, color="k", lw=0.7)
    ax.set_xticks(np.log2([256, 512, 1024, 2048, 4096])); ax.set_xticklabels([256, 512, 1024, 2048, 4096])
    ax.set_xlabel("baseline threshold Vth0 (fixed for both models)"); ax.set_title(t, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].legend(fontsize=7, frameon=False, ncol=2)
fig.suptitle("CARLA-DVS test split: effect of adaptation at matched Vth0 (mean ± sd over 5 split seeds)")
fig.savefig(os.path.join(out, "fig_vth_sweep.png"), dpi=130)

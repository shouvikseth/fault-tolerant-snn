"""Tables + figure for results/timely/timely.csv (round 4)."""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
pd.set_option("display.width", 260)
f = sys.argv[1]; out = os.path.dirname(f)
df = pd.read_csv(f); df["window"] = df["window"].astype(str)
CONDS = [("default", "normal"), ("density", "low"), ("density", "high"), ("noise", "medium"),
         ("noise", "high"), ("speed", "slow"), ("speed", "medium"), ("speed", "fast")]
COLS = ["timely", "early", "miss", "lead_ms_median", "fa_per_min", "neg_with_fa",
        "startup_pos", "startup_neg", "f1_timely", "spikes_per_seq"]
txt = []
for W in ["1000.0", "1500.0", "2000.0", "vis"]:
    s = df[(df.window == W) & (df.vth0.isin([1024, 2048]))]
    g = s.groupby(["cond", "level", "model"])[COLS].mean().round(3).unstack("model")
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    txt.append(f"=== window {W} (mean over 5 seeds x Vth0 in {{1024, 2048}}) ===\n{g.to_string()}")
# paired differences, all Vth0, W = 1.5 s
s = df[df.window == "1500.0"]
p = s.pivot_table(index=["cond", "level", "vth0", "seed"], columns="model",
                  values=["f1_timely", "timely", "early", "fa_per_min"])
lines = []
for c, l in CONDS:
    q = p.loc[(c, l)]
    for met in ["f1_timely", "timely", "early", "fa_per_min"]:
        for a, b in (("B", "A"), ("C", "A"), ("C", "B")):
            dlt = (q[(met, a)] - q[(met, b)])
            sub = dlt[dlt.index.get_level_values("vth0").isin([1024, 2048])]
            lines.append(dict(cond=c, level=l, metric=met, diff=f"{a}-{b}",
                              mean_1024_2048=round(sub.mean(), 3), sd=round(sub.std(), 3),
                              better=int(((sub > 0) if met in ("f1_timely", "timely") else (sub < 0)).sum()),
                              n=len(sub), mean_all_vth0=round(dlt.mean(), 3)))
pdf = pd.DataFrame(lines)
pdf.to_csv(os.path.join(out, "paired_diffs.csv"), index=False)
txt.append("=== paired differences, W = 1.5 s ('better' = runs out of n=10 where the first model is better) ===\n"
           + pdf.to_string(index=False))
open(os.path.join(out, "summary.txt"), "w").write("\n\n".join(txt))
print("\n\n".join(txt[1:2])); print(txt[-1])

# figure: outcome breakdown for positives + FA/min, W=1.5 s, Vth0 1024/2048
s = df[(df.window == "1500.0") & (df.vth0.isin([1024, 2048]))]
g = s.groupby(["cond", "level", "model"])[["timely", "early", "miss", "fa_per_min", "startup_pos"]].mean()
fig, axs = plt.subplots(1, 2, figsize=(16, 4.8), constrained_layout=True, gridspec_kw=dict(width_ratios=[3, 2]))
ax = axs[0]; x = 0; ticks = []; labs = []
for c, l in CONDS:
    for k, m in enumerate("ABC"):
        r = g.loc[(c, l, m)]
        ax.bar(x, r.timely, color="#3B7D5B", width=0.8)
        ax.bar(x, r.early, bottom=r.timely, color="#D1773B", width=0.8)
        ax.bar(x, r.miss, bottom=r.timely + r.early, color="#BBBBBB", width=0.8)
        ticks.append(x); labs.append(m); x += 1
    x += 0.8
ax.set_xticks(ticks); ax.set_xticklabels(labs, fontsize=7)
for i, (c, l) in enumerate(CONDS):
    ax.text(i * 3.8 + 1, 1.03, f"{c}\n{l}", ha="center", fontsize=8)
ax.set_ylim(0, 1.13); ax.set_ylabel("fraction of collision sequences")
ax.legend(["timely (last 1.5 s)", "early (after startup)", "miss"], fontsize=8, frameon=False, loc="lower left")
ax.spines[["top", "right"]].set_visible(False)
ax = axs[1]; w = 0.27
for k, (m, col) in enumerate((("A", "#4C6A92"), ("B", "#D1773B"), ("C", "#3B7D5B"))):
    v = [g.loc[(c, l, m)].fa_per_min for c, l in CONDS]
    ax.bar(np.arange(len(CONDS)) + (k - 1) * w, v, w, color=col, label=m)
ax.set_xticks(range(len(CONDS))); ax.set_xticklabels([f"{c}\n{l}" for c, l in CONDS], fontsize=7)
ax.set_ylabel("false alarms per minute (negatives, after startup)"); ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Timely-warning re-score of frozen round-2 models (mean over 5 seeds × Vth0 ∈ {1024, 2048})")
fig.savefig(os.path.join(out, "fig_timely.png"), dpi=120)

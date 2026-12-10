"""Paired differences + figure for results/threshold_controls (review step 2)."""
import os, sys, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
pd.set_option("display.width", 260)
f = sys.argv[1]; out = os.path.dirname(f)
df = pd.read_csv(f)
CONDS = [("default", "normal"), ("density", "low"), ("density", "high"), ("noise", "medium"),
         ("noise", "high"), ("speed", "slow"), ("speed", "medium"), ("speed", "fast")]
SCHEMES = ["own", "shared", "fa0.5", "fa1.0"]
s = df[df.vth0.isin([1024, 2048])]
rows = []
for (c, l) in CONDS:
    for sc in SCHEMES:
        q = s[(s.cond == c) & (s.level == l) & (s.scheme == sc)].pivot_table(
            index=["vth0", "seed"], columns="model", values=["f1_timely", "timely", "fa_per_min"])
        for met in ["f1_timely", "timely", "fa_per_min"]:
            for a, b in (("B", "A"), ("C", "A"), ("C", "B")):
                dlt = (q[(met, a)] - q[(met, b)]).values
                n = len(dlt); m = dlt.mean(); se = dlt.std(ddof=1) / np.sqrt(n)
                h = stats.t.ppf(0.975, n - 1) * se
                good = (dlt > 0) if met != "fa_per_min" else (dlt < 0)
                rows.append(dict(cond=c, level=l, scheme=sc, metric=met, diff=f"{a}-{b}",
                                 mean=round(m, 3), ci95_lo=round(m - h, 3), ci95_hi=round(m + h, 3),
                                 better=f"{int(good.sum())}/{n}"))
pdf = pd.DataFrame(rows); pdf.to_csv(os.path.join(out, "paired_diffs.csv"), index=False)
g = s.groupby(["cond", "level", "scheme", "model"])[["f1_timely", "timely", "early", "miss", "fa_per_min",
                                                     "lead_ms_median", "theta"]].mean().round(3).unstack("model")
g.columns = [f"{a}_{b}" for a, b in g.columns]
th = pd.DataFrame(json.load(open(os.path.join(out, "thetas.json"))))
tt = th[th.vth0.isin([1024, 2048])].groupby("model")[["own", "fa0.5", "fa1.0", "own_val_fa"]].mean().round(4)
txt = ("NOTE: runs = 5 seeds x Vth0 in {1024, 2048} (n=10, not fully independent: same seeds at two Vth0).\n"
       "95% CI = t-interval over the 10 paired differences.\n\n=== means ===\n" + g.to_string()
       + "\n\n=== paired differences ===\n" + pdf.to_string(index=False)
       + "\n\n=== mean val-tuned thetas (Vth0 1024/2048) ===\n" + tt.to_string())
open(os.path.join(out, "summary.txt"), "w").write(txt)
key = pdf[(pdf.metric == "f1_timely") & (pdf.cond.isin(["density", "default", "noise"])) & (pdf.diff != "C-B")]
print(key.to_string(index=False)); print(tt)

fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), constrained_layout=True, sharey=True)
for ax, (c, l) in zip(axs, [("density", "low"), ("density", "high"), ("noise", "high"), ("default", "normal")]):
    for k, (m, col) in enumerate((("A", "#4C6A92"), ("B", "#D1773B"), ("C", "#3B7D5B"))):
        sub = s[(s.cond == c) & (s.level == l) & (s.model == m)].groupby("scheme").f1_timely.agg(["mean", "std"]).loc[SCHEMES]
        ax.bar(np.arange(4) + (k - 1) * 0.27, sub["mean"], 0.27, yerr=sub["std"], capsize=2, color=col, label=m)
    ax.set_xticks(range(4)); ax.set_xticklabels(["own θ", "shared θ\n(A's)", "matched FA\n0.5/min", "matched FA\n1.0/min"], fontsize=8)
    ax.set_title(f"{c} / {l}", fontsize=10); ax.set_ylim(0, 1); ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("timely F1 (test)"); axs[0].legend(frameon=False, fontsize=8)
fig.suptitle("Readout-threshold controls: frozen neurons, θ set on clean val (mean ± sd, 5 seeds × Vth0 ∈ {1024, 2048})")
fig.savefig(os.path.join(out, "fig_threshold_controls.png"), dpi=120)

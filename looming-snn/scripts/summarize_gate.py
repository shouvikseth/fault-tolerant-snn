"""Tables + figure for results/gate (round 9)."""
import os, sys, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
pd.set_option("display.width", 300); pd.set_option("display.max_rows", 500)
f = sys.argv[1]; out = os.path.dirname(f)
df = pd.read_csv(f); ORDER = list(dict.fromkeys(df.cond))
MAIN = ["A", "C", "C floor (val-picked)", "C rate (val-picked)", "C gate (val-picked)"]
df = df[df.variant.isin(MAIN)]


def paired(s, met, a, b):
    q = s.pivot_table(index=["vth0", "seed"], columns="variant", values=met)
    dl = (q[a] - q[b]).values; n = len(dl); m = dl.mean()
    h = stats.t.ppf(0.975, n - 1) * dl.std(ddof=1) / np.sqrt(n)
    good = (dl > 0) if met != "fa_per_min" else (dl < 0)
    return f"{m:+.3f} [{m-h:+.3f},{m+h:+.3f}] {int(good.sum())}/{n}"


f1 = df.groupby(["cond", "variant"]).f1_timely.mean().unstack().loc[ORDER][MAIN].round(3)
fa = df.groupby(["cond", "variant"]).fa_per_min.mean().unstack().loc[ORDER][MAIN].round(2)
rows = []
for c in ORDER:
    s = df[df.cond == c]
    rows.append(dict(cond=c, **{"gate - C": paired(s, "f1_timely", "C gate (val-picked)", "C"),
                                "gate - A": paired(s, "f1_timely", "C gate (val-picked)", "A"),
                                "gate - floor": paired(s, "f1_timely", "C gate (val-picked)", "C floor (val-picked)"),
                                "gate - rate": paired(s, "f1_timely", "C gate (val-picked)", "C rate (val-picked)"),
                                "FA gate - C": paired(s, "fa_per_min", "C gate (val-picked)", "C")}))
t = pd.DataFrame(rows); t.to_csv(os.path.join(out, "paired.csv"), index=False)
pk = pd.DataFrame([p for p in json.load(open(os.path.join(out, "val_picks.json"))) if p["variant"] == "PICKED"])
allv = pd.DataFrame([p for p in json.load(open(os.path.join(out, "val_picks.json"))) if p["variant"] != "PICKED"])
gv = allv[allv.variant.str.startswith("C gate") | (allv.variant == "C")].groupby("variant").mean(numeric_only=True)
gv = gv.drop(columns=[c for c in ["seed", "vth0", "theta"] if c in gv]).round(3).sort_values("mean_val_f1", ascending=False)
txt = ("=== timely F1 (theta at 0.5 FA/min on clean val; n=10) ===\n" + f1.to_string()
       + "\n\n=== false alarms / min ===\n" + fa.to_string()
       + "\n\n=== paired differences (mean [95% CI] better/n) ===\n" + t.to_string(index=False)
       + "\n\n=== validation picks ===\n" + pk.to_string(index=False)
       + "\n\n=== validation F1 of every gate setting (mean over seeds x Vth0) ===\n" + gv.to_string())
open(os.path.join(out, "summary.txt"), "w").write(txt)
print(txt)

cs = ["keep 0.6", "keep 0.4", "keep 0.3", "keep 0.2", "burst 0.5", "burst 0.25 + noise 8", "burst 0.5 + noise 8", "noise 16"]
cols = ["#4C6A92", "#3B7D5B", "#B8860B", "#7A4E9C", "#C0392B"]
fig, axs = plt.subplots(1, 2, figsize=(16, 4.3), constrained_layout=True)
for ax, tb, ttl in ((axs[0], f1, "timely F1"), (axs[1], fa, "false alarms / min")):
    for k, (m, c_) in enumerate(zip(MAIN, cols)):
        ax.bar(np.arange(len(cs)) + (k - 2) * 0.16, [tb.loc[c, m] for c in cs], 0.16, color=c_, label=m)
    ax.set_xticks(range(len(cs))); ax.set_xticklabels(cs, fontsize=7, rotation=20); ax.set_title(ttl, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].legend(fontsize=7, frameon=False); axs[0].set_ylim(0, 1)
fig.suptitle("Round 9: blackout gate for C's homeostasis vs floor and fall-rate limit (all picked on validation; θ at 0.5 FA/min; 5 seeds × Vth0 ∈ {1024, 2048})")
fig.savefig(os.path.join(out, "fig_gate.png"), dpi=120)

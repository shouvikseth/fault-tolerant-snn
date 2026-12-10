"""Tables + figure for results/rate_limit (round 8)."""
import os, sys, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
pd.set_option("display.width", 280); pd.set_option("display.max_rows", 500)
f = sys.argv[1]; out = os.path.dirname(f)
df = pd.read_csv(f); ORDER = list(dict.fromkeys(df.cond))
MAIN = ["A", "C", "C floor (val-picked)", "C rate (val-picked)"]


def paired(s, met, a, b):
    q = s.pivot_table(index=["vth0", "seed"], columns="variant", values=met)
    dl = (q[a] - q[b]).values; n = len(dl); m = dl.mean()
    h = stats.t.ppf(0.975, n - 1) * dl.std(ddof=1) / np.sqrt(n)
    good = (dl > 0) if met != "fa_per_min" else (dl < 0)
    return f"{m:+.3f} [{m-h:+.3f},{m+h:+.3f}] {int(good.sum())}/{n}"


f1 = df.groupby(["cond", "variant"]).f1_timely.mean().unstack().loc[ORDER].round(3)
fa = df.groupby(["cond", "variant"]).fa_per_min.mean().unstack().loc[ORDER].round(2)
rows = []
for c in ORDER:
    s = df[df.cond == c]
    rows.append(dict(cond=c,
                     **{f"F1 {k}": f1.loc[c, k] for k in MAIN},
                     **{f"FA {k}": fa.loc[c, k] for k in MAIN},
                     **{"rate - C": paired(s, "f1_timely", "C rate (val-picked)", "C"),
                        "rate - floor": paired(s, "f1_timely", "C rate (val-picked)", "C floor (val-picked)"),
                        "rate - A": paired(s, "f1_timely", "C rate (val-picked)", "A"),
                        "FA rate - C": paired(s, "fa_per_min", "C rate (val-picked)", "C")}))
t = pd.DataFrame(rows); t.to_csv(os.path.join(out, "table_main.csv"), index=False)
picks = [p for p in json.load(open(os.path.join(out, "val_picks.json"))) if p["variant"] == "PICKED"]
pk = pd.DataFrame(picks)
txt = ("=== main comparison (theta at 0.5 FA/min on clean val; n=10) ===\n" + t.to_string(index=False)
       + "\n\n=== validation picks ===\n" + pk.to_string(index=False)
       + "\n\n=== all variants: timely F1 ===\n" + f1.to_string() + "\n\n=== all variants: FA/min ===\n" + fa.to_string())
open(os.path.join(out, "summary.txt"), "w").write(txt)
print(txt[:9000])

rates = sorted(float(c.split()[-1]) for c in df.variant.unique() if c.startswith("C rate 0"))
fig, axs = plt.subplots(1, 3, figsize=(17, 4.3), constrained_layout=True)
for c, col in (("keep 0.2", "#7A4E9C"), ("keep 0.3", "#3B7D5B"), ("keep 0.4", "#8CC4A3"),
               ("burst 0.25 + noise 8", "#B8860B"), ("burst 0.5 + noise 8", "#D1773B"), ("keep 1.0", "#4C6A92")):
    y = [f1.loc[c, f"C rate {r:g}"] for r in rates]
    axs[0].plot(rates, y, marker="o", color=col, label=c)
    axs[0].axhline(f1.loc[c, "C"], color=col, ls=":", lw=0.8)
    z = [fa.loc[c, f"C rate {r:g}"] for r in rates]
    axs[1].plot(rates, z, marker="o", color=col, label=c)
    axs[1].axhline(fa.loc[c, "C"], color=col, ls=":", lw=0.8)
for ax, t_ in ((axs[0], "timely F1 vs max fall rate (dotted = plain C)"), (axs[1], "false alarms / min vs max fall rate")):
    ax.set_xscale("log"); ax.set_xlabel("max fall per 10 ms bin (ρ)"); ax.set_title(t_, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].legend(fontsize=7, frameon=False)
cs = ["keep 0.6", "keep 0.4", "keep 0.3", "keep 0.2", "burst 0.5", "burst 0.25 + noise 8", "burst 0.5 + noise 8", "noise 16"]
cols = ["#4C6A92", "#3B7D5B", "#B8860B", "#7A4E9C"]
for k, (m, c_) in enumerate(zip(MAIN, cols)):
    axs[2].bar(np.arange(len(cs)) + (k - 1.5) * 0.2, [f1.loc[c, m] for c in cs], 0.2, color=c_, label=m)
axs[2].set_xticks(range(len(cs))); axs[2].set_xticklabels(cs, fontsize=7, rotation=20)
axs[2].set_ylim(0, 1); axs[2].legend(fontsize=7, frameon=False); axs[2].set_title("timely F1, validation-picked variants", fontsize=10)
axs[2].spines[["top", "right"]].set_visible(False)
fig.suptitle("Round 8: rate-limited fall of C's threshold (θ at 0.5 false alarms/min on clean val; 5 seeds × Vth0 ∈ {1024, 2048})")
fig.savefig(os.path.join(out, "fig_rate_limit.png"), dpi=120)

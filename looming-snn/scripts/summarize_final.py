"""Tables + figures for results/final (final A / B / C / C+gate)."""
import os, sys, glob
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
pd.set_option("display.width", 300); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 50)
out = sys.argv[1]
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out, "final_s*.csv")))])
df.to_csv(os.path.join(out, "final.csv"), index=False)
ORDER = list(dict.fromkeys(df.cond)); M = ["A", "B", "C", "C+gate"]
COL = {"A": "#7f7f7f", "B": "#4C6A92", "C": "#B8860B", "C+gate": "#C0392B"}


def paired(s, met, a, b):
    q = s.pivot_table(index=["vth0", "seed"], columns="model", values=met)
    dl = (q[a] - q[b]).dropna().values; n = len(dl); m = dl.mean()
    h = stats.t.ppf(0.975, n - 1) * dl.std(ddof=1) / np.sqrt(n)
    good = (dl < 0) if met in ("fa_per_min", "spikes_per_s") else (dl > 0)
    return f"{m:+.3f} [{m-h:+.3f},{m+h:+.3f}] {int(good.sum())}/{n}"


def table(s, met, nd=3):
    return s.groupby(["cond", "model"])[met].mean().unstack().reindex(ORDER).dropna(how="all")[M].round(nd)


txt = [f"n per cell = {df.groupby(['cond','model','scheme']).size().min()} (5 seeds x 2 Vth0)"]
for sch in ["fa0.5", "fa1.0"]:
    s = df[df.scheme == sch]
    txt += [f"\n##### theta at {sch[2:]} false alarms/min on clean validation #####"]
    for met, nm, nd in [("f1_timely", "timely F1", 3), ("fa_per_min", "false alarms / min", 2),
                        ("timely", "timely fraction of positives", 3), ("early", "early (premature) fraction", 3),
                        ("miss", "miss fraction", 3), ("lead_ms_median", "median lead time (ms)", 0)]:
        txt += [f"\n=== {nm} ===", table(s, met, nd).to_string()]
    rows = []
    for c in ORDER:
        sc = s[s.cond == c]
        rows.append(dict(cond=c, **{"F1 B-A": paired(sc, "f1_timely", "B", "A"),
                                    "F1 C+gate-A": paired(sc, "f1_timely", "C+gate", "A"),
                                    "F1 C+gate-B": paired(sc, "f1_timely", "C+gate", "B"),
                                    "F1 C+gate-C": paired(sc, "f1_timely", "C+gate", "C"),
                                    "FA B-A": paired(sc, "fa_per_min", "B", "A"),
                                    "FA C+gate-A": paired(sc, "fa_per_min", "C+gate", "A")}))
    t = pd.DataFrame(rows); t.to_csv(os.path.join(out, f"paired_{sch}.csv"), index=False)
    txt += ["\n=== paired differences (mean [95% CI] better/n) ===", t.to_string(index=False)]
    if sch == "fa0.5":
        f1 = table(s, "f1_timely")
        br = {}
        for m in M:
            ks = [k for k in [1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1] if (f1.loc["clean" if k == 1.0 else f"keep {k}", m] >= 0.5)]
            br[m] = min(ks)
        txt += ["\n=== lowest retention with timely F1 >= 0.5 ===", str(br)]
sp = df[df.scheme == "fa0.5"].groupby(["cond", "model"]).spikes_per_s.mean().unstack().reindex(ORDER)[M].round(0)
txt += ["\n=== network spikes per second (threshold-independent) ===", sp.to_string()]
rows = [dict(cond=c, **{"B-A": paired(df[(df.scheme == 'fa0.5') & (df.cond == c)], "spikes_per_s", "B", "A"),
                        "C+gate-A": paired(df[(df.scheme == 'fa0.5') & (df.cond == c)], "spikes_per_s", "C+gate", "A")})
        for c in ["clean", "density low", "density high", "noise high"]]
txt += ["\n=== paired spike differences (fewer = better) ===", pd.DataFrame(rows).to_string(index=False)]
g = df[(df.scheme == "fa0.5") & (df.model == "C+gate")].groupby("cond").gated_frac.mean().reindex(ORDER).round(3)
txt += ["\n=== fraction of time C+gate is gated ===", g.to_string()]
txt = "\n".join(txt); open(os.path.join(out, "summary.txt"), "w").write(txt); print(txt)

s = df[df.scheme == "fa0.5"]
f1 = table(s, "f1_timely"); fa = table(s, "fa_per_min", 2)
f1sd = s.groupby(["cond", "model"]).f1_timely.std().unstack()
# headline figure: proposal conditions
cs = ["clean", "density low", "density high", "noise medium", "noise high", "speed slow", "speed medium", "speed fast"]
fig, axs = plt.subplots(1, 3, figsize=(17, 4.2), constrained_layout=True,
                        gridspec_kw=dict(width_ratios=[3, 3, 1.3]))
for ax, tb, ttl in ((axs[0], f1, "timely F1"), (axs[1], fa, "false alarms / min (negatives)")):
    for k, m in enumerate(M):
        y = [tb.loc[c, m] for c in cs]
        err = [f1sd.loc[c, m] for c in cs] if tb is f1 else None
        ax.bar(np.arange(len(cs)) + (k - 1.5) * 0.2, y, 0.2, color=COL[m], label=m, yerr=err,
               error_kw=dict(lw=0.6, capsize=1.5))
    ax.set_xticks(range(len(cs))); ax.set_xticklabels(cs, fontsize=8, rotation=20); ax.set_title(ttl, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylim(0, 1); axs[0].legend(fontsize=8, frameon=False, ncol=4, loc="upper center")
spc = s[s.cond == "clean"].groupby("model").spikes_per_s.mean()[M]
axs[2].bar(M, spc.values, color=[COL[m] for m in M]); axs[2].set_title("spikes / s (clean)", fontsize=10)
axs[2].spines[["top", "right"]].set_visible(False)
fig.suptitle("Final: A fixed / B adaptive (proposal) / C two-way / C+gate. θ at 0.5 FA/min on clean val; mean ± sd over 5 seeds × Vth0 ∈ {1024, 2048}")
fig.savefig(os.path.join(out, "fig_final_headline.png"), dpi=120)
# robustness figure
fams = [("retention", "fraction of events kept", True), ("noise", "noise (events / px / s)", False),
        ("burst", "fraction of time blacked out (100 ms)", False)]
fig, axs = plt.subplots(2, 3, figsize=(15, 7), constrained_layout=True)
for j, (fam, xl, inv) in enumerate(fams):
    cs = [c for c in ORDER if (s[s.cond == c].family.iloc[0] == fam and not np.isnan(s[s.cond == c].level.iloc[0]))]
    xs = [0.0 if fam != "retention" else 1.0] + [s[s.cond == c].level.iloc[0] for c in cs]; cs = ["clean"] + cs
    for i, tb in enumerate((f1, fa)):
        for m in M:
            axs[i, j].plot(xs, [tb.loc[c, m] for c in cs], "o-", color=COL[m], label=m, lw=1.6, ms=4)
        axs[i, j].set_xlabel(xl); axs[i, j].spines[["top", "right"]].set_visible(False)
        if inv: axs[i, j].invert_xaxis()
    axs[0, j].set_ylim(0, 1)
axs[0, 0].set_ylabel("timely F1"); axs[1, 0].set_ylabel("false alarms / min"); axs[0, 0].legend(frameon=False)
fig.suptitle("Final robustness sweeps (θ at 0.5 FA/min on clean val; mean over 5 seeds × 2 Vth0)")
fig.savefig(os.path.join(out, "fig_final_robustness.png"), dpi=120)

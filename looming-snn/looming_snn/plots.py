import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

CA, CB = "#4C6A92", "#D1773B"
ORDER = [("default", "normal"), ("density", "low"), ("density", "high"),
         ("noise", "medium"), ("noise", "high"),
         ("speed", "slow"), ("speed", "medium"), ("speed", "fast")]


def make_plots(out, d, label=""):
    df = pd.read_csv(os.path.join(out, "results.csv"))
    tag = f" [{label}]" if label else ""
    xt = [f"{c}\n{l}" for c, l in ORDER]
    fig, axs = plt.subplots(2, 2, figsize=(13, 7.5), constrained_layout=True)
    for ax, (col, ttl) in zip(axs.flat, [("f1", "F1 (higher is better)"),
                                         ("far", "False-alarm rate (lower is better)"),
                                         ("warn_ms_median", "Median warning time, ms (higher is better)"),
                                         ("spikes_per_seq", "Spikes per sequence")]):
        for k, (m, c) in enumerate([("A", CA), ("B", CB)]):
            v = [df[(df.cond == cn) & (df.level == lv) & (df.model == m)][col].values[0] for cn, lv in ORDER]
            ax.bar(np.arange(len(ORDER)) + (k - 0.5) * 0.38, v, 0.38, color=c,
                   label="A: fixed threshold" if m == "A" else "B: adaptive threshold")
        ax.set_xticks(range(len(ORDER))); ax.set_xticklabels(xt, fontsize=8)
        ax.set_title(ttl, fontsize=10); ax.spines[["top", "right"]].set_visible(False)
    axs[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Model A vs Model B on test split" + tag)
    fig.savefig(os.path.join(out, "fig_conditions.png"), dpi=130); plt.close(fig)

    # alpha sweep
    res = json.load(open(os.path.join(out, "results.json")))
    alphas = sorted(float(a) for a in res["sweep"])
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    for cn, lv, ls in [("default", "normal", "-"), ("density", "high", "--"), ("noise", "high", ":"), ("density", "low", "-.")]:
        sub = df[(df.cond == cn) & (df.level == lv)]
        f1 = [sub[sub.model == f"sweep_a{a}"].f1.values[0] for a in alphas]
        far = [sub[sub.model == f"sweep_a{a}"].far.values[0] for a in alphas]
        sp = [sub[sub.model == f"sweep_a{a}"].spikes_per_seq.values[0] for a in alphas]
        for ax, v in zip(axs, (f1, far, sp)):
            ax.plot(range(len(alphas)), v, ls, marker="o", color="k", label=f"{cn}/{lv}")
    for ax, t in zip(axs, ("F1", "False-alarm rate", "Spikes / seq")):
        ax.set_xticks(range(len(alphas))); ax.set_xticklabels([f"{a:g}" for a in alphas])
        ax.set_xlabel("alpha / Vth0  (0 = Model A)"); ax.set_title(t, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Adaptation-strength sweep (theta retuned on val per alpha)" + tag)
    fig.savefig(os.path.join(out, "fig_alpha_sweep.png"), dpi=130); plt.close(fig)

    # regional responses (qualitative)
    tA = np.load(os.path.join(out, "traces_A.npz")); tB = np.load(os.path.join(out, "traces_B.npz"))
    idx = tA["idx"]; ct = d["coll_type"][idx]; dt = float(d["dt_ms"])
    pick = []
    for c in ("cars", "pedestrian", "none_with_traffic", "none_with_crossing", "none"):
        w = np.where(np.char.startswith(ct.astype(str), c))[0]
        if len(w): pick.append(w[0])
    fig, axs = plt.subplots(len(pick), 2, figsize=(12, 2.3 * len(pick)), constrained_layout=True, squeeze=False)
    cols = ["#3B7D5B", "#7A4E9C", "#B8860B"]
    for r, i in enumerate(pick):
        for c, (tr, nm) in enumerate([(tA, "A fixed"), (tB, "B adaptive")]):
            ax = axs[r, c]; rr = tr["region_rate"][i]; t = np.arange(rr.shape[0]) * dt
            for k, lab in enumerate(["left", "center", "right"][:rr.shape[1]]):
                ax.plot(t, rr[:, k], color=cols[k], lw=1, label=lab)
            ax.axhline(float(tr["theta"]), color="k", lw=0.8, ls="--")
            te_ = d["t_end"][idx[i]]
            if d["label"][idx[i]]: ax.axvline(te_, color="r", lw=0.8)
            ax.set_xlim(0, te_); ax.set_title(f"{nm} | {ct[i]}", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
    axs[0, 0].legend(frameon=False, fontsize=7, ncol=3)
    fig.suptitle("Region rates over time (dashed = decision threshold, red = collision)" + tag)
    fig.savefig(os.path.join(out, "fig_regions.png"), dpi=120); plt.close(fig)

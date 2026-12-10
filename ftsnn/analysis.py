"""Phase 7: metrics (proposal Section 10) and figures.

    python -m ftsnn.analysis runs/shd/neuron_loss

Writes summary.md, summary.csv, per_level.csv and figures/*.png next to the results.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAMES = {"A": "A: no adaptation", "B": "B: threshold", "C": "C: synaptic scaling",
         "D": "D: threshold + scaling", "FT": "Fine-tune (labels, upper bound)"}
# Validated categorical palette, fixed order; markers/line styles add a
# non-color channel so conditions never rely on hue alone.
COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "FT": "#ee7fac"}
MARKERS = {"A": "o", "B": "s", "C": "^", "D": "D", "FT": "v"}
STYLES = {"A": "-", "B": "--", "C": "-.", "D": "-", "FT": ":"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

MIN_ACC_DROP = 0.02   # gap undefined when baseline lost < 2 accuracy points
MIN_RATE_ERR = 0.05   # ... or baseline rate error < 5%
FLOOR_TOL = 0.05      # recovery: running H2 error back within 0.05 of healthy floor


def load(path):
    with open(os.path.join(path, "results.jsonl")) as f:
        return [json.loads(l) for l in f if l.strip()]


def crossing(ps, ys, level):
    """First damage level where y drops below `level`, linearly interpolated.
    Returns >max(p) marker (inf) if never crossed."""
    for i in range(len(ps)):
        if ys[i] < level:
            if i == 0:
                return ps[0]
            p0, p1, y0, y1 = ps[i - 1], ps[i], ys[i - 1], ys[i]
            return p0 + (y0 - level) / (y0 - y1) * (p1 - p0)
    return math.inf


def gap_terms(r, base, A0):
    """Eq. 10 pieces: fraction of rate error and of lost accuracy recovered vs A."""
    if (A0 - base["acc"]) < MIN_ACC_DROP or base["e_rate"] < MIN_RATE_ERR:
        return math.nan, math.nan, math.nan
    rate_frac = 1 - r["e_rate"] / base["e_rate"]
    acc_frac = (r["acc"] - base["acc"]) / (A0 - base["acc"])
    return rate_frac, acc_frac, rate_frac - acc_frac


def ms(v):
    v = np.asarray([x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))],
                   dtype=float)
    if len(v) == 0:
        return math.nan, math.nan, 0
    fin = v[np.isfinite(v)]
    if len(fin) < len(v):           # some seeds never crossed -> report as ">"
        return math.inf, math.nan, len(v)
    return float(v.mean()), float(v.std()), len(v)


def fmt(m, s, pct=False):
    if math.isinf(m):
        return "> max level"
    if math.isnan(m):
        return "n/a"
    if pct:
        return f"{100*m:.1f} ± {100*s:.1f}%"
    return f"{m:.3f} ± {s:.3f}"


def analyze(path, trace_p=0.5):
    rows = load(path)
    A0 = rows[0]["A0"]
    conds = [c for c in ["A", "B", "C", "D", "FT"] if any(r["condition"] == c for r in rows)]
    levels = sorted({r["p"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    idx = {(r["seed"], r["condition"], r["p"]): r for r in rows}

    for r in rows:
        base = idx.get((r["seed"], "A", r["p"]))
        rf, af, g = gap_terms(r, base, A0) if base and r["condition"] != "A" else (math.nan,) * 3
        r.update(rate_frac=rf, acc_frac=af, gap=g)

    # ---- recovery time from traces, relative to the healthy noise floor.
    # The running estimate r_hat (EMA over ~1 sample, batch of 128) has an
    # irreducible relative error vs r* even in the intact net (~0.15-0.2), so a
    # fixed +/-10% band is never reached. Floor = mean running error of the
    # unadapted net at p=0 for that seed; recovered = back within FLOOR_TOL of it.
    tf = os.path.join(path, "traces.json")
    if os.path.exists(tf):
        with open(tf) as f:
            TJ = json.load(f)
        every = TJ["trace_every"]
        for r in rows:
            r["recovery_time"] = None
            base = TJ["traces"].get(f"{r['seed']}|A|0.0")
            tr = TJ["traces"].get(f"{r['seed']}|{r['condition']}|{r['p']}")
            if not base or not tr:
                continue
            floor = float(np.mean(base))
            r["noise_floor"] = floor
            k = int(np.argmax(tr))
            if tr[k] <= floor + FLOOR_TOL:
                r["recovery_time"] = 0
                continue
            for i in range(k, len(tr)):
                if tr[i] <= floor + FLOOR_TOL:
                    r["recovery_time"] = (i - k) * every
                    break

    # ---- per-seed scalar metrics
    per = defaultdict(lambda: defaultdict(list))
    for c in conds:
        for s in seeds:
            ys = [idx[(s, c, p)]["anorm"] for p in levels if (s, c, p) in idx]
            if len(ys) != len(levels):
                continue
            per[c]["p90"].append(crossing(levels, ys, 0.9))
            per[c]["p50"].append(crossing(levels, ys, 0.5))
            per[c]["audc"].append(float(np.mean(ys)))
            per[c]["cost"].append(idx[(s, c, 0.0)]["acc"] - A0 if (s, c, 0.0) in idx else None)
            hi = [p for p in levels if p >= 0.3]
            per[c]["gap"].append(np.nanmean([idx[(s, c, p)]["gap"] for p in hi])
                                 if c != "A" else math.nan)

    # ---- tables
    lines = [f"# Results: {os.path.basename(os.path.abspath(path))}", "",
             f"Healthy test accuracy A0 = {A0:.4f}; seeds = {seeds}; levels = {levels}", "",
             "| Condition | p90 | p50 | AUDC | Healthy cost (ΔA0) | Mean gap G (p ≥ 30%) |",
             "|---|---|---|---|---|---|"]
    csv_rows = []
    for c in conds:
        d = per[c]
        p90, p50, au, co, gp = (ms(d[k]) for k in ["p90", "p50", "audc", "cost", "gap"])
        lines.append(f"| {NAMES[c]} | {fmt(*p90[:2], pct=True)} | {fmt(*p50[:2], pct=True)} | "
                     f"{fmt(*au[:2])} | {fmt(*co[:2])} | {fmt(*gp[:2])} |")
        csv_rows.append(dict(condition=c, p90_mean=p90[0], p90_std=p90[1], p50_mean=p50[0],
                             p50_std=p50[1], audc_mean=au[0], audc_std=au[1],
                             healthy_cost_mean=co[0], gap_mean=gp[0], gap_std=gp[1]))
    lines += ["", "## Per damage level (mean ± std over seeds)", "",
              "| Condition | p | A_norm | E_rate (H2) | Rate recovered | Accuracy recovered | Gap G | "
              "Recovery steps | Spikes/sample |", "|---|---|---|---|---|---|---|---|---|"]
    lvl_rows = []
    for c in conds:
        for p in levels:
            rs = [idx[(s, c, p)] for s in seeds if (s, c, p) in idx]
            agg = {k: ms([r[k] for r in rs]) for k in
                   ["anorm", "e_rate", "rate_frac", "acc_frac", "gap", "spikes"]}
            rt = [r["recovery_time"] for r in rs]
            rt_s = (f"{np.mean([t for t in rt if t is not None]):.0f} "
                    f"({sum(t is not None for t in rt)}/{len(rt)} reached)")
            lines.append(f"| {c} | {p:.0%} | {fmt(*agg['anorm'][:2])} | {fmt(*agg['e_rate'][:2])} | "
                         f"{fmt(*agg['rate_frac'][:2])} | {fmt(*agg['acc_frac'][:2])} | "
                         f"{fmt(*agg['gap'][:2])} | {rt_s if any(t is not None for t in rt) else 'not reached'} | "
                         f"{agg['spikes'][0]:.0f} |")
            lvl_rows.append(dict(condition=c, p=p, **{f"{k}_mean": v[0] for k, v in agg.items()},
                                 **{f"{k}_std": v[1] for k, v in agg.items()}))
    lines += ["", "Recovery steps: from the post-lesion peak of the running H2 rate error until it is within "
              f"{FLOOR_TOL} of the healthy noise floor (resolution 10 steps). Notes: p90/p50 = damage at which A_norm first drops below 0.9 / 0.5 "
              "(linear interpolation; '> max level' if any seed never crossed). "
              "Gap G (Eq. 10) is undefined where condition A lost < "
              f"{MIN_ACC_DROP:.0%} accuracy or had < {MIN_RATE_ERR:.0%} rate error. "
              "Positive G = firing rates recovered more than function did."]
    with open(os.path.join(path, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    for name, data in (("summary.csv", csv_rows), ("per_level.csv", lvl_rows)):
        with open(os.path.join(path, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    plots(path, rows, idx, conds, levels, seeds, A0, trace_p)
    print("\n".join(lines))


def _style(ax, xlabel, ylabel, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2)


def _curve(ax, idx, conds, levels, seeds, key, pct_x=True):
    for c in conds:
        M, S = [], []
        for p in levels:
            v = [idx[(s, c, p)][key] for s in seeds if (s, c, p) in idx]
            v = [x for x in v if x is not None and not math.isnan(x)]
            M.append(np.mean(v) if v else np.nan)
            S.append(np.std(v) if v else np.nan)
        M, S = np.array(M), np.array(S)
        x = np.array(levels) * (100 if pct_x else 1)
        ax.fill_between(x, M - S, M + S, color=COLORS[c], alpha=0.15, lw=0)
        ax.plot(x, M, STYLES[c], color=COLORS[c], lw=2, marker=MARKERS[c], ms=6,
                mec="white", mew=1.2, label=NAMES[c])


def plots(path, rows, idx, conds, levels, seeds, A0, trace_p=0.5):
    fd = os.path.join(path, "figures")
    os.makedirs(fd, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})

    # 1. degradation curves
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _curve(ax, idx, conds, levels, seeds, "anorm")
    for y in (0.9, 0.5):
        ax.axhline(y, color=INK2, lw=1, ls=":")
        ax.text(levels[0] * 100, y + 0.012, f"{y:.0%} of A0", color=INK2, ha="left",
                va="bottom", fontsize=9)
    ax.set_ylim(0, 1.1)
    _style(ax, "Neurons removed from H1 (%)", "Normalized accuracy A(p)/A0",
           f"Degradation under progressive damage (A0 = {A0:.1%}, mean ± SD, n={len(seeds)})")
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 0.12))
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "degradation.png"), dpi=160)
    plt.close(fig)

    # 2. firing-rate error
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _curve(ax, idx, conds, levels, seeds, "e_rate")
    _style(ax, "Neurons removed from H1 (%)", "Mean relative rate error, H2 (Eq. 9)",
           "Firing-rate recovery")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "rate_error.png"), dpi=160)
    plt.close(fig)

    # 3. activity-function plane: rate recovered vs accuracy recovered
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    ax.plot([-0.2, 1.05], [-0.2, 1.05], color=INK2, lw=1, ls=":")
    ax.text(0.15, 0.19, "activity = function", rotation=45, color=INK2, fontsize=8,
            ha="center", va="bottom")
    for c in conds:
        if c == "A":
            continue
        pts = []
        for p in levels:
            rs = [idx[(s, c, p)] for s in seeds if (s, c, p) in idx]
            x = [r["rate_frac"] for r in rs if not math.isnan(r["rate_frac"])]
            y = [r["acc_frac"] for r in rs if not math.isnan(r["acc_frac"])]
            if x and y:
                pts.append((np.mean(x), np.mean(y), p))
        if not pts:
            continue
        xs, ys, ps = zip(*pts)
        ax.plot(xs, ys, STYLES[c], color=COLORS[c], lw=1.5, alpha=0.6)
        ax.scatter(xs, ys, s=[30 + 120 * p for p in ps], marker=MARKERS[c], color=COLORS[c],
                   edgecolor="white", linewidth=1.2, zorder=3, label=NAMES[c])
    _style(ax, "Fraction of rate error recovered (vs A)",
           "Fraction of lost accuracy recovered (vs A)",
           "Does restoring activity restore function?")
    ax.text(0.02, 0.02, "marker size = damage level; below diagonal = positive gap G",
            transform=ax.transAxes, fontsize=8, color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "activity_function.png"), dpi=160)
    plt.close(fig)

    # 4. recovery traces at the level nearest 50%
    tf = os.path.join(path, "traces.json")
    if os.path.exists(tf):
        with open(tf) as f:
            T = json.load(f)
        every = T["trace_every"]
        p = min(levels, key=lambda q: abs(q - trace_p))
        fig, ax = plt.subplots(figsize=(7, 4))
        for c in [c for c in conds if c != "FT"]:
            tr = [T["traces"].get(f"{s}|{c}|{p}") for s in seeds]
            tr = [t for t in tr if t]
            if not tr:
                continue
            n = min(len(t) for t in tr)
            m = np.mean([t[:n] for t in tr], axis=0)
            ax.plot(np.arange(n) * every, m, STYLES[c], color=COLORS[c], lw=2, label=NAMES[c])
        fl = np.mean([np.mean(T["traces"][f"{s}|A|0.0"]) for s in seeds
                      if f"{s}|A|0.0" in T["traces"]])
        ax.axhline(fl, color=INK2, lw=1, ls=":")
        ax.text(1, fl + 0.005, "healthy noise floor", color=INK2, fontsize=9, va="bottom",
                ha="right", transform=ax.get_yaxis_transform())
        ax.set_ylim(0, None)
        _style(ax, "Simulation steps in recovery window (after 1-sample warm-up)", "Rate error, H2 (r̂ vs r*, 1-sample avg)",
               f"Recovery after the {p:.0%} damage stage")
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(fd, "recovery_trace.png"), dpi=160)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="experiment output dir (contains results.jsonl)")
    ap.add_argument("--trace-p", type=float, default=0.5, help="damage level for the recovery-trace figure")
    a = ap.parse_args(argv)
    analyze(a.path, a.trace_p)


if __name__ == "__main__":
    main()

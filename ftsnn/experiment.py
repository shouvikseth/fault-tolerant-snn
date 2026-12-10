"""Phases 3-6: progressive damage x {A,B,C,D} x seeds.

For each seed and condition, a fresh copy of the trained network goes through
the damage levels in order. At each level: apply the (nested) mask, run the
recovery window on unlabeled training data (condition A runs the same window
with the rules switched off, so its r_hat trace is comparable), freeze, and
evaluate on the SHD test set. Homeostatic state (thresholds, gains, r_hat)
carries over between levels -- the injury and the adaptation both accumulate.

    python -m ftsnn.experiment --run runs/shd --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .damage import DEFAULT_LEVELS, NestedDamage
from .data import SpikeDataset
from .homeostasis import (RULES, Homeostasis, HomeostasisConfig, measure_rates,
                          relative_rate_error, run_recovery)
from .model import SNN
from .train import evaluate, pick_device


def smooth(trace, window):
    """Causal moving average over `window` steps (one sample presentation), so
    within-utterance rate fluctuations don't count as recovery or relapse."""
    if window <= 1 or len(trace) < window:
        return list(trace)
    c = np.cumsum(np.insert(np.asarray(trace, dtype=float), 0, 0.0))
    return list((c[window:] - c[:-window]) / window)


def recovery_time(trace, tol=0.10, window=1):
    """Steps from the post-damage peak of the running H2 rate error until it is
    back within +/-tol of target. 0 if it never left the band; None if it did
    not get back within the window. (Measured from the peak because r_hat is
    carried over between stages, so the error builds up over the first ~1/(1-lam)
    steps after each new lesion rather than jumping instantly.)"""
    trace = smooth(trace, window)
    if not trace:
        return None
    k = int(max(range(len(trace)), key=lambda i: trace[i]))
    if trace[k] <= tol:
        return 0
    for i in range(k, len(trace)):
        if trace[i] <= tol:
            return i - k
    return None


def finetune(model, ds, n_batches, batch_size, lr, gen, device):
    """Optional upper bound: label-based backprop fine-tuning of the damaged net."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    it = ds.batches(batch_size, shuffle=True, generator=gen, device=device)
    for _ in range(n_batches):
        try:
            x, y = next(it)
        except StopIteration:
            it = ds.batches(batch_size, shuffle=True, generator=gen, device=device)
            x, y = next(it)
        logits, _ = model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()


def run(a):
    device = pick_device(a.device)
    base, extra = SNN.load(os.path.join(a.run, "model.pt"))
    dc = extra["data_cfg"]
    tr = SpikeDataset(os.path.join(a.data, "shd_train.h5"), dc["nb_steps"], dc["max_time"])
    te = SpikeDataset(os.path.join(a.data, "shd_test.h5"), dc["nb_steps"], dc["max_time"])
    A0 = extra["A0"]
    rstar = {k: v.to(device) for k, v in extra["rstar"].items()}
    hc = HomeostasisConfig(eta_th=a.eta_th, eta_w=a.eta_w, lam=a.lam,
                           layers=tuple(a.adapt_layers))
    probe = torch.randperm(len(tr), generator=torch.Generator().manual_seed(1234))[:a.probe]
    test_idx = None if a.test_subset is None else list(range(min(a.test_subset, len(te))))
    out_dir = os.path.join(a.run, a.tag)
    os.makedirs(out_dir, exist_ok=True)
    rec_f = open(os.path.join(out_dir, "results.jsonl"), "w")
    traces = {}
    conds = list(a.conditions) + (["FT"] if a.finetune else [])
    print(f"device={device} A0={A0:.4f} damage={a.damage} conditions={conds} "
          f"levels={a.levels}", flush=True)

    for seed in a.seeds:
        dmg = NestedDamage(base, a.damage, seed)
        for cond in conds:
            t0 = time.time()
            model = copy.deepcopy(base).to(device).eval()
            rule = RULES.get(cond, RULES["A"])
            homeo = Homeostasis(model, rstar, hc, rule["threshold"], rule["scaling"])
            gen = torch.Generator().manual_seed(10_000 + seed)  # same recovery data
            for p in a.levels:
                dmg.apply(model, p)
                start = homeo.steps
                if cond == "FT":
                    if p > 0:
                        finetune(model, tr, a.ft_batches, a.batch_size, a.ft_lr, gen, device)
                    run_recovery(model, homeo, tr, 1, a.batch_size, gen, device)
                else:
                    run_recovery(model, homeo, tr, a.recovery_batches, a.batch_size,
                                 gen, device)
                trace = homeo.trace[start:]
                acc, spk = evaluate(model, te, a.batch_size, device, test_idx)
                rates = measure_rates(model, tr, probe, a.batch_size, device)
                e_h2 = relative_rate_error(rates["h2"].to(device), rstar["h2"],
                                           homeo.eligible("h2"))
                e_h1 = relative_rate_error(rates["h1"].to(device), rstar["h1"],
                                           homeo.eligible("h1"))
                r = dict(seed=seed, condition=cond, p=p, acc=acc, A0=A0,
                         anorm=acc / A0, e_rate=e_h2, e_rate_h1=e_h1,
                         spikes=spk, recovery_time=recovery_time(trace, window=dc["nb_steps"]),
                         peak_rate_err=max(trace) if trace else None,
                         window_steps=len(trace),
                         vth_h2=float(model.l2.vth.mean()), gain_h2=float(model.l2.gain.mean()),
                         vth_h1=float(model.l1.vth.mean()), gain_h1=float(model.l1.gain.mean()))
                rec_f.write(json.dumps(r) + "\n")
                rec_f.flush()
                traces[f"{seed}|{cond}|{p}"] = smooth(trace, dc["nb_steps"])[::a.trace_every]
            print(f"seed {seed} cond {cond}: " +
                  " ".join(f"{q:.0%}" for q in a.levels) + " done "
                  f"({time.time()-t0:.0f}s)", flush=True)
    rec_f.close()
    with open(os.path.join(out_dir, "traces.json"), "w") as f:
        json.dump(dict(trace_every=a.trace_every, traces=traces), f)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(a), f, indent=1)
    print(f"wrote {out_dir}")
    return out_dir


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="dir containing model.pt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", default="neuron_loss", help="output subdir name")
    ap.add_argument("--damage", choices=["neuron", "synapse"], default="neuron")
    ap.add_argument("--levels", type=float, nargs="+", default=DEFAULT_LEVELS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--conditions", nargs="*", default=["A", "B", "C", "D"])
    ap.add_argument("--eta-th", type=float, default=0.1)
    ap.add_argument("--eta-w", type=float, default=2e-3)
    ap.add_argument("--lam", type=float, default=0.99)
    ap.add_argument("--adapt-layers", nargs="+", default=["h1", "h2"])
    ap.add_argument("--recovery-batches", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--probe", type=int, default=512, help="train samples for rate probe")
    ap.add_argument("--test-subset", type=int, default=None)
    ap.add_argument("--finetune", action="store_true", help="add label-based FT upper bound")
    ap.add_argument("--ft-batches", type=int, default=60)
    ap.add_argument("--ft-lr", type=float, default=1e-3)
    ap.add_argument("--trace-every", type=int, default=10)
    ap.add_argument("--device", default="auto")
    return ap


def main(argv=None):
    run(parser().parse_args(argv))


if __name__ == "__main__":
    main()

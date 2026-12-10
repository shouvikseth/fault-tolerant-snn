"""Phase 1-2: train the healthy SNN, then record A0 and per-neuron targets r*.

    python -m ftsnn.train --data data/shd --out runs/shd
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from .data import SpikeDataset
from .homeostasis import measure_rates
from .model import SNN


def pick_device(name: str):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, ds, batch_size, device, indices=None):
    model.eval()
    correct, n, spikes = 0, 0, 0.0
    for x, y in ds.batches(batch_size, indices=indices, device=device):
        logits, c = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        spikes += (c["h1"].sum() + c["h2"].sum()).item()
        n += len(y)
    return correct / n, spikes / n


def train_epoch(model, ds, opt, batch_size, device, gen, reg=0.0, max_batches=None):
    model.train()
    tot, n = 0.0, 0
    for k, (x, y) in enumerate(ds.batches(batch_size, shuffle=True, generator=gen,
                                          device=device)):
        if max_batches and k >= max_batches:
            break
        logits, c = model(x)
        loss = F.cross_entropy(logits, y)
        if reg > 0:  # mild penalty on mean firing to keep activity sparse
            T = x.shape[1]
            loss = loss + reg * sum(((c[k] / T) ** 2).mean() for k in c)
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item() * len(y)
        n += len(y)
    return tot / n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with shd_train.h5, shd_test.h5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--h1", type=int, default=256)
    ap.add_argument("--h2", type=int, default=128)
    ap.add_argument("--nb-steps", type=int, default=100)
    ap.add_argument("--max-time", type=float, default=1.0)
    ap.add_argument("--tau-mem", type=float, default=20e-3)
    ap.add_argument("--tau-syn", type=float, default=5e-3)
    ap.add_argument("--weight-scale", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reg", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-batches", type=int, default=None, help="debug: cap batches/epoch")
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    device = pick_device(a.device)
    os.makedirs(a.out, exist_ok=True)
    tr = SpikeDataset(os.path.join(a.data, "shd_train.h5"), a.nb_steps, a.max_time)
    te = SpikeDataset(os.path.join(a.data, "shd_test.h5"), a.nb_steps, a.max_time)
    print(f"device={device} train={len(tr)} test={len(te)}")

    model = SNN(h1=a.h1, h2=a.h2, dt=a.max_time / a.nb_steps, tau_mem=a.tau_mem,
                tau_syn=a.tau_syn, weight_scale=a.weight_scale).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    gen = torch.Generator().manual_seed(a.seed)
    log = []
    for ep in range(a.epochs):
        t0 = time.time()
        loss = train_epoch(model, tr, opt, a.batch_size, device, gen, a.reg, a.max_batches)
        sched.step()
        acc, spk = evaluate(model, te, a.batch_size, device)
        log.append(dict(epoch=ep, loss=loss, test_acc=acc, spikes=spk))
        print(f"ep {ep:3d} loss {loss:.3f} test {acc:.3f} spikes/sample {spk:.0f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    # Healthy reference (proposal Section 7.2): A0 on test, r* on training data.
    A0, spk0 = evaluate(model, te, a.batch_size, device)
    rstar = measure_rates(model, tr, None, a.batch_size, device)
    for k, r in rstar.items():
        act = (r >= 1e-3).float().mean().item()
        print(f"{k}: mean r*={r.mean():.4f} spikes/step, active={act:.0%}")
    extra = dict(A0=A0, spikes0=spk0, rstar={k: v for k, v in rstar.items()},
                 data_cfg=dict(nb_steps=a.nb_steps, max_time=a.max_time), args=vars(a))
    model.save(os.path.join(a.out, "model.pt"), extra)
    with open(os.path.join(a.out, "train_log.json"), "w") as f:
        json.dump(dict(log=log, A0=A0), f, indent=1)
    print(f"A0 = {A0:.4f}; saved {a.out}/model.pt")


if __name__ == "__main__":
    main()

"""v2 study: 5-fold networks, validation tuning, extended recovery rules.

Design (fixes the v1 evaluation problems):
  * FSDD's 3,000 recordings in one file; 5 folds by take (fold k tests takes
    10k..10k+9, 600 recordings), so every recording is a test sample once and
    there are 5 independently trained networks (different data and init).
  * Each fold holds out 5 further takes (300 recordings) as a validation set.
    All hyper-parameters (eta, ridge, lr) are chosen on validation with
    damage seeds 100+; the test set is touched once, with damage seeds 0-4.
  * Every method sees the same damage masks and recovery data (paired design).

    python -m ftsnn.study build   --recordings .../recordings --out data/fsdd_all.h5
    python -m ftsnn.study train   --data data/fsdd_all.h5 --out runs/v2 --fold 0 [--dropout 0.3]
    python -m ftsnn.study run     --data data/fsdd_all.h5 --net runs/v2/std_f0 --split test ...
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from .damage import DEFAULT_LEVELS, NestedDamage
from .data import SpikeDataset
from .experiment import finetune
from .homeostasis import (RULES, Homeostasis, HomeostasisConfig, measure_rates,
                          relative_rate_error, run_recovery)
from .model import SNN
from . import rules2

N_FOLDS = 5


# ---------------------------------------------------------------- data/folds
def build(recordings, out, seed=0):
    from .fsdd import encode
    rng = np.random.default_rng(seed)
    files = sorted(f for f in os.listdir(recordings) if f.endswith(".wav"))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with h5py.File(out, "w") as h:
        g = h.create_group("spikes")
        dt = g.create_dataset("times", (len(files),), dtype=h5py.vlen_dtype(np.float32))
        du = g.create_dataset("units", (len(files),), dtype=h5py.vlen_dtype(np.uint16))
        labels, takes, spk = [], [], []
        for i, f in enumerate(files):
            d, s, t = f[:-4].split("_")
            dt[i], du[i] = encode(os.path.join(recordings, f), rng)
            labels.append(int(d)); takes.append(int(t)); spk.append(s)
        h.create_dataset("labels", data=np.array(labels, dtype=np.uint8))
        e = h.create_group("extra")
        e.create_dataset("take", data=np.array(takes, dtype=np.int16))
        e.create_dataset("speaker", data=np.array(spk, dtype="S"))
    print(f"wrote {out}: {len(files)} recordings")


# SHD: one validation speaker per fold, held out from the official train set
# (the official test set has mostly unseen speakers, so a speaker-held-out
# validation set mirrors it). Test = the official SHD test set, shared by all
# five networks.
SHD_VAL_SPEAKERS = [0, 1, 2, 7, 9]


def build_shd(train_h5, test_h5, out):
    """Merge official shd_train.h5 + shd_test.h5 into one file with extra/split."""
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    T, U, L, S, SP = [], [], [], [], []
    for k, path in enumerate([train_h5, test_h5]):
        with h5py.File(path, "r") as h:
            T += list(h["spikes"]["times"][:]); U += list(h["spikes"]["units"][:])
            L.append(h["labels"][:]); n = len(h["labels"])
            SP.append(h["extra"]["speaker"][:]); S.append(np.full(n, k, dtype=np.int8))
    with h5py.File(out, "w") as h:
        g = h.create_group("spikes")
        dt = g.create_dataset("times", (len(T),), dtype=h5py.vlen_dtype(np.float32))
        du = g.create_dataset("units", (len(T),), dtype=h5py.vlen_dtype(np.uint16))
        for i, (t, u) in enumerate(zip(T, U)):
            dt[i] = np.asarray(t, np.float32); du[i] = np.asarray(u, np.uint16)
        h.create_dataset("labels", data=np.concatenate(L).astype(np.uint8))
        e = h.create_group("extra")
        e.create_dataset("split", data=np.concatenate(S))
        e.create_dataset("speaker", data=np.concatenate(SP).astype(np.int16))
    print(f"wrote {out}: {len(T)} samples")


def fold_indices(path, fold):
    with h5py.File(path, "r") as h:
        if "split" in h["extra"]:                      # SHD
            split = h["extra"]["split"][:]; spk = h["extra"]["speaker"][:]
            test = np.where(split == 1)[0]
            val = np.where((split == 0) & (spk == SHD_VAL_SPEAKERS[fold]))[0]
            train = np.where((split == 0) & (spk != SHD_VAL_SPEAKERS[fold]))[0]
            return dict(train=train.tolist(), val=val.tolist(), test=test.tolist())
        take = h["extra"]["take"][:]
    blk = take // 10
    test = np.where(blk == fold)[0]
    vb = (fold + 1) % N_FOLDS
    val = np.where((blk == vb) & (take % 10 < 5))[0]
    train = np.setdiff1d(np.arange(len(take)), np.concatenate([test, val]))
    return dict(train=train.tolist(), val=val.tolist(), test=test.tolist())


# ------------------------------------------------------------------- helpers
@torch.no_grad()
def evaluate(model, ds, idx, batch_size, device):
    model.eval()
    correct = []
    for x, y in ds.batches(batch_size, indices=idx, device=device):
        logits, _ = model(x)
        correct.append((logits.argmax(1) == y).cpu())
    c = torch.cat(correct)
    return float(c.float().mean()), "".join("1" if v else "0" for v in c.tolist())


@torch.no_grad()
def h2_counts(model, ds, idx, batch_size, device):
    out = []
    for x, _ in ds.batches(batch_size, indices=idx, device=device):
        _, c = model(x)
        out.append(c["h2"].cpu())
    return torch.cat(out)


# --------------------------------------------------------------------- train
def train(a):
    torch.manual_seed(a.seed + 1000 * a.fold)
    device = torch.device(a.device)
    ds = SpikeDataset(a.data)
    fi = fold_indices(a.data, a.fold)
    name = f"{'drop' if a.dropout > 0 else 'std'}_f{a.fold}"
    out = os.path.join(a.out, name)
    os.makedirs(out, exist_ok=True)
    model = SNN(h1=a.h1, h2=a.h2, h1_dropout=a.dropout, tau_mem=a.tau_mem, tau_syn=a.tau_syn).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    gen = torch.Generator().manual_seed(a.seed + 1000 * a.fold)
    log = []
    ck = os.path.join(out, "ckpt.pt")              # per-epoch resume point
    start = 0
    if os.path.exists(ck):
        st_ = torch.load(ck, weights_only=False)
        model.load_state_dict(st_["model"]); opt.load_state_dict(st_["opt"])
        sched.load_state_dict(st_["sched"]); gen.set_state(st_["gen"])
        torch.set_rng_state(st_["rng"]); log = st_["log"]; start = st_["epoch"] + 1
        print(f"{name}: resuming at epoch {start}", flush=True)
    for ep in range(start, a.epochs):
        model.train()
        t0 = time.time()
        for x, y in ds.batches(a.batch_size, shuffle=True, generator=gen,
                               indices=fi["train"], device=device):
            logits, c = model(x)
            T = x.shape[1]
            loss = F.cross_entropy(logits, y) + a.reg * sum(((c[k] / T) ** 2).mean() for k in c)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        va, _ = evaluate(model, ds, fi["val"], a.batch_size, device)
        log.append(dict(epoch=ep, val_acc=va))
        print(f"{name} ep {ep} val {va:.3f} ({time.time()-t0:.0f}s)", flush=True)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        gen=gen.get_state(), rng=torch.get_rng_state(), log=log, epoch=ep), ck + ".tmp")
        os.replace(ck + ".tmp", ck)
    model.eval()
    A0_val, _ = evaluate(model, ds, fi["val"], a.batch_size, device)
    A0_test, _ = evaluate(model, ds, fi["test"], a.batch_size, device)
    rstar = measure_rates(model, ds, fi["train"], a.batch_size, device)
    calib = torch.randperm(len(fi["train"]), generator=torch.Generator().manual_seed(7))[:512]
    calib = [fi["train"][i] for i in calib.tolist()]
    st = rules2.healthy_stats(model, ds, calib, a.batch_size, device)
    model.save(os.path.join(out, "model.pt"),
               dict(A0_val=A0_val, A0_test=A0_test, rstar=rstar, fold=a.fold,
                    dropout=a.dropout, calib=calib, stats=st))
    json.dump(dict(log=log, A0_val=A0_val, A0_test=A0_test), open(os.path.join(out, "train_log.json"), "w"))
    print(f"{name}: A0 val {A0_val:.3f} test {A0_test:.3f}", flush=True)


# ----------------------------------------------------------------------- run
LABEL_FREE = ["A", "B", "C", "D", "R", "M", "E", "EM", "F"]


def run_condition(base, extra, ds, fi, cond, damage, seed, levels, hp, split, device,
                  batch_size=128):
    """One network x damage seed x condition across the nested damage levels."""
    eval_idx = fi[split]
    A0 = extra["A0_" + split]
    rstar = {k: v.to(device) for k, v in extra["rstar"].items()}
    st = extra["stats"]
    probe = extra["calib"][:256]
    ref_counts = st["counts"][:256]
    model = copy.deepcopy(base).to(device).eval()
    W2h = base.l2.W.detach().clone().to(device)
    rule = RULES.get(cond, RULES["A"])
    hc = HomeostasisConfig(eta_th=hp["eta_th"], eta_w=hp["eta_w"])
    homeo = Homeostasis(model, rstar, hc, rule["threshold"], rule["scaling"])
    dmg = NestedDamage(base, damage, seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    train_ds_idx = fi["train"]
    rows = []
    for p in levels:
        dmg.apply(model, p)
        t0 = time.time()
        if cond in RULES:                               # A, B, C, D (online)
            run_recovery_idx(model, homeo, ds, train_ds_idx, hp["recovery_batches"],
                             batch_size, gen, device)
        elif cond == "R":
            rules2.reset_l2(model, W2h)
            rules2.apply_rescale(model, p)
        elif cond == "M":
            rules2.reset_l2(model, W2h)
            rules2.apply_meanvar(model, st, SubsetDS(ds, train_ds_idx), gen,
                                 hp["mv_batches"], batch_size, device)
        elif cond in ("E", "EM"):
            rules2.reset_l2(model, W2h)
            if p > 0:
                rules2.apply_redistribution(model, W2h, st["K"], hp["ridge"], damage)
            if cond == "EM":
                # E's re-routed weights, then M sets gain/bias (M's bias also
                # sets the mean, so E's constant term is superseded)
                rules2.apply_meanvar(model, st, SubsetDS(ds, train_ds_idx), gen,
                                     hp["mv_batches"], batch_size, device)
        elif cond == "F":
            if p > 0:
                rules2.distill(model, base.to(device).eval(), SubsetDS(ds, train_ds_idx),
                               hp["ft_batches"], batch_size, hp["fd_lr"], gen, device)
        elif cond == "P":
            if p > 0:
                rules2.readout_probe(model, SubsetDS(ds, train_ds_idx), hp["ft_batches"],
                                     batch_size, hp["probe_lr"], gen, device)
        elif cond == "FT":
            if p > 0:
                finetune(model, SubsetDS(ds, train_ds_idx), hp["ft_batches"], batch_size,
                         hp["ft_lr"], gen, device)
        else:
            raise ValueError(cond)
        model.eval()
        acc, bits = evaluate(model, ds, eval_idx, batch_size, device)
        rates = measure_rates(model, ds, probe, batch_size, device)
        cnt = h2_counts(model, ds, probe, batch_size, device)
        rows.append(dict(
            seed=seed, condition=cond, p=p, acc=acc, A0=A0, anorm=acc / A0,
            e_rate=relative_rate_error(rates["h2"].to(device), rstar["h2"], homeo.eligible("h2")),
            cka_h2=rules2.linear_cka(cnt, ref_counts),
            spikes=float(cnt.sum(1).mean()), bits=bits, secs=time.time() - t0))
    return rows


class SubsetDS:
    """View of a SpikeDataset restricted to given indices (for shuffled batches)."""

    def __init__(self, ds, idx):
        self.ds, self.idx = ds, list(idx)
        self.nb_steps = ds.nb_steps

    def batches(self, batch_size, shuffle=False, generator=None, indices=None, device="cpu"):
        idx = self.idx if indices is None else [self.idx[i] for i in indices]
        return self.ds.batches(batch_size, shuffle=shuffle, generator=generator,
                               indices=idx, device=device)


def run_recovery_idx(model, homeo, ds, idx, n_batches, batch_size, gen, device):
    run_recovery(model, homeo, SubsetDS(ds, idx), n_batches, batch_size, gen, device)


DEFAULT_HP = dict(eta_th=0.1, eta_w=2e-3, recovery_batches=20, mv_batches=4, ridge=1e-2,
                  ft_batches=60, ft_lr=1e-3, fd_lr=1e-3, probe_lr=5e-3)


def run(a):
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    ds = SpikeDataset(a.data)
    base, extra = SNN.load(os.path.join(a.net, "model.pt"))
    base = base.to(device).eval()
    fi = fold_indices(a.data, extra["fold"])
    hp = dict(DEFAULT_HP)
    if a.hp:
        hp.update(json.load(open(a.hp)))
    for kv in a.set or []:
        k, v = kv.split("=")
        hp[k] = float(v) if "." in v or "e" in v else int(v)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = set()                       # resume: skip finished (seed, condition)
    if os.path.exists(a.out):
        for line in open(a.out):
            if line.strip():
                r = json.loads(line)
                done.add((r["seed"], r["condition"]))
    if True:
        for seed in a.seeds:
            for cond in a.conditions:
                if (seed, cond) in done:
                    continue
                t0 = time.time()
                rows = run_condition(base, extra, ds, fi, cond, a.damage, seed, a.levels, hp,
                                     a.split, device)
                with open(a.out, "a") as f:     # closed per condition (durable on network mounts)
                    for r in rows:
                        r.update(net=os.path.basename(a.net.rstrip("/")), damage=a.damage,
                                 split=a.split, hp=a.tag or "")
                        f.write(json.dumps(r) + "\n")
                print(f"{os.path.basename(a.net)} {a.damage} {a.split} seed {seed} {cond}: "
                      + " ".join(f"{r['acc']:.2f}" for r in rows)
                      + f" ({time.time()-t0:.0f}s)", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--recordings", required=True); b.add_argument("--out", required=True)
    bs = sub.add_parser("build-shd"); bs.add_argument("--train", required=True)
    bs.add_argument("--test", required=True); bs.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    t.add_argument("--fold", type=int, required=True); t.add_argument("--dropout", type=float, default=0.0)
    t.add_argument("--h1", type=int, default=256); t.add_argument("--h2", type=int, default=128)
    t.add_argument("--epochs", type=int, default=30); t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--lr", type=float, default=1e-3); t.add_argument("--reg", type=float, default=1.0)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--device", default="cpu")
    t.add_argument("--threads", type=int, default=1)
    t.add_argument("--tau-mem", type=float, default=20e-3); t.add_argument("--tau-syn", type=float, default=5e-3)
    r = sub.add_parser("run")
    r.add_argument("--data", required=True); r.add_argument("--net", required=True)
    r.add_argument("--out", required=True); r.add_argument("--split", choices=["val", "test"], default="test")
    r.add_argument("--damage", choices=["neuron", "synapse"], default="neuron")
    r.add_argument("--conditions", nargs="+", default=LABEL_FREE + ["P", "FT"])
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    r.add_argument("--levels", type=float, nargs="+", default=DEFAULT_LEVELS)
    r.add_argument("--hp", default=None, help="json file of hyper-parameters")
    r.add_argument("--set", nargs="*", help="override hp: key=value")
    r.add_argument("--tag", default=None); r.add_argument("--device", default="cpu")
    r.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.recordings, a.out)
    elif a.cmd == "build-shd":
        build_shd(a.train, a.test, a.out)
    elif a.cmd == "train":
        torch.set_num_threads(a.threads)
        train(a)
    else:
        run(a)


if __name__ == "__main__":
    main()

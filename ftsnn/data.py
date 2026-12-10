"""SHD loading and spike binning.

SHD files (shd_train.h5 / shd_test.h5) store, per sample, a ragged array of
spike times (seconds) and channel ids (0..699), plus an integer label. We bin
spikes into `nb_steps` time bins over `max_time` seconds and build dense
binary tensors of shape [B, T, 700] one batch at a time (the full dense train
set would be ~0.5 GB).
"""
from __future__ import annotations

import gzip
import os
import shutil
import urllib.request

import h5py
import numpy as np
import torch

SHD_URL = "https://zenkelab.org/datasets/{name}.h5.gz"
NB_CHANNELS = 700
NB_CLASSES = 20


class SpikeDataset:
    """Holds binned spike indices for every sample; densifies on demand."""

    def __init__(self, path: str, nb_steps: int = 100, max_time: float = 1.0,
                 nb_channels: int = NB_CHANNELS):
        self.nb_steps = nb_steps
        self.nb_channels = nb_channels
        with h5py.File(path, "r") as f:
            times = f["spikes"]["times"][:]
            units = f["spikes"]["units"][:]
            self.labels = torch.as_tensor(np.asarray(f["labels"][:], dtype=np.int64))
        self.t_idx, self.u_idx = [], []
        for t, u in zip(times, units):
            tb = np.floor(np.asarray(t) / max_time * nb_steps).astype(np.int64)
            keep = (tb >= 0) & (tb < nb_steps)
            self.t_idx.append(torch.as_tensor(tb[keep]))
            self.u_idx.append(torch.as_tensor(np.asarray(u, dtype=np.int64)[keep]))

    def __len__(self) -> int:
        return len(self.labels)

    def dense(self, idx) -> torch.Tensor:
        idx = list(idx)
        x = torch.zeros(len(idx), self.nb_steps, self.nb_channels)
        b = torch.cat([torch.full_like(self.t_idx[i], k) for k, i in enumerate(idx)])
        t = torch.cat([self.t_idx[i] for i in idx])
        u = torch.cat([self.u_idx[i] for i in idx])
        x[b, t, u] = 1.0
        return x

    def batches(self, batch_size: int, shuffle: bool = False, generator=None,
                indices=None, device="cpu"):
        idx = torch.arange(len(self)) if indices is None else torch.as_tensor(indices)
        if shuffle:
            idx = idx[torch.randperm(len(idx), generator=generator)]
        for s in range(0, len(idx), batch_size):
            bi = idx[s:s + batch_size].tolist()
            yield self.dense(bi).to(device), self.labels[bi].to(device)


def download_shd(data_dir: str) -> None:
    """Download and unzip SHD train/test into data_dir (~ 0.5 GB unzipped)."""
    os.makedirs(data_dir, exist_ok=True)
    for name in ("shd_train", "shd_test"):
        h5 = os.path.join(data_dir, f"{name}.h5")
        if os.path.exists(h5):
            print(f"{h5} exists, skipping")
            continue
        gz = h5 + ".gz"
        print(f"downloading {SHD_URL.format(name=name)}")
        urllib.request.urlretrieve(SHD_URL.format(name=name), gz)
        with gzip.open(gz, "rb") as fi, open(h5, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        os.remove(gz)


def make_synthetic(data_dir: str, n_train: int = 2000, n_test: int = 500,
                   nb_channels: int = NB_CHANNELS, nb_classes: int = NB_CLASSES,
                   seed: int = 0) -> None:
    """Write an SHD-format toy dataset (for smoke tests when SHD is unavailable).

    Each class is a sequence of 4 'formants': bands of channels that fire during
    consecutive time windows, with time jitter, band jitter and background noise.
    It is a pipeline check only -- results on it say nothing about SHD.
    """
    rng = np.random.default_rng(seed)
    os.makedirs(data_dir, exist_ok=True)
    templates = [[(rng.integers(0, nb_channels - 60), rng.uniform(0.05, 0.75))
                  for _ in range(4)] for _ in range(nb_classes)]

    def sample(c):
        ts, us = [], []
        for start, t0 in templates[c]:
            band = start + rng.integers(-15, 16)
            t0 = t0 + rng.normal(0, 0.03)
            n = rng.poisson(250)
            us.append(np.clip(band + rng.integers(0, 50, n), 0, nb_channels - 1))
            ts.append(np.clip(t0 + rng.uniform(0, 0.2, n), 0, 0.999))
        n_noise = rng.poisson(300)
        us.append(rng.integers(0, nb_channels, n_noise))
        ts.append(rng.uniform(0, 0.999, n_noise))
        t, u = np.concatenate(ts), np.concatenate(us)
        o = np.argsort(t)
        return t[o].astype(np.float32), u[o].astype(np.uint16)

    for name, n in (("shd_train", n_train), ("shd_test", n_test)):
        labels = rng.integers(0, nb_classes, n)
        with h5py.File(os.path.join(data_dir, f"{name}.h5"), "w") as f:
            vt = h5py.vlen_dtype(np.float32)
            vu = h5py.vlen_dtype(np.uint16)
            g = f.create_group("spikes")
            dt = g.create_dataset("times", (n,), dtype=vt)
            du = g.create_dataset("units", (n,), dtype=vu)
            for i, c in enumerate(labels):
                dt[i], du[i] = sample(int(c))
            f.create_dataset("labels", data=labels.astype(np.uint8))

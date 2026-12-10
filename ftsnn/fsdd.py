"""Encode the Free Spoken Digit Dataset (FSDD) into SHD-format spike trains.

Used as a real-audio stand-in when SHD itself cannot be downloaded. FSDD:
3,000 recordings (6 speakers x 10 digits x 50 takes, 8 kHz, English) from
https://github.com/Jakobovski/free-spoken-digit-dataset. Official split:
takes 0-4 -> test (300), takes 5-49 -> train (2,700).

Encoding (a simple cochlea-like front end, deliberately SHD-shaped):
  * 1 ms hop, 25 ms Hann window, 70 mel bands from 50 Hz to 4 kHz
  * log energy, normalised per utterance to the top 60 dB -> e in [0, 1]
  * each band gets 10 "level" neurons with thresholds 0.05, 0.15, ..., 0.95
    (thermometer / population code): 70 x 10 = 700 input channels, like SHD
  * an active level neuron emits a spike in each 1 ms step with probability 0.05
    (~50 Hz while active), so spike trains are stochastic and sparse.
Output: shd_train.h5 / shd_test.h5 with spikes/times (s), spikes/units, labels,
extra/speaker -- readable by ftsnn.data.SpikeDataset unchanged.

    python -m ftsnn.fsdd --recordings path/to/free-spoken-digit-dataset/recordings --out data/fsdd
"""
from __future__ import annotations

import argparse
import os

import h5py
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

SR = 8000
N_BANDS, N_LEVELS = 70, 10
HOP, WIN, NFFT = 8, 200, 256          # 1 ms hop, 25 ms window at 8 kHz
MAX_T = 1.0
P_SPIKE = 0.05


def mel_filters(n_bands, n_fft, sr, fmin=50.0, fmax=4000.0):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = imel(np.linspace(mel(fmin), mel(fmax), n_bands + 2))
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = np.zeros((n_bands, len(freqs)))
    for b in range(n_bands):
        l, c, r = pts[b], pts[b + 1], pts[b + 2]
        fb[b] = np.clip(np.minimum((freqs - l) / (c - l), (r - freqs) / (r - c)), 0, None)
        if fb[b].sum() == 0:                       # narrow low bands: nearest bin
            fb[b, np.argmin(abs(freqs - c))] = 1.0
    return fb


FB = mel_filters(N_BANDS, NFFT, SR)
WINDOW = np.hanning(WIN)
THRESH = (np.arange(N_LEVELS) + 0.5) / N_LEVELS


def encode(path, rng):
    sr, x = wavfile.read(path)
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        x = resample_poly(x, SR, sr)
    x = x[: int(MAX_T * SR)]
    x = x / (np.abs(x).max() + 1e-9)
    x = np.pad(x, (WIN // 2, WIN // 2))
    n = 1 + (len(x) - WIN) // HOP
    frames = np.stack([x[i * HOP:i * HOP + WIN] * WINDOW for i in range(n)])
    pw = np.abs(np.fft.rfft(frames, NFFT)) ** 2               # [T, F]
    e = 10 * np.log10(pw @ FB.T + 1e-12)                       # [T, bands] dB
    e = np.clip((e - (e.max() - 60)) / 60, 0, 1)
    active = e[:, :, None] > THRESH[None, None, :]             # [T, bands, levels]
    spk = active & (rng.random(active.shape) < P_SPIKE)
    t, b, k = np.nonzero(spk)
    times = (t * HOP / SR).astype(np.float32)
    units = (b * N_LEVELS + k).astype(np.uint16)
    return times, units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    files = sorted(f for f in os.listdir(a.recordings) if f.endswith(".wav"))
    split = {"shd_train": [], "shd_test": []}
    for f in files:
        digit, speaker, take = f[:-4].split("_")
        split["shd_test" if int(take) < 5 else "shd_train"].append((f, int(digit), speaker))
    os.makedirs(a.out, exist_ok=True)
    for name, items in split.items():
        with h5py.File(os.path.join(a.out, f"{name}.h5"), "w") as h:
            g = h.create_group("spikes")
            dt = g.create_dataset("times", (len(items),), dtype=h5py.vlen_dtype(np.float32))
            du = g.create_dataset("units", (len(items),), dtype=h5py.vlen_dtype(np.uint16))
            counts = []
            for i, (f, _, _) in enumerate(items):
                dt[i], du[i] = encode(os.path.join(a.recordings, f), rng)
                counts.append(len(du[i]))
            h.create_dataset("labels", data=np.array([d for _, d, _ in items], dtype=np.uint8))
            h.create_group("extra").create_dataset(
                "speaker", data=np.array([s for _, _, s in items], dtype="S"))
        print(f"{name}: {len(items)} samples, mean {np.mean(counts):.0f} spikes/sample")


if __name__ == "__main__":
    main()

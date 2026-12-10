"""Loading CARLA-DVS sequences and binning them into a coarse cell grid.

Raw format (Schubert et al. 2025, figshare 10.25377/sussex.29114609):
  <seq_dir>/events.npy   structured array [t <u4 (ms), x <u2, y <u2, p <u2]
  <seq_dir>/sim_data.npz coll_type, t_end (ms), dt (ms), vel (m/s), diameter_object

We bin events into a GY x GX grid of cells and DT_MS time bins, split by
polarity. Every robustness manipulation in the proposal (random subsampling,
duplication, uniform noise injection) acts independently per event, so it can
be applied exactly on these counts (see conditions.py). The binned file is
~1-3 MB per sequence instead of ~10 MB, which is what makes running on the
15 GB archive practical.
"""
import os
import numpy as np

WIDTH, HEIGHT = 640, 480          # sensor size used for the random_spawn set
GX, GY = 12, 9                    # cell grid (regions are groups of columns)
DT_MS = 10                        # time-bin size (= simulator step of the dataset)
T_MAX_MS = 8200                   # real sequences run up to 8.17 s (t_end varies)
# NOTE: data/carla_binned.npz was made with T_MAX_MS = 8000, so events after
# 7.99 s were piled into the last bin for 3 none_with_crossing sequences.
# load_binned() repairs that file (see below); a re-bin with 8200 needs no repair.
# The released archive uses "pedestrians" and also has "none_with_crossing"
# (objects crossing in front without collision), which the readme omits.
POS_TYPES = ("cars", "pedestrian", "pedestrians")
NEG_TYPES = ("none", "none_with_traffic", "none_with_crossing")
ALL_TYPES = POS_TYPES + NEG_TYPES


def find_event_file(seq_dir):
    for name in ("events.npy", "event.npy"):
        p = os.path.join(seq_dir, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no events.npy in {seq_dir}")


def load_meta(seq_dir):
    m = np.load(os.path.join(seq_dir, "sim_data.npz"), allow_pickle=True)
    def f(k):
        v = m[k] if k in m.files else np.nan
        v = np.asarray(v).item()
        return np.nan if v is None else v
    return dict(coll_type=str(f("coll_type")), t_end=float(f("t_end")),
                dt=float(f("dt")), vel=float(f("vel")),
                diameter=float(f("diameter_object")))


def bin_events(ev, width=WIDTH, height=HEIGHT, gx=GX, gy=GY,
               dt_ms=DT_MS, t_max_ms=T_MAX_MS):
    """events -> uint16 counts [T, 2, GY, GX] (polarity 0=OFF, 1=ON)."""
    nt = int(np.ceil(t_max_ms / dt_ms))
    out = np.zeros((nt, 2, gy, gx), dtype=np.uint32)
    if len(ev):
        t = np.minimum(ev["t"].astype(np.int64) // dt_ms, nt - 1)
        cx = np.minimum(ev["x"].astype(np.int64) * gx // width, gx - 1)
        cy = np.minimum(ev["y"].astype(np.int64) * gy // height, gy - 1)
        p = (ev["p"] > 0).astype(np.int64)
        np.add.at(out, (t, p, cy, cx), 1)
    return np.minimum(out, 65535).astype(np.uint16)


def prep_folder(root, out_path, limit=None, verbose=True):
    """Bin every sequence folder under root into one compressed npz."""
    seqs = sorted(d for d in os.listdir(root)
                  if os.path.isdir(os.path.join(root, d)))
    if limit:
        seqs = seqs[:limit]
    counts, metas, names = [], [], []
    for i, s in enumerate(seqs):
        d = os.path.join(root, s)
        try:
            ev = np.load(find_event_file(d))
            meta = load_meta(d)
        except Exception as e:  # corrupt / partial folder
            print("skip", s, e)
            continue
        counts.append(bin_events(ev))
        metas.append(meta)
        names.append(s)
        if verbose and i % 50 == 0:
            print(f"{i}/{len(seqs)} {s} {meta['coll_type']} n_ev={len(ev)}", flush=True)
    np.savez_compressed(
        out_path, counts=np.stack(counts), names=np.array(names),
        coll_type=np.array([m["coll_type"] for m in metas]),
        t_end=np.array([m["t_end"] for m in metas]),
        vel=np.array([m["vel"] for m in metas]),
        diameter=np.array([m["diameter"] for m in metas]),
        dt_ms=DT_MS, width=WIDTH, height=HEIGHT)
    return out_path


def load_binned(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["label"] = np.isin(d["coll_type"], POS_TYPES).astype(int)
    # Overflow repair: bin_events clips late events into the last bin. For any
    # sequence that runs past the binned range, zero that last bin and score
    # only up to its start (t_eff). For every other sequence t_eff = t_end.
    T = d["counts"].shape[1]; dt = float(d["dt_ms"])
    last_start = (T - 1) * dt
    over = d["t_end"] > last_start
    if over.any():
        d["counts"] = d["counts"].copy()
        d["counts"][over, -1] = 0
    d["t_eff"] = np.minimum(d["t_end"], last_start)
    d["n_overflow"] = int(over.sum())
    return d


def stratified_split(coll_type, fracs=(0.5, 0.2, 0.3), seed=0):
    """train / val / test indices, stratified by coll_type."""
    rng = np.random.default_rng(seed)
    parts = ([], [], [])
    for c in np.unique(coll_type):
        idx = rng.permutation(np.where(coll_type == c)[0])
        n = len(idx)
        a = int(round(fracs[0] * n)); b = a + int(round(fracs[1] * n))
        parts[0].extend(idx[:a]); parts[1].extend(idx[a:b]); parts[2].extend(idx[b:])
    return tuple(np.sort(np.array(p)) for p in parts)

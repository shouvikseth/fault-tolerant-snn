"""Bin CARLA-DVS sequences straight from the .tar.gz, without extracting.

usage: python stream_prep.py <archive.tar.gz or partial .crdownload> <out.npz> [max_seqs]
Works on a partially downloaded archive too: it stops cleanly at the
truncation point. Members appear in random order in the archive, so a
partial read is a random subset of sequences. Needs only numpy.
"""
import io, os, sys, tarfile, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from looming_snn.data import bin_events, DT_MS, WIDTH, HEIGHT

src, out = sys.argv[1], sys.argv[2]
args = [a for a in sys.argv[3:] if not a.startswith("--")]
max_seqs = int(args[0]) if args else 10**9
pending = {}  # seq -> dict(counts=?, meta=?)
done_c, done_m, names = [], [], []
t0 = time.time()


def meta_from_bytes(b):
    m = np.load(io.BytesIO(b), allow_pickle=True)
    g = lambda k: (lambda v: np.nan if v is None else v)(np.asarray(m[k]).item() if k in m.files else np.nan)
    return dict(coll_type=str(g("coll_type")), t_end=float(g("t_end")),
                vel=float(g("vel")), diameter=float(g("diameter_object")))


def flush(seq):
    e = pending[seq]
    if "counts" in e and "meta" in e:
        done_c.append(e["counts"]); done_m.append(e["meta"]); names.append(seq)
        del pending[seq]


def save():
    np.savez_compressed(
        out, counts=np.stack(done_c), names=np.array(names),
        coll_type=np.array([m["coll_type"] for m in done_m]),
        t_end=np.array([m["t_end"] for m in done_m]),
        vel=np.array([m["vel"] for m in done_m]),
        diameter=np.array([m["diameter"] for m in done_m]),
        dt_ms=DT_MS, width=WIDTH, height=HEIGHT)


class Follow(io.RawIOBase):
    """Read a file that is still being downloaded: on EOF, wait for it to grow.
    Gives up after `idle` seconds without growth (download finished/stalled)."""
    def __init__(self, path, idle=300):
        self.f = open(path, "rb"); self.idle = idle
    def readable(self):
        return True
    def readinto(self, b):
        waited = 0
        while True:
            n = self.f.readinto(b)
            if n:
                return n
            if waited >= self.idle:
                return 0
            time.sleep(5); waited += 5


follow = "--follow" in sys.argv
try:
    fobj = io.BufferedReader(Follow(src), 1 << 20) if follow else open(src, "rb")
    with tarfile.open(fileobj=fobj, mode="r|gz") as tf:
        for mem in tf:
            if not mem.isfile():
                continue
            seq = os.path.basename(os.path.dirname(mem.name))
            base = os.path.basename(mem.name)
            f = tf.extractfile(mem)
            b = f.read()
            if base in ("events.npy", "event.npy"):
                ev = np.load(io.BytesIO(b))
                pending.setdefault(seq, {})["counts"] = bin_events(ev)
            elif base == "sim_data.npz":
                pending.setdefault(seq, {})["meta"] = meta_from_bytes(b)
            else:
                continue
            flush(seq)
            if len(names) and len(names) % 100 == 0 and seq == names[-1]:
                print(f"{len(names)} seqs, {time.time()-t0:.0f}s", flush=True)
                save()
            if len(names) >= max_seqs:
                break
except (EOFError, tarfile.ReadError, OSError, Exception) as e:
    print("stopped at truncation/err:", type(e).__name__, e)
save()
print("saved", len(names), "sequences to", out,
      dict(zip(*np.unique([m["coll_type"] for m in done_m], return_counts=True))))

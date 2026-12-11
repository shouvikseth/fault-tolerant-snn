"""Quick probe used to pick SHD neuron time constants on fold-0 validation.

    python scripts/shd_tau_probe.py REG TAU_MEM TAU_SYN NAME [DATA]   (10 epochs)
"""
import os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ftsnn.data import SpikeDataset
from ftsnn.model import SNN
from ftsnn.study import fold_indices, evaluate
reg, tm, ts, name = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
torch.set_num_threads(1); torch.manual_seed(0)
D = sys.argv[5] if len(sys.argv) > 5 else "data/shd_all.h5"; ds = SpikeDataset(D); fi = fold_indices(D, 0)
m = SNN(tau_mem=tm, tau_syn=ts); opt = torch.optim.Adam(m.parameters(), 1e-3)
g = torch.Generator().manual_seed(0)
for ep in range(10):
    m.train(); t0 = time.time()
    for x, y in ds.batches(128, shuffle=True, generator=g, indices=fi["train"]):
        lo, c = m(x); T = x.shape[1]
        loss = F.cross_entropy(lo, y) + reg * sum(((c[k] / T) ** 2).mean() for k in c)
        opt.zero_grad(); loss.backward(); opt.step()
    tr, _ = evaluate(m, ds, fi["train"][:800], 128, "cpu"); va, _ = evaluate(m, ds, fi["val"], 128, "cpu")
    print(name, ep, f"train {tr:.3f} val {va:.3f} ({time.time()-t0:.0f}s)", flush=True)

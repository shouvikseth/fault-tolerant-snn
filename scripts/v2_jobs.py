"""Print the v2 study's job lines (one `python -m ftsnn.study run ...` per line).

    python scripts/v2_jobs.py tune  | xargs -P4 -I{} sh -c "{}"
    python scripts/v2_jobs.py pick                 # -> runs/v2/hp.json
    python scripts/v2_jobs.py test  | xargs -P4 -I{} sh -c "{}"

Tuning uses the validation split and damage seeds 100/101 (never the test
split or test seeds). Each hyper-parameter is chosen by mean validation
accuracy over damage levels (validation AUDC), averaged over networks/seeds.
"""
import json
import os
import sys
from collections import defaultdict

D = os.environ.get("V2_DATA", "data/fsdd_all.h5")
R = os.environ.get("V2_RUN", "runs/v2")
STD = [f"{R}/std_f{k}" for k in range(5)]
DROP = [f"{R}/drop_f{k}" for k in range(5)]
LEVELS = "0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8"

GRID = {
    "B": ("eta_th", [0.025, 0.05, 0.1, 0.25, 0.5]),
    "C": ("eta_w", [5e-4, 1e-3, 2e-3, 5e-3, 1e-2]),
    "E": ("ridge", [1e-3, 1e-2, 1e-1, 1.0]),
    "F": ("fd_lr", [3e-4, 1e-3, 3e-3]),
    "FT": ("ft_lr", [3e-4, 1e-3, 3e-3]),
    "P": ("probe_lr", [1e-3, 5e-3, 2e-2]),
}
SLOW = {"F", "FT", "P"}


def cmd(net, out, conds, seeds, split="test", damage="neuron", hp=None, setv=None, tag=None):
    c = (f"python -m ftsnn.study run --data {D} --net {net} --out {out} --split {split} "
         f"--damage {damage} --conditions {' '.join(conds)} --seeds {' '.join(map(str, seeds))} "
         f"--levels {LEVELS} --threads 1")
    if hp:
        c += f" --hp {hp}"
    if setv:
        c += f" --set {setv}"
    if tag:
        c += f" --tag {tag}"
    log = out.replace(".jsonl", ".log")
    return c + f" >> {log} 2>&1"


def tune():
    for cond, (k, vals) in GRID.items():
        nets, seeds = (STD[:2], [100]) if cond in SLOW else (STD, [100, 101])
        for v in vals:
            for n in nets:
                yield cmd(n, f"{R}/tune/{cond}_{k}_{v}_{os.path.basename(n)}.jsonl", [cond], seeds,
                          split="val", setv=f"{k}={v}", tag=f"{k}={v}")


def pick():
    import glob
    score = defaultdict(list)
    for f in glob.glob(f"{R}/tune/*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            if r["p"] > 0:
                score[(r["condition"], r["hp"])].append(r["acc"])
    hp = {}
    report = {}
    for cond, (k, vals) in GRID.items():
        res = {v: sum(score[(cond, f"{k}={v}")]) / max(1, len(score[(cond, f"{k}={v}")]))
               for v in vals}
        best = max(res, key=res.get)
        hp[k] = best
        report[cond] = dict(param=k, val_audc=res, best=best)
    json.dump(hp, open(f"{R}/hp.json", "w"), indent=1)
    json.dump(report, open(f"{R}/tuning_report.json", "w"), indent=1)
    print(json.dumps(report, indent=1))


def test():
    hp = f"{R}/hp.json"
    o = f"{R}/test"
    # slow (gradient-based) conditions first so they don't trail at the end
    for n in STD:
        for c in ["FT", "F", "P"]:
            yield cmd(n, f"{o}/neuron_{os.path.basename(n)}_{c}.jsonl", [c], [0, 1, 2], hp=hp)
    for n in STD:
        yield cmd(n, f"{o}/synapse_{os.path.basename(n)}_FT.jsonl", ["FT"], [0, 1, 2],
                  damage="synapse", hp=hp)
    for n in STD:
        for c in ["A", "B", "C", "D"]:
            yield cmd(n, f"{o}/neuron_{os.path.basename(n)}_{c}.jsonl", [c], [0, 1, 2, 3, 4], hp=hp)
        yield cmd(n, f"{o}/neuron_{os.path.basename(n)}_closed.jsonl", ["R", "M", "E", "EM"],
                  [0, 1, 2, 3, 4], hp=hp)
        yield cmd(n, f"{o}/synapse_{os.path.basename(n)}_lf.jsonl",
                  ["A", "B", "C", "D", "R", "M", "E", "EM"], [0, 1, 2, 3, 4],
                  damage="synapse", hp=hp)
    for n in DROP:
        yield cmd(n, f"{o}/neuron_{os.path.basename(n)}_lf.jsonl",
                  ["A", "B", "D", "R", "M", "E", "EM"], [0, 1, 2, 3, 4], hp=hp)


if __name__ == "__main__":
    what = sys.argv[1]
    os.makedirs(f"{R}/tune", exist_ok=True)
    os.makedirs(f"{R}/test", exist_ok=True)
    if what == "pick":
        pick()
    else:
        for line in (tune() if what == "tune" else test()):
            print(line)

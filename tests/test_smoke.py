"""End-to-end smoke test on a tiny synthetic SHD-format dataset (~1 min on CPU).

    python -m pytest tests -q      (or: python tests/test_smoke.py)
"""
import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ftsnn import analysis, experiment, train  # noqa: E402
from ftsnn.damage import NestedDamage  # noqa: E402
from ftsnn.data import make_synthetic  # noqa: E402
from ftsnn.model import SNN  # noqa: E402


def test_nested_masks():
    m = SNN(h1=50, h2=20)
    d = NestedDamage(m, "neuron", seed=3)
    d.apply(m, 0.2); a = m.neuron_mask.clone()
    d.apply(m, 0.4); b = m.neuron_mask.clone()
    assert a.sum() == 40 and b.sum() == 30
    assert torch.all(b <= a)            # removed at 20% stay removed at 40%


def test_pipeline():
    with tempfile.TemporaryDirectory() as d:
        data, run = os.path.join(d, "data"), os.path.join(d, "run")
        make_synthetic(data, n_train=300, n_test=100)
        train.main(["--data", data, "--out", run, "--h1", "32", "--h2", "16",
                    "--epochs", "2", "--device", "cpu"])
        for dmg in ("neuron", "synapse"):
            out = experiment.run(experiment.parser().parse_args(
                ["--run", run, "--data", data, "--tag", dmg, "--damage", dmg,
                 "--levels", "0", "0.5", "--seeds", "0", "--recovery-batches", "2",
                 "--device", "cpu", "--finetune", "--ft-batches", "2"]))
            rows = [json.loads(l) for l in open(os.path.join(out, "results.jsonl"))]
            assert len(rows) == 2 * 5
            analysis.analyze(out)
            assert os.path.exists(os.path.join(out, "figures", "degradation.png"))


if __name__ == "__main__":
    test_nested_masks(); test_pipeline(); print("OK")

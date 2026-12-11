# Fault-tolerant spiking neural networks: local recovery after neuron and synapse loss

A study of how a trained feed-forward LIF spiking network can recover, without labels, after progressive damage. The network (700 → H1 256 → H2 128 → 20, PyTorch, surrogate gradients) loses up to 80% of its H1 neurons or H1→H2 synapses, and we compare recovery rules that store different amounts of information about the healthy network.

Course project for CS 525 Brain-Inspired Computing (Fall 2026).

> This repo also holds our second project, **[looming-snn/](looming-snn/)**: an adaptive-threshold spiking network for event-camera collision warning on CARLA-DVS. See its [README](looming-snn/README.md) and [RESULTS.md](looming-snn/RESULTS.md).

## Main result (v2)

After 80% H1 neuron death, restoring firing rates (threshold and synaptic-scaling homeostasis) recovers about 60% of the lost accuracy. **Covariance redistribution**, a closed-form re-routing of lost inputs onto correlated survivors, recovers 71%. **Self-distillation** from the healthy network recovers 95%, statistically indistinguishable from label-based fine-tuning. Across all rules, how well H2's representation is restored (CKA, ρ = +0.76) predicts accuracy much better than how well its firing rates are restored (ρ = −0.29).

| Rule | AUDC | A_norm at 80% damage |
|---|---|---|
| A none | 0.846 | 0.52 |
| D threshold + scaling | 0.937 | 0.82 |
| E covariance redistribution | 0.954 | 0.86 |
| F self-distillation | 0.991 | 0.98 |
| FT full fine-tune (labels) | 0.998 | 0.98 |

5 networks (5-fold CV by FSDD take), 5 damage seeds, hyper-parameters tuned on a validation split. Full report: **[REPORT.md](REPORT.md)**. Results write-up, caveats and statistics: [RESULTS_v2.md](RESULTS_v2.md) and [runs/v2/report/results.md](runs/v2/report/results.md).

![Neuron loss curves](runs/v2/report/curves_std_neuron.png)

**On real SHD** (same protocol, official test set, 49% healthy accuracy) the ranking holds but the gaps widen: AUDC A 0.52, D 0.68, E 0.84, F 0.92, FT 0.91. Rate homeostasis recovers only ~20% of lost accuracy at 80% damage (62% on FSDD). See [RESULTS_SHD.md](RESULTS_SHD.md) and [runs/shd_v2/report/results.md](runs/shd_v2/report/results.md).

## Repository layout

```
ftsnn/              package
  model.py          LIF SNN (700-256-128-20), surrogate gradients
  train.py          training and healthy reference (A0, target rates r*)
  damage.py         nested random neuron masks, synapse loss
  homeostasis.py    v1 rules: threshold adaptation, synaptic scaling
  rules2.py         v2 rules: oracle rescale, mean+var matching, covariance redistribution, self-distillation, readout probe, fine-tune
  study.py          v2 pipeline: build dataset, train per fold, run damage/recovery
  stats2.py         v2 statistics (paired t, sign-flip, McNemar, CKA) and figures
  experiment.py, analysis.py, sweep.py   v1 pipeline
  fsdd.py, data.py, data_cli.py          data encoding and loading
scripts/v2_jobs.py  job lists for tuning and testing
tests/test_smoke.py smoke test (~10 s, no download)
REPORT.md           project report
runs/v2/            v2 raw results (jsonl), tuning, logs, report and figures
runs/fsdd/          v1 results summaries
looming-snn/        separate project: event-based looming (collision) detection
docs/README_v1.md   original v1 README (SHD pipeline, implementation decisions)
```

## Setup

```bash
pip install -r requirements.txt
python tests/test_smoke.py
```

## Data

The intended dataset is the Spiking Heidelberg Digits (SHD). The reported results use the Free Spoken Digit Dataset (FSDD) re-encoded into SHD format (700 channels) by `ftsnn/fsdd.py`, because SHD was not reachable from the build environment. The pipeline runs unchanged on SHD. No data is stored in this repo.

## Reproduce v2

```bash
git clone https://github.com/Jakobovski/free-spoken-digit-dataset /tmp/fsdd
python -m ftsnn.study build --recordings /tmp/fsdd/recordings --out data/fsdd_all.h5
for k in 0 1 2 3 4; do
  python -m ftsnn.study train --data data/fsdd_all.h5 --out runs/v2 --fold $k
  python -m ftsnn.study train --data data/fsdd_all.h5 --out runs/v2 --fold $k --dropout 0.3
done
python scripts/v2_jobs.py tune | xargs -P4 -I{} sh -c "{}"
python scripts/v2_jobs.py pick
python scripts/v2_jobs.py test | xargs -P4 -I{} sh -c "{}"
python -m ftsnn.stats2 runs/v2/test runs/v2/report
```

About 2.5 hours on 4 CPU cores.

## Trained models

The 10 trained v2 networks (`runs/v2/{std,drop}_f{0..4}/model.pt`) and the v1 model are not committed. They are attached to the [v2.0 release](../../releases/tag/v2.0) as `checkpoints_v2.zip`; unzip it at the repo root to skip training.

# Local Homeostatic Adaptation for Fault-Tolerant SNNs

Code for the core study in the proposal (Seth, Afreen, Vidwans, Ramamurthy, Rutgers, Fall 2026). It trains a feed-forward LIF SNN on SHD, removes H1 neurons progressively, and compares four label-free recovery rules: none, threshold, synaptic scaling, and both. It reports degradation curves, critical damage fractions, firing-rate recovery and the activity–function gap.

## Quick start

```bash
pip install -r requirements.txt
bash run_all.sh                 # download SHD -> train -> A/B/C/D x 5 seeds -> analysis
bash run_all.sh --finetune      # also run the label-based fine-tuning upper bound
```

Step by step:

```bash
python -m ftsnn.data_cli download --dir data/shd            # ~0.5 GB from zenkelab.org
python -m ftsnn.train      --data data/shd --out runs/shd   # A0 and r* saved in model.pt
python -m ftsnn.experiment --run runs/shd --data data/shd   # results.jsonl, traces.json
python -m ftsnn.analysis   runs/shd/neuron_loss             # summary.md/.csv, figures/
```

Extensions and ablations:

```bash
# random synapse loss (H1->H2), same nested protocol
python -m ftsnn.experiment --run runs/shd --data data/shd --damage synapse --tag synapse_loss
# Section 11 sensitivity: adaptation strength
python -m ftsnn.sweep --run runs/shd --data data/shd --param eta_th --values 0.05 0.1 0.25 0.5 1.0
python -m ftsnn.sweep --run runs/shd --data data/shd --param eta_w  --values 5e-4 1e-3 2e-3 5e-3
# smaller net if A's curve is too flat (proposal §7.1: damage must matter)
python -m ftsnn.train --data data/shd --out runs/shd_small --h1 128 --h2 64
```

Smoke test, no download needed (~10 s): `python tests/test_smoke.py`

## How the code maps to the proposal

| Proposal | Where |
|---|---|
| Report §3.2: 700 → H1 (256) → H2 (128) → 20 LIF, surrogate gradients | `ftsnn/model.py` |
| §7.2: healthy reference, A0 (test) and r*ᵢ (train) | `ftsnn/train.py` |
| Eq. 4: nested random neuron masks on H1, synapse loss | `ftsnn/damage.py` |
| Eq. 5–7: running rate, threshold rule, synaptic scaling | `ftsnn/homeostasis.py` |
| §7.4–7.5, Table 2: recovery window → freeze → test eval, conditions A–D (+FT) | `ftsnn/experiment.py` |
| Eq. 8–10: A_norm, p90/p50, E_rate, gap G, AUDC, recovery time, spikes, healthy cost | `ftsnn/analysis.py` |
| §11: η sensitivity | `ftsnn/sweep.py` |

Suggested owners (§14): Shouvik `model.py`/`train.py`; Zeba `data.py` and rate recording; Shaunak `damage.py`/`analysis.py`; Sridevi `homeostasis.py` and the activity–function analysis.

## Implementation decisions to agree on as a team

These choices are not fixed by the proposal. Each one is a CLI flag or a single line of code.

1. **Synaptic scaling is a per-neuron gain.** Multiplying all incoming weights of neuron i by a factor (Eq. 7) is the same as multiplying its input current by a gain gᵢ. The gain is stored separately from W, so the trained weights stay unchanged and the input layer can be precomputed. Both excitatory and inhibitory weights scale.
2. **Rates are measured in spikes per time step.** The defaults are 10 ms bins, 100 steps and 1 s, so a value of 0.04 means 4 Hz. sᵢ(t) in Eq. 2 is the neuron's spike averaged over the batch of parallel unlabeled presentations. It is still local, with no labels and no other neuron's information.
3. **Which neurons adapt.** Neurons adapt only if they are alive and had r*ᵢ ≥ 0.001 in the healthy network. Removed neurons have nothing to regulate, and silent neurons have no target (Eq. 4 divides by r*). Both H1 and H2 run the rules (`--adapt-layers`).
4. **State carries over between stages.** Thresholds, gains and r̂ persist from 10% to 20% damage and so on, just as the injury accumulates. r̂ starts at r*.
5. **Recovery window.** Each stage gets 20 batches × 128 unlabeled training samples, which is 2,000 simulation steps (`--recovery-batches`). Condition A runs the same window with the rules off, so its r̂ trace is comparable.
6. **E_rate (Eq. 7)** is measured on the frozen network over a fixed 512-sample training probe. It covers eligible H2 neurons, which are the "affected" neurons downstream of the H1 damage. Test data never touches recovery or rate targets.
7. **Recovery time** is the number of steps from the post-lesion peak of the running H2 rate error (smoothed over one sample) until it is back within 0.05 of the healthy noise floor.
8. **Gap G (Eq. 8)** is reported as undefined when condition A lost less than 2 accuracy points or had less than 5% rate error, since the denominators blow up there. The summary averages G over p ≥ 30%.
9. **p90/p50** are linearly interpolated between damage levels. They are reported as "> max level" if any seed never crosses.
10. **Defaults:** η_θ = 0.1 (chosen by sweep; results were similar for 0.05–0.5), η_w = 2e-3, λ = 0.99 (about one sample of memory). The fine-tuning upper bound uses 60 Adam steps per stage at lr 1e-3. At 20 steps and lr 2e-4 it under-performed the local rules, so it was not a valid upper bound.

## Results (FSDD encoded in SHD format)

SHD's hosts were unreachable from the build environment. The reported study therefore uses the **Free Spoken Digit Dataset**, real recordings encoded into SHD's 700-channel format (`python -m ftsnn.fsdd`). Results are in `runs/fsdd/`, and the write-up is the final report (.docx).

| Condition | p90 | A_norm at 80% loss | AUDC | Mean gap G (p ≥ 30%) |
|---|---|---|---|---|
| A: no adaptation | 41.6 ± 5.8% | 0.44 ± 0.11 | 0.850 | — |
| B: threshold | 64.5 ± 4.7% | 0.77 ± 0.05 | 0.927 | 0.42 |
| C: synaptic scaling | 59.0 ± 8.5% | 0.77 ± 0.05 | 0.925 | 0.47 |
| D: both | 60.3 ± 8.0% | 0.78 ± 0.04 | 0.925 | 0.41 |
| FT: label fine-tuning (3 seeds) | > 80% | 0.93 ± 0.03 | 0.969 | −0.07 |

A0 = 85.0% on 300 held-out recordings, with 5 damage seeds. The rules restore over 90% of the H2 firing-rate error but only about half of the lost accuracy. Synapse loss (`runs/fsdd/synapse_loss`) is milder, and homeostasis repairs more of it. The η sweeps are in `runs/fsdd/sweep_eta_*.json`.

To reproduce:

```bash
git clone https://github.com/Jakobovski/free-spoken-digit-dataset
python -m ftsnn.fsdd --recordings free-spoken-digit-dataset/recordings --out data/fsdd
python -m ftsnn.train --data data/fsdd --out runs/fsdd --epochs 30
python -m ftsnn.experiment --run runs/fsdd --data data/fsdd --tag neuron_loss
python -m ftsnn.analysis runs/fsdd/neuron_loss --trace-p 0.8
```

Recovery time in the analysis is measured from the post-lesion peak of the running H2 rate error until it is back within 0.05 of the healthy noise floor (about 0.17). A fixed ±10% band is never reached, even by an undamaged network, because a one-sample running average is noisy.

Equation numbers in code comments refer to the final report.

Runtime on 2 CPU cores: about 3 minutes to train, about 7 minutes for the A–D core experiment over 5 seeds, and about 2.5 minutes per seed for fine-tuning.

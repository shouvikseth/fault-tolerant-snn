# v2 study: what does a damaged SNN need to remember to recover?

**One-line result.** Restoring firing rates (rules B/C/D) recovers about 60% of the accuracy lost after 80% H1 neuron death. Two new label-free rules do better. Covariance redistribution, a closed-form fix with no learning, recovers 71%. Self-distillation from the healthy network recovers 95%, which is statistically indistinguishable from label-based fine-tuning. Across all rules, how well H2's *representation* is restored (CKA, ρ = +0.76) predicts accuracy far better than how well its *firing rates* are restored (ρ = −0.29).

Everything here is in `runs/v2/` (raw rows, tuning, `report/results.md` with all tables and tests, figures). The code is in `ftsnn/rules2.py`, `ftsnn/study.py`, `ftsnn/stats2.py` and `scripts/v2_jobs.py`.

## What changed from v1 (the evaluation fixes)

| v1 problem | v2 fix |
|---|---|
| One trained network | **5 networks** trained independently (5-fold cross-validation by FSDD take), plus 5 more trained with dropout |
| 300 test recordings | Every one of the **3,000 recordings** is a test sample exactly once (600 per fold) |
| eta and other settings tuned on the test set | **Validation split** (300 recordings per fold, damage seeds 100/101). The test set and seeds 0–4 were used once. Choices are in `runs/v2/tuning_report.json` |
| 3 seeds for FT and synapse loss, no tests | 5 damage seeds (3 for gradient-based arms) × 5 networks, identical masks across methods. Paired t-test on per-network AUDC, exact sign-flip test, pooled McNemar over 3,000 recordings |

Healthy test accuracy is 80.9% on average (79.5–84.0%) for standard networks and 78.5% for dropout networks.

## The ladder of rules (what each stores about the healthy network)

| Rule | Stores | Labels? |
|---|---|---|
| A none | nothing | no |
| B/C/D threshold / scaling / both (v1) | target rate per neuron | no |
| R oracle 1/(1−p) rescale | the damage fraction | no |
| M mean+variance matching of each H2 neuron's input drive | 2 numbers per neuron | no |
| E covariance redistribution: least-squares re-routing of each lost input's weight onto survivors that predict it, using the stored H1 correlation matrix | H1×H1 matrix | no |
| EM E then M | both | no |
| F self-distillation: match the healthy network's outputs on unlabeled audio | whole healthy network | no |
| P readout-only fine-tune (diagnostic) | — | yes |
| FT full fine-tune (upper bound) | — | yes |

## Main result: H1 neuron loss, 5 standard networks

Mean ± 95% CI over networks. AUDC = mean normalized accuracy over 10–80% damage.

| Rule | AUDC | A_norm at 80% | Lost accuracy recovered at 80% | Share of FT's gain (AUDC) |
|---|---|---|---|---|
| A none | 0.846 ± 0.028 | 0.52 ± 0.06 | — | — |
| D threshold + scaling (v1, retuned) | 0.937 ± 0.019 | 0.82 ± 0.03 | 62 ± 4% | 60 ± 3% |
| R oracle rescale | 0.887 ± 0.024 | 0.71 ± 0.03 | 38 ± 8% | 27 ± 8% |
| M mean+variance | 0.920 ± 0.021 | 0.78 ± 0.04 | 55 ± 8% | 49 ± 3% |
| **E covariance redistribution** | **0.954 ± 0.016** | **0.86 ± 0.02** | **71 ± 4%** | **71 ± 4%** |
| EM | 0.952 ± 0.016 | 0.86 ± 0.02 | 71 ± 2% | 70 ± 6% |
| **F self-distillation** | **0.991 ± 0.021** | **0.98 ± 0.03** | **95 ± 6%** | **96 ± 5%** |
| P readout only (labels) | 0.942 ± 0.023 | 0.72 ± 0.06 | 42 ± 10% | 63 ± 9% |
| FT full fine-tune (labels) | 0.998 ± 0.015 | 0.98 ± 0.02 | 96 ± 3% | — |

Key comparisons. Positive means the first rule is better. McNemar is pooled over 3,000 test recordings at 80% damage.
- **E vs D:** +1.7 points AUDC (paired t p = 0.003). E is better in all 5 damage seeds (McNemar p ≤ 0.002 in each).
- **F vs D:** +5.4 points (p = 4e-6). McNemar p < 1e-38 in every seed.
- **FT vs F:** +0.7 points, not significant (p = 0.07). The McNemar counts are balanced, e.g. 301 vs 312 recordings.
- **M vs D:** −1.7 points (p = 0.005). Matching mean and variance alone is *worse* than rate homeostasis.
- **R vs D:** −5.0 points (p = 0.0008). Homeostasis does much more than undo the 1/(1−p) loss of drive.
- **D vs B:** no difference (p = 0.24). Adding scaling to threshold adaptation buys nothing.

With 5 networks, the exact sign-flip test cannot go below p = 0.0625. Every rule beats A in 5/5 networks, which is that minimum.

![Neuron loss](runs/v2/report/curves_std_neuron.png)

## Why rate homeostasis stalls

![Rate error vs CKA](runs/v2/report/rate_vs_cka_std_neuron.png)

- B/C/D drive H2 rate error to about 5% but recover only about 60% of accuracy. F leaves rate error at 32% and recovers 95%. **Rates are the wrong target.**
- Linear CKA between damaged and healthy H2 activity tracks accuracy (Spearman ρ = +0.76 over 360 network × rule × level points; +0.90 in dropout networks). Rate error barely does (ρ = −0.29).
- **The readout probe says the damage is in H2's code, not just the readout.** Relearning only the readout with labels (P) gets 0.72 at 80% damage, below label-free D (0.82). So the fix has to reach H1→H2, which E and F do.

## Synapse loss and dropout training

- **Synapse loss (H1→H2)** is milder. Rate rules already recover 83% at 80% loss, and E, M and EM are not better than D (all |ΔAUDC| ≤ 0.002, p > 0.18). FT goes *above* the healthy network (A_norm 1.02), because 8 rounds of fine-tuning are extra training.
- **Dropout training (p = 0.3) does not make homeostasis unnecessary.** Standard and dropout networks collapse about equally without recovery (A_norm at 80%: 0.52 vs 0.50). Dropout does make the recovery rules work better: D 0.82 → 0.85, EM 0.86 → 0.88, the best local label-free result. The cost is about 2.4 points of healthy accuracy.

## Caveats to state in the report

- **Data:** FSDD (6 speakers, digits) re-encoded into SHD format, not SHD itself. zenkelab.org is blocked from the build environment. The pipeline will run unchanged on SHD.
- **Locality:** F is label-free but not local, since it needs a stored copy of the healthy network. E needs the H1×H1 correlation matrix, which a Hebbian rule could learn but which is not a per-neuron quantity. That is the honest trade-off: the more state a rule stores, the more it recovers.
- **Tuning grids:** the validation-chosen values for B (eta_th = 0.025) and for F/FT (lr = 3e-3) sit at the edge of their grids. Validation differences for B were tiny (0.783 vs 0.782).
- **Network count:** 5 networks limits the network-level sign-flip test to p ≥ 0.0625. The paired t-tests and the pooled McNemar tests over 3,000 recordings carry the significance claims.

## Reproduce

```bash
git clone https://github.com/Jakobovski/free-spoken-digit-dataset /tmp/fsdd
python -m ftsnn.study build --recordings /tmp/fsdd/recordings --out data/fsdd_all.h5
for k in 0 1 2 3 4; do python -m ftsnn.study train --data data/fsdd_all.h5 --out runs/v2 --fold $k;
                       python -m ftsnn.study train --data data/fsdd_all.h5 --out runs/v2 --fold $k --dropout 0.3; done
python scripts/v2_jobs.py tune | xargs -P4 -I{} sh -c "{}"
python scripts/v2_jobs.py pick
python scripts/v2_jobs.py test | xargs -P4 -I{} sh -c "{}"
python -m ftsnn.stats2 runs/v2/test runs/v2/report
```

Compute: about 2.5 hours on 4 CPU cores. Training takes about 5 minutes per network; the gradient-based arms (F, P, FT) take most of the time. `study run` resumes where it left off.

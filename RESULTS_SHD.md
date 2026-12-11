# v2 study on SHD, and how it compares with FSDD

**One-line result.** The FSDD ranking holds on the real Spiking Heidelberg Digits. Self-distillation (F) beats covariance redistribution (E/EM), which beats rate homeostasis (B/C/D), and H2 representation similarity (CKA) predicts accuracy far better than H2 rate error. But SHD is much harder on everything. Damage hurts about twice as much, rate homeostasis recovers only about 20% of the lost accuracy (vs 62% on FSDD), and E's lead over the rate rules grows from 1.7 to about 17 AUDC points.

Everything is in `runs/shd_v2/`: raw rows (`test/`), tuning (`tune/`, `tuning_report.json`, `hp.json`), full tables and tests (`report/results.md`) and figures (`report/*.png`). The FSDD numbers are from `RESULTS_v2.md` / `runs/v2/report/results.md`.

## What was the same and what had to change

Same: the 700→256→128→20 LIF network, 10 networks (5 standard, 5 with H1 dropout 0.3), 30 epochs, the same hyper-parameter grids tuned on validation with damage seeds 100/101, test damage seeds 0–4 (0–2 for gradient-based arms), the same 9 damage levels, and the same rules A, B, C, D, R, M, E, EM, F, P and FT.

Changed, because SHD is not FSDD:

| | FSDD (v2) | SHD |
|---|---|---|
| Test set | 5 folds by take, 600 recordings each, each net has its own | Official SHD test set, **2,264 recordings shared by all 5 nets** (mostly unseen speakers) |
| Validation | 300 recordings from another take block | **One whole training speaker held out per network** (speakers 0, 1, 2, 7, 9), to mirror the unseen-speaker test |
| Training set | 2,100 recordings | 7,158–7,386 recordings |
| Neuron time constants | τ_mem 20 ms, τ_syn 5 ms | **τ_mem 50 ms, τ_syn 20 ms**. The FSDD values gave only ~33% validation accuracy on SHD after 10 epochs. 8 settings were compared on fold-0 validation (`runs/shd_v2/logs/probe_*.log`, `scripts/shd_tau_probe.py`), and 50/20 ms gave ~45%. |
| McNemar test | pooled over 3,000 distinct recordings | **per network** (2,264 recordings each), because pooling would count each test recording five times |

Healthy test accuracy is **49.2%** on average for standard networks (40.6–53.7%) and 47.0% for dropout networks, against 80.9% / 78.5% on FSDD. That is in the usual range for a small feedforward LIF network on SHD (recurrent networks reach 70–90%), so the absolute numbers are low but the damage-and-recovery comparisons are still valid. Speaker-held-out validation accuracy is lower and noisier (20–47%), so the tuning grids came out flat (e.g. B: 0.225 vs 0.224 validation AUDC across η). Chosen values: η_th 0.05, η_w 0.002, ridge 1e-3, F and FT lr 1e-3, probe lr 5e-3.

## Main result: H1 neuron loss, 5 standard networks

AUDC = mean normalized accuracy (A_norm) over 10–80% damage. Mean ± 95% CI over networks.

| Rule | AUDC SHD | AUDC FSDD | A_norm @80% SHD | A_norm @80% FSDD | Lost accuracy recovered @80% SHD | same, FSDD |
|---|---|---|---|---|---|---|
| A none | 0.521 ± 0.041 | 0.846 | 0.21 ± 0.04 | 0.52 | — | — |
| B threshold | 0.676 ± 0.017 | 0.936 | 0.37 ± 0.02 | 0.82 | 20 ± 5% | 62% |
| D threshold + scaling | 0.676 ± 0.018 | 0.937 | 0.37 ± 0.02 | 0.82 | 19 ± 5% | 62% |
| R oracle 1/(1−p) | 0.502 ± 0.042 | 0.887 | 0.21 ± 0.02 | 0.71 | −1 ± 3% | 38% |
| M mean + variance | 0.642 ± 0.038 | 0.920 | 0.32 ± 0.04 | 0.78 | 14 ± 3% | 55% |
| **E covariance redistribution** | **0.844 ± 0.027** | 0.954 | **0.54 ± 0.06** | 0.86 | **42 ± 6%** | 71% |
| EM | 0.850 ± 0.028 | 0.952 | 0.56 ± 0.08 | 0.86 | 45 ± 8% | 71% |
| **F self-distillation** | **0.922 ± 0.023** | 0.991 | **0.85 ± 0.04** | 0.98 | **81 ± 5%** | 95% |
| P readout only (labels) | 0.871 ± 0.024 | 0.942 | 0.71 ± 0.03 | 0.72 | 63 ± 3% | 42% |
| FT full fine-tune (labels) | 0.907 ± 0.029 | 0.998 | 0.84 ± 0.04 | 0.98 | 80 ± 5% | 96% |

Key comparisons on SHD (positive = first is better; McNemar per network at 80% damage over 25 network × seed pairs, 15 for F):
- **E vs D: +16.8 points AUDC** (paired t p = 3e-5). E is significantly better in 25 of 25 network × seed pairs. On FSDD this gap was only +1.7.
- **F vs EM: +7.1 points** (p = 0.002), F better in 15 of 15 pairs.
- **F vs FT: F is 1.5 points *better*** (p = 0.02; McNemar significant in only 3 of 15 pairs, 2 favouring F). Label fine-tuning has no edge on SHD, likely because training on the training speakers does not carry over to the unseen test speakers, while distillation copies the healthy network's behaviour.
- **M vs D: −3.4 points** (p = 0.01). Mean+variance matching is again worse than plain rate homeostasis.
- **R vs D: −17.4 points** (p = 4e-5). The oracle 1/(1−p) rescale does nothing on SHD.
- **D vs B:** no difference (p = 0.69), same as FSDD.

**Rates are still the wrong target, and more clearly so.** Across label-free rules, networks and levels, Spearman ρ between A_norm and H2 CKA is **+0.91** (FSDD +0.76), and with H2 rate error it is −0.51 (FSDD −0.29). D gets H2 rate error down to 12% but recovers only 19% of the lost accuracy. F leaves 69% rate error and recovers 81%.

**The readout probe flips.** On FSDD, readout-only relearning (P, 0.72 at 80%) was worse than label-free D (0.82), which said the damage was in H2's code. On SHD, P (0.71) is far better than D (0.37) and E (0.54). So on SHD a large part of what is lost can be fixed by the readout alone, and the label-free rules are leaving that on the table. F and FT, which can change the readout, are the only ones that capture it.

![Neuron loss on SHD](runs/shd_v2/report/curves_std_neuron.png)

![Rate error vs CKA on SHD](runs/shd_v2/report/rate_vs_cka_std_neuron.png)

## Synapse loss (H1→H2)

| Rule | AUDC SHD | AUDC FSDD | A_norm @80% SHD | A_norm @80% FSDD |
|---|---|---|---|---|
| A none | 0.599 ± 0.031 | 0.922 | 0.28 | 0.67 |
| D | 0.756 ± 0.044 | 0.983 | 0.45 | 0.94 |
| M | 0.738 ± 0.031 | 0.981 | 0.41 | 0.94 |
| **E** | **0.885 ± 0.028** | 0.981 | **0.58** | 0.93 |
| EM | 0.904 ± 0.019 | 0.981 | 0.63 | 0.93 |
| FT (labels) | 0.937 ± 0.021 | 1.015 | 0.92 | 1.02 |

On FSDD synapse loss was mild and the new rules were no better than D. **On SHD synapse loss is severe and E beats D by 12.9 points** (p = 5e-5, significant in 20 of 25 pairs). EM adds a further 1.9 points over E (p = 0.03). The FSDD conclusion "for synapse loss, rate homeostasis is enough" does not carry over.

## Dropout training

| Rule | AUDC standard | AUDC dropout | FSDD standard | FSDD dropout |
|---|---|---|---|---|
| A none | 0.521 | **0.734** | 0.846 | 0.861 |
| D | 0.676 | 0.854 | 0.937 | 0.955 |
| E | 0.844 | 0.914 | 0.954 | 0.959 |
| EM | 0.850 | **0.931** | 0.952 | 0.962 |

On FSDD, dropout barely changed the unrecovered collapse. **On SHD dropout matters a lot**: with no recovery at all, AUDC goes from 0.52 to 0.73, and dropout + EM (0.931, A_norm 0.78 at 80%) is the best local label-free result, about as good as F on standard networks. The price is the same as on FSDD, about 2.2 points of healthy accuracy (49.2% → 47.0%). Homeostasis is still needed on top: EM adds 20 points over A even in dropout networks.

## What carries over from FSDD and what does not

Carries over:
1. The ladder F > E/EM > B/C/D > M > R, with every rule better than nothing.
2. Representation similarity (CKA), not rate error, predicts recovered accuracy.
3. Threshold and scaling are interchangeable (B = C = D), and matching mean and variance alone is worse than rate homeostasis.
4. Self-distillation is as good as label fine-tuning, and on SHD it is slightly better.

Does not carry over:
1. **How much rate homeostasis buys.** 62% of lost accuracy on FSDD vs 19% on SHD. FSDD made the v1 rules look much stronger than they are on a harder task.
2. **E's advantage** grows from marginal to large (+1.7 → +16.8 AUDC points), and it now also wins for synapse loss.
3. **The readout diagnostic.** On SHD relearning the readout alone recovers most of the loss, so the label-free rules leave a lot unrecovered at the output layer.
4. **Dropout** goes from a small help to a large one.

## Caveats

- Healthy accuracy is ~49%, so A_norm is relative to a weak network, and 1 point of A_norm is about 0.5 points of absolute accuracy. A recurrent SNN would be needed to get SHD accuracy into the 70–90% range.
- τ_mem and τ_syn differ from the FSDD runs (50/20 ms vs 20/5 ms). They were chosen on validation only, but it means the SHD and FSDD networks are not identical.
- Validation uses one unseen speaker per network and is noisy, so the hyper-parameter grids are nearly flat. Since the choices barely change validation scores, this should not change the ranking.
- All 5 networks share one test set, so network-level CIs reflect training variability, not test-set sampling. With 5 networks the sign-flip test cannot go below p = 0.0625. The paired t-tests and per-network McNemar tests carry the significance claims.

## Reproduce

```bash
# put shd_train.h5 and shd_test.h5 in data/shd (not in git)
SHD_DIR=data/shd bash scripts/shd_driver.sh    # resumable; writes runs/shd_v2
```

Compute: about 7 hours of wall time on 4 CPU cores (training ~45 min, tuning ~1 h, test sweep ~5 h). The driver resumes after interruptions: training checkpoints every epoch, and result rows are written after each condition.

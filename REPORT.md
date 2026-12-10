# Local homeostatic and label-free recovery in fault-tolerant SNNs

Dec 9, 2026 · Shouvik Seth, Zeba Afreen, Shaunak Vidwans, Sridevi Mudiyanur Ramamurthy

## The story in one paragraph

We set out to show that a spiking network could heal itself the way neurons do, by keeping their firing rates steady. It half worked. When we killed 80% of a hidden layer, homeostasis brought the firing rates back almost perfectly, but only about 60% of the lost accuracy. Chasing that gap taught us that damage does not just make the network quieter; it scrambles *which* inputs drive each neuron. A repair rule that only remembers firing rates cannot see this. Rules that remember more about the healthy network can: one that remembers how inputs co-vary recovers 71%, and one that remembers the healthy network's outputs recovers 95%, matching retraining with labels. The lesson is that self-repair should aim to restore the structure of the neural code, not its activity level, and that the right question for hardware is how much memory of its healthy self a chip can afford.

## 1. The puzzle: firing rates come back, accuracy doesn't

Neuromorphic chips run spiking networks in silicon, and silicon fails: neurons die, synapses drop out, and nobody is standing by with a labelled dataset to retrain the network. Brains face the same problem and handle it with homeostasis. When a neuron loses input, it lowers its threshold or scales up its remaining synapses until its firing rate returns to a set point (Turrigiano; Zenke and Gerstner). Astrocyte-inspired self-repair for SNNs builds on the same idea (Rastogi et al.; Han et al.).

So we built that. We trained a 700–256–128–20 leaky integrate-and-fire network on spoken digits and removed H1 neurons in steps up to 80%. After each step, every neuron ran a local, label-free rule: adapt its threshold (B), scale its input gain (C), or both (D).

The rules did exactly what they were designed to do. At 80% neuron loss they pulled H2 firing rates back to within about 5% of their healthy values, from a 96% error with no repair. Accuracy did not follow. Without repair the network kept 52% of its healthy accuracy; with homeostasis it kept 82%. That is a real rescue, but about 40% of what was lost stayed lost, even though by the rules' own measure the network looked healed.

That gap is the puzzle this report is about: **if the neurons are firing at the right rates again, what is still broken?**

## 2. Making sure the puzzle is real

Our first version had three weaknesses a sceptic would spot. All of them could have created or hidden the gap, so we fixed them before chasing it.

| Problem in the first version | Why it mattered | What we did |
| --- | --- | --- |
| One trained network | The gap could be a quirk of that network | 5 networks per regime, trained independently by 5-fold cross-validation |
| 300 test recordings | Differences under about 5 points were noise | All 3,000 recordings used, each as test data exactly once |
| Adaptation rates tuned on the test set | Optimistic, biased numbers | All settings chosen on a separate validation split, with separate damage seeds |

Every rule now sees identical damage masks and identical unlabelled recovery data, so rules are compared pairwise, network by network. Retuned this way, rate homeostasis did a little better than before (82% vs 77% of healthy accuracy at 80% loss). The gap did not close. The puzzle is real. Details are in Appendices A and B.

## 3. The clue: the code is scrambled, not quieted

Two measurements told us what homeostasis misses.

**First clue: the readout cannot fix it.** If damage only shrank or shifted H2's activity, retraining the final readout layer with labels should recover most of the accuracy. It did not. Readout-only retraining (P) reached 72% of healthy accuracy at 80% neuron loss. That is worse than label-free homeostasis (82%), even with labels. The class information in H2 is not just rescaled; it is rearranged in a way a new readout cannot undo.

**Second clue: similarity predicts accuracy, rates do not.** We measured how much H2's activity across recordings still resembles the healthy network's, using linear centred kernel alignment (CKA; Kornblith et al.). Across every label-free rule, network and damage level (n = 360), CKA tracks accuracy closely (Spearman ρ = +0.76). Firing-rate error barely does (ρ = −0.29). Homeostasis gives the lowest rate error of all rules but not the highest accuracy.

![H2 rate error and H2 CKA against accuracy at 80% damage](runs/v2/report/rate_vs_cka_std_neuron.png)

*Figure 1. At 80% neuron loss, each point is one network under one rule. Left: rate homeostasis (B–D) has the lowest rate error but not the highest accuracy. Right: CKA with the healthy H2 representation orders the rules by accuracy.*

The picture that emerges is simple. After neuron death, each H2 neuron gets the right *amount* of drive back from homeostasis, but from a different mix of inputs, so it responds to different sounds than before. A rule that only measures its own firing rate is blind to this. This matches Zenke and Gerstner's warning that single set-point homeostasis can erase selectivity, and spike-coding theory, where compensation for lost neurons happens at the level of the population code (Denève et al.).

## 4. The fix: give the repair rule more memory

If homeostasis fails because it remembers only one number per neuron, the natural experiment is to let repair rules remember more about the healthy network and see how far each step up gets. We built a ladder of label-free rules, each storing more than the last:

- **M, mean and variance matching** remembers 2 numbers per H2 neuron: the mean and spread of its input current. After damage it rescales and shifts that current to match.
- **E, covariance redistribution** remembers how H1 neurons fire together (an H1 × H1 correlation matrix). When an input dies, its weight is re-routed onto the survivors that used to fire with it, in closed form, with no training.
- **F, self-distillation** remembers the whole healthy network and uses its outputs as a teacher on unlabelled recordings.

We compared these against rate homeostasis, an oracle that simply rescales by 1/(1−p), and label-based fine-tuning as the ceiling. Means ± 95% CI over 5 networks, at 80% H1 neuron loss:

| Rule | Remembers about the healthy net | Accuracy kept (A/A0) | Lost accuracy recovered |
| --- | --- | --- | --- |
| A: no repair | nothing | 0.52 ± 0.06 | — |
| R: oracle 1/(1−p) rescale | the damage fraction | 0.71 ± 0.03 | 38 ± 8% |
| M: mean + variance | 2 numbers per neuron | 0.78 ± 0.04 | 55 ± 8% |
| D: rate homeostasis | 1 number per neuron | 0.82 ± 0.03 | 62 ± 4% |
| E: covariance redistribution | H1 co-firing structure | 0.86 ± 0.02 | 71 ± 4% |
| F: self-distillation | the whole network | 0.98 ± 0.03 | 95 ± 6% |
| FT: fine-tuning with labels | labels | 0.98 ± 0.02 | 96 ± 3% |

![Normalized accuracy vs. H1 neuron loss for each recovery rule](runs/v2/report/curves_std_neuron.png)

*Figure 2. Normalized accuracy against H1 neuron loss, mean and 95% CI over 5 networks. Self-distillation (F) tracks fine-tuning (FT); covariance redistribution (E, EM) sits above rate homeostasis (D).*

The ladder mostly climbs, and where it does not, it teaches something.

- **Remembering how inputs co-vary beats remembering rates.** E beats homeostasis in every damage seed (paired t p = 0.003 across networks; McNemar p ≤ 0.002 per seed over 3,000 recordings). It works because under neuron death the surviving H1 spikes are unchanged, so the healthy H2 current is an exact target that correlated survivors can stand in for.
- **Remembering the healthy outputs is enough to match labels.** F is indistinguishable from fine-tuning (Δ = 0.7 points of AUDC, p = 0.07; 301 vs 312 recordings where only one was right). Labels were never the missing ingredient; knowledge of the healthy function was.
- **More numbers are not automatically better.** M stores twice as much per neuron as homeostasis but does worse (p = 0.005). It restores the statistics of each neuron's input without restoring what that input means, which is the same mistake in a more elaborate form.
- **Homeostasis is much more than a volume knob.** The oracle 1/(1−p) rescale is 5 AUDC points worse than D (p < 0.001), so local adaptation is doing real, neuron-specific work.

One result was flat: adding synaptic scaling to threshold adaptation (D vs B) changed nothing (p = 0.24).

## 5. Two twists

**Synapse loss is a different, easier injury.** When we cut random H1→H2 synapses instead of killing neurons, damage hurt less (67% of healthy accuracy at 80% loss with no repair), and rate homeostasis alone recovered 83% of the loss. The richer rules M, E and EM added nothing (|ΔAUDC| ≤ 0.002, p > 0.18). Each H2 neuron loses a different random subset of its inputs, so what it hears stays a fair sample of the original and a gain adjustment is close to the right repair. Neuron death is different: every H2 neuron loses the *same* inputs, which changes what the whole layer encodes. Which repair you need depends on the kind of fault.

**Training for robustness does not replace repair.** We trained a second set of networks with dropout on H1 (30% of neurons silenced per sample). Without repair they collapsed just as badly (50% of healthy accuracy at 80% loss, vs 52% for standard networks). With repair they did better: homeostasis kept 85% instead of 82%, and covariance redistribution plus mean/variance matching kept 88%, the best of any local, closed-form rule. The cost was 2.4 points of healthy accuracy. Robust training and self-repair are complements, not substitutes.

## 6. Why this matters

**For neuromorphic hardware,** it changes the design question. Most fault tolerance today either assumes faults are detected and mapped around (ReSpawn, RescueSNN; Putra et al.) or needs labelled retraining. Our results show a middle path: a chip that keeps a compact memory of its healthy self can repair itself without labels, and the amount of memory sets how much it recovers. Rates cost 1 number per neuron and buy about 60%. An input-correlation matrix buys about 70% with a closed-form update and no backpropagation. A stored snapshot of the healthy network's outputs buys about 95%. Designers can now trade memory against resilience deliberately instead of guessing.

**For how we evaluate self-repair,** it shows that restored activity is a misleading success signal. A self-repair rule can report "rates back to target" while 40% of the lost function is still gone. Representation similarity (CKA) is a much better proxy, and a cheap one to monitor.

**For neuroscience,** it gives a concrete, testable reason why the brain might need more than firing-rate homeostasis after injury: rate set points restore excitability, but restoring function needs mechanisms that see the structure of activity, such as correlation-based or Hebbian plasticity.

**For our own project,** it turns a half-negative result ("homeostasis only recovers half") into an explanation and a measured trade-off, backed by an evaluation that holds up: 5 networks, 3,000 test recordings, validation-only tuning and paired tests.

## 7. Takeaways

1. **Healthy firing rates do not mean a healthy network.** Rate homeostasis restores rates to within 5% but recovers only about 60% of the accuracy lost at 80% neuron death.
2. **Damage scrambles the code, not just its volume.** Retraining the readout with labels cannot fix it (72%), and representation similarity predicts accuracy (ρ = +0.76) where rate error does not (ρ = −0.29).
3. **What a repair rule remembers decides what it can restore.** Rates: 62%. Input correlations: 71%. Healthy outputs: 95%.
4. **Labels are not required to fully recover.** Self-distillation from the healthy network matches supervised fine-tuning.
5. **Remembering more is only useful if it is the right thing.** Matching each neuron's input mean and variance does worse than plain homeostasis.
6. **The injury decides the cure.** For random synapse loss, simple homeostasis is already enough; for neuron death, structure-aware repair wins.
7. **Robust training and self-repair stack.** Dropout-trained networks do not avoid the collapse, but they repair better (88% kept with the best local rule).
8. **Measure what you mean.** With one network and 300 test recordings our first results were within noise; 5 networks, 3,000 recordings and validation-only tuning made every claim here checkable.

## What we can't claim yet

- **Dataset.** Results use FSDD (6 speakers, 10 digits) encoded into SHD format, not SHD itself. The pipeline runs unchanged on SHD once its host is reachable, which is the most important next step.
- **Locality.** F needs a stored copy of the healthy network, and E needs a matrix over pairs of H1 neurons. Only A–D and M are strictly per-neuron.
- **Statistical resolution.** Five networks limit the exact sign-flip test to p ≥ 0.0625. Significance claims rest on paired t-tests across networks and pooled McNemar tests over 3,000 recordings.
- **Tuning grids.** The chosen η\_θ (0.025) and the F/FT learning rate (3 × 10⁻³) sit at the edge of their validation grids, though validation differences for η\_θ were under 0.1 point.
- **Fault types.** We model random silent neurons and lost synapses. Stuck-on (saturated) neurons, targeted damage and threshold drift are untested.
- **Next steps.** Learn E's correlation matrix online with a Hebbian trace. Replace the full teacher in F with stored calibration logits. Test a wider H1 to see whether redundancy limits E.

## Appendix A: Methods

### Data

We use the Free Spoken Digit Dataset (FSDD): 3,000 recordings of the digits 0–9 by 6 speakers, 50 takes each, at 8 kHz. The Spiking Heidelberg Digits (SHD) host was unreachable from our build environment, so we encode FSDD into SHD's format. A cochlea-like front end computes 70 mel bands (50 Hz–4 kHz, 1 ms hop, 25 ms window). It normalizes log energy to the top 60 dB of each utterance and gives each band 10 thermometer-coded level neurons, for 700 input channels. An active level neuron fires with probability 0.05 per millisecond. Spikes are binned into 100 steps of 10 ms.

### Network

A feed-forward LIF network, 700 → H1 (256) → H2 (128) → 20 readout, with current-based synapses (τ\_syn = 5 ms, τ\_mem = 20 ms, threshold 1). The class is the maximum over time of the non-spiking readout membrane. Training uses surrogate gradients (fast sigmoid), Adam (lr 10⁻³, cosine schedule, 30 epochs, batch 128) and a mild firing-rate penalty. A second set of networks is trained with H1 neuron dropout (p = 0.3, one mask per sample held fixed across time steps), to test whether training for robustness makes recovery unnecessary.

### Damage

Neuron loss silences a random, nested subset of H1 neurons: the neurons removed at 20% include those removed at 10%. We apply levels of 0–80% in steps of 10%. Synapse loss removes a nested random subset of H1→H2 synapses over the same levels. Damage accumulates and recovery state carries over between levels, as in a chip that degrades over time.

### Recovery rules

After each damage level, a rule runs on unlabeled training recordings; the network is then frozen and evaluated. The rules form a ladder of how much they store about the healthy network.

| Rule | What it does | Stores about the healthy net | Labels |
| --- | --- | --- | --- |
| A: none | Same recovery window, rules off | Nothing | No |
| B: threshold | V\_th,i += η\_θ (r̂\_i − r\*\_i) | Target rate r\*\_i per neuron | No |
| C: synaptic scaling | Gain g\_i ×= 1 + η\_w (r\*\_i − r̂\_i)/r\*\_i on all inputs of neuron i | Target rate per neuron | No |
| D: both | B and C together | Target rate per neuron | No |
| R: oracle rescale | H2 input gain = 1/(1 − p) | The damage fraction p | No |
| M: mean + variance matching | Per H2 neuron, gain and bias that restore the mean and std of its input drive | 2 numbers per neuron | No |
| E: covariance redistribution | Least-squares re-routing of each lost input onto correlated survivors | H1 × H1 spike correlation matrix | No |
| EM: E then M | Both | Both | No |
| F: self-distillation | Match the healthy network's output distribution (KL), 60 Adam steps per level | The healthy network | No |
| P: readout probe | Retrain only the readout weights, 60 steps | — | Yes |
| FT: fine-tuning | Retrain all weights, 60 steps (upper bound) | — | Yes |

Rules B–D update online with a running rate r̂\_i(t+1) = λ r̂\_i(t) + (1 − λ) s\_i(t), λ = 0.99, over 20 batches of 128 recordings per level. R, M, E and EM are closed-form and recomputed from the healthy reference at every level.

Rule E is the main new local rule. If S are an H2 neuron's surviving inputs (plus a constant) and D its lost inputs, the lost spikes are predicted from the survivors using the stored second-moment matrix K = E\[s sᵀ\] of H1 activity:

```latex
B = (K_{SS} + \lambda I)^{-1} K_{SD}, \qquad W'_{S} = W_{S} + W_{D} B^{\top}
```

This is the label-free least-squares solution that best reconstructs each H2 neuron's healthy input current from what remains.

## Appendix B: Experimental design and statistics

Every recording is a test sample exactly once, and no test data is used for tuning.

- **Five networks by cross-validation.** FSDD is split into 5 folds by take: fold k tests takes 10k to 10k+9 (600 recordings). Five further takes (300 recordings) form a validation set, and the remaining 2,100 recordings train the network. This gives 5 independently trained networks per training regime (standard and dropout), 10 in total, with 3,000 test recordings pooled.
- **Validation tuning.** η\_θ, η\_w, the ridge λ of rule E and the learning rates of F, P and FT are chosen by mean validation accuracy over damage levels 10–80%, using damage seeds 100 and 101. Chosen: η\_θ = 0.025, η\_w = 10⁻³, λ = 10⁻³, lr = 3 × 10⁻³ for F and FT, 2 × 10⁻² for P. D uses the B and C choices.
- **Paired damage.** Test runs use damage seeds 0–4 (0–2 for the gradient-based F, P and FT). Every rule sees the same masks and the same recovery data for a given network and seed.

Metrics:

- **Normalized accuracy** A\_norm = A / A0, where A0 is the network's healthy test accuracy.
- **AUDC**: mean A\_norm over damage levels 10–80%.
- **Lost accuracy recovered** at 80%: (A\_rule − A\_none) / (A0 − A\_none).
- **Share of fine-tuning's gain**: (AUDC\_rule − AUDC\_none) / (AUDC\_FT − AUDC\_none).
- **H2 rate error**: mean relative deviation of H2 firing rates from r\*.
- **H2 CKA**: linear centered kernel alignment between damaged and healthy H2 spike counts on 256 fixed training recordings.

The network is the unit of analysis: damage seeds are averaged within each network, and we report means with 95% t-intervals over the 5 networks. Rules are compared with a paired t-test on per-network AUDC and an exact sign-flip permutation test. With 5 networks the sign-flip test cannot go below p = 0.0625. For extra resolution we also run a McNemar test at 80% damage, pooled over all 3,000 test recordings, separately for each damage seed.

## References

1. Cramer, B., Stradmann, Y., Schemmel, J., Zenke, F. (2022). The Heidelberg spiking data sets for the systematic evaluation of spiking neural networks. *IEEE TNNLS*. [arXiv:1910.07407](https://arxiv.org/abs/1910.07407)
2. Zenke, F., Gerstner, W. (2017). Hebbian plasticity requires compensatory processes on multiple timescales. *Phil. Trans. R. Soc. B*. [PMC5247595](https://pmc.ncbi.nlm.nih.gov/articles/PMC5247595)
3. Denève, S., Alemi, A., Bourdoukan, R. (2017). The brain as an efficient and robust adaptive learner. *Neuron*. [arXiv:1705.08031](https://arxiv.org/abs/1705.08031)
4. Rastogi, M., Lu, S., Islam, N., Sengupta, A. (2021). On the self-repair role of astrocytes in STDP enabled unsupervised SNNs. *Frontiers in Neuroscience*. [PMC7841294](https://pmc.ncbi.nlm.nih.gov/articles/PMC7841294)
5. Han, Z., Islam, A. N., Sengupta, A. (2022). Astromorphic self-repair of neuromorphic hardware systems. [arXiv:2209.07428](https://arxiv.org/abs/2209.07428)
6. Putra, R. V. W., Hanif, M. A., Shafique, M. (2021). ReSpawn: energy-efficient fault-tolerance for spiking neural networks considering unreliable memories. *ICCAD*. [arXiv:2108.10271](https://arxiv.org/abs/2108.10271)
7. Putra, R. V. W., Hanif, M. A., Shafique, M. (2023). RescueSNN: enabling reliable executions on spiking neural network accelerators under permanent faults. *Frontiers in Neuroscience*. [PMC10130579](https://pmc.ncbi.nlm.nih.gov/articles/PMC10130579)
8. Jordan, K., Sedghi, H., Saukh, O., Entezari, R., Neyshabur, B. (2023). REPAIR: renormalizing permuted activations for interpolation repair. *ICLR*. [arXiv:2211.08403](https://arxiv.org/abs/2211.08403)
9. Kornblith, S., Norouzi, M., Lee, H., Hinton, G. (2019). Similarity of neural network representations revisited. *ICML*. [arXiv:1905.00414](https://arxiv.org/abs/1905.00414)
10. Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the knowledge in a neural network. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
11. Zenke, F., Ganguli, S. (2018). SuperSpike: supervised learning in multilayer spiking neural networks. *Neural Computation*. [arXiv:1705.11146](https://arxiv.org/abs/1705.11146)
12. Turrigiano, G. (2012). Homeostatic synaptic plasticity: local and global mechanisms for stabilizing neuronal function. *Cold Spring Harb. Perspect. Biol.*
13. Jackson, Z. et al. Free Spoken Digit Dataset. [GitHub](https://github.com/Jakobovski/free-spoken-digit-dataset)
14. Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation*.

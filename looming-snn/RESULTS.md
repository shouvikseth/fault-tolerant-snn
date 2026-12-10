# Results: fixed vs adaptive vs two-way threshold LIF on CARLA-DVS

CS 525 project: "Adaptive Spiking Neural Dynamics for Robust Event-Based Looming Detection".

- **Round 2 (2026-12-06):** hits only count in a window before the collision, and there is a new two-way threshold rule (Model C).
- **Round 3:** a wider tuning search for C, in its own section below.
- **Final results (2026-12-10): start here.** A / B / C / C+gate under one frozen protocol, consolidating rounds 4 to 9. It comes right after Setup.
- **Round 9 (2026-12-10):** a blackout gate for C's homeostasis, which pauses it when the whole sensor suddenly goes quiet. It comes first, below.
- **Round 8 (2026-12-10):** limits how fast C's threshold can fall, instead of how far. It comes first, below.
- **Round 7 (2026-12-10):** a targeted model change for event loss (review step 4): neighbour pooling, longer integration, and a floor on C's threshold drop. It comes first, below.
- **Round 6 (2026-12-10):** stress test (review step 3), which looks at where each model breaks under event loss, noise, burst dropout and combinations of them. It comes first, below.
- **Round 5 (2026-12-10):** threshold controls (review step 2), which test whether the gains come from adaptive dynamics or from a looser decision threshold. It comes first, below.
- **Round 4 (2026-12-10):** the round-2 models re-scored with a timely-warning metric, startup alarms counted separately, and false alarms per minute. It comes first, below.
- **Round 1 (no window):** at the end of this file.

The network is hand-designed with no learned weights. The Final results section is the report-ready summary; the rounds below it are the working notebook.

## Setup

### Data

- **Source:** CARLA-DVS, Schubert et al. 2025 (figshare `10.25377/sussex.29114609`, CC BY 4.0). All 1,406 sequences, and the archive's md5 matches the published checksum.
- **Positives (770):** 420 cars and 350 `pedestrians`.
- **Negatives (636):** 294 none, 167 none_with_traffic, and 175 none_with_crossing. **That last class is missing from the readme; we treat it as a negative.**
- **Format:** 640×480 sensor, 10 ms simulator step. `t_end` runs up to about 7 s (positives have a median of about 2.1 s).
- **Splits:** 50/20/30 train/val/test, stratified by `coll_type`, over 5 split seeds.
- **Binning:** a 12×9 grid of cells and 10 ms bins, with polarities merged (`data/carla_binned.npz`).

### Network (shared by every model)

- **Neurons:** one LIF neuron per cell, 108 in total. τ_m = 20 ms, reset by subtraction.
- **Regions:** left, center and right are thirds of the grid columns. The region rate is smoothed with τ = 25 ms.
- **Looming score:** the maximum over the three regions.

### Threshold rules

| Model | Threshold | Free parameters |
|---|---|---|
| A fixed | V_th = V_th0 | — |
| B adaptive (up only, the proposal's rule) | V_th = V_th0 + α·A(t), with A(t+1) = λA + (1−λ)S | α, λ |
| C two-way (homeostatic) | V_th = V_base(t) + α·A(t), with V_base = V_th0 · clip(exp(κ(H − h*)/h*), 1/16, 16) and H(t+1) = λ_h·H + (1−λ_h)·S | α, λ, κ, h*, λ_h |

How Model C works:
- H is a slow trace of the neuron's own spikes, about 0.5 to 2 s. It starts at h*, so every model starts at V_th0.
- A neuron that stays quieter than its target rate h* lowers its baseline, below V_th0 if it needs to. A neuron that stays busier raises it.
- The fast term α·A is B's rule, unchanged. So C = B + homeostasis, and κ = 0 gives back exactly B.

### Decision rule (same for all models)

- **Alarm:** the first 10 ms bin in [100 ms, t_end) where score ≥ θ. Each sequence gets one alarm.
- **Hit window W = 1.0 s or 1.5 s:**
  - On a collision sequence, the alarm is a hit only if it falls in the last W before t_end.
  - An earlier alarm is **premature**. It counts as a miss, and the premature rate is reported separately.
  - Any alarm on a non-collision sequence is a false alarm.

### Fairness

- V_th0 is held fixed and matched across models at 256, 512, 1024, 2048 and 4096. Model A's validation F1 is nearly flat in V_th0, so tuning it by itself was unstable.
- For each (seed, V_th0, W), every model tunes its own free parameters **and** θ on the validation split, at the default condition only.
- Model selection is by val F1; ties go to longer median warning time, then fewer spikes.

### Test conditions

| Condition | Levels |
|---|---|
| Density | keep 40% of events / unchanged / every event duplicated (×2) |
| Noise | uniform noise at 2 and 8 events per px per s |
| Speed | `vel` tertiles of the positive sequences, with all negatives |

The tuned parameters are frozen before testing.

## Final results (`results/final/`): report-ready

This section replaces rounds 4 to 9 for the report. Those rounds stay below as the lab notebook that got us here. **Every number in this section comes from one run, `scripts/final.py`, under one protocol.**

### Models

| Model | Threshold rule | Role in the report |
|---|---|---|
| A fixed | V_th = V_th0 | Baseline |
| B adaptive (the proposal's rule) | V_th0 + α·A(t), rising only | **The controlled test of the proposal:** A vs B differ only in this rule |
| C two-way (homeostatic) | V_base(t) + α·A(t), where V_base can fall below V_th0 | Extension (round 2) |
| **C+gate (final C)** | C, plus homeostasis pauses when whole-sensor input falls below 0.8 × its recent (300 ms) average, for at most 300 ms | **Final extension** (round 9). The gate settings are fixed here, not picked again for each seed |

Plain C is kept in the tables so the cost and benefit of the gate can be seen. In the report, "Model C" means C+gate.

### Protocol (frozen; no test data used for any choice)

- **Neurons:** frozen from round 2 (`results/sweep_abc`, W = 1.5 s rows), at matched V_th0 ∈ {1024, 2048}. α, λ (B) and κ, h*, λ_h (C) were tuned on validation there.
- **Readout:** each model's θ is the most sensitive value that keeps **clean validation** false alarms at or below **0.5 per minute** (main result) or 1.0 per minute (check). This compares the models at equal false-alarm cost. Round 5 showed that a shared θ unfairly penalizes B and C.
- **Metric** (`looming_snn/timely.py`):
  - Alarms are rising edges of score ≥ θ, held for 1 s.
  - The first 300 ms after the stream starts is reported separately.
  - A positive is **timely** if the first alarm after startup lands in the last 1.5 s before impact. An alarm before that window is **early**; no alarm is a **miss**.
  - F1 is computed from timely hits; any alarm on a negative after startup is a false positive.
  - False alarms per minute are counted on negatives.
  - 18 positives with t_end ≤ 400 ms are excluded.
- **Runs:** 5 split seeds × 2 V_th0 give n = 10 paired runs. Differences are reported as mean [95% t-CI], plus the number of runs in which the first model wins.
- **Conditions:** 30 in total, each generated once per seed and shared by every model:
  - the proposal's conditions (density, noise, speed)
  - event-loss, noise and blackout severity sweeps
  - 7 combinations of those

![headline](results/final/fig_final_headline.png)
![robustness](results/final/fig_final_robustness.png)

### 1. Proposal conditions (θ at 0.5 false alarms per minute)

Timely F1 (false alarms per minute in brackets):

| Condition | A | B | C | **C+gate** | B − A | C+gate − A |
|---|---|---|---|---|---|---|
| clean | .880 (0.38) | .917 (0.35) | .923 (0.34) | **.927 (0.41)** | +.037 [+.021,+.053] 9/10 | +.047 [+.034,+.060] 10/10 |
| density low (40% kept) | .007 (0) | .243 (0) | .722 (0) | **.719 (0)** | +.236 [+.093,+.379] 10/10 | +.712 [+.606,+.818] 10/10 |
| density high (×2) | .783 (7.88) | .825 (7.15) | .895 (3.04) | **.893 (3.14)** | +.042 [+.026,+.058] 10/10 | +.110 [+.092,+.128] 10/10 |
| noise 2 ev/px/s | .895 (0.55) | .921 (0.52) | .923 (0.47) | **.927 (0.48)** | +.026 [+.012,+.040] 9/10 | +.032 [+.013,+.051] 10/10 |
| noise 8 ev/px/s | .912 (1.69) | .918 (1.53) | .918 (0.65) | **.925 (0.73)** | +.006 [−.002,+.013] 7/10 | +.013 [−.002,+.028] 8/10 |
| speed slow | .788 | .839 | .842 | **.845** | +.051 [+.021,+.081] 9/10 | +.056 [+.028,+.085] 10/10 |
| speed medium | .881 | .915 | .921 | **.920** | +.034 [+.020,+.048] 9/10 | +.039 [+.021,+.057] 10/10 |
| speed fast | .904 | .939 | .945 | **.942** | +.035 [+.025,+.045] 10/10 | +.038 [+.022,+.054] 10/10 |

Network spikes per second (they do not depend on θ):

| | A | B | C+gate |
|---|---|---|---|
| clean | 474 | 236 (−50%, 10/10) | 313 (−34%, 6/10) |
| density high | 1530 | 662 | 564 |
| density low | 47 | 29 | 114 (more than A, by design) |
| noise 8 | 914 | 421 | 614 |

Timing on clean data:

| | A | B | C+gate |
|---|---|---|---|
| Early (premature) alarms | 2.4% | 1.7% | 0.8% |
| Median lead time | 72 ms | 93 ms | 114 ms |

### 2. Robustness sweeps (θ at 0.5 false alarms per minute)

| | A | B | C | **C+gate** |
|---|---|---|---|---|
| Lowest event retention with timely F1 ≥ 0.5 | 0.8 | 0.6 | 0.3 | **0.3** |
| F1 at 60% / 40% / 20% kept | .43 / .01 / 0 | .70 / .25 / 0 | .85 / .72 / .41 | **.85 / .72 / .40** |
| F1 at noise 16 (false alarms per minute) | .805 (6.98) | .849 (5.72) | .874 (3.42) | **.883 (3.91)** |
| F1 at 50% blackout (false alarms per minute) | .671 (0.32) | .764 (0.59) | .797 (1.87) | **.785 (0.77)** |
| F1 with blackout 25% + noise 8 (false alarms per minute) | .863 (1.55) | .878 (1.84) | .849 (3.14) | **.870 (1.42)** |
| F1 with blackout 50% + noise 8 (false alarms per minute) | .772 (1.19) | .796 (2.34) | .761 (6.47) | **.773 (2.93)** |
| F1 with 40% kept + noise 8 | .260 | .607 | .760 | **.772** |
| F1 with 40% kept + blackout 25% | .005 | .187 | .643 | **.606** |
| F1 with duplicated events + noise 8 (false alarms per minute) | .718 (9.75) | .767 (9.88) | .880 (3.89) | **.873 (4.17)** |

Full tables (both θ levels, timely / early / miss / lead) are in `results/final/summary.txt`. Paired differences are in `paired_fa0.5.csv` and `paired_fa1.0.csv`.

### Findings

1. **The proposal's rule works (A vs B, the controlled test).**
   - B beats A on clean data (+0.037 timely F1, 9/10) and at every speed (+0.03 to +0.05). It also beats A at high density (+0.042, 10/10) and medium noise (+0.026).
   - B does this while firing **half as many spikes** (−50%, 10/10).
   - It also roughly doubles the event loss A can tolerate: F1 stays ≥ 0.5 down to 60% of events kept, against 80% for A.
   - At 8 ev/px/s noise the F1 gain is small and not significant (+0.006).
   - At high density, B barely reduces false alarms (7.15 vs 7.88 per minute).
2. **B's rule only raises thresholds, so it cannot rescue weak input.**
   - At 40% of events kept, B reaches only 0.24 F1. Round 5 showed even that gain comes from B's lower θ, not from its dynamics.
   - Letting the threshold fall when a neuron is under-active (C) is what fixes this: 0.72 at 40% kept and 0.40 at 20%, where A and B score 0.
3. **The two-way rule also cuts false alarms in dense and noisy scenes.**
   - High density: 3.1 vs 7.9 false alarms per minute for A.
   - Noise 8: 0.73 vs 1.69 per minute.
   - Duplicated events + noise 8: 4.2 vs 9.8 per minute.
   - At high density this gives the largest F1 gain on the proposal conditions (+0.110, 10/10).
4. **The gate removes C's one failure mode at little cost.**
   - Plain C lowers its thresholds during sensor blackouts and then false-alarms when input returns. At 50% blackout it gives 1.87 false alarms per minute vs 0.32 for A, and 6.47 vs 1.19 with noise.
   - The gate cuts this to 0.77 and 2.93 per minute. With blackout + noise, C+gate's F1 is now level with A (.870 vs .863, .773 vs .772, both n.s.).
   - The gate leaves the event-loss and density gains untouched (all within ±0.01 of C).
   - **Cost:** −0.037 F1 vs C at 40% kept + 25% blackout (0/10), and +0.07 false alarms per minute on clean data.
5. **Where B is still the better choice.** Under blackout + noise, B is slightly ahead of C+gate (.796 vs .773 at 50% blackout, C+gate − B = −0.022, 2/10). B also spends the fewest spikes in every condition. If spike budget matters more than event-loss robustness, B is the efficient option; C+gate is the robust one.
6. **Fewer early alarms, slightly more warning.** C's slower thresholds cut premature alarms (2.4% → 0.8% on clean data). The median lead time rises from 72 to 114 ms.
7. **The 1.0 false-alarm-per-minute check gives the same picture.**
   - B − A: +0.015 clean (10/10), +0.264 low density, +0.041 high density.
   - C+gate − A: +0.024, +0.709, +0.114.
   - The one difference: C+gate vs A at 50% blackout + noise turns slightly negative (−0.025, n.s.).

### Limitations to state in the report

- **Lead times are short.** Median warning is about 0.1 s before impact with every model, because the score only crosses θ once the object is large. A useful 1 to 2 s warning would need either a predictive (time-to-contact) readout or a looser θ at higher false-alarm cost.
- **The network is hand-designed.** There are no learned weights, the grid is 12×9 at 10 ms, and the score is the maximum over three column regions. The absolute F1 numbers are specific to this readout; the A/B/C comparisons are the result.
- **The gate also fires on natural dips.** It is active about 9% of the time on clean data, not only during blackouts. Its settings (0.8, 300 ms, 300 ms) were chosen on validation in round 9 and then fixed.
- **Simulated data.** Blackouts and event loss are simulated corruptions, and all data is CARLA-simulated DVS, not a real sensor.
- **Some conditions are far from significant.**
  - Corrupted runs are paired (the same corruption for every model).
  - With n = 10, an F1 difference below about 0.01 is not significant.
- **Noise levels:** 2 and 8 ev/px/s follow Schubert et al.'s noise sweep; 16 is an extra stress level.

## Round 9: a blackout gate for C's homeostasis (`results/gate/`)

### How the gate works (`SNNParams.gate_*`)

1. Let G(t) be the summed input over the whole sensor in each 10 ms bin, and R(t) its recent average (time constant 100 or 300 ms).
2. When G(t) < r·R(t), the bin is treated as a blackout. C's slow trace H is paused, and its baseline is held at its current value.
3. R is not updated during a blackout. So a blackout cannot drag the reference down.
4. A gate lasts at most 300 ms or 1 s. A drop longer than that is accepted as the new normal: R resets to the new level and homeostasis resumes.
5. Event thinning lowers activity evenly from the start of the sequence, so it does not trigger the gate. Blackouts are sudden, sensor-wide drops, so they do.

### Protocol

Identical to round 8:
- Neurons are frozen from round 2, at matched V_th0 ∈ {1024, 2048}.
- Each readout θ is set on clean validation to 0.5 false alarms per minute.
- The gate settings are **picked on validation**, per seed and V_th0, from r ∈ {0.5, 0.7, 0.8, 0.9} × time constant {100, 300} ms × max gate {0.3, 1} s. This uses the same validation corruption set as round 8. The floor and fall rate were re-picked the same way.
- Test corruptions are shared by all models. Sample: n = 10 paired runs.

Validation picks:
- r = 0.7 to 0.9 in 9 of 10 runs, with a 0.3 s maximum gate in 8 of 10.
- The 1 s maximum gate does worse on validation under 20% kept, because a long gate holds the threshold up when activity is genuinely low.

### Results (timely F1, false alarms per minute in brackets)

| Condition | A | C | C + floor | C + rate | **C + gate** |
|---|---|---|---|---|---|
| kept 100% | 0.880 (0.38) | 0.923 (0.34) | 0.925 | 0.921 | **0.931** (0.45) |
| kept 40% | 0.009 | 0.725 | 0.730 | 0.724 | **0.731** |
| kept 30% | 0 | 0.592 | 0.601 | 0.596 | **0.608** |
| kept 20% | 0 | 0.405 | 0.419 | 0.400 | 0.411 |
| burst 50% | 0.657 (0.32) | 0.783 (2.05) | 0.785 (2.12) | 0.789 (1.87) | 0.782 (**0.66**) |
| burst 25% + noise 8 | 0.870 (1.63) | 0.850 (3.08) | 0.850 (3.27) | 0.853 (2.94) | **0.873** (**1.79**) |
| burst 50% + noise 8 | 0.786 (1.29) | 0.755 (6.52) | 0.756 (6.85) | 0.772 (6.13) | 0.778 (**3.70**) |
| kept 40% + noise 8 | 0.261 | 0.761 | 0.768 | 0.766 | **0.788** |
| kept 40% + burst 25% | 0.005 | **0.640** | 0.645 | 0.641 | 0.613 |
| ×2 density + noise 8 | 0.718 (9.76) | **0.878** (3.91) | 0.874 | 0.878 | 0.861 (4.75) |
| noise 16 | 0.809 (7.07) | 0.873 (3.34) | 0.879 | **0.887** (2.70) | 0.884 (4.14) |

Paired differences for the gate:

| Comparison | Condition | Timely F1, mean [95% CI] | Runs better | False alarms |
|---|---|---|---|---|
| gate − C | burst 25% + noise | +0.023 [0.008, 0.038] | 9/10 | 1.79 vs 3.08 per min (8/10 lower) |
| gate − C | burst 50% + noise | +0.023 [0.004, 0.041] | 9/10 | 3.70 vs 6.52 per min (10/10 lower) |
| gate − C | burst 50% alone | — | — | 0.66 vs 2.05 per min (10/10 lower) |
| gate − A | burst 25% + noise | +0.003 [−0.022, 0.028] | 8/10 | |
| gate − A | burst 50% + noise | −0.008 [−0.036, 0.020] | 5/10 | |
| gate − A | 40% kept | +0.72 | 10/10 | |
| gate − A | 20% kept | +0.41 | 9/10 | |

Under blackouts plus noise the gate now matches A, where plain C trailed it. Full tables are in `summary.txt` and `paired.csv`. The figure is `fig_gate.png`.

### Findings

1. **The gate is the first change that removes C's blackout weakness without giving back the event-loss gains.**
   - It cuts C's false alarms after blackouts by 40 to 70%.
   - It brings C level with A under blackouts plus noise.
   - It leaves C's large advantage under event loss intact, and slightly better at 30 to 40% kept.
   - The floor (round 7) and the fall-rate limit (round 8) could not do both, because they cannot tell a blackout from weak input. The gate can, because blackouts silence the whole sensor at once.
2. **Remaining costs, all small:**
   - −0.027 F1 vs C when event loss and blackouts are combined (1/10 runs better): the gate also pauses the drop that the thinned input needs.
   - −0.016 vs C under doubled density + noise.
   - Slightly more false alarms on clean data (0.45 vs 0.34 per minute) and under heavy noise (4.1 vs 3.3).
   - Under blackouts, C still raises more false alarms than A (0.66 vs 0.32 per minute at 50% blackout).
3. **Recommended final Model C:** C + blackout gate, with r ≈ 0.8, a 300 ms time constant and a 300 ms maximum gate. Its parameters were picked on validation only.

## Round 8: limit how fast C's threshold falls, not how far (`results/rate_limit/`)

### Change

C's homeostatic baseline may fall by at most a fraction ρ per 10 ms bin, while rising freely: V_base(t) = max(target(t), V_base(t−1)·(1−ρ)). `SNNParams.down_rate` sets ρ, and ρ = 0 gives back plain C.

| ρ (per bin) | Half-life of the fall |
|---|---|
| 0.001 | 6.9 s |
| 0.002 | 3.5 s |
| 0.005 | 1.4 s |
| 0.01 | 0.7 s |
| 0.02 | 0.35 s |
| 0.05 | 0.14 s |

### Protocol

Same as rounds 5 to 7, with one addition:
- Neurons are frozen from round 2, at matched V_th0 ∈ {1024, 2048}.
- Each readout θ is set on clean validation to 0.5 false alarms per minute.
- Test corruptions are shared by every model. Sample: n = 10 paired runs.
- **New:** ρ was picked **on validation**, per seed and V_th0, as the value with the best mean timely F1 over a validation corruption set: clean, 40% kept, 20% kept, 50% blackout, 25% blackout + noise 8, and noise 16. These are validation sequences with their own corruption seeds.
- For a fair comparison, the floor was picked the same way, from {1/16 (plain C), 1/4, 1/2}.
- **Validation picks:** ρ = 0.005 to 0.01 in 8 of 10 runs (0.02 once, 0.002 once). Floor = 1/4 in 6 of 10 runs and plain C in 4. The 1/2 floor was never picked.

### Results (timely F1; false alarms per minute in brackets)

| Condition | A | C | C + floor (val-picked) | C + rate (val-picked) | C, ρ = 0.002 | C, ρ = 0.001 |
|---|---|---|---|---|---|---|
| kept 100% | 0.880 | 0.923 | 0.925 | 0.921 | 0.932 | 0.933 |
| kept 40% | 0.009 | 0.725 | 0.730 | 0.724 | 0.619 | 0.513 |
| kept 30% | 0 | 0.592 | 0.601 | 0.596 | 0.371 | 0.216 |
| kept 20% | 0 | 0.405 | 0.419 | 0.400 | 0.048 | 0.009 |
| burst 50% | 0.657 (0.32) | 0.783 (2.05) | 0.785 (2.12) | 0.789 (1.87) | 0.785 | 0.779 |
| burst 25% + noise 8 | 0.870 (1.63) | 0.850 (3.08) | 0.850 (3.27) | 0.853 (2.94) | 0.875 | **0.887** |
| burst 50% + noise 8 | 0.786 (1.29) | 0.755 (6.52) | 0.756 (6.85) | 0.772 (6.13) | 0.801 | **0.810** |
| noise 16 | 0.809 (7.07) | 0.873 (3.34) | 0.879 (3.46) | 0.887 (2.70) | 0.898 | 0.908 |

Paired differences for the validation-picked rate:
- **Rate vs plain C** is within ±0.02 F1 in every condition, with no consistent winner: 2 to 6 of 10 runs better, and every 95% CI includes 0.
- **Rate vs the validation-picked floor:** the same, no consistent winner.
- **Rate vs A** under blackouts plus noise: −0.017 [−0.046, +0.013] at 25% blackout and −0.014 [−0.042, +0.014] at 50%, with 2 to 3 of 10 runs better. **The weakness remains.**

The full tables are in `summary.txt` and `table_main.csv`, and the figure is `fig_rate_limit.png`.

### Findings

1. **The validation-picked rate does not fix C's weakness, and it does not hurt anything either.** Validation picks fast rates (half-life about 0.7 to 1.4 s), and those behave almost like plain C.
2. **The ρ sweep shows the same trade-off as the floor in round 7, moved to a new axis:**
   - Slow falls (ρ = 0.001 to 0.002) fix blackouts plus noise. C beats A there: 0.887 vs 0.870 and 0.810 vs 0.786. They also give the best F1 under heavy noise.
   - But they destroy C's advantage under event loss: 0.05 or less at 20% kept, and 0.51 to 0.62 at 40%.
   - Any limit that stops the threshold from dropping during a 100 ms blackout also slows the drop that sustained event loss needs. Within the 1.5 to 3 s before a collision, "how far" and "how fast" are the same trade-off.
3. **Which point validation picks depends on how the validation set weights event loss against blackouts.** With this balanced set, it picked the event-loss end.
4. **Likely way out, not tested:** let the homeostasis tell a blackout apart from weak input.
   - A blackout silences the whole sensor at once. Thinned input still produces scattered events.
   - So pausing the slow trace H when *global* activity suddenly collapses, for example a > 90% drop from its recent average, should keep the deep, fast drop for sparse input while ignoring blackouts.
   - With noise added on top of a blackout, the gate needs a relative drop, not zero events.

## Round 7: can weak signals be recovered without losing the false-alarm gains? (`results/step4/`)

### Variants

Each variant was run with A (fixed), B (up-only) and C (two-way) dynamics:

| Variant | What changes | How it is matched |
|---|---|---|
| pool | each neuron integrates its own cell + 0.5 × its 8 neighbouring cells (3×3 spatial summation) | V_th0 × 5, so uniform activity drives the neuron as before and only the *spatial* integration differs |
| long | τ_m goes from 20 to 80 ms | V_th0 × 3.35, so a constant input reaches the same steady-state potential and only the *temporal* integration differs |
| C floor 1/4, 1/2 | C's homeostatic baseline can drop only to V_th0/4 or V_th0/2 (was V_th0/16) | a cheap fix for C's blackout + noise false alarms (round 6) |

### Protocol

Same as rounds 5 and 6:
- All other neuron settings are frozen from round 2, at matched V_th0 ∈ {1024, 2048}.
- Every model's readout θ is set on clean validation to 0.5 and 1.0 false alarms per minute before any test data is touched.
- The 13 test corruptions are generated once per seed and shared by every model.
- Scoring is the timely metric. Sample: n = 10 paired runs.

### Timely F1 (θ at 0.5 false alarms per minute)

| Condition | A | A pool | A long | B | B pool | C | C pool | C long | C floor ½ |
|---|---|---|---|---|---|---|---|---|---|
| kept 100% | 0.880 | 0.898 | 0.816 | 0.917 | 0.914 | 0.923 | 0.887 | 0.912 | 0.934 |
| kept 60% | 0.430 | 0.504 | 0.236 | 0.694 | 0.681 | **0.844** | 0.799 | 0.781 | 0.846 |
| kept 40% | 0.008 | 0.035 | 0.006 | 0.242 | 0.226 | **0.721** | 0.664 | 0.609 | 0.681 |
| kept 20% | 0 | 0 | 0 | 0 | 0 | **0.405** | 0.331 | 0.237 | 0.123 |
| kept 40% + noise 8 | 0.266 | 0.389 | 0.223 | 0.612 | 0.601 | 0.763 | 0.707 | 0.648 | **0.783** |
| burst 50% | 0.658 | 0.683 | 0.529 | 0.745 | 0.742 | 0.784 | 0.766 | 0.766 | **0.796** |
| burst 25% + noise 8 | 0.868 | **0.886** | 0.822 | 0.881 | 0.888 | 0.853 | 0.837 | 0.765 | 0.871 |
| noise 16 | 0.811 | 0.790 | 0.810 | 0.854 | 0.844 | 0.872 | 0.837 | 0.748 | **0.892** |

### False alarms per minute (θ at 0.5)

| Condition | A | A pool | C | C long | C floor ½ |
|---|---|---|---|---|---|
| noise 8 | 1.66 | 2.03 | 0.65 | 8.47 | 0.71 |
| noise 16 | 6.99 | 7.88 | 3.28 | **25.1** | 2.22 |
| burst 50% | 0.29 | 0.28 | 2.10 | 1.91 | **1.48** |
| burst 25% + noise 8 | 1.63 | 1.81 | 3.13 | 12.7 | **2.59** |

Event loss alone gives about zero false alarms for every variant. The full tables and all paired differences are in `summary.txt` and `paired_fa0.5.csv`, and the figure is `fig_step4.png`.

### Findings

1. **Neighbour pooling helps the fixed model, but only a little, and it never comes close to adaptation.**
   - A pool − A: +0.07 [0.02, 0.13] at 60% kept (8/10), and +0.12 [0.06, 0.19] at 40% kept + noise (9/10).
   - Below 40% kept it does nothing: A is still about 0 at 30% and 20% kept.
   - A pool − C: −0.34 at 60% kept and −0.69 at 40%, with 0/10 runs in A's favour. **At matched gain, spatial integration recovers a small share of what C's homeostasis recovers.**
   - Its false-alarm cost is small but present under noise: 2.03 vs 1.66 per minute at noise 8.
2. **Pooling does not add to adaptation.** C pool − C is −0.04 to −0.07 at every level of event loss (0 to 2/10 runs better). B pool ≈ B.
   - C's homeostasis already compensates for weak input in each cell. Spreading input to neighbours blurs the edge of the looming object and adds activity that the homeostasis then works against.
3. **Longer integration hurts at matched gain.**
   - A long is worse than A at every event-loss level (−0.16 at 80% kept, −0.20 at 60%). C long is worse than C everywhere.
   - C long's false alarms explode under noise: 25 per minute at noise 16. Slow integration plus a threshold that can drop lets noise build up.
   - Sparse events are not rescued by integrating longer at the same steady-state gain. The leak still wins, and the threshold is effectively harder to cross on transients.
4. **The threshold floor is a real trade-off, not a free fix.**
   - Floor V_th0/4 changes nothing measurable: C rarely drops that low under these conditions.
   - Floor V_th0/2 cuts C's blackout false alarms: 2.10 → 1.48 at 50% blackout, and 3.13 → 2.59 under blackout + noise. It closes C's gap to A under blackout + noise (0.871 vs 0.868).
   - It also gives the best F1 under heavy noise and blackouts.
   - **The cost is severe event loss:** −0.04 at 40% kept, −0.13 at 30%, and −0.28 at 20% (0/10 runs better). These are exactly the regimes where the deep threshold drop is what recovers the signal.
5. **Answer to the review's question:** weak signals can be recovered without losing the false-alarm gains, but by **C's adaptive gain**, not by spatial pooling or longer integration at matched gain.
   - Under pure event loss, C recovers up to 0.72 timely F1 at about zero false alarms.
   - The open trade-off is how far C's threshold may drop. A deep drop recovers weak signals but causes false alarms after blackouts. A V_th0/2 floor fixes the blackouts but gives back about a third of the gain at 20 to 30% kept.

### Caveats and possible next steps

- **Gain matching:** pooled and long variants were matched in gain to isolate integration. A pooled model that is also allowed a lower effective threshold would be more sensitive, but that mixes the two effects.
- **The floor was swept on test conditions** (two values), not tuned. To pick one for the report, choose it on validation corruptions, or make the floor adaptive. For example, limit how fast the baseline can fall rather than how far.

## Round 6: stress test, where each model breaks (`results/stress/`)

### Setup

- **Nothing is tuned here.**
  - Neurons are frozen from round 2, at matched V_th0 ∈ {1024, 2048}.
  - Readout thresholds are frozen from round 5, set on clean validation to 0.5 false alarms per minute (main) or 1.0 (check).
- **Identical inputs.** For each seed and corruption, the corrupted test sequences are generated once and shared by A, B and C.
- **Scoring** is the round-4 timely metric: 1.5 s window, startup 300 ms.
- **Sample:** n = 10 paired runs (5 seeds × 2 V_th0). The 95% CI is a t-interval, which is somewhat optimistic because each seed appears at both V_th0 values.
- **Corruptions:**

| Corruption | What it does | Levels |
|---|---|---|
| Event retention | random thinning: each event is kept with probability p | p = 1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1 |
| Background noise | uniform noise events | 1, 2, 4, 8, 16 events per px per s |
| Burst dropout (new) | whole-sensor blackouts: time is cut into 100 ms slots, and each slot is dropped with probability f | f = 0.1, 0.25, 0.5; plus 300 ms slots at f = 0.25 |
| Combinations | several corruptions applied together | listed in the combinations table below |

### Degradation (θ at 0.5 false alarms per minute)

Values are timely F1. Every "C − A" here is above zero in at least 9 of 10 runs, except at 10% retention.

| Kept | A | B | C | C − A [95% CI] |
|---|---|---|---|---|
| 100% | 0.880 | 0.917 | 0.923 | +0.04 [0.03, 0.06] |
| 80% | 0.779 | 0.862 | 0.897 | +0.12 [0.09, 0.14] |
| 60% | 0.425 | 0.700 | 0.846 | +0.42 [0.37, 0.47] |
| 40% | 0.010 | 0.243 | 0.725 | +0.72 [0.61, 0.82] |
| 30% | 0.000 | 0.048 | 0.594 | +0.59 [0.43, 0.76] |
| 20% | 0.000 | 0.000 | 0.406 | +0.41 [0.24, 0.57] |
| 10% | 0.000 | 0.000 | 0.049 | +0.05 [−0.00, 0.10], 6/10 |

- **Breaking point:** the lowest retention that still gives timely F1 ≥ 0.5 is A 0.8, B 0.6 and C 0.3. At the 1.0 per minute target it is 0.6 / 0.6 / 0.2.
- **Average over the whole retention sweep:** A 0.37, B 0.50, C 0.73.
- **Shape:** A falls off a cliff between 80% and 60% kept. C degrades gradually and is still usable at 30%.
- **False alarms stay at about zero for every model as events are lost.** C's gain at low retention costs no false alarms.

### Noise

All three models hold timely F1 ≥ 0.8 up to 16 events per px per s.

| Noise (events/px/s) | Timely F1, A / B / C | False alarms per minute, A / B / C |
|---|---|---|
| 1 to 8 | within 0.03 of each other | — |
| 8 | about the same | 1.70 / 1.53 / 0.55 |
| 16 | 0.809 / 0.851 / 0.875 | 6.99 / 5.64 / 3.51 |

- **Noise alone is mostly a false-alarm problem.**
- **C keeps false alarms lowest as noise rises.** At 16 events/px/s, C − A is +0.07 [0.00, 0.13] (8/10).

### Burst dropout

| Blackout fraction | Timely F1, A / B / C | C − A | C's false alarms per minute |
|---|---|---|---|
| 10% | 0.850 / 0.897 / 0.913 | | 0.54 |
| 25% | 0.793 / 0.853 / 0.881 | +0.09 [0.07, 0.10], 10/10 | 0.92 |
| 50% | 0.654 / 0.738 / 0.795 | +0.14 [0.12, 0.17], 10/10 | 1.89 |

- B and C both beat A on timely F1, and B > A in 10/10 runs at every level.
- **C pays for it in false alarms.** Its rate climbs from 0.54 to 1.89 per minute as blackouts grow, while A stays at about 0.35.
- During a blackout C's quiet neurons lower their thresholds. When events come back, they overshoot.
- With longer 300 ms blackouts, C's advantage over B disappears (0.819 vs 0.818), and C has 1.27 false alarms per minute vs 0.33 for A.

### Combinations (θ at 0.5 false alarms per minute)

| Corruption | Timely F1, A / B / C | C − A [95% CI] | C − B |
|---|---|---|---|
| kept 40% + noise 2 | 0.030 / 0.343 / 0.745 | +0.72 [0.64, 0.79] | +0.40 |
| kept 40% + noise 8 | 0.267 / 0.613 / 0.761 | +0.49 [0.42, 0.57] | +0.15 |
| kept 60% + noise 8 | 0.756 / 0.848 / 0.856 | +0.10 [0.06, 0.14] | +0.01 (n.s.) |
| kept 40% + burst 25% | 0.005 / 0.181 / 0.639 | +0.63 [0.53, 0.74] | +0.46 |
| ×2 density + noise 8 | 0.716 / 0.765 / 0.875 | +0.16 [0.12, 0.20] | +0.11 |
| kept 40% + burst 25% + noise 8 | 0.192 / 0.496 / 0.693 | +0.50 [0.44, 0.56] | +0.20 |
| **burst 25% + noise 8** | 0.869 / 0.878 / **0.851** | **−0.02 [−0.06, 0.02], 4/10** | −0.03 |

### Findings

1. **The event-loss gains hold, and they hold when corruptions are combined.** Every combination that includes event loss keeps C well ahead of A (+0.49 to +0.72) and of B.
2. **Noise partly makes up for event loss in A.** At 40% kept, adding 8 events/px/s of noise *raises* A's F1 from 0.01 to 0.27, because the noise pushes its quiet neurons back over threshold. This is a side effect of input level, not useful detection.
3. **C's one clear weakness: burst dropout combined with noise.**
   - It is the only condition where C is no better than A: −0.02 at the 0.5 target, −0.04 at 1.0, with 4/10 runs better in both cases.
   - C has the most false alarms there: 2.97 per minute vs 1.57 for A.
   - Blackouts lower C's thresholds, and then the noise trips them. Pure burst dropout shows the same mechanism as rising false alarms.
   - A floor on how far the baseline can drop, or a slower homeostatic time constant, are the obvious fixes.
4. **B's advantage comes mostly from moderate loss.** It beats A at 80 to 40% kept, but breaks at 40% (0.24) and is gone by 30%.
5. **The 1.0 false-alarm-per-minute readout gives the same picture.** `summary.txt` has both tables in full.

## Round 5: is it the dynamics or the decision threshold? (`results/threshold_controls/`)

### Setup

- **Neurons frozen.** Every neuron setting is frozen from round 2: matched V_th0, B's α and λ, and C's κ, h* and λ_h.
- **Only the readout threshold θ changes.** It is set on **clean validation data** before any test sequence is run.
- **Four ways to set θ:**

| Name | How θ is set |
|---|---|
| own | each model maximizes its own validation timely F1 |
| shared | all three models use A's own θ. The score has the same units for every model: smoothed spikes per neuron per bin |
| matched FA 0.5 | each model uses its most sensitive θ that gives ≤ 0.5 false alarms per minute on clean validation |
| matched FA 1.0 | the same, with ≤ 1.0 false alarms per minute |

- **Scoring** is the round-4 timely metric: W = 1.5 s, startup 300 ms, 1 s alarm hold.
- **Sample:** 5 seeds × V_th0 ∈ {1024, 2048}, so n = 10 paired runs. The 95% CI is a t-interval over the paired differences. The runs share seeds across the two V_th0 values, so the intervals are somewhat optimistic.
- **The matched targets held on test:** at the default condition the test false alarms per minute were 0.38 (A), 0.35 (B) and 0.34 (C) at the 0.5 target.

### Timely F1 differences vs A on test (mean [95% CI], runs where the model beats A)

| Condition | θ set by | B − A | C − A |
|---|---|---|---|
| **density low (40%)** | own | +0.24 [0.09, 0.40], 9/10 | +0.64 [0.58, 0.71], 10/10 |
| | shared (A's θ) | **−0.08 [−0.14, −0.02], 0/10** | **+0.47 [0.24, 0.70], 9/10** |
| | matched FA 0.5/min | +0.24 [0.09, 0.39], 9/10 | **+0.72 [0.62, 0.82], 10/10** |
| | matched FA 1.0/min | +0.27 [0.14, 0.40], 10/10 | +0.71 [0.63, 0.79], 10/10 |
| density high (×2) | own | +0.07 [0.04, 0.10], 10/10 | +0.16 [0.12, 0.19], 10/10 |
| | shared | +0.13 [0.08, 0.19], 9/10 | +0.13 [0.08, 0.18], 9/10 |
| | matched FA 0.5/min | +0.04 [0.03, 0.06], 10/10 | +0.11 [0.09, 0.13], 10/10 |
| | matched FA 1.0/min | +0.04 [0.02, 0.06], 9/10 | +0.12 [0.09, 0.14], 10/10 |
| noise high | own | +0.05 [0.03, 0.07], 10/10 | +0.08 [0.05, 0.10], 10/10 |
| | matched FA 0.5/min | +0.00 [−0.00, 0.01], 8/10 | +0.01 [−0.01, 0.02], 5/10 |
| | matched FA 1.0/min | +0.01 [0.00, 0.02], 9/10 | +0.04 [0.01, 0.07], 8/10 |
| default | own | +0.01 [0.00, 0.02], 8/10 | +0.01 [−0.00, 0.03], 9/10 |
| | shared | −0.15 [−0.31, 0.01], 3/10 | −0.11 [−0.22, −0.01], 1/10 |
| | matched FA 0.5/min | +0.04 [0.02, 0.05], 9/10 | +0.04 [0.03, 0.06], 10/10 |

The full tables are in `summary.txt` and `paired_diffs.csv`, and the figure is `fig_threshold_controls.png`.

### Findings

1. **C's low-density gain comes from its dynamics, not from a looser threshold.**
   - With every model held to the same false-alarm rate on clean data, C still beats A by +0.72 timely F1 (10/10 runs).
   - Even when C is forced to use A's own θ, it beats A by +0.47 (9/10).
   - Quiet neurons lower their own thresholds, so a weak object still drives spikes. A fixed or up-only neuron cannot do that.
2. **B's low-density gain is a readout effect.**
   - At A's θ, B is *worse* than A at low density (−0.08, 0/10).
   - B's up-only adaptation lowers the whole score scale, so it needs a lower θ.
   - That lower θ is not paid for with extra false alarms: at matched false-alarm rates, B still beats A by +0.24 (9/10). The adaptation keeps clean-data background activity down, which lets the readout sit lower safely.
   - So B helps at low density only through the readout it allows, not because its neurons respond better to weak input.
3. **A shared θ is not a neutral comparison.**
   - A's θ is too strict for B and C at default and medium noise, because adaptation shrinks their scores. It costs them 0.11 to 0.15 F1 there.
   - **Matched false-alarm rate is the fair control.** Under it, B and C beat A at default (+0.04, 9 to 10/10) and at doubled density.
4. **The high-density gain holds under every control.** At matched false alarms, B − A is +0.04 (10/10) and C − A is +0.11 (10/10).
5. **The high-noise gain mostly disappears at matched false alarms.**
   - At 0.5 per minute, all three models perform about the same.
   - At 1.0 per minute, C is slightly better (+0.04, 8/10).
   - The "own θ" gains under noise came mainly from where each model's θ sat.
6. **Mean validation-tuned θ (V_th0 1024/2048):** A 0.32, B 0.18, C 0.21.
   - C's own θ is lower than A's, but its gain survives A's θ.
   - The lower θ explains only part of C's gain at low density: +0.47 out of +0.64 remains at A's θ.

## Round 4: timely-warning re-score (`results/timely/`)

### The question

Does the strongest result, the gain under doubled event density, survive two changes?
1. Startup alarms are counted separately.
2. Alarms are judged by whether they warn at a useful time.

### What was done

- **No re-tuning.** The round-2 models (A, B and C at matched V_th0, tuned on clean validation data with the 1.5 s window) were frozen. Their saved parameters and decision thresholds were reused unchanged.
- **Same inputs for every model.** Each model was re-simulated on the same corrupted test sequences, using the same seeds as round 2.
- **Paired comparison.** Results are paired by seed and V_th0, so each model is compared on identical inputs.

### Binning fix

`carla_binned.npz` was binned to 8.0 s. Three `none_with_crossing` sequences run to 8.06 to 8.17 s, and their late events had been piled into the last bin.
- `load_binned()` now zeroes that bin for those 3 sequences and scores them only up to 7.99 s (`t_eff`).
- `T_MAX_MS` is now 8200, so a re-bin will not need the repair.
- This touches only 3 non-collision sequences, so earlier rounds are essentially unaffected.

### Definitions (`looming_snn/timely.py`)

- **Alarms:** an alarm is a rising edge of score ≥ θ. Once raised it holds for 1 s, so flicker around θ counts as one alarm.
- **Startup period: the first 300 ms.**
  - Chosen from validation data under doubled density (models frozen, test set unused).
  - 20 to 57% of first alarms on collision sequences fall in 0 to 200 ms.
  - After about 300 ms the alarm rate settles at a background level of about 0.01 to 0.02 per 100 ms.
  - Alarms in this period are reported as *startup alarms* and do not decide the outcome.
- **Timely window: the last 1.5 s before impact.** It is based on how big the object looks in the camera:
  - The object only becomes as wide as one grid cell (53 px) when its time-to-contact is below f·D/(53·v), with a 90° field of view, so f = 320 px.
  - Over the 770 collision sequences this happens at a median of 1.75 s before impact (interquartile range 0.78 to 2.68 s).
  - Before that point, the object is too small for this detector to "see". 1.5 s sits just inside the median.
  - Checked with 1.0 s, 2.0 s, and a per-sequence window equal to each sequence's own visibility time. All give the same ranking.
- **Collision sequences**, judged by the first alarm after startup:
  - *timely:* the alarm falls in the window.
  - *early:* the alarm comes after startup but before the window.
  - *miss:* no alarm after startup.
  - *lead time:* impact time minus alarm time, for timely alarms.
- **Non-collision sequences:** false alarms per minute over the scored period (all alarms, not only the first), plus the share of sequences with at least one false alarm.
- **Timely F1:** TP = timely, FN = early + miss, FP = non-collision sequences with at least one false alarm after startup.
- **Excluded:** 18 collision sequences with t_end ≤ 400 ms. In 10 of them the collision time is negative in the metadata. These cannot be scored once startup is excluded.

### Results

W = 1.5 s, mean over 5 seeds and V_th0 ∈ {1024, 2048}. Comparison counts are out of 10 paired runs.

| Condition | Model | Timely | Early | Miss | Median lead (ms) | False alarms/min | Startup alarms (collisions) | Timely F1 |
|---|---|---|---|---|---|---|---|---|
| default | A | 0.833 | 0.029 | 0.137 | 87 | 0.58 | 0.058 | 0.895 |
| | B | 0.859 | 0.018 | 0.122 | 92 | 0.36 | 0.069 | 0.915 |
| | C | 0.890 | 0.009 | 0.100 | 120 | 0.55 | 0.028 | 0.927 |
| density high (×2) | A | 0.822 | 0.083 | 0.095 | 357 | 8.44 | 0.507 | 0.763 |
| | B | 0.899 | 0.068 | 0.033 | 295 | 6.85 | 0.513 | 0.827 |
| | C | 0.931 | 0.037 | 0.032 | 239 | 3.80 | 0.334 | 0.880 |
| noise high | A | 0.900 | 0.052 | 0.048 | 161 | 2.46 | 0.191 | 0.897 |
| | B | 0.911 | 0.030 | 0.060 | 144 | 1.63 | 0.223 | 0.915 |
| | C | 0.896 | 0.011 | 0.093 | 136 | 1.07 | 0.106 | 0.917 |
| density low (40%) | A | 0.013 | 0 | 0.987 | 23 | 0 | 0 | 0.025 |
| | B | 0.159 | 0 | 0.841 | 21 | 0 | 0 | 0.244 |
| | C | 0.606 | 0 | 0.394 | 42 | 0.02 | 0 | 0.743 |

The full tables for every condition and window, plus paired differences, are in `results/timely/summary.txt` and `paired_diffs.csv`. The figure is `results/timely/fig_timely.png`.

### Findings

1. **The high-density gain holds, and is clearer than in round 2.**
   - Timely F1 is 0.763 (A), 0.827 (B) and 0.880 (C). B > A in 10/10 paired runs (+0.064 ± 0.031). C > A in 10/10 (+0.117 ± 0.033).
   - Same result for every window length tried: 1.0 s, 2.0 s, and the per-sequence visibility window.
   - False alarms per minute fall from 8.4 to 6.8 (B, better in 9/10 runs) and to 3.8 (C, 10/10).
   - Round 2 understated A, B and C here. About half of all collision sequences get a startup alarm under doubled density, and round 2 counted those as premature misses.
2. **Startup alarms are mostly a high-density effect.**
   - Under doubled density they hit about half of collision sequences for A and B, and a third for C.
   - At the default condition they are rare (3 to 7%).
   - B does not reduce them, because its adaptation trace starts from rest. C reduces them.
3. **Lead times are short for every model.**
   - The median is 85 to 125 ms at default. C gives the longest lead (about 120 ms vs 87 ms for A).
   - Under doubled density, timely alarms come earlier (240 to 360 ms), because the extra events push the score over θ sooner. A has the longest lead there, partly because its alarms are less selective.
   - However it is scored, this detector warns late. That is a limit of the readout, not of adaptation.
4. **High noise is a trade-off for C.**
   - C has the fewest false alarms per minute (1.07 vs 2.46 for A) and the fewest early alarms.
   - But it misses more collisions (9.3% vs 4.8%), so its timely rate is no better than A's: −0.004 at V_th0 1024/2048, and −0.04 averaged over all V_th0.
   - B gains modestly here, with B > A in 8/10 runs.
5. **Default and speed conditions:**
   - The gains are small and less consistent.
   - B > A in 6 to 9 of 10 runs. C > A in 8 to 10 of 10 runs on timely F1.
6. **Low density is unchanged:** C keeps the largest advantage.
   - The review's question is still open: is that advantage adaptive dynamics, or a more permissive decision threshold?
   - The planned test is to compare the models at a shared θ, or at a matched false-alarm target. It has not been run yet.

### Not done yet (review steps 2 to 4)

- **Step 2:** done in round 5.
- **Step 3:** done in round 6.
- **Step 4:** done in round 7.

## Round 2 main result (`results/sweep_abc/`, W = 1.5 s, mean over 5 seeds and V_th0 ∈ {1024, 2048})

| Condition | F1 A / B / C | False-alarm rate A / B / C | Premature A / B / C | Median warning, ms A / B / C | Spikes per seq A / B / C |
|---|---|---|---|---|---|
| default | 0.859 / 0.874 / **0.910** | 0.041 / 0.032 / 0.039 | 0.080 / 0.074 / **0.028** | 87 / 92 / **122** | 1470 / 723 / 999 |
| density low (40%) | 0.024 / 0.244 / **0.734** | 0 / 0 / 0.001 | 0 / 0 / 0 | 24 / 20 / 41 | 146 / 89 / 379 |
| density high (×2) | 0.511 / 0.556 / **0.716** | 0.445 / 0.364 / **0.263** | 0.517 / 0.480 / **0.290** | 373 / 305 / 242 | 4729 / 2016 / 1756 |
| noise medium | 0.864 / 0.871 / **0.906** | 0.053 / 0.046 / 0.048 | 0.096 / 0.090 / 0.036 | 100 / 102 / 127 | 1718 / 829 / 1130 |
| noise high | 0.794 / 0.804 / **0.875** | 0.137 / 0.116 / **0.081** | 0.219 / 0.201 / **0.080** | 160 / 144 / 137 | 2823 / 1280 / 1910 |
| speed slow | 0.791 / 0.807 / 0.826 | (same negatives as default) | 0.025 / 0.026 / 0.007 | 97 / 101 / 127 | |
| speed medium | 0.811 / 0.846 / **0.888** | | | 84 / 89 / 128 | |
| speed fast | 0.876 / 0.895 / **0.921** | | | 85 / 89 / 117 | |

The full tables for every V_th0 and both windows, with per-seed win counts, are in `results/sweep_abc/summary.txt`. The figures are `fig_abc_w1000.png` and `fig_abc_w1500.png`.

### What changes with the window

- **Model A's F1** drops from about 0.93 to about 0.86 at the default condition. Many of round 1's "hits" were premature alarms set off by bursts of activity early in the sequence.
- **Doubled density:** this condition really breaks the fixed model. Before, F1 was about 0.80, because every early burst counted as a hit. Now it is about 0.51.
- **Warning times are short:** typically 80 to 130 ms. This network only crosses threshold in the final expansion phase.

### Findings

1. **B (the proposal's up-only rule):**
   - It beats A in most conditions and seeds: at default, about +0.015 F1, and B ≥ A in 4 or 5 of 5 seeds at most V_th0.
   - It lowers false alarms under high activity.
   - It halves the spike count.
   - With the window in place, the F1 gains are modest.
2. **C (two-way) is the strongest model everywhere except slow approaches:**
   - At default, F1 is +0.05 over A and +0.035 over B.
   - C beats A in 5 of 5 seeds at V_th0 ≥ 1024, at both window lengths.
3. **The sparse-event failure is fixed:**
   - With 40% of events kept, C keeps F1 at 0.70 to 0.80 for V_th0 ≤ 2048. A gets about 0.05 and B gets 0.07 to 0.57.
   - Quiet neurons lower their own thresholds, which brings back the sensitivity that B's up-only rule cannot.
   - At V_th0 = 4096, the 1/16 floor on V_base limits how far the threshold can drop, and C reaches only 0.32.
4. **C is also the most robust to extra activity:**
   - Under doubled density it has the lowest false-alarm and premature rates, and an F1 of about 0.72 vs 0.51 (A).
   - Under high noise it has the lowest false-alarm and premature rates, and an F1 of about 0.88 vs 0.79 (A).
5. **Warning time:** C detects earlier inside the window, with a median of about 120 ms vs 85 to 90 ms at default. It also has far fewer premature alarms (2.8% vs 8%).
6. **Costs:**
   - C uses more spikes than B, but still fewer than A at V_th0 ≤ 2048. At V_th0 = 4096 it spikes more than A, because it raises sensitivity.
   - C has 3 more parameters, all tuned on validation only.
7. **Slow approaches:** the gains here are small and not consistent across seeds for any model.

## Caveats and open items

- **Wider tuning for C (round 3, below):** the extra gain from a wider search is small, and it costs extra spikes.
- **C is reported as a third model (decided 2026-12-06).** The proposal promised one adaptation rule, and C adds a second, slow one. The report should say so plainly:
  - A vs B remains the controlled test of the proposal's rule.
  - C (= B + homeostasis, with κ = 0 giving back exactly B) is the follow-up, motivated by B's failure when events are lost.
- **Unequal windows:** negatives run longer than positives (3 to 7 s vs about 2 s), so they have more time to raise false alarms.
- **No training:** the network is a fixed retinotopic readout with no learned weights. The absolute numbers are not comparable to Schubert et al.

## Round 3: wider tuning for Model C (`results/sweep_abc_wide/`)

### What changed

The round-2 search often picked the top value for κ (homeostasis strength) and h* (target rate). Round 3 widened the grid:

| Parameter | Round 2 | Round 3 |
|---|---|---|
| κ | up to 2 | {0.5, 1, 2, 4, 8} |
| h* | up to 0.1 | {0.03, 0.1, 0.3} |
| V_base floor | 1/16 only | 1/16 or 1/64 |

Everything else is identical: same seeds, splits, A and B results, and validation-only selection.

### Results

W = 1.5 s, mean over 5 seeds and V_th0 ∈ {1024, 2048}:

| Condition | F1, C (round 2) | F1, C (round 3) | Premature alarms, round 2 → 3 | Spikes per seq, round 2 → 3 (A for reference) |
|---|---|---|---|---|
| default | 0.910 | 0.919 | 0.028 → 0.023 | 999 → 1589 (A 1470) |
| density low | 0.734 | 0.730 | 0 → 0 | 379 → 670 (A 146) |
| density high | 0.716 | 0.719 | 0.290 → 0.269 | 1756 → 2720 (A 4729) |
| noise high | 0.875 | 0.885 | 0.080 → 0.055 | 1910 → 3275 (A 2823) |
| speed medium | 0.888 | 0.897 | 0.041 → 0.031 | 919 → 1509 (A 1327) |
| speed slow | 0.826 | 0.838 | 0.007 → 0.001 | 844 → 1386 (A 1210) |

### Takeaways

- **The gain is small:** at most +0.01 F1, and none at low density.
- **The cost is about 1.6× more spikes.** At the default condition, the round-3 C now spikes more than A.
- **Selection keeps pushing toward more activity:** h* landed at the new top value, 0.3, in 35 of 50 runs. κ was spread across all values, and the 1/64 floor was rarely chosen.
- **Validation trades spikes for very small F1 gains.** Pushing the grid further would mostly buy more spikes.
- **Recommendation:** keep the round-2 C as the headline model, and report round 3 as a sensitivity check. Its conclusions are the same, and it shows C's ranking does not depend on a narrow tuning grid.
- **Adding a spike cost to model selection** would make this trade-off explicit, for example by maximizing F1 − λ·spikes, or by capping spikes at A's level.

## Round 1 (no hit window), kept for reference

Folders: `results/carla/` (protocol run, seed 0) and `results/vth_sweep/` (A vs B, 5 seeds × V_th0).

- Without a window, B beat A by +0.01 to +0.03 F1, cut false alarms under high density and noise, and used 25 to 50% fewer spikes.
- Both models failed at 40% density.
- Round 1 counted premature alarms as hits, which made F1 and warning time look better than they are under high activity.
- `results/carla_w1500/` re-runs the round 1 protocol (V_th0 tuned on val) with the 1.5 s window.

## Reproduce

```
python scripts/sweep_abc.py data/carla_binned.npz results/sweep_abc        # ~18 min, 4 cores
python scripts/summarize_abc.py results/sweep_abc/sweep_abc.csv
python scripts/rescore_timely.py data/carla_binned.npz results/sweep_abc/sweep_abc.csv results/timely   # round 4, ~6 min
python scripts/summarize_timely.py results/timely/timely.csv
python scripts/threshold_controls.py data/carla_binned.npz results/sweep_abc/sweep_abc.csv results/threshold_controls   # round 5, ~7 min
python scripts/summarize_threshold_controls.py results/threshold_controls/threshold_controls.csv
python scripts/stress_test.py data/carla_binned.npz results/sweep_abc/sweep_abc.csv results/threshold_controls/thetas.json results/stress   # round 6, ~14 min
python scripts/summarize_stress.py results/stress/stress.csv
python scripts/step4_variants.py data/carla_binned.npz results/sweep_abc/sweep_abc.csv results/step4   # round 7, ~18 min
python scripts/summarize_step4.py results/step4/step4.csv
python scripts/rate_limit.py data/carla_binned.npz results/sweep_abc/sweep_abc.csv results/rate_limit   # round 8, ~25 min
python scripts/summarize_rate_limit.py results/rate_limit/rate_limit.csv
python scripts/gate.py data/carla_binned.npz results/sweep_abc/sweep_abc.csv results/gate   # round 9, ~27 min
python scripts/summarize_gate.py results/gate/gate.csv
for s in 0 1 2 3 4; do python scripts/final.py data/carla_binned.npz results/sweep_abc/sweep_abc.csv results/final $s; done   # final, ~4.5 min per seed (2 in parallel max on 16 GB)
python scripts/summarize_final.py results/final
python scripts/sweep_abc.py data/carla_binned.npz results/sweep_abc_wide --wide   # round 3, ~24 min
python run_experiments.py --data data/carla_binned.npz --out results/carla_w1500 --window 1500
```

`results/synthetic/` was used only to debug the pipeline. Do not report it.

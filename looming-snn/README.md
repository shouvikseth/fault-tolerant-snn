# looming-snn: adaptive-threshold spiking networks for event-based collision warning

A small hand-designed spiking neural network (one LIF neuron per cell of a 12×9 grid) that watches an event camera and raises an alarm when something is about to hit the vehicle. We compare three threshold rules on CARLA-DVS (Schubert et al. 2025):

- **A fixed** threshold (baseline)
- **B adaptive**: the threshold rises with recent activity (the proposal's rule)
- **C two-way homeostatic**: the threshold can also fall when a neuron is under-active, plus a blackout gate that pauses this when the whole sensor suddenly goes quiet (final model, "C+gate")

Course project for CS 525 Brain-Inspired Computing (Fall 2026). Needs only numpy and scipy, plus matplotlib and pandas for plots.

## Main results

Timely F1 with each model's alarm threshold set to 0.5 false alarms per minute on validation, 5 split seeds × 2 base thresholds (n = 10 paired runs):

| Condition | A fixed | B adaptive | C+gate |
|---|---|---|---|
| clean | .880 | .917 | **.927** |
| low density (40% of events kept) | .007 | .243 | **.719** |
| high density (×2) | .783 | .825 | **.893** |
| noise 8 ev/px/s | .912 | .918 | **.925** |

- **The proposal's rule works.** B beats A on clean data (9/10 runs) while using half the spikes.
- **Letting thresholds fall rescues weak input.** C+gate keeps F1 ≥ 0.5 down to 30% of events kept; A needs 80%.
- **C also cuts false alarms** in dense and noisy scenes (3.1 vs 7.9 per minute at high density).
- **Limitation:** median warning is only about 0.1 s before impact for every model.

Full write-up, all conditions, statistics and limitations: **[RESULTS.md](RESULTS.md)** (start at "Final results").

![headline](results/final/fig_final_headline.png)

## Data

CARLA-DVS (figshare `10.25377/sussex.29114609`, CC BY 4.0). The binned dataset (`data/carla_binned.npz`, 88 MB) is not committed. Re-create it from the 15 GB archive with:

```
python scripts/stream_prep.py Schubert_et_al_NeuromorphComput2025_DVSsequences.tar.gz data/carla_binned.npz   # ~50 min
```

## Final results run

```
pip install -r requirements.txt
python scripts/sweep_abc.py data/carla_binned.npz results/sweep_abc        # ~18 min, 4 cores
for s in 0 1 2 3 4; do python scripts/final.py data/carla_binned.npz results/sweep_abc/sweep_abc.csv results/final $s; done
python scripts/summarize_final.py results/final
```

Every round's commands are in the "Reproduce" section of RESULTS.md.

## Layout

Fixed vs adaptive-threshold spatial LIF SNN for event-based looming detection on CARLA-DVS (CS 525, Fall 2026). Needs only numpy, plus matplotlib and pandas for the plots. See RESULTS.md for the current findings.

```
looming_snn/data.py        loading, 12x9 x 10 ms binning, stratified splits
looming_snn/conditions.py  density / noise manipulations, speed tertiles
looming_snn/model.py       LIF layer: A fixed, B V_th0+alpha*A(t), C adds slow homeostatic baseline (kappa>0)
looming_snn/evaluate.py    decision rule + F1, FAR, warning time, spikes, r_hat
looming_snn/synth.py       SYNTHETIC stand-in generator (pipeline testing only)
run_experiments.py         proposal protocol: tune on val, test all conditions, alpha sweep, figures
scripts/stream_prep.py     bin the 15 GB tar.gz directly (no extraction); --follow works on a partial download
scripts/vth_sweep.py       round 1: matched-V_th0 A vs B, no hit window
scripts/sweep_abc.py       round 2 (main): A vs B vs C, 5 seeds x V_th0 x hit windows 1.0/1.5 s
scripts/summarize_abc.py   tables + figures for sweep_abc
scripts/plot_vth_sweep.py  figure for the above
scripts/final.py           final A / B / C / C+gate run (results/final/)
results/                   CSVs, summaries and figures for every round
data/carla_binned.npz      (not committed) binned CARLA-DVS, 1406 seqs, counts[S, 800, 2, 9, 12]
```

Original quick-start (round 1):
```
python scripts/stream_prep.py Schubert_et_al_NeuromorphComput2025_DVSsequences.tar.gz data/carla_binned.npz   # ~50 min
python run_experiments.py --data data/carla_binned.npz --out results/carla --label CARLA-DVS                  # ~1 min
python scripts/vth_sweep.py data/carla_binned.npz results/vth_sweep                                            # ~6 min
python scripts/plot_vth_sweep.py results/vth_sweep/vth_sweep.csv
```

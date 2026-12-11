# Multi-Model SHD Summary (5 networks x 5 damage seeds = 25 runs per condition)

Models: runs/shd (A0=0.4311), runs/shd_s1 (A0=0.4103), runs/shd_s2 (A0=0.4682), runs/shd_s3 (A0=0.4033), runs/shd_s4 (A0=0.3635)
Mean healthy A0 = 0.4153 +/- 0.0343

| Condition | p90 | p50 | AUDC | Healthy cost (dA0) | Mean gap G (p >= 30%) | A_norm at 80% |
|---|---|---|---|---|---|---|
| A: no adaptation | 21.2 ± 7.2% | 65.9 ± 8.7% | 0.719 ± 0.050 | 0.000 ± 0.000 | n/a | 0.325 ± 0.089 |
| B: threshold | 33.3 ± 10.1% | > max level | 0.828 ± 0.039 | 0.001 ± 0.006 | 0.506 ± 0.125 | 0.544 ± 0.095 |
| C: synaptic scaling | 33.8 ± 10.2% | > max level | 0.827 ± 0.040 | 0.003 ± 0.008 | 0.552 ± 0.144 | 0.537 ± 0.097 |
| D: threshold + scaling | 31.8 ± 9.8% | > max level | 0.827 ± 0.039 | 0.000 ± 0.008 | 0.506 ± 0.132 | 0.541 ± 0.094 |

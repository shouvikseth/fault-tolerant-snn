# v2 study results

## Neuron loss (H1), standard-trained networks

Networks: 5 (A0 test = 79.5%, 84.0%, 79.8%, 81.5%, 79.7%; mean 80.9%). Mean ± 95% CI over networks; damage seeds averaged within a network.

| Rule | Stores | AUDC | A_norm @80% | Lost acc. recovered @80% | Share of FT gain | ΔAUDC vs A (t-test p / sign-flip p) | Healthy cost (pp) | H2 rate error @80% | H2 CKA @80% |
|---|---|---|---|---|---|---|---|---|---|
| A  none | nothing | 0.846 ± 0.028 | 0.522 ± 0.058 | — | — | — | +0.0 ± 0.0 | 0.959 ± 0.016 | 0.651 ± 0.069 |
| B  threshold | rate r* (1/neuron) | 0.936 ± 0.018 | 0.815 ± 0.020 | 61.2 ± 3.9% | 58.9 ± 1.8% | +0.090 ± 0.012 (3.42e-05 / 0.0625) | +0.1 ± 0.9 | 0.057 ± 0.006 | 0.914 ± 0.026 |
| C  synaptic scaling | rate r* (1/neuron) | 0.936 ± 0.018 | 0.818 ± 0.023 | 61.9 ± 4.4% | 59.3 ± 1.6% | +0.090 ± 0.012 (3.01e-05 / 0.0625) | +0.2 ± 0.8 | 0.094 ± 0.006 | 0.915 ± 0.025 |
| D  threshold+scaling | rate r* (1/neuron) | 0.937 ± 0.019 | 0.818 ± 0.025 | 61.8 ± 4.3% | 59.6 ± 2.5% | +0.091 ± 0.013 (3.83e-05 / 0.0625) | +0.2 ± 1.0 | 0.051 ± 0.006 | 0.913 ± 0.027 |
| R  oracle 1/(1-p) rescale | damage fraction p (oracle) | 0.887 ± 0.024 | 0.705 ± 0.026 | 37.8 ± 8.4% | 26.7 ± 7.9% | +0.041 ± 0.014 (0.00123 / 0.0625) | +0.0 ± 0.0 | 0.630 ± 0.031 | 0.864 ± 0.046 |
| M  mean+variance match | drive mean+std (2/neuron) | 0.920 ± 0.021 | 0.783 ± 0.037 | 54.5 ± 8.1% | 48.8 ± 3.3% | +0.074 ± 0.010 (2.82e-05 / 0.0625) | -0.0 ± 0.4 | 0.265 ± 0.013 | 0.910 ± 0.025 |
| E  covariance redistribution | H1 correlation (H1xH1) | 0.954 ± 0.016 | 0.864 ± 0.019 | 71.4 ± 3.8% | 70.9 ± 4.3% | +0.108 ± 0.015 (3.39e-05 / 0.0625) | +0.0 ± 0.0 | 0.274 ± 0.028 | 0.939 ± 0.005 |
| EM redistribution + mean/var | H1 corr. + mean/std | 0.952 ± 0.016 | 0.860 ± 0.019 | 70.8 ± 2.3% | 69.7 ± 6.4% | +0.106 ± 0.016 (5.1e-05 / 0.0625) | -0.0 ± 0.4 | 0.085 ± 0.007 | 0.946 ± 0.006 |
| F  self-distillation | whole healthy net (teacher) | 0.991 ± 0.021 | 0.975 ± 0.031 | 94.9 ± 6.2% | 95.8 ± 4.9% | +0.145 ± 0.013 (5.52e-06 / 0.0625) | +0.0 ± 0.0 | 0.318 ± 0.021 | 0.935 ± 0.010 |
| P  readout-only fine-tune (labels) | labels | 0.942 ± 0.023 | 0.724 ± 0.061 | 42.3 ± 10.0% | 63.2 ± 9.1% | +0.096 ± 0.018 (0.000109 / 0.0625) | +0.0 ± 0.0 | 0.961 ± 0.015 | 0.641 ± 0.070 |
| FT full fine-tune (labels) | labels | 0.998 ± 0.015 | 0.980 ± 0.017 | 95.9 ± 3.3% | — | +0.152 ± 0.016 (1.3e-05 / 0.0625) | +0.0 ± 0.0 | 0.346 ± 0.036 | 0.901 ± 0.019 |

Pairwise comparisons (positive = first is better):

- **M vs D**: ΔAUDC -0.017 ± 0.008 (paired t p = 0.00484, sign-flip p = 0.0625). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 176:258 (p=9.7e-05), 195:228 (p=0.12), 126:307 (p=1.6e-18), 177:249 (p=0.00057), 170:221 (p=0.011) [recordings only the first / only the second got right]
- **E vs D**: ΔAUDC +0.017 ± 0.007 (paired t p = 0.0026, sign-flip p = 0.0625). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 370:277 (p=0.00029), 369:228 (p=8.6e-09), 334:258 (p=0.002), 343:212 (p=3e-08), 377:260 (p=4.1e-06) [recordings only the first / only the second got right]
- **EM vs D**: ΔAUDC +0.015 ± 0.011 (paired t p = 0.0184, sign-flip p = 0.0625). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 365:291 (p=0.0043), 369:242 (p=3.1e-07), 329:251 (p=0.0014), 337:219 (p=6.4e-07), 365:246 (p=1.7e-06) [recordings only the first / only the second got right]
- **EM vs E**: ΔAUDC -0.002 ± 0.004 (paired t p = 0.27, sign-flip p = 0.25). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 193:212 (p=0.37), 169:183 (p=0.49), 174:172 (p=0.96), 171:184 (p=0.52), 184:182 (p=0.96) [recordings only the first / only the second got right]
- **F vs D**: ΔAUDC +0.054 ± 0.004 (paired t p = 4.46e-06, sign-flip p = 0.0625). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 608:234 (p=4.3e-39), 647:258 (p=3e-39), 603:214 (p=1.2e-43) [recordings only the first / only the second got right]
- **F vs EM**: ΔAUDC +0.039 ± 0.013 (paired t p = 0.00104, sign-flip p = 0.0625). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 544:244 (p=4e-27), 505:243 (p=5.2e-22), 533:222 (p=2.4e-30) [recordings only the first / only the second got right]
- **FT vs F**: ΔAUDC +0.007 ± 0.007 (paired t p = 0.0686, sign-flip p = 0.125). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 301:312 (p=0.69), 292:251 (p=0.086), 269:260 (p=0.73) [recordings only the first / only the second got right]
- **R vs D**: ΔAUDC -0.050 ± 0.015 (paired t p = 0.000773, sign-flip p = 0.0625). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 178:443 (p=5.1e-27), 216:456 (p=1.2e-20), 143:534 (p=6.3e-54), 183:408 (p=1.1e-20), 182:432 (p=2.1e-24) [recordings only the first / only the second got right]
- **D vs B**: ΔAUDC +0.001 ± 0.002 (paired t p = 0.242, sign-flip p = 0.375). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 90:95 (p=0.77), 83:74 (p=0.52), 85:66 (p=0.14), 94:74 (p=0.14), 74:84 (p=0.47) [recordings only the first / only the second got right]

Across label-free rules, networks and levels (n = 360), Spearman correlation of A_norm with H2 rate error is -0.29 (p = 1.5e-08); with H2 CKA it is +0.76 (p = 2.2e-68).

![](curves_std_neuron.png)

![](rate_vs_cka_std_neuron.png)

## Synapse loss (H1→H2), standard-trained networks

Networks: 5 (A0 test = 79.5%, 84.0%, 79.8%, 81.5%, 79.7%; mean 80.9%). Mean ± 95% CI over networks; damage seeds averaged within a network.

| Rule | Stores | AUDC | A_norm @80% | Lost acc. recovered @80% | Share of FT gain | ΔAUDC vs A (t-test p / sign-flip p) | Healthy cost (pp) | H2 rate error @80% | H2 CKA @80% |
|---|---|---|---|---|---|---|---|---|---|
| A  none | nothing | 0.922 ± 0.015 | 0.672 ± 0.032 | — | — | — | +0.0 ± 0.0 | 0.955 ± 0.009 | 0.756 ± 0.047 |
| B  threshold | rate r* (1/neuron) | 0.984 ± 0.014 | 0.943 ± 0.025 | 82.8 ± 7.3% | 67.1 ± 6.5% | +0.062 ± 0.013 (0.000167 / 0.0625) | +0.1 ± 0.9 | 0.056 ± 0.008 | 0.973 ± 0.006 |
| C  synaptic scaling | rate r* (1/neuron) | 0.986 ± 0.011 | 0.944 ± 0.016 | 83.1 ± 4.1% | 68.9 ± 6.5% | +0.063 ± 0.011 (7.89e-05 / 0.0625) | +0.2 ± 0.8 | 0.094 ± 0.010 | 0.976 ± 0.006 |
| D  threshold+scaling | rate r* (1/neuron) | 0.983 ± 0.013 | 0.944 ± 0.018 | 83.0 ± 5.1% | 66.2 ± 6.3% | +0.061 ± 0.012 (0.000161 / 0.0625) | +0.2 ± 1.0 | 0.049 ± 0.005 | 0.973 ± 0.006 |
| R  oracle 1/(1-p) rescale | damage fraction p (oracle) | 0.969 ± 0.013 | 0.891 ± 0.024 | 66.7 ± 6.6% | 50.5 ± 3.8% | +0.047 ± 0.009 (0.000129 / 0.0625) | +0.0 ± 0.0 | 0.661 ± 0.016 | 0.920 ± 0.020 |
| M  mean+variance match | drive mean+std (2/neuron) | 0.981 ± 0.012 | 0.937 ± 0.020 | 80.7 ± 5.2% | 64.6 ± 5.5% | +0.059 ± 0.007 (2.48e-05 / 0.0625) | -0.0 ± 0.4 | 0.267 ± 0.012 | 0.974 ± 0.006 |
| E  covariance redistribution | H1 correlation (H1xH1) | 0.981 ± 0.012 | 0.930 ± 0.018 | 78.6 ± 6.0% | 64.0 ± 9.4% | +0.059 ± 0.012 (0.000187 / 0.0625) | +0.0 ± 0.0 | 0.275 ± 0.030 | 0.971 ± 0.001 |
| EM redistribution + mean/var | H1 corr. + mean/std | 0.981 ± 0.013 | 0.934 ± 0.018 | 80.1 ± 4.5% | 63.8 ± 10.8% | +0.059 ± 0.014 (0.000291 / 0.0625) | -0.0 ± 0.4 | 0.088 ± 0.010 | 0.977 ± 0.002 |
| FT full fine-tune (labels) | labels | 1.015 ± 0.016 | 1.015 ± 0.019 | 104.7 ± 5.5% | — | +0.092 ± 0.017 (0.000114 / 0.0625) | +0.0 ± 0.0 | 0.408 ± 0.045 | 0.926 ± 0.018 |

Pairwise comparisons (positive = first is better):

- **M vs D**: ΔAUDC -0.002 ± 0.005 (paired t p = 0.333, sign-flip p = 0.375). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 152:200 (p=0.012), 152:169 (p=0.37), 162:189 (p=0.17), 205:170 (p=0.079), 157:194 (p=0.055) [recordings only the first / only the second got right]
- **E vs D**: ΔAUDC -0.002 ± 0.004 (paired t p = 0.23, sign-flip p = 0.25). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 191:267 (p=0.00045), 225:246 (p=0.36), 232:247 (p=0.52), 268:271 (p=0.93), 210:267 (p=0.01) [recordings only the first / only the second got right]
- **EM vs D**: ΔAUDC -0.002 ± 0.004 (paired t p = 0.186, sign-flip p = 0.25). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 206:232 (p=0.23), 212:234 (p=0.32), 227:251 (p=0.29), 267:265 (p=0.97), 209:259 (p=0.023) [recordings only the first / only the second got right]
- **EM vs E**: ΔAUDC -0.000 ± 0.003 (paired t p = 0.913, sign-flip p = 0.812). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 201:151 (p=0.0089), 172:173 (p=1), 171:180 (p=0.67), 184:179 (p=0.83), 177:170 (p=0.75) [recordings only the first / only the second got right]
- **R vs D**: ΔAUDC -0.015 ± 0.005 (paired t p = 0.00124, sign-flip p = 0.0625). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 169:287 (p=3.6e-08), 181:299 (p=8e-08), 162:333 (p=1.2e-14), 219:331 (p=2e-06), 186:317 (p=5.6e-09) [recordings only the first / only the second got right]
- **D vs B**: ΔAUDC -0.001 ± 0.002 (paired t p = 0.359, sign-flip p = 0.5). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 102:90 (p=0.43), 81:82 (p=1), 66:100 (p=0.01), 109:102 (p=0.68), 102:76 (p=0.061) [recordings only the first / only the second got right]

Across label-free rules, networks and levels (n = 320), Spearman correlation of A_norm with H2 rate error is -0.39 (p = 2.2e-13); with H2 CKA it is +0.76 (p = 4e-62).

![](curves_std_synapse.png)

![](rate_vs_cka_std_synapse.png)

## Neuron loss (H1), dropout-trained networks (p=0.3)

Networks: 5 (A0 test = 76.8%, 80.0%, 79.3%, 80.8%, 75.5%; mean 78.5%). Mean ± 95% CI over networks; damage seeds averaged within a network.

| Rule | Stores | AUDC | A_norm @80% | Lost acc. recovered @80% | Share of FT gain | ΔAUDC vs A (t-test p / sign-flip p) | Healthy cost (pp) | H2 rate error @80% | H2 CKA @80% |
|---|---|---|---|---|---|---|---|---|---|
| A  none | nothing | 0.861 ± 0.016 | 0.504 ± 0.063 | — | — | — | +0.0 ± 0.0 | 0.969 ± 0.015 | 0.595 ± 0.053 |
| B  threshold | rate r* (1/neuron) | 0.955 ± 0.017 | 0.853 ± 0.022 | 70.3 ± 4.1% | — | +0.094 ± 0.007 (3.95e-06 / 0.0625) | +0.2 ± 0.6 | 0.055 ± 0.011 | 0.911 ± 0.020 |
| D  threshold+scaling | rate r* (1/neuron) | 0.955 ± 0.015 | 0.852 ± 0.025 | 70.0 ± 5.8% | — | +0.094 ± 0.010 (1.12e-05 / 0.0625) | +0.3 ± 0.7 | 0.050 ± 0.008 | 0.911 ± 0.020 |
| R  oracle 1/(1-p) rescale | damage fraction p (oracle) | 0.922 ± 0.016 | 0.766 ± 0.037 | 52.2 ± 10.4% | — | +0.061 ± 0.014 (0.000242 / 0.0625) | +0.0 ± 0.0 | 0.576 ± 0.062 | 0.862 ± 0.035 |
| M  mean+variance match | drive mean+std (2/neuron) | 0.943 ± 0.013 | 0.823 ± 0.041 | 63.9 ± 10.5% | — | +0.082 ± 0.012 (4.52e-05 / 0.0625) | -0.2 ± 0.4 | 0.240 ± 0.005 | 0.901 ± 0.017 |
| E  covariance redistribution | H1 correlation (H1xH1) | 0.959 ± 0.018 | 0.874 ± 0.038 | 74.7 ± 6.3% | — | +0.098 ± 0.008 (4.85e-06 / 0.0625) | +0.0 ± 0.0 | 0.298 ± 0.039 | 0.935 ± 0.007 |
| EM redistribution + mean/var | H1 corr. + mean/std | 0.962 ± 0.016 | 0.881 ± 0.035 | 76.2 ± 5.6% | — | +0.101 ± 0.005 (8.72e-07 / 0.0625) | -0.2 ± 0.4 | 0.081 ± 0.009 | 0.945 ± 0.007 |

Pairwise comparisons (positive = first is better):

- **M vs D**: ΔAUDC -0.012 ± 0.009 (paired t p = 0.0208, sign-flip p = 0.0625). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 184:205 (p=0.31), 168:221 (p=0.0083), 125:284 (p=2.5e-15), 190:219 (p=0.17), 140:223 (p=1.5e-05) [recordings only the first / only the second got right]
- **E vs D**: ΔAUDC +0.004 ± 0.007 (paired t p = 0.156, sign-flip p = 0.188). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 339:295 (p=0.088), 327:259 (p=0.0056), 297:252 (p=0.06), 303:245 (p=0.015), 309:267 (p=0.087) [recordings only the first / only the second got right]
- **EM vs D**: ΔAUDC +0.007 ± 0.006 (paired t p = 0.031, sign-flip p = 0.0625). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 353:286 (p=0.009), 339:265 (p=0.0029), 312:251 (p=0.011), 352:244 (p=1.1e-05), 313:280 (p=0.19) [recordings only the first / only the second got right]
- **EM vs E**: ΔAUDC +0.003 ± 0.003 (paired t p = 0.0909, sign-flip p = 0.0625). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 190:167 (p=0.24), 176:170 (p=0.79), 182:166 (p=0.42), 198:148 (p=0.0083), 175:184 (p=0.67) [recordings only the first / only the second got right]
- **R vs D**: ΔAUDC -0.033 ± 0.010 (paired t p = 0.000787, sign-flip p = 0.0625). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 178:375 (p=3.6e-17), 175:388 (p=1.5e-19), 152:464 (p=1.2e-37), 195:328 (p=6.5e-09), 189:356 (p=7.7e-13) [recordings only the first / only the second got right]
- **D vs B**: ΔAUDC +0.000 ± 0.004 (paired t p = 0.792, sign-flip p = 0.812). Pooled McNemar at 80% damage over 3000 test recordings, per damage seed: 83:107 (p=0.095), 66:86 (p=0.12), 106:69 (p=0.0063), 99:109 (p=0.53), 97:91 (p=0.72) [recordings only the first / only the second got right]

Across label-free rules, networks and levels (n = 280), Spearman correlation of A_norm with H2 rate error is -0.44 (p = 2.2e-14); with H2 CKA it is +0.90 (p = 4.4e-102).

![](curves_drop_neuron.png)

![](rate_vs_cka_drop_neuron.png)

## Does robust training make homeostasis unnecessary?

| Rule | AUDC standard nets | AUDC dropout nets | A0 standard | A0 dropout |
|---|---|---|---|---|
| A  none | 0.846 ± 0.028 | 0.861 ± 0.016 | 80.9% | 78.5% |
| B  threshold | 0.936 ± 0.018 | 0.955 ± 0.017 | 80.9% | 78.5% |
| D  threshold+scaling | 0.937 ± 0.019 | 0.955 ± 0.015 | 80.9% | 78.5% |
| R  oracle 1/(1-p) rescale | 0.887 ± 0.024 | 0.922 ± 0.016 | 80.9% | 78.5% |
| M  mean+variance match | 0.920 ± 0.021 | 0.943 ± 0.013 | 80.9% | 78.5% |
| E  covariance redistribution | 0.954 ± 0.016 | 0.959 ± 0.018 | 80.9% | 78.5% |
| EM redistribution + mean/var | 0.952 ± 0.016 | 0.962 ± 0.016 | 80.9% | 78.5% |

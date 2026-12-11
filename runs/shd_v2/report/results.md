# v2 study results

## Neuron loss (H1), standard-trained networks

Networks: 5 (A0 test = 52.6%, 40.6%, 47.3%, 53.7%, 51.7%; mean 49.2%). Mean ± 95% CI over networks; damage seeds averaged within a network.

| Rule | Stores | AUDC | A_norm @80% | Lost acc. recovered @80% | Share of FT gain | ΔAUDC vs A (t-test p / sign-flip p) | Healthy cost (pp) | H2 rate error @80% | H2 CKA @80% |
|---|---|---|---|---|---|---|---|---|---|
| A  none | nothing | 0.521 ± 0.041 | 0.214 ± 0.035 | — | — | — | +0.0 ± 0.0 | 0.899 ± 0.099 | 0.826 ± 0.014 |
| B  threshold | rate r* (1/neuron) | 0.676 ± 0.017 | 0.369 ± 0.019 | 19.6 ± 5.0% | 40.0 ± 4.7% | +0.155 ± 0.024 (6.01e-05 / 0.0625) | -0.4 ± 0.6 | 0.191 ± 0.025 | 0.843 ± 0.019 |
| C  synaptic scaling | rate r* (1/neuron) | 0.675 ± 0.020 | 0.365 ± 0.021 | 19.1 ± 5.0% | 39.9 ± 4.1% | +0.154 ± 0.022 (4.07e-05 / 0.0625) | -0.5 ± 0.5 | 0.197 ± 0.037 | 0.849 ± 0.018 |
| D  threshold+scaling | rate r* (1/neuron) | 0.676 ± 0.018 | 0.367 ± 0.020 | 19.4 ± 4.5% | 40.1 ± 4.6% | +0.155 ± 0.024 (5.74e-05 / 0.0625) | -0.4 ± 0.7 | 0.123 ± 0.028 | 0.834 ± 0.020 |
| R  oracle 1/(1-p) rescale | damage fraction p (oracle) | 0.502 ± 0.042 | 0.209 ± 0.020 | -0.7 ± 3.1% | -4.9 ± 1.8% | -0.019 ± 0.007 (0.00127 / 0.0625) | +0.0 ± 0.0 | 2.231 ± 0.550 | 0.844 ± 0.014 |
| M  mean+variance match | drive mean+std (2/neuron) | 0.642 ± 0.038 | 0.321 ± 0.036 | 13.7 ± 2.8% | 31.5 ± 3.7% | +0.121 ± 0.010 (5.26e-06 / 0.0625) | -0.2 ± 0.2 | 0.509 ± 0.084 | 0.853 ± 0.016 |
| E  covariance redistribution | H1 correlation (H1xH1) | 0.844 ± 0.027 | 0.542 ± 0.063 | 41.8 ± 6.4% | 83.6 ± 6.1% | +0.323 ± 0.029 (6.73e-06 / 0.0625) | +0.0 ± 0.0 | 0.432 ± 0.017 | 0.896 ± 0.019 |
| EM redistribution + mean/var | H1 corr. + mean/std | 0.850 ± 0.028 | 0.563 ± 0.076 | 44.5 ± 8.4% | 85.4 ± 7.0% | +0.330 ± 0.028 (5.01e-06 / 0.0625) | -0.2 ± 0.2 | 0.241 ± 0.035 | 0.906 ± 0.019 |
| F  self-distillation | whole healthy net (teacher) | 0.922 ± 0.023 | 0.851 ± 0.036 | 81.1 ± 4.6% | 103.8 ± 3.0% | +0.401 ± 0.029 (2.67e-06 / 0.0625) | +0.0 ± 0.0 | 0.687 ± 0.088 | 0.914 ± 0.016 |
| P  readout-only fine-tune (labels) | labels | 0.871 ± 0.024 | 0.705 ± 0.029 | 62.5 ± 3.2% | 90.6 ± 2.9% | +0.350 ± 0.031 (5.97e-06 / 0.0625) | +0.0 ± 0.0 | 0.885 ± 0.090 | 0.826 ± 0.033 |
| FT full fine-tune (labels) | labels | 0.907 ± 0.029 | 0.843 ± 0.042 | 80.0 ± 5.2% | — | +0.386 ± 0.025 (1.78e-06 / 0.0625) | +0.0 ± 0.0 | 0.740 ± 0.038 | 0.910 ± 0.009 |

Pairwise comparisons (positive = first is better):

- **M vs D**: ΔAUDC -0.034 ± 0.021 (paired t p = 0.0116, sign-flip p = 0.0625). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 0, second significantly better in 14 (p < 0.05); median p = 0.0077.
- **E vs D**: ΔAUDC +0.168 ± 0.021 (paired t p = 2.69e-05, sign-flip p = 0.0625). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 25, second significantly better in 0 (p < 0.05); median p = 1.3e-18.
- **EM vs D**: ΔAUDC +0.174 ± 0.023 (paired t p = 2.93e-05, sign-flip p = 0.0625). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 24, second significantly better in 0 (p < 0.05); median p = 1.6e-23.
- **EM vs E**: ΔAUDC +0.007 ± 0.017 (paired t p = 0.337, sign-flip p = 0.438). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 9, second significantly better in 0 (p < 0.05); median p = 0.17.
- **F vs D**: ΔAUDC +0.246 ± 0.014 (paired t p = 1.03e-06, sign-flip p = 0.0625). Per-network McNemar at 80% damage (2264 test recordings each), over 15 network x seed pairs: first significantly better in 15, second significantly better in 0 (p < 0.05); median p = 8.1e-74.
- **F vs EM**: ΔAUDC +0.071 ± 0.027 (paired t p = 0.00197, sign-flip p = 0.0625). Per-network McNemar at 80% damage (2264 test recordings each), over 15 network x seed pairs: first significantly better in 15, second significantly better in 0 (p < 0.05); median p = 6.5e-31.
- **FT vs F**: ΔAUDC -0.015 ± 0.011 (paired t p = 0.0237, sign-flip p = 0.125). Per-network McNemar at 80% damage (2264 test recordings each), over 15 network x seed pairs: first significantly better in 1, second significantly better in 2 (p < 0.05); median p = 0.31.
- **R vs D**: ΔAUDC -0.174 ± 0.024 (paired t p = 3.7e-05, sign-flip p = 0.0625). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 0, second significantly better in 25 (p < 0.05); median p = 7.5e-17.
- **D vs B**: ΔAUDC +0.000 ± 0.003 (paired t p = 0.694, sign-flip p = 0.688). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 1, second significantly better in 1 (p < 0.05); median p = 0.28.

Across label-free rules, networks and levels (n = 360), Spearman correlation of A_norm with H2 rate error is -0.51 (p = 2.3e-25); with H2 CKA it is +0.91 (p = 3.8e-137).

![](curves_std_neuron.png)

![](rate_vs_cka_std_neuron.png)

## Synapse loss (H1→H2), standard-trained networks

Networks: 5 (A0 test = 52.6%, 40.6%, 47.3%, 53.7%, 51.7%; mean 49.2%). Mean ± 95% CI over networks; damage seeds averaged within a network.

| Rule | Stores | AUDC | A_norm @80% | Lost acc. recovered @80% | Share of FT gain | ΔAUDC vs A (t-test p / sign-flip p) | Healthy cost (pp) | H2 rate error @80% | H2 CKA @80% |
|---|---|---|---|---|---|---|---|---|---|
| A  none | nothing | 0.599 ± 0.031 | 0.279 ± 0.052 | — | — | — | +0.0 ± 0.0 | 0.976 ± 0.108 | 0.882 ± 0.015 |
| B  threshold | rate r* (1/neuron) | 0.757 ± 0.046 | 0.445 ± 0.049 | 22.9 ± 5.5% | 46.9 ± 7.4% | +0.158 ± 0.023 (4.77e-05 / 0.0625) | -0.4 ± 0.6 | 0.183 ± 0.025 | 0.896 ± 0.027 |
| C  synaptic scaling | rate r* (1/neuron) | 0.755 ± 0.045 | 0.440 ± 0.059 | 22.3 ± 5.8% | 46.3 ± 7.6% | +0.157 ± 0.025 (6.18e-05 / 0.0625) | -0.5 ± 0.5 | 0.191 ± 0.012 | 0.902 ± 0.026 |
| D  threshold+scaling | rate r* (1/neuron) | 0.756 ± 0.044 | 0.445 ± 0.043 | 22.9 ± 5.5% | 46.6 ± 7.3% | +0.158 ± 0.023 (4.81e-05 / 0.0625) | -0.4 ± 0.7 | 0.123 ± 0.009 | 0.884 ± 0.027 |
| R  oracle 1/(1-p) rescale | damage fraction p (oracle) | 0.576 ± 0.036 | 0.245 ± 0.025 | -5.0 ± 5.3% | -6.5 ± 3.1% | -0.022 ± 0.011 (0.00456 / 0.0625) | +0.0 ± 0.0 | 2.637 ± 0.626 | 0.886 ± 0.014 |
| M  mean+variance match | drive mean+std (2/neuron) | 0.738 ± 0.031 | 0.409 ± 0.043 | 17.9 ± 5.6% | 41.2 ± 3.7% | +0.139 ± 0.012 (6.34e-06 / 0.0625) | -0.2 ± 0.2 | 0.560 ± 0.105 | 0.906 ± 0.023 |
| E  covariance redistribution | H1 correlation (H1xH1) | 0.885 ± 0.028 | 0.577 ± 0.049 | 41.1 ± 8.5% | 84.7 ± 5.5% | +0.287 ± 0.022 (3.72e-06 / 0.0625) | +0.0 ± 0.0 | 0.432 ± 0.024 | 0.927 ± 0.010 |
| EM redistribution + mean/var | H1 corr. + mean/std | 0.904 ± 0.019 | 0.628 ± 0.034 | 48.2 ± 7.2% | 90.4 ± 4.5% | +0.306 ± 0.020 (1.68e-06 / 0.0625) | -0.2 ± 0.2 | 0.228 ± 0.026 | 0.939 ± 0.009 |
| FT full fine-tune (labels) | labels | 0.937 ± 0.021 | 0.919 ± 0.027 | 88.8 ± 3.3% | — | +0.338 ± 0.013 (2.01e-07 / 0.0625) | +0.0 ± 0.0 | 0.866 ± 0.296 | 0.944 ± 0.009 |

Pairwise comparisons (positive = first is better):

- **M vs D**: ΔAUDC -0.018 ± 0.017 (paired t p = 0.0408, sign-flip p = 0.0625). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 5, second significantly better in 12 (p < 0.05); median p = 0.012.
- **E vs D**: ΔAUDC +0.129 ± 0.019 (paired t p = 4.57e-05, sign-flip p = 0.0625). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 20, second significantly better in 0 (p < 0.05); median p = 3.1e-10.
- **EM vs D**: ΔAUDC +0.148 ± 0.030 (paired t p = 0.000159, sign-flip p = 0.0625). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 21, second significantly better in 0 (p < 0.05); median p = 3.1e-17.
- **EM vs E**: ΔAUDC +0.019 ± 0.016 (paired t p = 0.0272, sign-flip p = 0.0625). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 16, second significantly better in 0 (p < 0.05); median p = 0.0017.
- **R vs D**: ΔAUDC -0.180 ± 0.029 (paired t p = 6.31e-05, sign-flip p = 0.0625). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 0, second significantly better in 25 (p < 0.05); median p = 4.1e-30.
- **D vs B**: ΔAUDC -0.001 ± 0.002 (paired t p = 0.29, sign-flip p = 0.25). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 5, second significantly better in 1 (p < 0.05); median p = 0.26.

Across label-free rules, networks and levels (n = 320), Spearman correlation of A_norm with H2 rate error is -0.66 (p = 1e-41); with H2 CKA it is +0.93 (p = 4.6e-138).

![](curves_std_synapse.png)

![](rate_vs_cka_std_synapse.png)

## Neuron loss (H1), dropout-trained networks (p=0.3)

Networks: 5 (A0 test = 49.4%, 43.1%, 46.4%, 50.6%, 45.6%; mean 47.0%). Mean ± 95% CI over networks; damage seeds averaged within a network.

| Rule | Stores | AUDC | A_norm @80% | Lost acc. recovered @80% | Share of FT gain | ΔAUDC vs A (t-test p / sign-flip p) | Healthy cost (pp) | H2 rate error @80% | H2 CKA @80% |
|---|---|---|---|---|---|---|---|---|---|
| A  none | nothing | 0.734 ± 0.041 | 0.382 ± 0.059 | — | — | — | +0.0 ± 0.0 | 0.803 ± 0.031 | 0.755 ± 0.042 |
| B  threshold | rate r* (1/neuron) | 0.856 ± 0.017 | 0.605 ± 0.018 | 35.7 ± 6.9% | — | +0.121 ± 0.047 (0.00196 / 0.0625) | -0.1 ± 0.5 | 0.128 ± 0.007 | 0.867 ± 0.037 |
| D  threshold+scaling | rate r* (1/neuron) | 0.854 ± 0.018 | 0.603 ± 0.018 | 35.5 ± 7.4% | — | +0.119 ± 0.049 (0.00244 / 0.0625) | -0.1 ± 0.7 | 0.081 ± 0.007 | 0.865 ± 0.037 |
| R  oracle 1/(1-p) rescale | damage fraction p (oracle) | 0.787 ± 0.015 | 0.450 ± 0.048 | 10.7 ± 7.8% | — | +0.052 ± 0.041 (0.0239 / 0.0625) | +0.0 ± 0.0 | 1.945 ± 0.442 | 0.851 ± 0.044 |
| M  mean+variance match | drive mean+std (2/neuron) | 0.854 ± 0.020 | 0.595 ± 0.017 | 34.1 ± 8.4% | — | +0.120 ± 0.046 (0.00197 / 0.0625) | +0.0 ± 0.3 | 0.396 ± 0.061 | 0.852 ± 0.039 |
| E  covariance redistribution | H1 correlation (H1xH1) | 0.914 ± 0.019 | 0.714 ± 0.064 | 53.3 ± 12.8% | — | +0.179 ± 0.058 (0.00103 / 0.0625) | +0.0 ± 0.0 | 0.404 ± 0.031 | 0.914 ± 0.032 |
| EM redistribution + mean/var | H1 corr. + mean/std | 0.931 ± 0.019 | 0.784 ± 0.056 | 64.5 ± 11.1% | — | +0.197 ± 0.059 (0.000766 / 0.0625) | +0.0 ± 0.3 | 0.202 ± 0.010 | 0.927 ± 0.027 |

Pairwise comparisons (positive = first is better):

- **M vs D**: ΔAUDC +0.000 ± 0.006 (paired t p = 0.975, sign-flip p = 1). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 6, second significantly better in 7 (p < 0.05); median p = 0.049.
- **E vs D**: ΔAUDC +0.060 ± 0.024 (paired t p = 0.0024, sign-flip p = 0.0625). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 22, second significantly better in 1 (p < 0.05); median p = 1.8e-05.
- **EM vs D**: ΔAUDC +0.078 ± 0.022 (paired t p = 0.000568, sign-flip p = 0.0625). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 25, second significantly better in 0 (p < 0.05); median p = 1.7e-16.
- **EM vs E**: ΔAUDC +0.018 ± 0.010 (paired t p = 0.00812, sign-flip p = 0.0625). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 23, second significantly better in 0 (p < 0.05); median p = 7.3e-06.
- **R vs D**: ΔAUDC -0.067 ± 0.008 (paired t p = 2.24e-05, sign-flip p = 0.0625). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 0, second significantly better in 24 (p < 0.05); median p = 1.4e-11.
- **D vs B**: ΔAUDC -0.002 ± 0.002 (paired t p = 0.0831, sign-flip p = 0.188). Per-network McNemar at 80% damage (2264 test recordings each), over 25 network x seed pairs: first significantly better in 1, second significantly better in 0 (p < 0.05); median p = 0.56.

Across label-free rules, networks and levels (n = 280), Spearman correlation of A_norm with H2 rate error is -0.56 (p = 5.9e-25); with H2 CKA it is +0.95 (p = 6.7e-144).

![](curves_drop_neuron.png)

![](rate_vs_cka_drop_neuron.png)

## Does robust training make homeostasis unnecessary?

| Rule | AUDC standard nets | AUDC dropout nets | A0 standard | A0 dropout |
|---|---|---|---|---|
| A  none | 0.521 ± 0.041 | 0.734 ± 0.041 | 49.2% | 47.0% |
| B  threshold | 0.676 ± 0.017 | 0.856 ± 0.017 | 49.2% | 47.0% |
| D  threshold+scaling | 0.676 ± 0.018 | 0.854 ± 0.018 | 49.2% | 47.0% |
| R  oracle 1/(1-p) rescale | 0.502 ± 0.042 | 0.787 ± 0.015 | 49.2% | 47.0% |
| M  mean+variance match | 0.642 ± 0.038 | 0.854 ± 0.020 | 49.2% | 47.0% |
| E  covariance redistribution | 0.844 ± 0.027 | 0.914 ± 0.019 | 49.2% | 47.0% |
| EM redistribution + mean/var | 0.850 ± 0.028 | 0.931 ± 0.019 | 49.2% | 47.0% |

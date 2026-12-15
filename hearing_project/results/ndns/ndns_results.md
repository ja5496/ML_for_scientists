
**Quality numbers on: local N-DNS-style test set (VCTK + FSD50K, 100 x 10 s)**

| Metric | Test set | Comparable to leaderboard | Noisy input | Compact S1 | Compact S1T | Compact S1d (S1 + 10k steps, LR decay) | Compact S2 | Compact S2x (S2, 2x training) | Compact S2xd (S2x + 45 min, LR decay) | Compact S3 | Full model (not retrained) | Original RNN (not retrained) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation SI-SNR (dB) | local validation set (40 x 10 s) | no |  | 13.72 | 13.50 | 13.98 | 14.17 | 14.56 | 14.93 | 12.45 | 10.21 | 10.32 |
| SI-SNR (dB) | local N-DNS-style test set (VCTK + FSD50K, 100 x 10 s) | no (different test set) | 6.58 | 13.10 | 13.01 | 13.43 | 13.26 | 13.82 | 13.96 | 11.52 | 9.59 | 8.99 |
| SI-SNRi over noisy (dB) | local N-DNS-style test set (VCTK + FSD50K, 100 x 10 s) | no (different test set) |  | 6.52 | 6.43 | 6.85 | 6.68 | 7.24 | 7.38 | 4.93 | 3.01 | 2.41 |
| SI-SNRi over enc+dec (dB) | local N-DNS-style test set (VCTK + FSD50K, 100 x 10 s) | no (different test set) |  | 6.52 | 6.43 | 6.85 | 6.68 | 7.24 | 7.38 | 4.93 | 3.01 | 2.41 |
| DNSMOS OVRL | local N-DNS-style test set (VCTK + FSD50K, 100 x 10 s) | no (different test set) | 2.46 | 2.92 | 2.92 | 2.93 | 2.94 | 2.94 | 2.95 | 2.82 | 2.70 | 2.56 |
| DNSMOS SIG | local N-DNS-style test set (VCTK + FSD50K, 100 x 10 s) | no (different test set) | 3.29 | 3.36 | 3.37 | 3.35 | 3.36 | 3.37 | 3.34 | 3.33 | 3.38 | 3.28 |
| DNSMOS BAK | local N-DNS-style test set (VCTK + FSD50K, 100 x 10 s) | no (different test set) | 2.65 | 3.61 | 3.62 | 3.66 | 3.68 | 3.65 | 3.70 | 3.45 | 3.08 | 2.90 |
| Latency: data buffer (ms) | - | yes |  | 8.00 | 8.00 | 8.00 | 8.00 | 8.00 | 8.00 | 5.00 | 5.00 | 5.00 |
| Latency: enc+dec compute (ms) | - | yes (CPU-timed) |  | 0.019 | 0.019 | 0.019 | 0.019 | 0.019 | 0.019 | 0.020 | 0.019 | 0.019 |
| Latency: network lag (ms) | local N-DNS-style test set (VCTK + FSD50K, 100 x 10 s) | yes |  | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Latency: total (ms) | - | yes |  | 8.02 | 8.02 | 8.02 | 8.02 | 8.02 | 8.02 | 5.02 | 5.02 | 5.02 |
| SynOPS (M/s) | - | yes |  | 13.75 | 13.75 | 13.75 | 46.87 | 46.87 | 46.87 | 15.20 | 233.00 | 178.59 |
| NeuronOPS (M/s) | - | yes |  | 0.058 | 0.058 | 0.058 | 0.103 | 0.103 | 0.103 | 0.083 | 0.445 | 0.256 |
| Power proxy (M-Ops/s) | - | yes |  | 14.33 | 14.33 | 14.33 | 47.90 | 47.90 | 47.90 | 16.03 | 237.46 | 181.15 |
| PDP proxy (M-Ops) | - | yes |  | 0.115 | 0.115 | 0.115 | 0.384 | 0.384 | 0.384 | 0.080 | 1.192 | 0.909 |
| Parameters (k) | - | yes |  | 54.5 | 54.5 | 54.5 | 189.4 | 189.4 | 189.4 | 37.4 | 754.4 | 152.4 |
| Size (KB, fp32) | - | yes |  | 212.8 | 212.8 | 212.8 | 739.7 | 739.7 | 739.7 | 146.1 | 2946.9 | 595.2 |

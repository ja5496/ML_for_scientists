# N-DNS Track 1 benchmark: compact transient-reduction model (2026-12-15)

**Read this first:** every quality number below (SI-SNR, DNSMOS) comes from our **local N-DNS-style test set**, not
the official Test Set 1, so it is **not directly comparable** to the leaderboard. Operation counts, latency and
parameter counts follow N-DNS rules and **are** directly comparable. Reference entries are from the fork README's
"Track 1 final results (Test Set 1)" table.

## Result in plain words

- **Chosen configuration (validation only): compact S2xd** ("Ours" in the figure). It is S2 after two rounds of
  extra training: S2x (10,800 more steps from S2's best checkpoint), then 45 more minutes (9,200 steps) with the
  learning rate decaying to zero:
  - 13.96 dB SI-SNR on our test set, +7.38 dB over the noisy input;
  - 47.9 M-Ops/s power proxy, 8.0 ms latency, 189k parameters.

  It meets every *must* target and the latency and parameter *aim* targets. It misses the power-proxy aim of
  ≤ 30 M-Ops/s. Both rounds of extra training together added +0.70 dB on the test set (+0.76 dB on validation) at
  the same cost: S2 → S2x +0.56 dB, S2x → S2xd +0.14 dB.
- **Compact S1d, the efficient option** ("Ours (lite)" in the figure): S1 trained 10,000 more steps with the learning
  rate decaying to zero.
  - 13.43 dB, +6.85 dB over noisy (S1 before the extra training: +6.52 dB);
  - 14.3 M-Ops/s, 8.0 ms, 54k parameters.

  It meets the *stretch* targets for power proxy (≤ 14.54) and parameters (≤ 250k) and the latency aim.
- **Against the leaderboard** (rough comparison: different test sets, so compare gains over noisy, not raw SI-SNR):
  - *Baseline SDNN*: +4.89 dB at 14.5 M-Ops/s, 32 ms, 525k parameters. At the same compute, S1d gains about 2.0 dB
    more, with 4× lower latency and 10× fewer parameters.
  - *Clairaudience model_S* (closest comparator): +6.52 dB at 29.2 M-Ops/s, 32 ms, 521k parameters. S1d gains 0.3 dB
    more with half the compute.
  - *Clairaudience model_M*: +7.34 dB at 53.6 M-Ops/s, 32 ms, 954k parameters. S2xd gains about the same (+7.38 dB)
    with a little less compute, a fifth of the parameters and a quarter of the latency.
  - The 6.6 dB noisy level of our set is similar to Test Set 1's 7.37 dB, but only Test Set 1 can confirm the
    comparison.
- **The full model** (not retrained, trained for transients only) gains +3.0 dB here at 237 M-Ops/s. The compact
  models beat it on this background-noise task because they were trained for it.
- **Transients:** S2xd removes more of a transient's peak than the full model, at a fifth of its compute. At STR
  −15 dB on unseen types: S2xd 14.5 dB, S2 13.4 dB, S2x 13.0 dB, full model 13.8 dB. Speech level changes by under
  0.3 dB in all of them; S2xd changes it least at −15 dB (−0.19 dB, full model −0.23 dB) and has the highest SI-SNR. Adding transients to training (S1T vs S1) raised peak removal by about 0.5–1 dB at the same compute. The
  cost was 0.2 dB of validation SI-SNR on background noise and about 0.05 dB more speech-level change.
- **More training:**
  - S2x was still improving when it stopped (validation loss −7.4% over its last 2,000 steps). Decaying the learning
    rate (S2xd) added +0.37 dB on validation and +0.14 dB on the test set. S2xd's curve is flat at the end because
    its learning rate reached zero. Each round of extra training gained less than the one before, so more training
    of this size would likely add a few tenths of a dB at most.
  - S1 and S1T had levelled off at a constant learning rate. Decaying the learning rate (S1d) added +0.27 dB on
    validation and +0.33 dB on the test set.
  - S3 was stopped early while still rising.

  See `training_curves.png` and `training_trend.csv`.

![SI-SNR vs power proxy](ndns_comparison.png)

## Targets (brief) for the chosen configuration and the efficient option

| Target | Must | Aim | Stretch | S2xd (chosen) | S1d (lite) |
|---|---|---|---|---|---|
| Latency (ms) | ≤ 40 | ≤ 10 | ≤ 5 | 8.02, aim met | 8.02, aim met |
| SI-SNR (dB) | > 12.50 | ≥ 14 | ≥ 14.60 | 13.96 (local set, must met there; needs Test Set 1) | 13.43 (local set) |
| Power proxy (M-Ops/s) | ≤ 60 | ≤ 30 | ≤ 14.54 | 47.90, must met | 14.33, stretch met |
| Parameters | ≤ 1000k | ≤ 500k | ≤ 250k | 189k, stretch met | 54k, stretch met |
| SI-SNRi over noisy and over enc+dec | > 3 dB | | | 7.38 / 7.38 | 6.85 / 6.85 |

The first selection (before S2 was trained further) chose S2; it is kept in `chosen_before_S2x.json`. Selection was
re-run after S1d (`chosen_before_S1d.json`; S2x stayed the choice) and after S2xd (`chosen_before_S2xd.json` keeps
the S2x choice); S2xd is the current choice.

## Results table (all configurations, the full model and the original RNN, neither retrained)

The "Comparable to leaderboard" column says which numbers compare directly with the README table. The quality rows
become comparable once `score_testset1.py` has run on Test Set 1. CSV: `ndns_results.csv`; per-stage operation
inventory: `inventory.csv`; published entries: `published_track1_test_set_1.csv`.

**Quality numbers on: local N-DNS-style test set (VCTK + FSD50K, 100 x 10 s)**

| Metric | Test set | Comparable to leaderboard | Noisy input | Compact S1 | Compact S1T | Compact S1d (lite) | Compact S2 | Compact S2x | Compact S2xd (chosen) | Compact S3 | Full model (not retrained) | Original RNN (not retrained) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation SI-SNR (dB) | local validation set (40 x 10 s) | no |  | 13.72 | 13.50 | 13.98 | 14.17 | 14.56 | 14.93 | 12.45 | 10.21 | 10.32 |
| SI-SNR (dB) | local test set | no (different test set) | 6.58 | 13.10 | 13.01 | 13.43 | 13.26 | 13.82 | 13.96 | 11.52 | 9.59 | 8.99 |
| SI-SNRi over noisy (dB) | local test set | no (different test set) |  | 6.52 | 6.43 | 6.85 | 6.68 | 7.24 | 7.38 | 4.93 | 3.01 | 2.41 |
| SI-SNRi over enc+dec (dB) | local test set | no (different test set) |  | 6.52 | 6.43 | 6.85 | 6.68 | 7.24 | 7.38 | 4.93 | 3.01 | 2.41 |
| DNSMOS OVRL | local test set | no (different test set) | 2.46 | 2.92 | 2.92 | 2.93 | 2.94 | 2.94 | 2.95 | 2.82 | 2.70 | 2.56 |
| DNSMOS SIG | local test set | no (different test set) | 3.29 | 3.36 | 3.37 | 3.35 | 3.36 | 3.37 | 3.34 | 3.33 | 3.38 | 3.28 |
| DNSMOS BAK | local test set | no (different test set) | 2.65 | 3.61 | 3.62 | 3.66 | 3.68 | 3.65 | 3.70 | 3.45 | 3.08 | 2.90 |
| Latency: data buffer (ms) | - | yes |  | 8.00 | 8.00 | 8.00 | 8.00 | 8.00 | 8.00 | 5.00 | 5.00 | 5.00 |
| Latency: enc+dec compute (ms) | - | yes (CPU-timed) |  | 0.018 | 0.018 | 0.018 | 0.018 | 0.018 | 0.018 | 0.018 | 0.018 | 0.018 |
| Latency: network lag (ms) | local test set | yes |  | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Latency: total (ms) | - | yes |  | 8.02 | 8.02 | 8.02 | 8.02 | 8.02 | 8.02 | 5.02 | 5.02 | 5.02 |
| SynOPS (M/s) | - | yes |  | 13.75 | 13.75 | 13.75 | 46.87 | 46.87 | 46.87 | 15.20 | 233.00 | 178.59 |
| NeuronOPS (M/s) | - | yes |  | 0.058 | 0.058 | 0.058 | 0.103 | 0.103 | 0.103 | 0.083 | 0.445 | 0.256 |
| Power proxy (M-Ops/s) | - | yes |  | 14.33 | 14.33 | 14.33 | 47.90 | 47.90 | 47.90 | 16.03 | 237.46 | 181.15 |
| PDP proxy (M-Ops) | - | yes |  | 0.115 | 0.115 | 0.115 | 0.384 | 0.384 | 0.384 | 0.080 | 1.192 | 0.909 |
| Parameters (k) | - | yes |  | 54.5 | 54.5 | 54.5 | 189.4 | 189.4 | 189.4 | 37.4 | 754.4 | 152.4 |
| Size (KB, fp32) | - | yes |  | 212.8 | 212.8 | 212.8 | 739.7 | 739.7 | 739.7 | 146.1 | 2946.9 | 595.2 |

Encoder + decoder alone (all gains 1) returns the input exactly, so SI-SNRi over enc+dec equals SI-SNRi over noisy.
The enc+dec compute time is measured on this CPU, so it varies by a few µs between runs.

Reference (README, Test Set 1): Baseline SDNN 12.26 dB (+4.89), OVRL 2.70, 32.015 ms, 14.52 M-Ops/s, 525k ·
Clairaudience model_S 13.89 dB (+6.52), OVRL 2.97, 32.03 ms, 29.24 M-Ops/s, 521k · Microsoft NsNet2 11.63 dB (+4.26),
OVRL 2.95, 20.024 ms, 136.13 M-Ops/s, 2,681k · Test Set 1 noisy 7.37 dB, OVRL 2.43.

## Transient test set (held-out transient types and crinkling, 100 mixtures per cell)

Peak-level reduction of the transient (dB; higher = more removed):

| | unseen STR −15 dB | unseen −10 | unseen −5 | crinkling −15 | crinkling −10 | crinkling −5 |
|---|---:|---:|---:|---:|---:|---:|
| Compact S1 | 11.6 | 6.3 | 5.1 | 15.6 | 11.9 | 8.0 |
| Compact S1T | 12.5 | 7.0 | 5.6 | 16.1 | 12.6 | 9.0 |
| Compact S1d (lite) | 12.9 | 7.4 | 5.5 | 16.5 | 12.8 | 8.8 |
| Compact S2 | 13.4 | 7.5 | 5.8 | 16.7 | 12.8 | 9.0 |
| Compact S2x | 13.0 | 7.7 | 5.4 | 16.0 | 12.3 | 8.9 |
| Compact S2xd (chosen) | 14.5 | 8.3 | 5.5 | 17.0 | 13.0 | 9.2 |
| Compact S3 | 6.8 | 4.2 | 3.0 | 10.0 | 7.4 | 5.4 |
| Full model (not retrained) | 13.8 | 7.7 | 5.8 | 16.3 | 13.0 | 9.5 |
| Original RNN (not retrained) | 8.0 | 5.2 | 3.6 | 14.9 | 10.6 | 6.9 |

Speech-level change from the same gains applied to clean speech alone (dB; closer to 0 = speech preserved):

| | unseen STR −15 dB | unseen −10 | unseen −5 | crinkling −15 | crinkling −10 | crinkling −5 |
|---|---:|---:|---:|---:|---:|---:|
| Compact S1 | −0.22 | −0.17 | −0.14 | −0.22 | −0.16 | −0.11 |
| Compact S1T | −0.27 | −0.23 | −0.19 | −0.29 | −0.22 | −0.17 |
| Compact S1d (lite) | −0.26 | −0.19 | −0.16 | −0.25 | −0.18 | −0.12 |
| Compact S2 | −0.27 | −0.20 | −0.16 | −0.28 | −0.22 | −0.12 |
| Compact S2x | −0.21 | −0.16 | −0.13 | −0.17 | −0.11 | −0.08 |
| Compact S2xd (chosen) | −0.19 | −0.13 | −0.10 | −0.19 | −0.10 | −0.07 |
| Compact S3 | −0.50 | −0.40 | −0.38 | −0.53 | −0.46 | −0.37 |
| Full model (not retrained) | −0.23 | −0.17 | −0.12 | −0.24 | −0.12 | −0.11 |
| Original RNN (not retrained) | −0.30 | −0.25 | −0.22 | −0.48 | −0.32 | −0.27 |

SI-SNR (dB) and STOI:

| | unseen −15 | unseen −10 | unseen −5 | crinkling −15 | crinkling −10 | crinkling −5 | STOI, unseen −15 | STOI, crinkling −15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Noisy input | 5.2 | 9.9 | 15.2 | 6.4 | 11.2 | 16.1 | 0.921 | 0.922 |
| Compact S1 | 16.5 | 18.7 | 21.3 | 18.9 | 21.0 | 23.8 | 0.946 | 0.953 |
| Compact S1T | 16.6 | 18.8 | 21.1 | 18.7 | 20.7 | 23.2 | 0.949 | 0.954 |
| Compact S1d (lite) | 17.2 | 19.3 | 21.7 | 19.2 | 21.3 | 24.0 | 0.950 | 0.956 |
| Compact S2 | 17.2 | 19.2 | 21.9 | 18.9 | 21.0 | 23.7 | 0.951 | 0.955 |
| Compact S2x | 17.6 | 19.9 | 22.6 | 19.6 | 22.0 | 24.6 | 0.953 | 0.957 |
| Compact S2xd (chosen) | 18.6 | 20.5 | 23.2 | 19.9 | 22.4 | 25.2 | 0.957 | 0.958 |
| Compact S3 | 11.7 | 14.7 | 18.0 | 14.0 | 17.0 | 20.1 | 0.932 | 0.937 |
| Full model (not retrained) | 17.3 | 18.8 | 22.4 | 18.6 | 21.4 | 24.4 | 0.954 | 0.955 |
| Original RNN (not retrained) | 12.7 | 16.0 | 18.7 | 16.2 | 18.4 | 20.8 | 0.943 | 0.949 |

All STOI values per cell are in `transient_results.csv`.

## Training curves: would more training help?

![training curves](training_curves.png)

| Config | Steps | Minutes | Stopped by | Best val loss | Val-loss drop, last 2,000 steps | Val SI-SNR gain, last 2,000 steps |
|---|---:|---:|---|---:|---:|---:|
| S1 | 20,000 | 70 | 20,000-step cap | 0.0373 | 3.3% | +0.02 dB |
| S1T | 8,000 + 12,600 | 28 + 45 | time budget | 0.0379 | 1.1% | +0.00 dB |
| S1d | 20,000 + 10,000 | 70 + 20 | 10,000-step cap (LR decayed to 0) | 0.0345 | 0.0% | +0.00 dB |
| S2 | 10,800 | 85 | time budget | 0.0357 | 4.5% | +0.06 dB |
| S2x | 10,600 + 10,800 | 85 + 52 | 10,800-step cap | 0.0298 | 7.4% | +0.02 dB |
| S2xd | 21,200 + 9,200 | 85 + 52 + 40 | 9,200-step cap (LR decayed to 0) | 0.0268 | 0.0% | +0.04 dB |
| S3 | 4,400 | 21 | stopped early | 0.0501 | 10.9% | +0.50 dB |

S2x's validation loss was still falling when it stopped; S2xd and S1d are flat at the end because their learning
rates decayed to zero; S3 was still rising; S1 and S1T had levelled off at a constant learning rate. Every warm start
restarted Adam's moment estimates.

## What was built

**Same architecture, smaller settings.** The compact model keeps the full model's identity: gammatone-weighted STFT
front end → belief network (causal conv-RBM tree) with coherence attention against NMF speech/noise memories →
recurrent (LSTM) mask estimator → band gains (IRM targets) → applied to the input STFT and resynthesised by
overlap-add. Only the scaling levers changed (bands, hop/window, tree depth and units, readout size, LSTM sizes).

| | Full model H_28k | Compact S1 / S1T | Compact S2 | Compact S3 |
|---|---|---|---|---|
| Bands | 64 | 32 | 32 | 32 |
| Window / hop | 5 ms / 2.5 ms | 8 ms / 4 ms | 8 ms / 4 ms | 5 ms / 2.5 ms |
| Belief network | 4 layers, 15 sub-networks × 48 units, width 12 | 2 layers, 3 × 16, width 6 | 3 layers, 7 × 16, width 6 | 2 layers, 3 × 16, width 6 |
| Memories (speech + noise) | 4 + 4 (+ 2 fixed) | 4 + 4 | 4 + 4 | 4 + 4 |
| LSTM | 128 / 64 | 64 / 32 | 128 / 64 | 48 / 24 |

**Encoder / denoiser / decoder split** (`ndns/compact.py`):
- *Encoder* (no learned weights): sqrt-Hann window, FFT, fixed gammatone band weights → band energies.
- *Denoiser* (all learned weights): log energies → belief network + attention → LSTM → one gain per band.
- *Decoder* (no learned weights): band gains spread to FFT bins with the fixed band weights, inverse FFT, overlap-add.

**Checks** (`ndns/check_causal.py`, results in `checkpoints/*_checks.txt`): changing the input after sample n leaves
every earlier mask frame bit-identical (causal, streams frame by frame); with all gains at 1 the encoder + decoder
returns the input to float precision with 0 ms lag.

**Training** (`ndns/compact.py`): our own data, mixed the N-DNS way: 16 kHz, SNR uniform −5…20 dB, speech level
−35…−15 dBFS. Speech: VCTK training talkers. Noise: FSD50K non-speech, non-music clips (clip index mod 10 ≥ 2 for
training, = 1 validation, = 0 test). S1T adds a transient clip from our transient corpus (training split) to half the
mixtures at STR −15…0 dB and uses 16-bit PCM mixtures. Loss: mask MSE to the ideal ratio mask − 0.001 × SI-SNR of the
resynthesised output. Adam, batch 16 × 2 s, CPU only. Seed 0.

**Selection:** on validation only (`chosen.json`): highest validation SI-SNR among configurations meeting the must
targets for latency, power proxy and parameters. Each test set was scored once, after selection.

## How each number is measured

- **SI-SNR** and **DNSMOS** come from the N-DNS repository's own `snr.py` and `dnsmos.py`, imported unmodified
  (`ndns/official.py`). SI-SNRi over noisy = mean output SI-SNR − mean noisy SI-SNR (as in the README table);
  SI-SNRi over enc+dec = mean of (output − encode/decode-only) SI-SNR.
- **Latency** = data buffer (one analysis window) + encoder+decoder compute time per frame (measured, numpy, CPU) +
  network lag (lag of the peak cross-correlation between clean speech and output; 0 ms for every system).
- **Operation counts** (`ndns/evaluate.py: ops_tree`), the same rule for every configuration and the full model:
  - SynOPS = multiply-accumulates per second in the denoiser. Each belief-network sub-network's causal convolution
    costs U·C_in·W per *input* frame (it runs before pooling); attention (NNLS, 5 iterations + residual + gate)
    costs 2UK + K + 5(K² + K) + 6U per frame at the sub-network's own rate; readout 2U·r; each LSTM 4h(x + h) per
    frame; output layer, stream selector and LayerNorm s₂·n_out + s₂·L + 2·d_in per frame.
  - NeuronOPS = unit state updates per second: pooled conv units at the input rate, coherence units, readout units,
    LSTM cells (h and c counted as one update per unit), output units.
  - Power proxy = SynOPS + 10 × NeuronOPS; PDP proxy = power proxy × total latency.
  - Encoder and decoder operations are not charged (they have no learned weights), as in the challenge; they are
    listed per frame in `inventory.csv`.
  - All layers are dense, so the counts do not depend on the audio and compare directly with the leaderboard.
- **Parameters** = every stored number the denoiser uses: LSTM, readout, selector, LayerNorm, output layer, belief
  network weights and biases, memory dictionaries, input normalisation. Size = 4 bytes per parameter (fp32).

## Reproduce

```bash
bash ndns/setup_ndns.sh
```
```bash
python ndns/evaluate.py build
```
```bash
python ndns/compact.py --name S1 --minutes 85 --bands 32 --hop 64 --lstm 64 32 --units 16 --layers 2
```
```bash
python ndns/compact.py --name S1T --minutes 45 --init runs/ndns/init/S1_at_launch.pkl --transients 0.5 --q16 --lr 5e-4
```
```bash
python ndns/evaluate.py noisy && python ndns/evaluate.py full && python ndns/evaluate.py compact S1
```
```bash
python ndns/report.py
```
S2: `--lstm 128 64 --layers 3`; S3: `--hop 40 --lstm 48 24`; S2x: S2's flags plus
`--init runs/ndns/init/S2_best_step10600.pkl --max-steps 10800 --minutes 120 --seed 1`; S1d: S1's flags plus
`--init runs/ndns/init/S1_best_step20000.pkl --cosine --warmup 200 --max-steps 10000 --minutes 60 --seed 2`; S2xd:
S2's flags plus `--init runs/ndns/init/S2x_best_step21200.pkl --cosine --warmup 200 --max-steps 9200 --minutes 50
--seed 3` (init saved as `checkpoints/S2xd_init_S2x_best_step21200.pkl`). `runs/ndns/init/S1_at_launch.pkl` is S1's best checkpoint
at step 8,000 (28 minutes; identified by its validation loss), saved as `checkpoints/S1T_init_S1_at_launch.pkl`. Checkpoints, configs, training arguments
and validation histories of every run are in `checkpoints/`; curves in `training_curves.png`.

**Test Set 1, when it arrives:** extract it to
`external/IntelNeuromorphicDNSChallenge/data/MicrosoftDNS_4_ICASSP/test_set_1/` (folders `noisy/`, `clean/`, `noise/`)
and run

```bash
python ndns/score_testset1.py
```

It loads the clips with the repo's `audio_dataloader.DNSAudio`, scores every system with the repo's `snr.py` and
`dnsmos.py`, and rebuilds the tables, figure and `metricsboard_track_1_test_set_1.yml`, with those rows marked
comparable to the leaderboard. Tested end to end on stand-in files in the same layout.

## Deviations from the brief

1. **No Test Set 1 score yet.** Test Set 1 is a 28 GB set of release files that is not in the repo's git history
   (`test_set_1/download.sh` restores from a branch the fork does not have). All SI-SNR and DNSMOS numbers here come
   from our local N-DNS-style test set and are labelled so; they are **not** directly comparable to the leaderboard.
   Operations, latency and parameters are. `python ndns/score_testset1.py` scores Test Set 1 in one command once the
   folder exists.
2. **No DNS training corpus.** Training used our own speech (VCTK) and noise (FSD50K) plus, for S1T, our transient
   corpus, mixed with the N-DNS ranges. S1, S2 and S3 were trained on float mixtures; S1T and both local test sets
   use 16-bit PCM. Local test clips are 10 s, Test Set 1 clips are 30 s.
3. **DNSMOS model file.** The repo's `dnsmos.DNSMOS` class needs `sig_bak_ovr.onnx` from the `microsoft_dns` submodule,
   which was not initialised (SSH remote). The same Microsoft model file ships in the `speechmos` PyPI package
   (sha256 `269fbebd…f6edd`); it was passed to the repo's class, unchanged. It gives identical scores to `speechmos`.
4. **Reference numbers** are from the fork README's labelled Track 1 table (Test Set 1). They differ from some numbers
   in the brief (SDNN 12.26 dB / 14.52 M-Ops/s in the README vs 12.50 / 14.54 in the brief; the 12.50 dB, 8 ms,
   11.59 M-Ops/s entry in `example_metricsboard_writeout.py` is the validation-set board). DPSNN is not in the README
   table and is not plotted. The SDNN baseline was not re-run (as instructed).
5. **Metricsboard file.** `example_metricsboard_writeout.py` only holds hard-coded example entries under `__main__`, so
   it cannot be called. Our writer reads its entry keys from the file's source and uses the same `yaml.dump`, so the
   schema is identical. The `model` field names the test set behind the quality numbers.
6. **Separate branch.** Pushing a new branch was refused in this session, so the work is on the session branch
   `claude/awesome-einstein-iuj60b`, in new files under `ndns/` and `results/ndns/`. The full model's code and
   checkpoints are untouched.
7. **Short training.** Each configuration had 45–85 minutes of CPU, one seed (S2x: 85 + 52 minutes, S2xd: a further 40 minutes, S1d: 70 + 20 minutes, all by request). S3 was stopped after 21 minutes to free
   the CPU for S1T; its best validation checkpoint is reported as is. S1T is a warm start from S1's checkpoint at
   step 8,000 (28 minutes in) plus 45 minutes, about 73 minutes in total against S1's 70.
8. **No stop for review after step 3** (the 3.5-hour deadline). **No sparsity step** (step 7 is optional): every layer
   is dense, so operation counts do not depend on the input.
9. **Latency** encoder+decoder time is measured on this CPU with numpy, frame by frame; the network lag is measured on
   our test set (0 ms for every system).

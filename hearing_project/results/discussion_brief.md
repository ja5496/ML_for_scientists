# Brief for writing a discussion section

Project: belief-network + attention transient reduction for hearing aids, and an Intel N-DNS Track 1 comparison.

## Notes for the writer

- Every quality number is labelled with the test set it comes from. Keep those labels.
- N-DNS quality numbers (SI-SNR, DNSMOS) for our models come from a local N-DNS-style test set, NOT the official Test Set 1. They are not directly comparable to the leaderboard. Compare gains over the noisy input (SI-SNRi), not raw SI-SNR, and say the comparison is indicative.
- Operation counts, latency and parameter counts follow N-DNS rules and ARE directly comparable to the leaderboard.
- The main study and the N-DNS study use different transient metrics (section 4, "Points that need careful interpretation"). Do not mix numbers across them.
- Several results come from a single training seed. Say so where they are used.

---

## 1. The questions

1. Keshavarzi et al. (2021) built an LSTM that removes transients (knocks, crinkles) for hearing aids. Does it improve when a causal, hearing-aid-sized version of Bellur & Elhilali's (2020) belief network and memory-guided attention is placed between its gammatone front end and its LSTM? "Improve" means removing more transient without damaging speech.
2. Shrunk to a low-power budget, how does the same architecture compare with published entries on Intel's N-DNS Track 1 benchmark?

The idea behind the model: Keshavarzi's LSTM sees about 10 ms of audio, and in 10 ms a crinkle onset and a "p/t/k" look alike. Belief-network branches running at slower rates carry up to about 0.45 s of past context, giving a running picture of the ongoing speech. A transient does not fit that picture, and the attention gate is built to detect exactly that mismatch.

---

## 2. Methods

### 2.1 Main model (stages 1-7)

Architecture (all causal):

- Ear: 64-band gammatone-weighted STFT with a 5 ms square-root-Hann window and a 2.5 ms hop. It reconstructs the input perfectly when the mask is 1.
- Cortex: a tree of 15 causal convolutional RBM sub-networks in 4 layers.
  - Each has 48 units and 30 ms kernels, running at its own rate (2.5-67.5 ms per frame), with up to about 0.45 s of past context.
  - Pretrained without labels (CD-1 plus a sparsity penalty) on 8.7 h of open audio: LibriSpeech dev-clean, plus FSD50K everyday sounds and music with no transient labels. Then frozen.
- Attention: each sub-network has NMF memories learned from training data (4 speech, 2 transient, 2 free prototypes).
  - Each frame is projected onto these memories online (5 non-negative least-squares steps).
  - A 200 ms running coherence score drives a soft gate.
  - Both the attended (speech-coherent) and the rejected streams are passed on, so the mask network still knows where the transient is.
- Decision: per-branch readout -> stream selection -> LayerNorm -> LSTM 128 -> LSTM 64 -> 64 sigmoid band gains, trained against the ideal ratio mask (IRM). Gains are applied to the mixture spectrum and resynthesised by overlap-add.
- Causality is unit-tested for every model: changing future input must leave current output unchanged.

Data:

- Speech: VCTK 0.92, with talkers split 80 / 10 / 20 for train / validation / test.
- Transients: 22 FSD50K classes.
  - 15 seen classes are used in training.
  - 6 unseen classes are test-only; by chance most of them are impact sounds (knock, slam, thump, hammer, cutlery, coin).
  - "Crumpling and crinkling" is held out entirely (the "grandma test").
- Mixing: one transient per sentence. STR (speech-to-transient ratio) is measured in a 5 ms window at the transient's peak, as Keshavarzi did. Training uses STR -5/-10/-15 dB; testing uses -5 to -30 dB.
- Test set: 1,800 fixed mixtures per model (3 conditions x 6 STRs x 100). The same mixtures are used for every model and seed, so all comparisons are paired.

Comparison models:

| ID | Model |
|---|---|
| A | No processing |
| B | MCTR (non-neural) |
| C | Keshavarzi's RNN |
| D | C with memory over the whole utterance (controls for context) |
| E | Stateful LSTM matched to H's total parameter count, 745k (controls for size) |
| F | Belief network with no filterbank skip |
| G | No attention |
| H | Proposed model |
| I | Ideal mask |

Metrics:

- STOI.
- Transient removed: the transient's energy in its window, before vs after processing. Measured by applying the same mask separately to the clean speech and to the transient.
- Speech preserved: STOI of the processed clean speech.
- Headline metric, "transient removed at equal speech quality": each model's mask is raised to a power until its speech-preserved score reaches 0.985, 0.975 or 0.965. Transient removal is then compared at that matched level, on unseen types at STR -15 dB.
- PESQ was not available on this Python build. HASPI was not run.

Training:

- Stage 4: 2,000 steps x 16 two-second crops (about 4x Keshavarzi's frame budget), Adam at a constant 1e-3. Three seeds for C, E, G and H.
- Stage 5: +2,000 steps with the belief network unfrozen (learning rate 1e-5), against equal-budget frozen controls.
- Stage 6: C, E and H trained to 8,000 steps (seed 0 only).
- Stage 7: H trained to 28,000 steps (seed 0). The checkpoint was chosen on validation only.

### 2.2 N-DNS Track 1 benchmark

Rules followed:

- Same architecture identity; only the scaling levers (bands, hop, tree size, LSTM sizes) were changed.
- Encoder and decoder have no learned weights.
- Inference is causal and streaming.
- The repo's own snr.py, dnsmos.py and metricsboard schema are used unmodified.
- Models and configurations were selected on validation only.

Constraints:

- No Test Set 1: its 28 GB of release files are not recoverable from the fork.
- No DNS training corpus.
- The SDNN baseline was not re-run; its published numbers are used.
- No Loihi hardware numbers are reported. This is a comparison with published results, not a submission.

Compact configurations:

| | Full model H_28k | S1 / S1T / S1d | S2 / S2x / S2xd | S3 |
|---|---|---|---|---|
| Bands | 64 | 32 | 32 | 32 |
| Window / hop | 5 / 2.5 ms | 8 / 4 ms | 8 / 4 ms | 5 / 2.5 ms |
| Belief network | 4 layers, 15 x 48 units | 2 layers, 3 x 16 | 3 layers, 7 x 16 | 2 layers, 3 x 16 |
| Memories per sub-network | speech + transient + free | 4 speech + 4 noise | 4 + 4 | 4 + 4 |
| LSTM | 128 / 64 | 64 / 32 | 128 / 64 | 48 / 24 |

Encoder / denoiser / decoder split:

- Encoder: window -> FFT -> fixed gammatone band energies.
- Denoiser (all learned weights): belief network + attention -> LSTMs -> one gain per band.
- Decoder: gains spread to FFT bins -> inverse FFT -> overlap-add.

Training data, mixed the N-DNS way from our own sources:

- 16 kHz; SNR uniform -5 to 20 dB; speech level -35 to -15 dBFS.
- Speech: VCTK training talkers.
- Noise: FSD50K non-speech, non-music clips, split by clip index (80 / 10 / 10 % for train / validation / test).

Training procedure:

- Each compact belief network was pretrained with CD-1 for 600 steps per sub-network on training mixtures, then frozen.
- NMF memories came from clean-speech frames and noise-only crops.
- Loss = MSE(mask, IRM) - 0.001 x SI-SNR of the resynthesised output. Adam, gradient clip 1.0, batches of 16 x 2 s, CPU only.

Runs:

- S1: 20k steps, 70 min.
- S1T: a warm start from S1 at 8k steps. Half its mixtures add a transient at STR -15 to 0 dB, and it uses 16-bit mixtures.
- S1d: S1 + 10k steps with cosine learning-rate decay.
- S2: 10.8k steps, 85 min.
- S2x: S2 + 10.8k steps.
- S2xd: S2x + 9.2k steps with cosine decay. In total S2xd had about 30,400 steps and about 177 CPU-minutes.
- S3: stopped after 21 min to free the CPU.

Selection:

- Within a run, the checkpoint was chosen on 64 fixed 4-second validation mixtures.
- Across configurations, the choice was made on a separate validation set of 40 x 10 s clips (validation talkers and noise, 16-bit). Rule: highest validation SI-SNR among configurations meeting the "must" targets.

Test sets:

- Local N-DNS-style test set: 100 x 10 s clips, 16-bit. Each clip is held-out VCTK test talkers joined with 0.2 s gaps, plus a looped held-out noise clip. Noisy SI-SNR is 6.58 dB (Test Set 1's is 7.37 dB).
- Transient test set: the stage-4 frozen mixtures, unseen types and crinkling at STR -5/-10/-15 dB, 100 per cell. Metrics:
  - peak reduction: the loudest instant in the transient window, input vs output;
  - speech change: the level change of clean speech under the same gains;
  - SI-SNR and STOI.

Operation counting (the same rule for every model, including the full one):

- SynOPS = multiply-accumulates per second in the denoiser, counting the convolutions before pooling, attention, readout, the LSTMs, and the output/selector/LayerNorm.
- NeuronOPS = unit updates per second.
- Power proxy = SynOPS + 10 x NeuronOPS. PDP = power proxy x latency.
- Encoder and decoder are not charged, as in the challenge.
- All layers are dense, so the counts do not depend on the audio.

Latency = one analysis window + measured encode/decode time per frame + cross-correlation lag (0 ms for every system).

---

## 3. Results

### 3.1 Main study (transient test set)

H against the controls (three-seed means, unseen types, STR -15 dB, at equal speech quality 0.985 / 0.975 / 0.965):

| Comparison | Gain in transient removed | Notes |
|---|---|---|
| H vs C (Keshavarzi's RNN) | +0.9 / +1.7 / +2.6 dB | Also +0.004 to +0.005 STOI in every condition |
| H vs E (size-matched LSTM) | +0.6 / +1.0 / +1.3 dB | Smallest single seed +0.4 dB; holds on every seed |

Ablations:

- No filterbank (F): worse than the original RNN (-2.5 to -3.6 dB against H). The belief network adds to the filterbank; it cannot replace it.
- Belief-network features alone (G vs E): +0.2 / +0.5 / +0.9 dB, never below E on any seed.
- Attention (H vs G): +0.45 dB on average, but ranging from -0.15 to +1.1 dB across seeds. Its reliable effect is to make the model gentler: it removes 0.8-1.2 dB less transient but preserves more speech.

Crinkling: at 2k steps, H and C tie (mean +0.3 dB, median -0.3 dB; H ahead on 46% of mixtures). Crinkling gets the most dB removed of any condition, but it is still clearly audible after processing.

End-to-end fine-tuning (stage 5): slightly worse than or tied with the frozen control (-0.10 to -0.18 dB). The fine-tune barely moved the weights (0.2%), so this tested a gentle fine-tune only. The extra 2,000 steps alone were worth about as much as H's architectural lead.

Longer training (stage 6, one seed):

- All three models keep improving, with diminishing returns.
- At 8k steps, H - E is about +0.4 / +0.55 / +0.6 dB (roughly constant).
- H - C grows to +1.7 / +3.0 / +4.2 dB, because C levels off first.

Final model H_28k (stage 7, one seed), transient removed at equal speech quality:

| Model | 0.985 | 0.975 | 0.965 |
|---|---|---|---|
| H_28k | 11.3 dB | 15.4 dB | 18.8 dB |
| E at 8k | 10.0 dB | 13.6 dB | 16.6 dB |
| C at 8k | 8.7 dB | 11.1 dB | 13.1 dB |

- H_28k is +0.9 to +1.6 dB better than H at 8k, with speech preserved unchanged.
- On crinkling, H_28k removes +2.2 dB more than C at 8k (median +0.9 dB).
- The ideal mask still removes 22 dB at STOI 0.980, so a lot of headroom remains.

### 3.2 N-DNS benchmark

Our configurations (quality numbers: local N-DNS-style test set; validation: local validation set):

| Config | Val SI-SNR (dB) | Test SI-SNR (dB) | SI-SNRi (dB) | DNSMOS OVRL / SIG / BAK | Power proxy (M-Ops/s) | Params | Latency |
|---|---|---|---|---|---|---|---|
| Noisy input | - | 6.58 | - | 2.46 / 3.29 / 2.65 | - | - | - |
| S2xd ("Ours") | 14.93 | 13.96 | +7.38 | 2.95 / 3.34 / 3.70 | 47.9 | 189k | 8.0 ms |
| S2x | 14.56 | 13.82 | +7.24 | 2.94 / 3.37 / 3.65 | 47.9 | 189k | 8.0 ms |
| S2 | 14.17 | 13.26 | +6.68 | 2.94 / 3.36 / 3.68 | 47.9 | 189k | 8.0 ms |
| S1d ("Ours (lite)") | 13.98 | 13.43 | +6.85 | 2.93 / 3.35 / 3.66 | 14.3 | 54k | 8.0 ms |
| S1 | 13.72 | 13.10 | +6.52 | 2.92 / 3.36 / 3.61 | 14.3 | 54k | 8.0 ms |
| S1T | 13.50 | 13.01 | +6.43 | 2.92 / 3.37 / 3.62 | 14.3 | 54k | 8.0 ms |
| S3 | 12.45 | 11.52 | +4.93 | 2.82 / 3.33 / 3.45 | 16.0 | 37k | 5.0 ms |
| Full model H_28k (not retrained) | 10.21 | 9.59 | +3.01 | 2.70 / 3.38 / 3.08 | 237.5 | 754k | 5.0 ms |
| Original RNN, 8k steps (not retrained) | 10.32 | 8.99 | +2.41 | 2.56 / 3.28 / 2.90 | 181.2 | 152k | 5.0 ms |

Published entries (Test Set 1, from the N-DNS repository README; noisy input 7.37 dB, OVRL 2.43), with ours added for reference:

| Entry | SI-SNR (dB) | SI-SNRi (dB) | OVRL | Latency | Power proxy (M-Ops/s) | Params | PDP |
|---|---|---|---|---|---|---|---|
| Intel SDNN baseline | 12.26 | +4.89 | 2.70 | 32 ms | 14.5 | 525k | 0.46 |
| Clairaudience model_S | 13.89 | +6.52 | 2.97 | 32 ms | 29.2 | 521k | 0.94 |
| Clairaudience model_M | 14.71 | +7.34 | 3.05 | 32 ms | 53.6 | 954k | 1.72 |
| Clairaudience model_XL | 15.20 | +7.83 | 3.07 | 32 ms | 55.9 | 1,798k | 1.79 |
| Microsoft NsNet2 | 11.63 | +4.26 | 2.95 | 20 ms | 136.1 | 2,681k | 2.72 |
| Ours S2xd (local test set) | 13.96 | +7.38 | 2.95 | 8 ms | 47.9 | 189k | 0.38 |
| Ours S1d (local test set) | 13.43 | +6.85 | 2.93 | 8 ms | 14.3 | 54k | 0.115 |

Comparing gains over noisy input, not raw SI-SNR (indicative only, because the test sets differ):

- S1d vs SDNN: about 2 dB more gain at about the same compute, with 4x lower latency and 10x fewer parameters.
- S1d vs Clairaudience model_S (the closest comparator): 0.3 dB more gain with half the compute.
- S2xd vs model_M: about the same gain (+7.38 vs +7.34) with slightly less compute, a fifth of the parameters and a quarter of the latency.
- PDP: S1d's 0.115 is the lowest of any listed entry, because latency multiplies into it.

Against the brief's targets:

- S2xd:
  - meets every "must" target;
  - meets the latency aim (<= 10 ms) and the parameter stretch target (<= 250k);
  - misses the power-proxy aim (<= 30 M-Ops/s);
  - its test SI-SNR is 0.04 dB under the 14 dB aim, though validation is above it.
- S1d: meets the stretch targets for power proxy (<= 14.54 M-Ops/s) and parameters.
- Not reached: no configuration reached the 5 ms stretch latency at good quality. S3 (5 ms) was undertrained.

Where the compute goes (share of multiply-accumulates):

| Model | Belief network + attention | LSTMs |
|---|---|---|
| S2xd | 7% (5.5% conv, 1.6% attention) | 91% |
| S1 | 14% | 82% |
| Full model | 47% | 50% |

The original RNN costs 181 M-Ops/s with only 152k parameters because it re-runs its LSTMs over a 3-frame window at every 2.5 ms hop.

Transients (transient test set; peak reduction / speech change at STR -15 dB):

| Model | Unseen types | Crinkling |
|---|---|---|
| S2xd | 14.5 / -0.19 dB | 17.0 / -0.19 dB |
| S2x | 13.0 / -0.21 dB | 16.0 / -0.17 dB |
| S2 | 13.4 / -0.27 dB | 16.7 / -0.28 dB |
| S1 -> S1T (with transient training), peak reduction only | 11.6 -> 12.5 dB | 15.6 -> 16.1 dB |
| Full model H_28k | 13.8 / -0.23 dB | 16.3 / -0.24 dB |
| Original RNN | 8.0 / -0.30 dB | 14.9 / -0.48 dB |

- At unseen -15 dB, S2xd reaches SI-SNR 18.6 dB (noisy 5.2, full model 17.3) and STOI 0.957 (noisy 0.921, full model 0.954).
- S2xd was trained only on background noise, yet it slightly beats the full model, which was trained for transients, at a fifth of its compute.
- Adding transients to training (S1T) added about 0.5-1 dB of peak removal. It cost 0.2 dB of validation SI-SNR on background noise and about 0.05 dB more speech-level change.

Training dynamics:

| Step | Test SI-SNR, local test set (dB) | Change (dB) |
|---|---|---|
| S2 | 13.26 | - |
| S2x | 13.82 | +0.56 |
| S2xd | 13.96 | +0.14 |

- Returns diminish with each round.
- Learning-rate decay added +0.33 dB on test for S1 -> S1d and +0.14 dB for S2x -> S2xd.
- Validation runs 0.5-1.0 dB above test for every configuration (S2xd: 0.97 dB).

---

## 4. Context for the discussion

### What the results support

- Belief-network features add something beyond size and context.
  - H beat a parameter-matched, context-matched LSTM on every seed at 2k steps.
  - The lead held at about +0.4 to +0.6 dB to 8k steps (one seed).
  - The gains are largest on unseen impact sounds. That fits the hypothesis that longer context and a speech prior help tell onsets from transients.
- "Ear -> cortex" is the right order. The belief network cannot replace the filterbank (F < C).
- The architecture scales down well.
  - At 54-189k parameters it gives competitive gains at 8 ms latency.
  - The biologically inspired parts cost only 7-14% of compute in the compact models. The efficiency question is mostly about the LSTMs, not the belief network.
- Low latency is the clearest structural advantage.
  - 8 ms against the 32 ms typical on the leaderboard, within the roughly 10 ms that hearing aids tolerate.
  - It is why our PDP numbers are so low.

### Points that need careful interpretation

- Training budget is as big as the architecture effects.
  - Stage 5: 2k extra steps were worth about H's whole lead.
  - Stage 7: H_28k's lead over C and E at 8k is partly just more training.
  - N-DNS: S2's own extra training was worth 0.7 dB.
  - A fair "best vs best" needs C and E trained as long as H.
- Attention is the weakest part. It mainly trades transient removal for speech preservation, and its benefit at equal quality varies by seed. Its settings (alpha, beta) were fixed before any results and never tuned.
- Task transfer is lopsided.
  - The transient-trained full model does poorly on broad background noise (+3.0 dB).
  - The noise-trained compact model handles transients well.
  - One possible reason: FSD50K's non-transient sound pool contains many impulsive events. The SI-SNR term in the loss and longer training may also contribute. These are hypotheses, not tested.
- The DNSMOS gain is smaller than the SI-SNR gain suggests.
  - Gain over noisy: S2xd +0.49 OVRL, against model_S +0.54 and model_M +0.62 (different test sets). Most of our improvement is in BAK; SIG barely moves (+0.05).
  - A plausible cause is frequency resolution: an 8 ms window gives 125 Hz FFT bins and 32 bands, too coarse to remove noise between speech harmonics. The 32 ms-window entries get 31 Hz bins.
  - This is the latency-versus-resolution trade-off behind our latency advantage.
- Different metrics in different parts. The main study used energy-based "transient removed" with equal-quality calibration and STOI-based "speech preserved". The N-DNS transient table uses peak-level reduction and speech-level change, with no calibration. Do not mix numbers across the two.
- Two latency conventions. The project quoted about 7.5 ms for the full model, following Keshavarzi. Under N-DNS rules (buffer = one window) the same front end counts as 5 ms.

### Limitations

1. No Test Set 1. The SI-SNR and DNSMOS comparisons with the leaderboard are indicative only.
   - Our local set uses different speech (VCTK studio read English) and noise sources, and 10 s clips instead of 30 s.
   - The noise is split by clip, not class, so test noise types were seen in training. Talkers are disjoint.
   - Test Set 1's input is 0.8 dB cleaner, and gains usually shrink at higher input SNR. So if anything, expect our SI-SNRi to come out a little lower there.
2. One seed per compact configuration, with no confidence intervals. Per-clip results exist and could be bootstrapped.
3. The test set was not a single final run. Each configuration was scored as it finished. Selection always used validation, but the decisions to train S2 and S1 further came after seeing earlier results, including test scores.
4. Operation counts are our implementation of the stated rule, all dense.
   - Spiking and sparse entries on the leaderboard exploit activation sparsity; we did not use sparsity or delta activations.
   - Encode/decode is not charged. It is cheap, though: about 2 M-Ops/s if it were.
   - The power proxy is an operation count, not measured energy.
5. The latency compute term was timed on a CPU with numpy, not on target hardware.
6. The DNSMOS model file came from the speechmos package (the same Microsoft model, identical scores), because the repo's submodule could not be initialised.
7. No PESQ, HASPI/HASQI or listening tests. Speech change measures level, not distortion. Comfort for hearing-aid users, the real goal, is untested.
8. Main-study single-seed stages.
   - Stages 6-7 used only seed 0, which was H's strongest seed against C earlier.
   - The equal-quality analysis covers a single cell (unseen types, STR -15 dB).
9. A minor caveat for the full-model row on N-DNS. Its belief network was pretrained (unsupervised, no mixing) on the FSD50K sound pool that later supplied the local test noise. The compact models used only the training split. That row scored low anyway.

### Open questions and next steps

- Score Test Set 1 once the data is available. This is the single most important missing piece.
- Run multiple seeds and compute bootstrap confidence intervals for the compact models.
- Train on mixed background noise and transients together, and score both test sets.
- Add sparse or delta activations and lower precision to cut operations, aimed at the LSTMs, which dominate.
- Train a properly sized 5 ms-window configuration to test whether the 5 ms stretch latency is reachable at good quality.
- Compare best against best: train C and E as long as H.
- Try a stronger end-to-end fine-tune, and tune attention on validation.
- Run hearing-impaired metrics (HASPI with Keshavarzi's audiograms), harder crinkling tests (louder transients, babble background), and listening tests.

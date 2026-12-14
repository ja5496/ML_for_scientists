# Stage 6 results: longer training (CPU, seed 0 only, 2026-12-14)

## The question

Stage 5 showed that 2,000 extra training steps were worth about as much as H's lead over the size-matched LSTM (E).
So: does H's lead hold if every model trains longer?

All three models were trained to 2,000, 4,000 and 8,000 steps, with each model seeing the same data within a seed:

| Steps | C (original RNN) | E (size-matched LSTM) | H (proposed) |
|---|---|---|---|
| 2,000 | stage 4 | stage 4 | stage 4 |
| 4,000 | `C_cont` (trained here on the stage-5 data) | `E_cont` (stage 5) | `H_cont` (stage 5) |
| 8,000 | `C_long`: +4,000 steps on new data | `E_long`: same | `H_long`: same |

The belief network stays frozen throughout. Each run keeps the checkpoint with the lowest validation error.

**Only seed 0 was run.** Seeds 1 and 2 were stopped by request partway through seed 1, in favour of training the
proposed model further (stage 7). Treat every number below as one training run. In stages 4–5, seed 0 was H's
**strongest** seed against C, so the H − C gaps here are probably on the high side.

## Results (seed 0)

Transient removed (dB) at equal speech quality, unseen transient types, STR −15 dB:

| speech preserved → | 0.985 (gentle) | 0.975 | 0.965 (harsh) |
|---|---|---|---|
| C, 2k / 4k / 8k steps | 7.9 / 8.5 / 8.7 | 10.1 / 10.9 / 11.1 | 11.9 / 12.8 / 13.1 |
| E, 2k / 4k / 8k steps | 8.7 / 9.6 / 10.0 | 11.7 / 13.0 / 13.6 | 14.1 / 15.9 / 16.6 |
| H, 2k / 4k / 8k steps | 9.2 / 10.0 / 10.4 | 12.3 / 13.5 / 14.1 | 15.0 / 16.5 / 17.3 |
| **H − E**, 2k / 4k / 8k | +0.42 / +0.36 / +0.41 | +0.61 / +0.54 / +0.55 | +0.85 / +0.68 / +0.61 |
| **H − C**, 2k / 4k / 8k | +1.26 / +1.44 / +1.68 | +2.16 / +2.60 / +2.98 | +3.13 / +3.75 / +4.16 |

Validation mask error (MSE), 2k → 4k → 8k: C 0.0385 → 0.0366 → 0.0353, E 0.0209 → 0.0190 → 0.0175,
H 0.0205 → 0.0186 → 0.0174.

![learning curve](stage6_learning_curve.png)

## What the numbers say (one seed)

1. **All three models keep improving, with diminishing returns.** Going from 4k to 8k steps added about half of what
   going from 2k to 4k did (at 0.975: C +0.8 then +0.2 dB, E +1.3 then +0.6, H +1.2 then +0.6).
2. **H stays ahead of E by a roughly constant amount at the gentle and middle settings** (about +0.4 and +0.55 dB).
   At the harshest setting the lead shrinks (+0.85 → +0.61 dB).
3. **H's lead over C grows**, mostly because C levels off first: it is the smallest model (152k parameters).
4. As trained (no re-tuning), H − E at 8k is +0.43 dB transient removed and +0.0025 STOI on unseen types, with speech
   preserved unchanged (−0.0002). See `stage6_summary.txt` section C.

## Files

- `stage6_summary.txt`: all tables, including as-trained paired differences for seen, unseen and crinkling.
- `stage6_equal_quality.csv`, `stage6_paired_diffs.csv`, `seed0_results.csv`, `seed0_tradeoff.csv`
- `stage6_learning_curve.png`
- `weights/{C_cont,C_long,E_long,H_long}/seed0/`: checkpoints and training logs.
- `stage6_log.txt`: the run log, including the start of seed 1 before it was stopped.

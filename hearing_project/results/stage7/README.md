# Stage 7 results: training the proposed model further (CPU, seed 0 only, 2026-12-14/15)

## What was done

By request, the goal changed from "is H's lead real across seeds?" to "get the best possible H". So stage 6's seeds 1–2
were dropped, and H (seed 0) was trained on from its 8,000-step checkpoint (`H_long`):

- **4,000-step blocks** at the same constant learning rate (1e-4), each on new training mixtures, belief network frozen.
  Each block keeps its lowest-validation checkpoint.
- **Run 1, to 24k:** stopped by the pre-set rule (less than 2% validation improvement per block: 1.5% at 24k). It was
  followed by 2,000 steps with the learning rate decaying to 0 (`H_24k_decay`), which added almost nothing.
- **Run 2, by request:** two more blocks from `H_24k` at constant learning rate. 28k finished; the 32k block was
  stopped by request at step ~1,600 of 4,000. It had not improved on its starting point, so nothing was lost.
- **The final model is chosen by validation error only.** Test scores were computed for every checkpoint but never used
  to choose.

**Final model: `H_28k` (28,000 steps), weights in `weights/H_28k/seed0/best.pkl`.**

The container restarted once (in the 20k block); that block was redone from the 16k checkpoint. `stage7_log.txt` has
all parts of the run.

## Results

Transient removed (dB) at equal speech quality, unseen transient types, STR −15 dB:

| | val error | 0.985 (gentle) | 0.975 | 0.965 (harsh) |
|---|---|---|---|---|
| H, 8,000 steps (stage 6) | 0.0174 | 10.36 | 14.11 | 17.25 |
| H, 12,000 | 0.0168 | 10.51 | 14.32 | 17.51 |
| H, 16,000 | 0.0163 | 10.42 | 14.30 | 17.47 |
| H, 20,000 | 0.0159 | 10.73 | 14.77 | 18.11 |
| H, 24,000 | 0.0156 | 10.90 | 15.07 | 18.47 |
| H, 24,000 + 2,000 lr decay (`H_24k_decay`) | 0.0156 | 11.01 | 15.11 | 18.46 |
| **H, 28,000 (`H_28k`), final** | **0.0151** | **11.26** | **15.42** | **18.83** |
| **Gain over 8,000 steps** | | **+0.90** | **+1.31** | **+1.58** |
| E (size-matched LSTM), 8,000 steps | | 9.95 | 13.56 | 16.64 |
| C (original RNN), 8,000 steps | | 8.68 | 11.13 | 13.08 |

![learning curve](stage7_learning_curve.png)

As trained (no re-tuning), the final model against the 8,000-step models on the same 1,800 test mixtures
(`final_vs_8k_as_trained.txt`):

| final minus … | seen types | unseen types | crinkling |
|---|---|---|---|
| H at 8k: STOI | +0.004 | +0.005 | +0.004 |
| H at 8k: transient removed | +1.1 dB | +1.2 dB | +0.6 dB |
| H at 8k: speech preserved | −0.0001 | −0.0001 | +0.002 |
| E at 8k: transient removed | +1.3 dB | +1.7 dB | +1.1 dB |
| C at 8k: transient removed | +4.2 dB | +5.2 dB | +2.2 dB (median +0.9) |
| C at 8k: STOI | +0.010 | +0.012 | +0.009 |

Unlike `H_24k_decay`, the final model removes more transient **without** giving up speech (speech preserved unchanged
against H at 8k).

## What the numbers say

1. **Training past 8,000 steps helped H by +0.9 to +1.6 dB at equal speech quality** (gentle → harsh), and by +0.005
   STOI on unseen types.
2. **Gains are uneven from block to block.** There was no gain from 12k to 16k, then +0.5 dB from 16k to 20k. A single
   flat block is not a plateau.
3. **The learning-rate decay added almost nothing** (+0.04 dB at 0.975). Constant-rate training to 28k did better.
4. **H is probably still not fully trained.** The score rose ~0.3–0.35 dB per block up to 28k. Validation uses held-out
   clips of the *training* transient classes, so it can flatten before the unseen-type score does.
5. **Crinkling improves too.** As trained, the final model removes +2.2 dB more crinkling than C at 8k (median +0.9 dB,
   ahead on 59% of mixtures) with higher STOI. At 2,000 steps H and C tied on crinkling.

## Caveats

- **One training run (seed 0).** In stages 4–5, seed 0 was H's strongest seed against C.
- **C and E stopped at 8,000 steps.** Their curves were still rising (E: +0.6 dB from 4k to 8k), so H's lead over them
  at 28k is partly just more training. A fair "best vs best" would need C and E trained the same way.

## Files

- `stage7_summary.txt`, `stage7_progress.csv`: the table above (constant-rate blocks only).
- `*_tradeoff.csv`: trade-off curves (mask ** p) for every checkpoint.
- `H_28k_results.csv`: per-mixture scores of the final model, all conditions. `H_24k_decay_results.csv`: same for the
  earlier decayed model.
- `final_vs_8k_as_trained.txt`: paired comparison with stage 6's 8k models (`H_24k_decay_vs_8k_as_trained.txt`: same
  for the decayed model).
- `weights/H_28k/seed0/best.pkl`: **the final model.** `weights/H_24k_decay/seed0/best.pkl`: the earlier decayed model.
  `weights/*/seed0/log.csv`: training logs of every block.

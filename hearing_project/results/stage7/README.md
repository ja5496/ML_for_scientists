# Stage 7 results: training the proposed model further (CPU, seed 0 only, 2026-12-14/15)

## What was done

By request, the goal changed from "is H's lead real across seeds?" to "get the best possible H". So stage 6's seeds 1–2
were dropped, and H (seed 0) was trained on from its 8,000-step checkpoint (`H_long`):

- **4,000-step blocks** at the same constant learning rate (1e-4), each on new training mixtures, belief network frozen.
  Each block keeps its lowest-validation checkpoint.
- **Stopping rule (set before the run):** stop adding blocks when one improves validation error by less than 2%.
  This happened at 24,000 steps (1.5%).
- **Final 2,000 steps** with the learning rate decaying smoothly to 0 (cosine).
- **The final model is chosen by validation error only.** Test scores were computed for every checkpoint but never used
  to choose.

**Final model: `H_24k_decay` (26,000 steps), weights in `weights/H_24k_decay/seed0/best.pkl`.**

The container restarted once mid-run (partway through the 20k block). That block was redone from the 16k checkpoint.
`stage7_log.txt` contains both parts.

## Results

Transient removed (dB) at equal speech quality, unseen transient types, STR −15 dB:

| | val error | 0.985 (gentle) | 0.975 | 0.965 (harsh) |
|---|---|---|---|---|
| H, 8,000 steps (stage 6) | 0.0174 | 10.36 | 14.11 | 17.25 |
| H, 12,000 | 0.0168 | 10.51 | 14.32 | 17.51 |
| H, 16,000 | 0.0163 | 10.42 | 14.30 | 17.47 |
| H, 20,000 | 0.0159 | 10.73 | 14.77 | 18.11 |
| H, 24,000 | 0.0156 | 10.90 | 15.07 | 18.47 |
| **H, 26,000 (24k + lr decay), final** | **0.0156** | **11.01** | **15.11** | **18.46** |
| **Gain over 8,000 steps** | | **+0.65** | **+1.00** | **+1.21** |
| E (size-matched LSTM), 8,000 steps | | 9.95 | 13.56 | 16.64 |
| C (original RNN), 8,000 steps | | 8.68 | 11.13 | 13.08 |

![learning curve](stage7_learning_curve.png)

As trained (no re-tuning), the final model against the 8,000-step models on the same 1,800 test mixtures
(`final_vs_8k_as_trained.txt`):

| final minus … | seen types | unseen types | crinkling |
|---|---|---|---|
| H at 8k: STOI | +0.003 | +0.004 | +0.003 |
| H at 8k: transient removed | +1.4 dB | +1.5 dB | +0.8 dB |
| E at 8k: transient removed | +1.6 dB | +2.0 dB | +1.3 dB |
| C at 8k: transient removed | +4.4 dB | +5.5 dB | +2.4 dB (median +1.3) |
| C at 8k: STOI | +0.009 | +0.011 | +0.008 |

Speech preserved drops slightly (−0.002 vs H at 8k on unseen types): as trained, the final model is a little more
aggressive. That is why the equal-quality table above is the fair comparison.

## What the numbers say

1. **Training past 8,000 steps helped H by about +1 dB at equal speech quality** (+0.65 to +1.21 dB, gentle → harsh).
   The gain is uneven: flat from 12k to 16k, then +0.5 dB from 16k to 20k. A single flat block is not a plateau.
2. **The learning-rate decay added almost nothing** (+0.04 dB at 0.975, validation 0.01561 → 0.01556).
3. **H is probably not fully trained yet.** The test score was still rising ~0.3 dB per block when the validation rule
   stopped the run. Validation uses the *training* transient classes (held-out clips), so it flattens before the
   unseen-type score does.
4. **Crinkling improves too.** As trained, the final model removes +2.4 dB more crinkling than C at 8k (median +1.3 dB,
   ahead on 62% of mixtures) with higher STOI. At 2,000 steps H and C tied on crinkling. This is one seed, against a C
   that stopped at 8k.

## Caveats

- **One training run (seed 0).** In stages 4–5, seed 0 was H's strongest seed against C.
- **C and E stopped at 8,000 steps.** Their curves were still rising (E: +0.6 dB from 4k to 8k), so H's lead over them
  at 26k is partly just more training. A fair "best vs best" would need C and E trained the same way.

## Files

- `stage7_summary.txt`, `stage7_progress.csv`: the table above.
- `*_tradeoff.csv`: trade-off curves (mask ** p) for every checkpoint. `final_results.csv`: per-mixture scores of the
  final model, all conditions.
- `final_vs_8k_as_trained.txt`: paired comparison with stage 6's 8k models.
- `weights/H_24k_decay/seed0/best.pkl`: the final model. `weights/*/seed0/log.csv`: training logs of every block.

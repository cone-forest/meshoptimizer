# Depth-0 move audit

Complete local reference set requested by the 25 December 2026 pilot audit. Prior logs in `research/experiments/clod-cut-20261225/` stayed frozen. Dragon and pirate stayed outside tuning. Stock `clodDefaultConfig(128)` remains the incumbent.

## Conclusion

The one-step neighborhood is fully measured: 270 legal moves, 245 unique bakes including stock, 144 views per bake.

Restored labels change the pilot story. Default Q1 now requires tail checks and depth/normal limits. Every teapot move fails that gate. Of 270 moves, 39 are Q0: 33 on bunny and 6 on spot.

A few Q0 moves reduce official-radius mean triangles on spot. The largest official-radius saving is 8.889 triangles, 0.196% of stock. One of those swaps is the edit already timed on the RTX 3060 at 0.991× stock. That margin does not clear the 5% time rule, so this run does not start another GPU benchmark. Stock stays.

The activation score ranks raw work well on teapot (Spearman 0.982) and spot (0.865), and only moderately on bunny (0.494). At budgets 4 and 8 it misses every official-radius Q0 winner. The next branch is to improve ranking so gated survivors are preferred. DiffSimp recovery of the bunny near-miss stays deferred until that ranking pass, or until relaxed gains are the only remaining option.

## Freeze and move identity

Legal-move counts match the starting revision: teapot 17, bunny 203, spot 50. Keys are in `legal_move_keys.txt`. Prior file hashes are in `FROZEN.json`.

## Quality labels

Official quality uses the frozen 2.5R radius, 12 views, and thresholds 1/2/4. Extra radii are diagnostic.

- Missing floors return `unscored` and stay out of strict selection.
- Default Q1 requires hard validity, mean IoU regression ≤ 0.005, tails p95 ≤ 0.010 and worst ≤ 0.020, and depth/normal within floor × 1 plus numeric slack.
- 2× and 4× slack probes are reported separately as `q1_2x` and `q1_4x`.
- IoU-only diagnostics remain visible when depth or normal limits fail.
- DAG validity, stuck rate, seams, and Hausdorff are logged separately. Stock regrouping publishes no snapshots, so seams are not applicable. Captured floors omit Hausdorff, so that check is skipped.

Regression tests cover a missing floor, one failed tail, and a normal-only miss.

| Asset | Moves | Q0 | Default Q1 | 2× slack | Unique edited bakes |
| --- | ---: | ---: | ---: | ---: | ---: |
| teapot | 17 | 0 | 0 | 17 | 12 |
| bunny | 203 | 33 | 0 | 170 | 182 |
| spot | 50 | 6 | 0 | 44 | 48 |

Stock itself is Q0 on all three development assets.

## Bunny recovery candidate

`xfer:49149d34e28f11b2:6` was rebaked and measured at full precision on all four radii. At 2.5R it still lowers mean triangles at every threshold:

| Threshold | Stock tris | Edited tris | Normal | Allowed |
| --- | ---: | ---: | ---: | ---: |
| 0.001 | 12905.667 | 12847.000 | 0.60639° | 0.5950° |
| 0.002 | 7927.000 | 7915.000 | 3.48627° | 3.4758° |
| 0.004 | 4090.000 | 4088.000 | 6.49157° | 6.5327° |

The only official appearance failure remains normal angle at thresholds 1 and 2. Four-radius mean work falls from 6186.958 to 6169.806. The restored label is `q1_2x`, not default Q1. Recovery fitting was not started.

## Scoring before bake

Each move was dry-run on the affected depth-0 groups and lock neighbors. The score is the change in `P × input triangles + (1 − P) × output triangles` under the same 12 directions, 4 radii, and 3 thresholds. Scores, bound-radius deltas, and error deltas were written before full-bake outcomes. Shuffling stored outcomes does not change the activation order.

Shared-edge order remains a separate control. Lock reduction is a separate control. Random order uses 100 fixed seeds.

## Ranking and budgets

Work for policy replay is mean drawn triangles over 4 radii × 12 views × 3 thresholds. Feasible means Q0, and stock is included.

| Asset | Spearman | Direction vs stock | Activation recall of cheapest 4 in top 8 | Best Q0 work vs stock |
| --- | ---: | ---: | ---: | --- |
| teapot | 0.982 | 1.000 | 1.00 | stock; no Q0 edit |
| bunny | 0.494 | 0.759 | 0.25 | four-radius Q0 win exists; official-radius Q0 wins do not |
| spot | 0.865 | 0.880 | 1.00 | activation finds the four-radius Q0 win only at budget 16 |

Bunny Q0 moves that reduce four-radius work all increase official-radius work. Spot has three Q0 moves with lower official-radius means:

- `swap:26d9af1670bc2076:441a2896a694fb09`: official −8.889, four-radius −2.222. Thr2 unchanged; thr4 +32.
- `swap:4398666e3b64d60f:4e2bf5bdc490d694`: same official and four-radius deltas. Prior GPU ratio 0.991.
- `xfer:d161c3a36361b088:0`: official −5.889, four-radius +21.250.

Activation budgets 4 and 8 keep stock on spot. Budget 16 selects `xfer:6434ab2c52d17660:0`, which is Q0 and cheaper on four radii, but draws more triangles at 2.5R.

Empty feasible sets did not occur: stock is Q0 on every development asset. Full budget tables, regret, and the three frozen B3 eight-attempt trajectories are in `ranking.json`.

## Estimator cost

Preparation caches unique vertex counts once per bake. Mean times across unique bakes and thresholds: preparation 3.60 ms, triangle-only A2 0.0034 ms, exact CPU cut counting 0.026 ms. Nesting failures on this corpus: 0. The joint-predicate fallback is implemented for a later nesting miss.

## Next branch

Improve ranking. The neighborhood still contains Q0 edits, so it is not exhausted. The activation score finds cheaper cuts that fail the restored gate, and it misses the small official-radius Q0 winners at the budgets used by the pilot. Training a ranker stays deferred until these measured labels are used as an independent check, not as a training set for the same 270 moves.

A target-renderer timing pass remains the later confirmation step, after a candidate clears quality and a work margin large enough to matter. The project renderer still does not import this fork’s hierarchy.

## Replay

```bash
bash research/experiments/clod-move-audit-20261225/replay.sh
```

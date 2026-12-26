# Cluster LOD cut-cost study

Replayable result for the 25 December 2026 research plan. CPU cuts and quality were measured first. GPU time was later measured on a rented RTX 3060. The illustrated write-up is `implementation_report.html`.

## Conclusion

Stock `clodDefaultConfig(128)` remains the strict incumbent on this corpus.

The check that kept stock in front is the captured official Q0 appearance gate, together with mean drawn triangles over 12 directions. View-0 `cut_tris` made the previous config incumbent look cheaper. After averaging the same 12 views, that incumbent draws **more** triangles than stock on teapot, bunny and spot, especially at 5R and 10R.

The analytic shell estimator (A2) preserved rankings well enough to score edits: relative error versus the discrete pilot cameras stayed within 1.1% on every development asset and threshold, and within 0.1% against 2,048 dense directions at threshold 2. A0 (stored triangles) and A1 (concentric log-distance) were worse. Scoring A2 took 6–18 ms.

Local regrouping produced many legal edits and several Q0 survivors, but none reduced mean drawn work across the frozen workload. The best Q0 local edit on spot left thr2 mean triangles unchanged. A global `partition_size=24` bake on teapot saved 2 triangles at the legacy 2.5R / thr2 view set and drew hundreds more at 1.5R.

Paired GPU traces did not produce a strict winner either. The strict policy stays stock.

## Observed results

### Baseline

Checkout `59ecb29825f7`. `clusterlod_eval --self-test`, DiffSimp tests and the sphere smoke test passed. Stock metrics on spot, teapot, bunny and dragon match the captured floors locked on the earlier harness branch.

Two independent baseline passes produced identical cut IDs and hashes.

The current incumbent is **not** identical to stock. Captured recipe: spatial clusters, fill 0.3, split 2, error merge 2.25/0.25, partition size 16.

Legacy view-0 thr2 `cut_tris` versus 12-view mean at 2.5R:

| Asset | Stock view-0 / mean | Incumbent view-0 / mean |
| --- | ---: | ---: |
| teapot | 3354 / 3354.0 | 3350 / 3977.0 |
| bunny | 8184 / 7927.0 | 8178 / 8263.3 |
| spot | 5152 / 5041.3 | 5134 / 5434.8 |

Using view 0 reversed the best-candidate identity on teapot and bunny at thr2 (`ranking_mismatch.json`: 2 of 3 assets). Rank order changed in 6 of 9 asset–threshold tables.

Incumbent minus stock mean thr2 triangles at farther cameras is larger still (teapot +1674 at 5R, bunny +3091 at 5R).

Across 165 asset–variant pairs, Q0 failures were dominated by normal and depth floors, then IoU. DiffSimp failed Q0 on teapot and spot. Snap passed Q0 on the three development meshes and is a different mode, not a stock regrouping.

### Estimator

On stock bakes, A2 vs exact mean triangles over 12 directions × 4 radii:

| Asset | thr1 | thr2 | thr4 | dense thr2 |
| --- | ---: | ---: | ---: | ---: |
| teapot | 0.00% | 0.71% | 1.02% | 0.02% |
| bunny | 0.12% | 0.78% | 0.66% | 0.07% |
| spot | 0.54% | 0.53% | 0.28% | 0.03% |
| dragon (holdout) | 0.08% | 0.34% | 0.50% | 0.04% |
| pirate (holdout) | 0.58% | 0.01% | 0.02% | 0.03% |

Nesting checks never failed on these stock hierarchies. Empty cuts did not occur. A1 relative error at thr2 was 8.6–17.7% on the development meshes. Uniform-sphere cameras remain a model of the evaluator, not of a walk-through.

The worked-example identity held: exact bitset cuts matched the fork selector, and float vs double selection disagreed on 0 of the self-test cameras.

### Local search

Empty edit scripts reproduced stock hashes. Depth-0 legal moves: teapot 17, bunny 203, spot 50.

The tournament was downscaled equally to 8 full bakes per arm per mesh (plan target 32) because this VM has 4 CPU cores and no GPU. B3 used three seeds.

| Arm | Q0 survivors | Notes |
| --- | ---: | --- |
| B1 incumbent | 3/3 assets | Q0 vs stock floors, higher mean triangles |
| B2 global | 1 | teapot partition 24 / ratio 0.5 |
| B3 random | 4 | bunny 3, spot 1 |
| B4 lock | 2 | bunny 1, spot 1 |
| B5 shared-edge proxy | 0 | first 8 high-boundary moves all Q1 |

Most local edits (114) landed in Q1: mean IoU loss within 0.005, but depth or normal floors failed. No edited bake was invalid.

Exact confirmation, not A2, decided the finalists:

- Teapot partition 24: thr2 / 2.5R mean 3352 vs stock 3354. At 1.5R / thr2, 6236 vs 5872.5. At 2.5R / thr1, 6078.7 vs 5594.
- Spot swap `4398666e3b64d60f:4e2bf5bdc490d694`: thr2 / 2.5R mean unchanged at 5041.3. A2 had predicted 3200.7 vs 3202.2, inside estimator error. Thr4 / 2.5R rose from 2896 to 2928.

B5 did not beat B3 or B4 on this budget. The two-level activation shortlist was not used as a replacement for full bakes after A2 already scored rebuilt hierarchies in ~10 ms.

Cache-delta updates were not enabled. The plan requires identical canonical cuts after 100 seeded edits before a cache may replace full sums.

## Hypotheses

- Boundary moves can change simplification outcomes. That remains plausible: many edits changed A2 and quality, usually for the worse on the Q0 depth/normal floors.
- A larger group sphere can cancel a collapse benefit. The incumbent’s farther-camera triangle counts are consistent with that, because merge previous 2.25 delays coarsening.
- Triangle counts may still mis-rank GPU time. On this CUDA pass they did for the previous config incumbent on teapot and spot: that bake drew more triangles and still finished the GPU target pass slightly sooner. Whole-frame time, which includes CPU cut selection, still favored stock.

## GPU validation

The project renderer was unavailable, and CuRast does not yet import this fork’s hierarchy. The timing reference is `clusterlod_gpu_bench`: it bakes with this fork, selects cuts with the same error test, and rasterizes the selected clusters with a CUDA depth pass. Culling stayed off. Selected IDs matched between stock and the reversed layout. Thr2 / 2.5R mean cuts matched the earlier CPU study on teapot, bunny and spot.

Machine: Vast.ai RTX 3060, driver 570.181, CUDA 12.4, 1920×1080, frozen 12×4×3 camera trace. Each finalist used 20 randomized paired blocks after warm-up. Baseline-versus-baseline blocks set the GPU noise margin at the p95 absolute ratio deviation, 0.56%.

| Comparison | GPU time ratio vs stock | Whole-frame ratio vs stock |
| --- | ---: | ---: |
| incumbent, equal-asset geomean | 1.050 (family CI 0.989–1.139) | 1.092 (family CI 1.022–1.194) |
| layout reverse, equal-asset geomean | 1.000 (family CI 0.999–1.000) | 1.000 (family CI 0.998–1.001) |
| teapot partition 24 | 1.000 | 1.000 |
| spot swap | 0.991 | 0.992 |

The incumbent is slower on bunny (+6.5% GPU) and dragon (+22% GPU). Its small GPU-pass wins on teapot and spot do not survive the whole-frame measure, and the five-asset interval does not clear a 5% reduction. The spot swap’s 0.9% GPU reduction is outside the noise margin and below the 5% target, and it was not confirmed on holdout families. Reverse layout did not change time on these meshes.

No candidate met the strict rule: Q0, legal resources, and an upper time-ratio bound below 1 minus the noise margin, with a 5% target. Hardware counters, motion traces, and a 32-variant timing pool were not collected.

## Missing evidence

- No hardware performance counters or motion traces. The GPU pass is a CUDA software raster of the imported cut, not `vk_lod_clusters`.
- Confirmation corpus is 5 meshes, not 12–20.
- Search budget was 8 rather than 32 full bakes per arm.
- DiffSimp recovery of Q1 near misses was skipped: the prerequisite of a cheap Q0-near edit that already saves work did not appear.
- Learned ranking was skipped: too few measured Q0 time labels exist.
- Pirate has no captured official floors, so it cannot enter a strict Q0 decision.

## Frozen decision

Policy: keep stock. Do not ship the previous config incumbent on the strength of view-0 `cut_tris` or a teapot GPU-pass delta. The paired RTX 3060 traces did not clear the strict time rule.

Best measured strict result: stock.
Best relaxed result: many Q1 local edits with IoU loss under 0.005; they are discovery-only and failed original depth/normal floors.
Strongest negative result: view-0 ranking hid a regression in the previous incumbent once every evaluator view was counted.

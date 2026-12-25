# GPU replay queue

This machine has no GPU (`/dev/dri` absent, `nvidia-smi` absent). CPU experiments are complete. The following measurements are still required before any runtime claim.

Do **not** treat triangle-count deltas as GPU time.

## Renderer

Use the project renderer if available. Otherwise build a separate benchmark around NVIDIA `vk_lod_clusters` or the CuRast `standalone_atomic_depth` path used by the earlier F2 oracle. Import the exact baked groups, cluster IDs, snapshots, bounds and error semantics from this fork. If the renderer rebuilds its own hierarchy, that run cannot confirm a fork change.

## Queue

1. Stock `clodDefaultConfig(128)` on teapot, bunny, spot, dragon, pirate.
2. Previously claimed incumbent (`cluster_spatial=true`, `fill=0.3`, `split=2`, merge `2.25/0.25`, `partition_size=16`) on the same assets.
3. Teapot `partition_size=24`, `simplify_ratio=0.5` (legacy thr2 mean cut 3352 vs stock 3354; closer views draw more).
4. Spot swap `swap:4398666e3b64d60f:4e2bf5bdc490d694` (thr2 mean unchanged; other thresholds mixed).
5. Layout control: reorder storage on the unchanged stock hierarchy and replay identical selected IDs.

## Protocol

- Fix resolution, camera trace, shading, LOD policy, culling and warm-up.
- 20 randomized paired baseline/candidate blocks per finalist after warm-up.
- Independent baseline-versus-baseline blocks for the noise band.
- Report target-pass GPU timestamps and whole-frame time separately.
- Leave missing values blank. Never write zero for absent GPU data.

## Decision rule (unchanged)

Keep stock unless Q0 holds everywhere, resources stay legal, and the upper time-ratio confidence bound is below 1 minus the predeclared noise margin. Target 5% lower time. This CPU study did not confirm such a winner.

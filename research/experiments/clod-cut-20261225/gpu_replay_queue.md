# GPU replay queue

The original CPU machine had no GPU. The queue below was later run on a rented RTX 3060 with `clusterlod_gpu_bench`. Results are in `gpu/` and `report.md`.

Do **not** treat triangle-count deltas as GPU time.

## Renderer

The project renderer was unavailable. CuRast does not import this fork’s hierarchy, and a renderer that rebuilds its own hierarchy cannot confirm a fork change. The replay imported exact baked groups, cluster IDs, snapshots, bounds and the fork error test, with culling disabled.

## Queue

1. Stock `clodDefaultConfig(128)` on teapot, bunny, spot, dragon, pirate.
2. Previously claimed incumbent (`cluster_spatial=true`, `fill=0.3`, `split=2`, merge `2.25/0.25`, `partition_size=16`) on the same assets.
3. Teapot `partition_size=24`, `simplify_ratio=0.5`.
4. Spot swap `swap:4398666e3b64d60f:4e2bf5bdc490d694`.
5. Layout control: reverse cluster storage on the unchanged stock hierarchy and replay identical selected IDs.

## Result

Stock remains the strict policy. See `gpu/gpu_decision.json`.

## Replay

```bash
bash research/experiments/clod-cut-20261225/gpu/replay_gpu.sh
```

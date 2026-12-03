# Research

DiffSimp and the clustered-LOD hook live here. They are off in a default meshoptimizer build (`MESHOPT_BUILD_DIFFSIMP=OFF`).

## Frozen-DAG gradients

A later cut-based optimisation should:

1. Bake once with `clodUseDiffsimp`. That freezes the cluster DAG and appends one `diffsimp_History` per simplify-hook call on `clodDiffsimpContext::group_histories`.
2. Evaluate a loss on one or more runtime cuts.
3. Zip those histories with `clodChainBindHistories` and call `clodChainBackward` so cut-position gradients reach the original vertex buffer.
4. Update the original, or finest-level unlocked, vertices.
5. Optionally re-place parent vertices with `diffsimp_replayForward` and the recorded collapses, without clustering again.

Hook call `i` is emitted group `i`. That list includes groups `clodBuild` later marks terminal, because the hook runs before the threshold test. The final root cluster is emitted with no history. `clodChainBindHistories` keeps this alignment and stores NULL for terminal attempts and for the root; it does not renumber histories onto only the non-terminal groups. The caller still destroys every pointer in `group_histories`.

Re-clustering, differentiating partition, boundary locks, or the stuck-group decision, and a fully differentiable baker, are out of scope. See `research/clusterlod_chain.h`.

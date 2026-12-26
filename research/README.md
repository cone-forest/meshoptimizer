# Research

DiffSimp and the clustered-LOD hook live here. They are off in a default meshoptimizer build (`MESHOPT_BUILD_DIFFSIMP=OFF`).

## Frozen-DAG gradients and closed-loop refinement

`research/clusterlod_chain.h` implements the Approach 1.5 frozen-DAG optimisation loop:

1. Bake once with `clodUseDiffsimp`. That freezes the cluster DAG and appends one `diffsimp_History` per simplify-hook call on `clodDiffsimpContext::group_histories`.
2. Zip those histories onto emitted groups with `clodChainBindHistories`.
3. Replay the recorded collapses from the current base vertex positions with `clodChainReplay` to obtain every group's pre-hook snapshot without re-clustering.
4. Evaluate a loss (and per-group position gradients) on one or more cuts using those replayed snapshots.
5. Call `clodChainBackwardSnapshots` (or `clodChainBackward` for a single cut) to propagate cut-position gradients through the recorded collapse histories back to the original vertex buffer.
6. Update unlocked base vertices (with optional seam-welding via `position_remap`, L2 anchor regularisation, and backtracking line search) and re-place parent vertices via `clodChainReplay`. `clodChainOptimize` wraps steps 3–6, and `clusterlod_eval --refine-chain` wires it to the multi-view ray-cast appearance loss.

Hook call `i` is emitted group `i`. That list includes groups `clodBuild` later marks terminal, because the hook runs before the threshold test. The final root cluster is emitted with no history. `clodChainBindHistories` keeps this alignment and stores NULL for terminal attempts and for the root; it does not renumber histories onto only the non-terminal groups. The caller still destroys every pointer in `group_histories`.

Re-clustering, differentiating partition, boundary locks, or the stuck-group decision, and a fully differentiable baker, are out of scope. See `research/clusterlod_chain.h`.

## Cluster LOD cut-cost study

`clusterlod_cut_study` records paired per-view cuts, the A0/A1/A2 expected-work estimators, and depth-0 regrouping trials. Results for the 25 December 2026 protocol are in `research/experiments/clod-cut-20261225/`. An empty regrouping script reproduces stock `clodBuild`.

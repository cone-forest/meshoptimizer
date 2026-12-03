# DiffSimp (research)

This directory contains a from-paper implementation of DiffSimp ([arXiv:2611.31018v1](https://arxiv.org/abs/2611.31018v1)). There is no official public reference implementation.

## Building

Enable the optional research target when configuring meshoptimizer:

```bash
cmake -S . -B build/diffsimp -DMESHOPT_BUILD_DIFFSIMP=ON
cmake --build build/diffsimp --target test_diffsimp
```

CUDA kernels are optional (`-DMESHOPT_DIFFSIMP_CUDA=ON` requires a CUDA toolkit). The CUDA forward/backward sources are not checked in yet; enabling the option fails configure until they land. PyTorch is not a library dependency of this code.

Optional PyTorch autograd replay (Appendix C.2.3) checks CPU backward against `research/diffsimp/tests/replay_history.py` when PyTorch is installed:

```bash
python3 -c "import torch" && DIFFSIMP_PYTORCH=1 ./build/diffsimp/test_diffsimp
```

## Scope

- **Clustered LOD extension:** locked-vertex behaviour is specific to the clustered LOD integration in this fork.
- **Out of scope:** UV attributes are not handled here.

Default meshoptimizer builds (`MESHOPT_BUILD_DIFFSIMP=OFF`) are unchanged.

## Chaining through clustered LOD

`clodChainBackward` (`research/clusterlod_chain.h`) applies `diffsimp_backwardCpu` to each kept group's recorded history, coarse to fine. Levels share the original vertex buffer, so a gradient on a removed vertex lands on that same id. `clodChainBindHistories` zips `group_histories` onto emitted groups: hook call `i` belongs to emitted group `i`, including calls that `clodBuild` later marks terminal (those records store NULL; the caller still owns the history). The final root cluster has no hook call. Do not pack histories down onto the non-terminal subset.

A later cut-based optimisation should bake once (frozen DAG and histories), evaluate the loss on one or more runtime cuts, call `clodChainBackward`, and step the original or finest-level unlocked vertices. Parents can then be re-placed with `diffsimp_replayForward` and the recorded collapses, without clustering again. That optimisation is not implemented here. Clustering, partitioning, boundary locks, and the stuck-group decision stay constant.
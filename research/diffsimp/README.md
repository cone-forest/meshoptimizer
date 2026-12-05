# DiffSimp (research)

This directory contains a from-paper implementation of DiffSimp ([arXiv:2611.31018v1](https://arxiv.org/abs/2611.31018v1)). There is no official public reference implementation.

## Building

Enable the optional research target when configuring meshoptimizer:

```bash
cmake -S . -B build/diffsimp -DMESHOPT_BUILD_DIFFSIMP=ON
cmake --build build/diffsimp --target test_diffsimp
```

CUDA forward and backward are optional and stay out of the default build. Either CUDA option requires both `src/cuda/forward.cu` and `src/cuda/backward.cu`. The two options cannot both be ON.

- `-DMESHOPT_BUILD_DIFFSIMP=ON -DMESHOPT_DIFFSIMP_CUDA=ON` compiles the `.cu` sources with nvcc and links cudart. A typical no-GPU compile check is `-DCMAKE_CXX_COMPILER=g++-12 -DCMAKE_CUDA_HOST_COMPILER=g++-12 -DCMAKE_CUDA_ARCHITECTURES=75`. `diffsimp_cudaAvailable()` is false when no device is present, and the CUDA tests skip.
- `-DMESHOPT_BUILD_DIFFSIMP=ON -DMESHOPT_DIFFSIMP_CUDA_EMULATE=ON` compiles those sources as C++17 (no toolkit). `DIFFSIMP_EMULATE_ORDER` is `forward` (default), `reverse`, or `shuffle`. `diffsimp_cudaEmulateSetOrder` selects the same three orders.

This tree was checked with the CPU emulator (forward, reverse, and shuffle) and by compiling the real nvcc sources on a machine without a GPU. The nvcc binary was not executed.

`diffsimp_backwardCuda` reads a history from `diffsimp_simplify` or `diffsimp_simplifyCuda`. On the host, `diffsimp_replayCollect` rebuilds each collapse's endpoint positions and quadrics (the same helper as `diffsimp_backwardCpu`) and the host walks passes and rounds in reverse. The recorded branch, clamp and `k_e` are not recomputed, and the stored pass mean area is not differentiated. The placement VJP (S8–S13), the face-quadric sum (eq. 8) and the face-quadric VJP (S15–S17) run in kernels. Face position gradients are gathered per vertex in ascending face order rather than with `atomicAdd`, so the sum does not depend on thread order. `g_Q` is ten floats in the quadric layout.

PyTorch is not a library dependency of this code.

Optional PyTorch autograd replay (Appendix C.2.3) checks CPU backward against `research/diffsimp/tests/replay_history.py` when PyTorch is installed:

```bash
python3 -c "import torch" && DIFFSIMP_PYTORCH=1 ./build/diffsimp/test_diffsimp
```

## Scope

- **Clustered LOD extension:** locked-vertex behaviour is specific to the clustered LOD integration in this fork.
- **Out of scope:** UV attributes are not handled here.

Default meshoptimizer builds (`MESHOPT_BUILD_DIFFSIMP=OFF`) are unchanged.

## Chaining through clustered LOD

`research/clusterlod_chain.h` provides the frozen-DAG Approach 1.5 primitives:

- `clodChainBindHistories` zips `group_histories` onto emitted groups: hook call `i` belongs to emitted group `i`, including calls that `clodBuild` later marks terminal (those records store NULL; the caller still owns the history). The final root cluster has no hook call. Do not pack histories down onto the non-terminal subset.
- `clodChainReplay` replays each kept group's recorded history in emission order via `diffsimp_replayForward`, rebuilding every group's pre-hook snapshot from updated base positions without re-clustering.
- `clodChainBackward` and `clodChainBackwardSnapshots` apply `diffsimp_backwardCpu` (or `diffsimp_backwardCuda` when a real CUDA device is available) coarse to fine across kept histories, propagating single- or multi-group cut gradients back to the original vertex buffer.
- `clodChainOptimize` runs the closed-loop optimisation (replay → cut loss → multi-group chain VJP → unlocked/seam-welded base-vertex step → optional parent replay), exercised from the CLI via `clusterlod_eval --refine-chain`.

Clustering, partitioning, boundary locks, and the stuck-group decision stay constant.
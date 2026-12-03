# DiffSimp (research)

This directory contains a from-paper implementation of DiffSimp ([arXiv:2611.31018v1](https://arxiv.org/abs/2611.31018v1)). There is no official public reference implementation.

## Building

Enable the optional research target when configuring meshoptimizer:

```bash
cmake -S . -B build/diffsimp -DMESHOPT_BUILD_DIFFSIMP=ON
cmake --build build/diffsimp --target test_diffsimp
```

CUDA kernels are optional (`-DMESHOPT_DIFFSIMP_CUDA=ON` requires a CUDA toolkit). PyTorch is not a library dependency of this code.

Optional PyTorch autograd replay (Appendix C.2.3) checks CPU backward against `research/diffsimp/tests/replay_history.py` when PyTorch is installed:

```bash
python3 -c "import torch" && DIFFSIMP_PYTORCH=1 ./build/diffsimp/test_diffsimp
```

## Scope

- **Clustered LOD extension:** locked-vertex behaviour is specific to the clustered LOD integration in this fork.
- **Out of scope:** UV attributes are not handled here.

Default meshoptimizer builds (`MESHOPT_BUILD_DIFFSIMP=OFF`) are unchanged.
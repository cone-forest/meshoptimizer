#!/usr/bin/env bash
# Rebuild and rerun the CUDA cut benchmark. Requires nvcc and a CUDA device.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
OUT="${OUT:-research/experiments/clod-cut-20261225/gpu}"
BUILD="${BUILD:-build/gpu}"

cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DMESHOPT_BUILD_DIFFSIMP=ON \
  -DMESHOPT_BUILD_CLOD_GPU_BENCH=ON -DCMAKE_CXX_COMPILER="${CXX:-g++}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-86}"
cmake --build "$BUILD" --target clusterlod_gpu_bench -j"$(nproc)"

mkdir -p "$OUT"
nvidia-smi --query-gpu=timestamp,name,driver_version,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu --format=csv \
  > "$OUT/nvidia_smi_before.csv" || true
"$BUILD/clusterlod_gpu_bench" --out "$OUT" \
  --obj research/meshes/teapot.obj \
  --obj research/meshes/bunny.obj \
  --obj research/meshes/spot.obj \
  --obj research/meshes/dragon.obj \
  --obj demo/pirate.obj
nvidia-smi --query-gpu=timestamp,name,driver_version,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu --format=csv \
  > "$OUT/nvidia_smi_after.csv" || true
python3 "$OUT/analyze_gpu.py"
echo "gpu replay finished in $OUT"

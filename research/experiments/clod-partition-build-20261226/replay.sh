#!/usr/bin/env bash
# Replay the depth-0 partition construction study from a clean Release build.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
OUT="${OUT:-research/experiments/clod-partition-build-20261226/replay}"
BUILD="${BUILD:-build/clod-partition-replay}"

cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DMESHOPT_BUILD_DIFFSIMP=ON -DCMAKE_CXX_COMPILER="${CXX:-g++}"
cmake --build "$BUILD" --target clusterlod_partition_build -j"$(nproc)"

mkdir -p "$OUT"
"$BUILD/clusterlod_partition_build" --self-test \
  --obj research/meshes/teapot.obj --obj research/meshes/bunny.obj --obj research/meshes/spot.obj
"$BUILD/clusterlod_partition_build" --run --out "$OUT" \
  --obj research/meshes/teapot.obj --obj research/meshes/bunny.obj --obj research/meshes/spot.obj
python3 research/experiments/clod-partition-build-20261226/analyze.py "$OUT"
echo "replay finished in $OUT"

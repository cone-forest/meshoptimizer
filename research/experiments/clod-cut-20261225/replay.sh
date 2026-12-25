#!/usr/bin/env bash
# Replay the cluster LOD cut study from a clean Release build.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
OUT="${OUT:-research/experiments/clod-cut-20261225/replay}"
BUILD="${BUILD:-build/clod-replay}"

cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DMESHOPT_BUILD_DIFFSIMP=ON -DCMAKE_CXX_COMPILER="${CXX:-g++}"
cmake --build "$BUILD" --target clusterlod_eval test_diffsimp clusterlod_cut_study -j"$(nproc)"

"$BUILD/clusterlod_eval" --self-test
"$BUILD/test_diffsimp"
"$BUILD/clusterlod_eval" --sphere
"$BUILD/clusterlod_eval" --obj research/meshes/spot.obj

mkdir -p "$OUT"
"$BUILD/clusterlod_cut_study" --self-test --out "$OUT"
"$BUILD/clusterlod_cut_study" --moves --out "$OUT" \
  --obj research/meshes/teapot.obj --obj research/meshes/bunny.obj --obj research/meshes/spot.obj
"$BUILD/clusterlod_cut_study" --estimator --out "$OUT" \
  --obj research/meshes/teapot.obj --obj research/meshes/bunny.obj --obj research/meshes/spot.obj
# Informative failed/near-miss edits from the frozen tournament:
"$BUILD/clusterlod_cut_study" --confirm --out "$OUT/confirm_teapot_b2" \
  --obj research/meshes/teapot.obj --partition 24 --ratio 0.5
"$BUILD/clusterlod_cut_study" --confirm --out "$OUT/confirm_spot_swap" \
  --obj research/meshes/spot.obj --edit 'swap:4398666e3b64d60f:4e2bf5bdc490d694'

echo "replay finished in $OUT"

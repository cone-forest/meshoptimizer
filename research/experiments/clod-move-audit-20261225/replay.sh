#!/usr/bin/env bash
# Replay the exhaustive depth-0 move audit from a clean Release build.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
OUT="${OUT:-research/experiments/clod-move-audit-20261225/replay}"
BUILD="${BUILD:-build/clod-audit-replay}"

cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DMESHOPT_BUILD_DIFFSIMP=ON -DCMAKE_CXX_COMPILER="${CXX:-g++}"
cmake --build "$BUILD" --target clusterlod_move_audit -j"$(nproc)"

mkdir -p "$OUT"
"$BUILD/clusterlod_move_audit" --self-test \
  --obj research/meshes/teapot.obj --obj research/meshes/bunny.obj --obj research/meshes/spot.obj
"$BUILD/clusterlod_move_audit" --run --out "$OUT" \
  --obj research/meshes/teapot.obj --obj research/meshes/bunny.obj --obj research/meshes/spot.obj
python3 research/experiments/clod-move-audit-20261225/analyze.py "$OUT"
echo "replay finished in $OUT"

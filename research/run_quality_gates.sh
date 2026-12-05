#!/usr/bin/env bash
# CI driver for cluster LOD no-regression quality gates.
# Requires MESHOPT_BUILD_DIFFSIMP binaries. Default mesh is spot (fast).
#
# Env:
#   BUILD_DIR  build directory (default: build/diffsimp)
#   FAST=1     only spot (default; currently the only mesh this script runs)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BUILD_DIR="${BUILD_DIR:-build/diffsimp}"
case "$BUILD_DIR" in
	/*) ;;
	*) BUILD_DIR="${ROOT}/${BUILD_DIR}" ;;
esac

OBJ="${ROOT}/research/meshes/spot.obj"
FLOORS="${ROOT}/research/baselines/example_floors.json"
OUT_JSON="${TMPDIR:-/tmp}/clusterlod_quality_gates_search.json"
BAKE_OUT="${TMPDIR:-/tmp}/clusterlod_quality_gates_bake"
TEST_LOG="${TMPDIR:-/tmp}/clusterlod_quality_gates_test.log"

for bin in clusterlod_diffsimp_test clusterlod_bake clusterlod_hierarchy_search; do
	if [[ ! -x "${BUILD_DIR}/${bin}" ]]; then
		echo "missing ${BUILD_DIR}/${bin} (build with -DMESHOPT_BUILD_DIFFSIMP=ON)" >&2
		exit 1
	fi
done
if [[ ! -f "$OBJ" ]]; then
	echo "missing $OBJ" >&2
	exit 1
fi
if [[ ! -f "$FLOORS" ]]; then
	echo "missing $FLOORS" >&2
	exit 1
fi

echo "== clusterlod_diffsimp_test =="
"${BUILD_DIR}/clusterlod_diffsimp_test" | tee "$TEST_LOG"
if ! grep -q "quality gates contract ok" "$TEST_LOG"; then
	echo "clusterlod_diffsimp_test did not print 'quality gates contract ok'" >&2
	exit 1
fi

echo "== clusterlod_bake stock (spot) =="
"${BUILD_DIR}/clusterlod_bake" --obj "$OBJ" --stock --out "$BAKE_OUT"

echo "== clusterlod_bake diffsimp (spot) =="
"${BUILD_DIR}/clusterlod_bake" --obj "$OBJ" --diffsimp --out "$BAKE_OUT"

echo "== clusterlod_hierarchy_search smoke (spot, both, phase A, max-candidates 1) =="
FAST="${FAST:-1}"
if [[ "$FAST" != "1" ]]; then
	echo "note: FAST=$FAST ignored; this driver only runs spot" >&2
fi
"${BUILD_DIR}/clusterlod_hierarchy_search" \
	--obj "$OBJ" \
	--method both \
	--phase A \
	--max-candidates 1 \
	--floors-json "$FLOORS" \
	--out-json "$OUT_JSON"

python3 - "$OUT_JSON" <<'PY'
import json, sys

path = sys.argv[1]
with open(path) as f:
    data = json.load(f)

cands = data.get("candidates") or []
stock_default = None
for c in cands:
    cfg = c.get("config") or {}
    if c.get("method") != "stock":
        continue
    if cfg.get("partition_size") != 16:
        continue
    if cfg.get("max_triangles") != 128:
        continue
    if abs(float(cfg.get("simplify_ratio", 0)) - 0.5) > 1e-6:
        continue
    stock_default = c
    break

if stock_default is None:
    print("quality gates: no default-config stock candidate in", path, file=sys.stderr)
    sys.exit(1)

if not stock_default.get("accepted"):
    print("quality gates: default stock candidate rejected:", stock_default.get("reject_reason"), file=sys.stderr)
    sys.exit(1)

gates = stock_default.get("gates") or {}
for key in ("dagOk", "seamsUnmoved", "stuck_rate", "appearance", "hausdorff"):
    if key not in gates:
        print("quality gates: default stock missing gates.%s" % key, file=sys.stderr)
        sys.exit(1)
    if gates[key] is not True:
        print("quality gates: default stock gates.%s is %r" % (key, gates[key]), file=sys.stderr)
        sys.exit(1)

print("quality gates: default stock candidate id=%s accepted" % stock_default.get("id"))
PY

echo "quality gates: ok"

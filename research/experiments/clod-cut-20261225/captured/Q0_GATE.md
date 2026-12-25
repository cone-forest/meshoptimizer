# Captured official Q0 gate

Source: `origin/cursor/hierarchy-search-harness-adcd` at `4f7df2e4910f1eb1c1cd3e3d130f753309434bce` (PRs #9/#10). This gate is **not** present on the inspected master revision `59ecb29825f7fe53afa69716607c2cf0a31fbc5f`. Master assets and the frozen `clusterlod_eval` path were left unchanged.

Copied verbatim into this directory:

- `clusterlod_quality_gates.h`
- `floors.json`
- `example_floors.json`
- `hierarchy_search_gate_usage.txt`

## Verbatim decision text from hierarchy search

```
Quality gates (reject_reason prefixes dagOk:/seamsUnmoved:/stuck_rate:/iou:/depth_mae:/normal_deg:/hausdorff:):
  Official Q0 appearance @ thr 1/2/4 vs floors: iou >= floor - 1e-4, depth_mae <= floor + 1e-5,
    normal_deg <= floor + 1e-3. Missing floor rejects with appearance:. Q0 never uses slack mults.
Reject candidate if any gate fails on any requested mesh/thr. Official accepted == Q0 only.
Proxy score: mean cut_tris at thr=2 (always). Rank accepted by ascending proxy as best_proxy.

Quality tracks (CLOD Autoresearch §03; do not replace Q0):
  Q0 = accepted (strict floors). Q1 = hard-valid + mean IoU regression <= --q1-eps (default 0.005)
    + depth/normal <= floor * --q1-*-slack-mult + numeric gate slack; tails p95<=2ε / worst<=4ε.
    Slack mults default 1.0 (= official floors); probe 1 / 2 / 4. JSON reports q1_at_1x/2x/4x.
  Q2 = hard-valid + mean IoU regression <= --q2-eps (default 0.030); tails 0.06/0.12.
  beyond/invalid = outside envelopes or hard-fail.
```

Numeric slacks from `clusterlod_quality_gates.h`:

- IoU: `1e-4`
- depth MAE: `1e-5`
- normal degrees: `1e-3`
- stuck rate: `0.05` and stuck count `+2` (both must fail to reject)
- Hausdorff: `max(1e-4, 1% of floor)` when a Hausdorff floor is present

Floors were locked on the harness branch against `clusterlod_eval` at git `59ecb29825f7`. This study labels Q0 using those captured stock floors. Fork diagnostics (per-view IoU / depth / normals / cut work) are reported separately and are not a substitute for the official gate.

The previously claimed incumbent on that branch is **not** stock:

- `cluster_spatial=true`, `cluster_fill_weight=0.3`, `cluster_split_factor=2`
- `simplify_ratio=0.5`, `simplify_error_merge_previous=2.25`, `simplify_error_merge_additive=0.25`
- `partition_size=16`

The rejected heavy island used `cluster_split_factor=4`, merge `2.5/0.3`.

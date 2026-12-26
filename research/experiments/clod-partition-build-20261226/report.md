# Depth-0 partition construction

This iteration asks whether analytic activation can guide construction of a better depth-0 hierarchy than stock `clodDefaultConfig(128)`. Prior audit logs stayed frozen. Dragon and pirate stayed outside tuning. Each constructor kept the stock group-size multiset and was charged for cluster capture, scoring, and the final bake.

## Conclusion

Keep stock. None of the nine constructed hierarchies clears official Q0. Several constructors draw fewer triangles than stock, including a 7.745% official-radius reduction on spot from spatial growth, and every one of those cuts fails the captured appearance floors. A candidate that only wins before quality or before scoring cost does not survive. No GPU rerun was started.

Stock remains Q0 on teapot, bunny, and spot. Replaying the stock assignment through the constructed-bake path reproduced the stock hash and the frozen audit work numbers on all three assets.

## What was built

Depth-0 clusters were captured from the stock clusterize and partition pass. Three growers then filled groups of the same sizes as stock:

- Activation seeds each group with the largest unused cluster and adds the adjacent unused cluster whose trial group has the lowest expected drawn triangles after a locked simplify. The trial uses the same 12 directions, 4 radii, and 3 thresholds as the study.
- Spatial growth adds the unused cluster nearest the current group centroid.
- Shared-edge growth adds the unused cluster with the most welded edges into the current group.

If no unused cluster shares an edge, growth falls back to any unused cluster. The finished assignment is baked with the stock hierarchical reduction. The move-graph connectivity test is not applied, because stock partitions themselves can fail that test.

## Control and freeze

`FROZEN.json` hashes the 17 files of `research/experiments/clod-move-audit-20261225/` at revision `920e14d7`. Those hashes still match.

| Asset | Stock hash | Official work | Four-radius work | Assignment replay |
| --- | --- | ---: | ---: | --- |
| teapot | `44e2629b0cf53466` | 3541.333 | 2807.875 | same hash and work |
| bunny | `e48009fb0c1ff925` | 8307.556 | 6186.958 | same hash and work |
| spot | `ea134cb5a0c7d3c9` | 4539.111 | 3201.056 | same hash and work |

Stock group sizes were teapot 21/18/14, bunny 18/16/15/15/14/14/14/13/11, and spot 21/14/11. Every constructor reproduced those size multisets.

## Quality and work

Official quality uses radius 2.5R, 12 views, and thresholds 1/2/4 against the captured stock floors. Extra radii are diagnostic. Work is mean drawn triangles.

| Asset | Constructor | Label | Official tris | vs stock | Four-radius tris | vs stock |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| teapot | activation | `q1_2x` | 3549.000 | +7.667 | 2796.250 | −11.625 |
| teapot | spatial | `q1_2x` | 3528.667 | −12.667 | 2758.389 | −49.486 |
| teapot | shared | `q1_2x` | 3474.000 | −67.333 | 2765.111 | −42.764 |
| bunny | activation | `q1_2x` | 8421.722 | +114.167 | 6261.639 | +74.681 |
| bunny | spatial | `q1_2x` | 8204.889 | −102.667 | 6256.736 | +69.778 |
| bunny | shared | `q1_2x` | 8332.722 | +25.167 | 6339.597 | +152.639 |
| spot | activation | `q1_4x` | 4422.222 | −116.889 | 3100.889 | −100.167 |
| spot | spatial | `iou_only` | 4187.556 | −351.556 | 3053.417 | −147.639 |
| spot | shared | `q1_4x` | 4367.111 | −172.000 | 3093.611 | −107.444 |

All nine constructed bakes were DAG-valid and within the stuck-rate check. Stock regrouping publishes no snapshots, so seams are not applicable.

The closest official miss is bunny activation: threshold 1 normal angle 0.69926° against allowed 0.5950°. That bake also draws 114.167 more official-radius triangles than stock. Spot spatial is the largest work reduction and the weakest label: at threshold 2, IoU is 0.998813 against allowed 0.9996, depth MAE is 0.004627 against 0.001040, and normal angle is 1.60502° against 0.4067°.

Per-threshold means and every Q0 miss are in `appearance.json`.

## Charged construction cost

Capture currently runs a full stock bake to obtain the depth-0 clusters. The final bake then rebuilds the hierarchy from the assignment. Charged time is capture plus scoring plus that bake. Stock charged time is one `clodBuild`.

| Asset | Stock ms | Activation ms | Spatial ms | Shared ms | Activation simplify calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| teapot | 12.4 | 359.6 | 32.1 | 32.1 | 392 |
| bunny | 30.7 | 1776.9 | 91.7 | 91.1 | 1042 |
| spot | 10.8 | 379.7 | 28.4 | 28.4 | 421 |

Bunny activation scoring alone took 1714.7 ms, about 56 stock bakes. Spatial and shared growth finish near one extra stock bake because they score only the finished groups. Even if scoring were free, no constructor would survive the quality gate.

## Did activation guide a better hierarchy?

Among the three constructors, the isolated activation score ranked them in the same order as measured four-radius work on every asset. That score still did not select a hierarchy that beats stock under Q0.

The greedy activation builder also lost its own objective to spatial growth on all three assets: teapot 4023.694 vs 3984.722, bunny 9619.083 vs 9602.931, spot 3937.444 vs 3861.889. Trial locks score one candidate group against the other current clusters. The finished bake uses the joint boundary locks of the completed partition, so a locally cheaper addition can leave a worse partition than nearest-center growth.

## Decision rule

Stock stays unless a candidate is Q0, resources stay legal, and a later GPU upper time-ratio bound is below 1 minus the noise margin. The target remains a 5% time reduction. This run stops at the quality gate. Multi-step regrouping, quality-aware rescoring, and DiffSimp recovery were not started.

## Replay

```bash
bash research/experiments/clod-partition-build-20261226/replay.sh
```

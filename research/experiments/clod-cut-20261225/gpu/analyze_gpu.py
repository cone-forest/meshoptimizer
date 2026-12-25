#!/usr/bin/env python3
"""Summarize paired GPU traces. Noise margin is the p95 |ratio-1| of baseline/baseline blocks."""
import csv
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def pct(xs, p):
    ys = sorted(xs)
    if not ys:
        return float("nan")
    i = p * (len(ys) - 1)
    lo = int(math.floor(i))
    hi = int(math.ceil(i))
    if lo == hi:
        return ys[lo]
    return ys[lo] * (hi - i) + ys[hi] * (i - lo)


def median_ci(xs, seed, n=2000):
    rng = random.Random(seed)
    boots = []
    for _ in range(n):
        sample = [xs[rng.randrange(len(xs))] for _ in xs]
        boots.append(pct(sample, 0.5))
    return pct(xs, 0.5), pct(boots, 0.025), pct(boots, 0.975)


def main():
    blocks = [json.loads(line) for line in (ROOT / "gpu_blocks.jsonl").read_text().splitlines() if line.strip()]
    noise = [b["b_gpu_ms"] / b["a_gpu_ms"] for b in blocks if b["kind"] == "noise"]
    noise_margin = pct([abs(x - 1.0) for x in noise], 0.95)

    pairs = {}
    for b in blocks:
        if b["kind"] != "paired":
            continue
        key = (b["asset"], b["b"])
        pairs.setdefault(key, {"gpu": [], "frame": [], "stock_gpu": [], "cand_gpu": []})
        pairs[key]["gpu"].append(b["b_gpu_ms"] / b["a_gpu_ms"])
        pairs[key]["frame"].append(b["b_frame_ms"] / b["a_frame_ms"])
        pairs[key]["stock_gpu"].append(b["a_gpu_ms"])
        pairs[key]["cand_gpu"].append(b["b_gpu_ms"])

    rows = []
    for (asset, cand), vals in sorted(pairs.items()):
        gmed, glo, ghi = median_ci(vals["gpu"], 11)
        fmed, flo, fhi = median_ci(vals["frame"], 13)
        rows.append({
            "asset": asset,
            "candidate": cand,
            "gpu_ratio_median": gmed,
            "gpu_ratio_ci95": [glo, ghi],
            "frame_ratio_median": fmed,
            "frame_ratio_ci95": [flo, fhi],
            "stock_gpu_ms_median": pct(vals["stock_gpu"], 0.5),
            "cand_gpu_ms_median": pct(vals["cand_gpu"], 0.5),
            "blocks": len(vals["gpu"]),
        })

    def family(cand, metric):
        assets = sorted({a for a, c in pairs if c == cand})
        logs = []
        for asset in assets:
            logs.append(math.log(pct(pairs[(asset, cand)][metric], 0.5)))
        point = math.exp(sum(logs) / len(logs))
        rng = random.Random(7)
        boots = []
        for _ in range(4000):
            fam = [assets[rng.randrange(len(assets))] for _ in assets]
            flogs = []
            for asset in fam:
                xs = pairs[(asset, cand)][metric]
                sample = [xs[rng.randrange(len(xs))] for _ in xs]
                flogs.append(math.log(pct(sample, 0.5)))
            boots.append(math.exp(sum(flogs) / len(flogs)))
        return {
            "candidate": cand,
            "metric": metric,
            "assets": assets,
            "geomean": point,
            "ci95": [pct(boots, 0.025), pct(boots, 0.975)],
        }

    families = []
    for cand in ("incumbent", "stock_layout_reverse"):
        families.append(family(cand, "gpu"))
        families.append(family(cand, "frame"))

    # Strict rule: upper GPU ratio bound below 1 - noise margin, and at least 5% lower.
    winners = []
    for row in rows:
        upper = row["gpu_ratio_ci95"][1]
        if upper < (1.0 - noise_margin) and row["gpu_ratio_median"] <= 0.95:
            winners.append(row)

    out = {
        "noise_margin_gpu": noise_margin,
        "noise_blocks": len(noise),
        "target_ratio": 0.95,
        "pairs": rows,
        "families": families,
        "strict_winners": winners,
        "decision": "keep_stock" if not winners else "candidate",
    }
    (ROOT / "gpu_decision.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"noise_margin_gpu": noise_margin, "decision": out["decision"], "winners": len(winners)}, indent=2))


if __name__ == "__main__":
    main()

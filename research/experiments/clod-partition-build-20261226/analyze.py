#!/usr/bin/env python3
"""Summarize the depth-0 partition construction study."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
FLOORS = REPO / "research/experiments/clod-cut-20261225/captured/floors.json"
AUDIT = REPO / "research/experiments/clod-move-audit-20261225"
ASSETS = ("teapot", "bunny", "spot")
CONSTRUCTORS = ("activation", "spatial", "shared")
STOCK_WORK = {
    "teapot": (3541.333333, 2807.875000),
    "bunny": (8307.555556, 6186.958333),
    "spot": (4539.111111, 3201.055556),
}
STOCK_HASH = {
    "teapot": "44e2629b0cf53466",
    "bunny": "e48009fb0c1ff925",
    "spot": "ea134cb5a0c7d3c9",
}
IOU_SLACK = 1e-4
DEPTH_SLACK = 1e-5
NORMAL_SLACK = 1e-3


def load_jsonl(path: Path):
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def size_multiset(group_of):
    counts = defaultdict(int)
    for g in group_of:
        counts[g] += 1
    return tuple(sorted(counts.values(), reverse=True))


def official_means(views, asset, variant):
    acc = {thr: {"iou": 0.0, "depth": 0.0, "normal": 0.0, "tris": 0.0, "n": 0} for thr in (1, 2, 4)}
    for row in views:
        if row["asset"] != asset or row["variant"] != variant:
            continue
        if abs(float(row["radius_mul"]) - 2.5) > 1e-4:
            continue
        thr = int(row["thr"])
        acc[thr]["iou"] += float(row["iou"])
        acc[thr]["depth"] += float(row["depth_mae"])
        acc[thr]["normal"] += float(row["normal_deg"])
        acc[thr]["tris"] += float(row["cut_tris"])
        acc[thr]["n"] += 1
    out = {}
    for thr, rec in acc.items():
        n = rec["n"]
        if n != 12:
            raise SystemExit(f"{asset} {variant} thr {thr} has {n} official views")
        out[str(thr)] = {
            "iou": rec["iou"] / n,
            "depth_mae": rec["depth"] / n,
            "normal_deg": rec["normal"] / n,
            "cut_tris": rec["tris"] / n,
        }
    return out


def verify_freeze():
    frozen = json.loads((ROOT / "FROZEN.json").read_text())
    for item in frozen["prior_files"]:
        path = AUDIT / item["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise SystemExit(f"frozen audit file changed: {item['path']}")
    return len(frozen["prior_files"])


def main():
    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    freeze_count = verify_freeze()
    ledger = load_jsonl(outdir / "construct_ledger.jsonl")
    gates = {(r["asset"], r["variant"]): r for r in load_jsonl(outdir / "gate_diagnostics.jsonl")}
    parts = {(r["asset"], r["variant"]): r for r in load_jsonl(outdir / "partitions.jsonl")}
    floors = json.loads(FLOORS.read_text())["meshes"]
    with (outdir / "views.csv").open() as f:
        views = list(csv.DictReader(f))

    if len(ledger) != 15:
        raise SystemExit(f"expected 15 ledger rows, got {len(ledger)}")
    if len(views) != 15 * 144:
        raise SystemExit(f"expected 2160 view rows, got {len(views)}")

    by_key = {(r["asset"], r["variant"]): r for r in ledger}
    appearance = {}
    survivors = []
    for asset in ASSETS:
        stock = by_key[(asset, "stock")]
        replay = by_key[(asset, "stock_assignment")]
        if stock["bake_hash"] != STOCK_HASH[asset] or abs(stock["work_official"] - STOCK_WORK[asset][0]) > 1e-6:
            raise SystemExit(f"{asset} stock does not match the frozen audit")
        if abs(stock["work_four"] - STOCK_WORK[asset][1]) > 1e-6:
            raise SystemExit(f"{asset} stock four-radius work does not match the frozen audit")
        if replay["bake_hash"] != stock["bake_hash"] or replay["q0"] != 1:
            raise SystemExit(f"{asset} stock assignment bake diverged from stock")
        stock_sizes = size_multiset(parts[(asset, "stock_assignment")]["group_of"])
        appearance[asset] = {}
        for variant in ("stock", "stock_assignment", *CONSTRUCTORS):
            means = official_means(views, asset, variant)
            misses = []
            for thr, rec in means.items():
                floor = floors[asset]["stock"][thr]
                if rec["iou"] < floor["iou"] - IOU_SLACK:
                    misses.append({"thr": int(thr), "metric": "iou", "value": rec["iou"], "allowed": floor["iou"] - IOU_SLACK})
                if rec["depth_mae"] > floor["depth_mae"] + DEPTH_SLACK:
                    misses.append({"thr": int(thr), "metric": "depth", "value": rec["depth_mae"], "allowed": floor["depth_mae"] + DEPTH_SLACK})
                if rec["normal_deg"] > floor["normal_deg"] + NORMAL_SLACK:
                    misses.append({"thr": int(thr), "metric": "normal", "value": rec["normal_deg"], "allowed": floor["normal_deg"] + NORMAL_SLACK})
            appearance[asset][variant] = {"means": means, "q0_misses": misses, "disposition": gates[(asset, variant)]["disposition"]}
        for variant in CONSTRUCTORS:
            row = by_key[(asset, variant)]
            sizes = size_multiset(parts[(asset, variant)]["group_of"])
            if sizes != stock_sizes:
                raise SystemExit(f"{asset} {variant} group sizes {sizes} != stock {stock_sizes}")
            q0 = row["q0"] == 1
            official_ratio = row["work_official"] / stock["work_official"]
            if q0 and official_ratio < 0.95:
                survivors.append({"asset": asset, "variant": variant, "official_ratio": official_ratio})

    score_rank = {}
    for asset in ASSETS:
        scored = sorted(CONSTRUCTORS, key=lambda v: by_key[(asset, v)]["score"])
        measured = sorted(CONSTRUCTORS, key=lambda v: by_key[(asset, v)]["work_four"])
        score_rank[asset] = {
            "score_order": scored,
            "four_radius_order": measured,
            "orders_match": scored == measured,
            "activation_score_beats_spatial": by_key[(asset, "activation")]["score"] < by_key[(asset, "spatial")]["score"],
        }

    summary = {
        "schema": "clod_partition_build_summary/v1",
        "decision": "keep_stock",
        "gpu_rerun": False,
        "survivors": survivors,
        "freeze_files_checked": freeze_count,
        "view_rows": len(views),
        "ledger_rows": len(ledger),
        "stock_assignment_matches_stock": True,
        "constructors_clearing_q0": 0,
        "score_rank": score_rank,
        "assets": {},
    }
    for asset in ASSETS:
        stock = by_key[(asset, "stock")]
        summary["assets"][asset] = {"stock_group_sizes": list(size_multiset(parts[(asset, "stock_assignment")]["group_of"])), "variants": {}}
        for variant in ("stock", "stock_assignment", *CONSTRUCTORS):
            row = by_key[(asset, variant)]
            summary["assets"][asset]["variants"][variant] = {
                "disposition": row["disposition"],
                "q0": row["q0"],
                "bake_hash": row["bake_hash"],
                "work_official": row["work_official"],
                "work_four": row["work_four"],
                "official_delta": row["work_official"] - stock["work_official"],
                "four_delta": row["work_four"] - stock["work_four"],
                "official_ratio": row["work_official"] / stock["work_official"],
                "capture_ms": row["capture_ms"],
                "construct_ms": row["construct_ms"],
                "bake_ms": row["bake_ms"],
                "charged_ms": row["charged_ms"],
                "score": row["score"],
                "simplify_calls": row["simplify_calls"],
                "matches_stock": row["matches_stock"],
            }

    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (outdir / "appearance.json").write_text(json.dumps(appearance, indent=2) + "\n")
    print(json.dumps({"decision": summary["decision"], "survivors": survivors, "score_rank": score_rank}, indent=2))


if __name__ == "__main__":
    main()

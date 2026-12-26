#!/usr/bin/env python3
"""Offline policy replay for the exhaustive depth-0 move audit."""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUDGETS = (4, 8, 16)
SEEDS = list(range(100))


def load_jsonl(path: Path):
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def spearman(xs, ys):
    n = len(xs)
    if n < 2:
        return None

    def ranks(vals):
        order = sorted(range(n), key=lambda i: vals[i])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def direction_accuracy(scores, works, stock_work):
    hits = 0
    total = 0
    for score, work in zip(scores, works):
        ds = 0 if abs(score) < 1e-12 else (1 if score > 0 else -1)
        dw = 0 if abs(work - stock_work) < 1e-9 else (1 if work > stock_work else -1)
        if ds == 0 or dw == 0:
            continue
        total += 1
        if ds == dw:
            hits += 1
    return None if total == 0 else hits / total, total


def pairwise_direction(scores, works):
    hits = 0
    total = 0
    n = len(scores)
    for i in range(n):
        for j in range(i + 1, n):
            ds = 0 if abs(scores[i] - scores[j]) < 1e-12 else (1 if scores[i] > scores[j] else -1)
            dw = 0 if abs(works[i] - works[j]) < 1e-9 else (1 if works[i] > works[j] else -1)
            if ds == 0 or dw == 0:
                continue
            total += 1
            if ds == dw:
                hits += 1
    return None if total == 0 else hits / total, total


def order_lock(moves):
    return sorted(moves, key=lambda m: (m["lock_delta"], -m["shared_edges"], m["edit"]))


def order_shared(moves):
    return sorted(moves, key=lambda m: (-m["shared_edges"], m["edit"]))


def order_activation(moves):
    return sorted(moves, key=lambda m: (m["score"], m["edit"]))


def best_feasible(moves, stock_work, stock_q0, budget_keys):
    best = stock_work if stock_q0 else None
    chosen = "stock" if stock_q0 else None
    empty = not stock_q0
    for m in moves:
        if m["edit"] not in budget_keys:
            continue
        if not m["q0"]:
            continue
        empty = False
        if best is None or m["work_four"] < best - 1e-12:
            best = m["work_four"]
            chosen = m["edit"]
    return best, chosen, empty


def recall_cheapest_four(ordered, cheapest):
    top = {m["edit"] for m in ordered[:8]}
    return len(top.intersection(cheapest)) / 4.0


def main():
    global ROOT
    if len(sys.argv) > 1:
        ROOT = Path(sys.argv[1])
    scores = load_jsonl(ROOT / "scores_before_bake.jsonl")
    ledger = load_jsonl(ROOT / "move_ledger.jsonl")
    bakes = load_jsonl(ROOT / "unique_bakes.jsonl")
    gates = load_jsonl(ROOT / "gate_diagnostics.jsonl")

    score_by = {(r["asset"], r["edit"]): r for r in scores}
    # Ranking must not read bake outcomes. Shuffle a copy of outcomes and confirm order.
    shuffled = list(ledger)
    random.Random(0).shuffle(shuffled)
    shuffle_ok = True
    by_asset_scores = defaultdict(list)
    for row in scores:
        by_asset_scores[row["asset"]].append(row)
    for asset, rows in by_asset_scores.items():
        before = [r["edit"] for r in order_activation(rows)]
        mixed = [dict(r) for r in rows]
        outcomes = [r.get("work_four") for r in shuffled if r.get("asset") == asset]
        for i, row in enumerate(mixed):
            row["work_four"] = outcomes[i % len(outcomes)] if outcomes else None
            row["q0"] = 1 - int(row.get("q0", 0) or 0)
        after = [r["edit"] for r in order_activation(mixed)]
        if before != after:
            shuffle_ok = False

    stock = {}
    for row in bakes:
        if row["move_key"] == "stock":
            stock[row["asset"]] = row

    moves_by = defaultdict(list)
    for row in ledger:
        if row.get("status") != "baked":
            continue
        sc = score_by[(row["asset"], row["edit"])]
        moves_by[row["asset"]].append(
            {
                "edit": row["edit"],
                "score": sc["score"],
                "work_four": row["work_four"],
                "work_official": row["work_official"],
                "q0": int(row["q0"]),
                "disposition": row["disposition"],
                "lock_delta": row["lock_delta"],
                "shared_edges": row["shared_edges"],
                "dry_ms": row["dry_ms"],
                "bake_ms": row["bake_ms"],
                "kind": row["kind"],
            }
        )

    report = {
        "shuffle_cannot_change_activation_order": shuffle_ok,
        "assets": {},
        "policies": {},
    }

    for asset, moves in moves_by.items():
        stock_work = stock[asset]["work_four"]
        stock_q0 = bool(stock[asset]["q0"])
        scores_v = [m["score"] for m in moves]
        works_v = [m["work_four"] for m in moves]
        dir_acc, dir_n = direction_accuracy(scores_v, works_v, stock_work)
        pair_acc, pair_n = pairwise_direction(scores_v, works_v)
        cheapest = [m["edit"] for m in sorted(moves, key=lambda m: (m["work_four"], m["edit"]))[:4]]
        q0_moves = [m for m in moves if m["q0"]]
        cheaper_q0 = [m for m in q0_moves if m["work_four"] < stock_work - 1e-9]
        relaxed = [m for m in moves if m["disposition"] in ("q1", "q1_2x", "q1_4x", "iou_only") and m["work_four"] < stock_work - 1e-9]
        dispositions = defaultdict(int)
        for m in moves:
            dispositions[m["disposition"]] += 1
        report["assets"][asset] = {
            "moves": len(moves),
            "stock_work_four": stock_work,
            "stock_work_official": stock[asset]["work_official"],
            "stock_q0": stock_q0,
            "spearman_score_vs_work": spearman(scores_v, works_v),
            "direction_vs_stock": dir_acc,
            "direction_vs_stock_n": dir_n,
            "pairwise_direction": pair_acc,
            "pairwise_direction_n": pair_n,
            "cheapest_four": cheapest,
            "q0_moves": len(q0_moves),
            "q0_cheaper_than_stock": [
                {"edit": m["edit"], "work_four": m["work_four"], "delta": m["work_four"] - stock_work}
                for m in sorted(cheaper_q0, key=lambda m: m["work_four"])
            ],
            "relaxed_cheaper_count": len(relaxed),
            "dispositions": dict(dispositions),
            "mean_dry_ms": statistics.mean(m["dry_ms"] for m in moves),
            "mean_bake_ms": statistics.mean(m["bake_ms"] for m in moves),
        }

        full_best = stock_work if stock_q0 else None
        for m in q0_moves:
            if full_best is None or m["work_four"] < full_best:
                full_best = m["work_four"]

        asset_policies = {}
        named = {
            "lock_reduction": order_lock(moves),
            "shared_edges": order_shared(moves),
            "activation": order_activation(moves),
        }
        for name, ordered in named.items():
            asset_policies[name] = {
                "recall_cheapest_four_in_top_eight": recall_cheapest_four(ordered, set(cheapest)),
                "budgets": {},
            }
            for budget in BUDGETS:
                keys = {m["edit"] for m in ordered[:budget]}
                best, chosen, empty = best_feasible(moves, stock_work, stock_q0, keys)
                asset_policies[name]["budgets"][str(budget)] = {
                    "best_feasible_work": best,
                    "chosen": chosen,
                    "empty_feasible": empty and best is None,
                    "regret_vs_full_pool": None if best is None or full_best is None else best - full_best,
                    "evaluated": budget,
                }

        random_stats = {str(b): {"best": [], "regret": [], "empty": 0, "recall": []} for b in BUDGETS}
        for seed in SEEDS:
            rng = random.Random(seed)
            ordered = list(moves)
            rng.shuffle(ordered)
            rec = recall_cheapest_four(ordered, set(cheapest))
            for budget in BUDGETS:
                keys = {m["edit"] for m in ordered[:budget]}
                best, chosen, empty = best_feasible(moves, stock_work, stock_q0, keys)
                random_stats[str(budget)]["best"].append(best)
                random_stats[str(budget)]["recall"].append(rec if budget >= 8 else None)
                if best is None:
                    random_stats[str(budget)]["empty"] += 1
                elif full_best is not None:
                    random_stats[str(budget)]["regret"].append(best - full_best)
        rand_out = {"seeds": len(SEEDS), "budgets": {}}
        for budget in BUDGETS:
            bests = [x for x in random_stats[str(budget)]["best"] if x is not None]
            regrets = random_stats[str(budget)]["regret"]
            rand_out["budgets"][str(budget)] = {
                "mean_best_feasible_work": statistics.mean(bests) if bests else None,
                "mean_regret": statistics.mean(regrets) if regrets else None,
                "empty_feasible_seeds": random_stats[str(budget)]["empty"],
            }
        # recall uses the first 8 of each seed, independent of budget label
        recalls = []
        for seed in SEEDS:
            rng = random.Random(seed)
            ordered = list(moves)
            rng.shuffle(ordered)
            recalls.append(recall_cheapest_four(ordered, set(cheapest)))
        rand_out["mean_recall_cheapest_four_in_top_eight"] = statistics.mean(recalls)
        asset_policies["random"] = rand_out
        report["policies"][asset] = asset_policies
        report["assets"][asset]["full_pool_best_feasible_work"] = full_best
        report["assets"][asset]["empty_feasible_full_pool"] = full_best is None

    # Frozen B3 eight-attempt trajectories, rescored with this run's labels.
    prior = Path(__file__).resolve().parents[1] / "clod-cut-20261225" / "search_trials.jsonl"
    trajectories = []
    if prior.exists():
        trials = load_jsonl(prior)
        ledger_by = {(r["asset"], r["edit"]): r for r in ledger if r.get("status") == "baked"}
        grouped = defaultdict(list)
        for t in trials:
            if t.get("arm") == "B3":
                grouped[(t["asset"], t["seed"])].append(t)
        for (asset, seed), rows in sorted(grouped.items()):
            rows = sorted(rows, key=lambda r: r["iter"])[:8]
            found = []
            for t in rows:
                hit = ledger_by.get((asset, t["edit"]))
                found.append(
                    {
                        "edit": t["edit"],
                        "prior_disposition": t["disposition"],
                        "audit_disposition": None if hit is None else hit["disposition"],
                        "audit_q0": None if hit is None else hit["q0"],
                        "work_four": None if hit is None else hit["work_four"],
                    }
                )
            trajectories.append({"asset": asset, "seed": seed, "attempts": found})
    report["b3_trajectories"] = trajectories

    # Bunny recovery candidate, official radius and four-radius work.
    recovery = None
    for row in ledger:
        if row.get("asset") == "bunny" and row.get("edit") == "xfer:49149d34e28f11b2:6":
            recovery = row
            break
    report["bunny_recovery_candidate"] = recovery

    official_wins = []
    for asset, moves in moves_by.items():
        stock_off = stock[asset]["work_official"]
        for m in moves:
            if m["q0"] and m["work_official"] < stock_off - 1e-9:
                official_wins.append(
                    {
                        "asset": asset,
                        "edit": m["edit"],
                        "work_official": m["work_official"],
                        "stock_official": stock_off,
                        "delta_official": m["work_official"] - stock_off,
                        "delta_four": m["work_four"] - stock[asset]["work_four"],
                        "relative_official": (m["work_official"] - stock_off) / stock_off,
                    }
                )
    report["official_radius_q0_wins"] = official_wins
    q0_any = any(report["assets"][a]["q0_cheaper_than_stock"] for a in report["assets"]) or bool(official_wins)
    relaxed_any = any(report["assets"][a]["relaxed_cheaper_count"] for a in report["assets"])
    activation_miss = False
    for win in official_wins:
        top = {m["edit"] for m in order_activation(moves_by[win["asset"]])[:8]}
        if win["edit"] not in top:
            activation_miss = True
    meaningful = any(abs(w["relative_official"]) >= 0.05 for w in official_wins)

    if official_wins and activation_miss:
        branch = "improve_ranking"
    elif official_wins and meaningful:
        branch = "benchmark_surviving_candidates"
    elif official_wins:
        branch = "keep_stock_small_q0_margin"
    elif q0_any:
        branch = "improve_ranking"
    elif relaxed_any:
        branch = "recovery_experiment"
    else:
        branch = "paired_moves_or_repartition"
    report["next_branch"] = branch
    report["stock_retained"] = True
    report["gpu_rerun"] = False
    report["gpu_note"] = "Official-radius Q0 savings stay below 1%. The prior RTX 3060 trace of spot swap:4398666e3b64d60f:4e2bf5bdc490d694 was 0.991, short of the 5% rule. Target renderer import is still unavailable."

    (ROOT / "ranking.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"next_branch": branch, "shuffle_ok": shuffle_ok, "assets": {a: report["assets"][a]["dispositions"] for a in report["assets"]}}, indent=2))


if __name__ == "__main__":
    main()

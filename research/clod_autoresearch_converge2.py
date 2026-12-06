#!/usr/bin/env python3
"""CLOD Autoresearch converge pass 2 — GPU-aware Q0 island + membership repair.

Ranks parents by expected full_frame / stage mix (avoid massive-tri Q0 island),
not thr2 cut_tris alone. Adds mesh-adaptive error-merge calibration and true
partition membership repair (matched control = repair_passes=0).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research"))
from clod_autoresearch_pilot import (  # noqa: E402
    BIN,
    DOCS,
    FLOORS,
    INTERNAL,
    MESHES,
    Q1_EPS_DEFAULT,
    Q2_EPS,
    RAW_DIR,
    append_jsonl,
    frontier_points,
    git_sha,
    summarize_run,
    utc_now,
    write_frontier_html,
)
from clod_autoresearch_round2 import enrich_rows, run_search  # noqa: E402

EVAL_V = "clod_autoresearch_qtracks_v3_converge2"
KNOBS_DIR = INTERNAL / "knobs_cv2"


def append_log(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_knobs(name: str, configs: list[dict]) -> Path:
    KNOBS_DIR.mkdir(parents=True, exist_ok=True)
    path = KNOBS_DIR / f"{name}.json"
    path.write_text(json.dumps({"configs": configs}, indent=2) + "\n")
    return path


def base_cfg(**overrides) -> dict:
    c = {
        "partition_size": 16,
        "partition_spatial": True,
        "partition_sort": False,
        "partition_repair_passes": 0,
        "max_triangles": 128,
        "cluster_spatial": False,
        "cluster_fill_weight": 0.0,
        "cluster_split_factor": 2.0,
        "simplify_ratio": 0.5,
        "simplify_threshold": 0.85,
        "simplify_error_merge_previous": 1.0,
        "simplify_error_merge_additive": 0.0,
    }
    c.update(overrides)
    return c


def gpu_aware_configs() -> list[dict]:
    """Parents biased toward R2 speed stage mix + mild Q0 recovery (not heavy error island)."""
    out: list[dict] = []
    # R2 stock_cfg2 speed parent neighborhood
    for part in (16, 24):
        for split in (2.0, 4.0):
            for ratio in (0.5, 0.505, 0.52):
                for mp, ma in ((1.0, 0.0), (1.25, 0.05), (1.5, 0.1), (2.0, 0.15), (2.5, 0.3)):
                    for repair in (0, 2, 4):
                        out.append(
                            base_cfg(
                                partition_size=part,
                                cluster_spatial=True,
                                cluster_fill_weight=0.5,
                                cluster_split_factor=split,
                                simplify_ratio=ratio,
                                simplify_error_merge_previous=mp,
                                simplify_error_merge_additive=ma,
                                partition_repair_passes=repair,
                            )
                        )
    # Mild partition_spatial=false control (R2 cfg1-like) with light merge
    for mp, ma in ((1.0, 0.0), (1.5, 0.1), (2.0, 0.2)):
        for repair in (0, 2):
            out.append(
                base_cfg(
                    partition_size=8,
                    partition_spatial=False,
                    cluster_spatial=True,
                    cluster_fill_weight=0.5,
                    cluster_split_factor=2.0,
                    simplify_ratio=0.5,
                    simplify_error_merge_previous=mp,
                    simplify_error_merge_additive=ma,
                    partition_repair_passes=repair,
                )
            )
    # Dedup
    seen = set()
    uniq = []
    for c in out:
        key = tuple(sorted(c.items()))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    return uniq


def q0_island_stage_mix_configs() -> list[dict]:
    """Retune known Q0 island away from massive-tri recipe (split4 + heavy merge)."""
    out = []
    for split in (2.0, 3.0, 4.0):
        for fill in (0.3, 0.5):
            for ratio in (0.5, 0.505, 0.51, 0.53):
                for mp, ma in ((1.25, 0.05), (1.5, 0.1), (1.75, 0.15), (2.0, 0.2), (2.5, 0.3)):
                    for part in (16, 24):
                        for repair in (0, 2):
                            out.append(
                                base_cfg(
                                    partition_size=part,
                                    cluster_spatial=True,
                                    cluster_fill_weight=fill,
                                    cluster_split_factor=split,
                                    simplify_ratio=ratio,
                                    simplify_error_merge_previous=mp,
                                    simplify_error_merge_additive=ma,
                                    partition_repair_passes=repair,
                                )
                            )
    seen = set()
    uniq = []
    for c in out:
        key = tuple(sorted(c.items()))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    return uniq


def mesh_adaptive_configs() -> dict[str, list[dict]]:
    """Per-mesh error-merge / ratio calibration around GPU-friendly structural parents."""
    structural = [
        dict(partition_size=24, cluster_spatial=True, cluster_fill_weight=0.5, cluster_split_factor=2.0),
        dict(partition_size=16, cluster_spatial=True, cluster_fill_weight=0.5, cluster_split_factor=2.0),
        dict(partition_size=16, cluster_spatial=True, cluster_fill_weight=0.5, cluster_split_factor=4.0),
    ]
    merges = [
        (1.0, 0.0),
        (1.25, 0.05),
        (1.5, 0.1),
        (1.75, 0.15),
        (2.0, 0.2),
        (2.25, 0.25),
        (2.5, 0.3),
    ]
    ratios = (0.5, 0.505, 0.52)
    repairs = (0, 2, 4)
    per_mesh: dict[str, list[dict]] = {}
    for mesh in ("spot", "teapot", "bunny"):
        cfgs = []
        for st in structural:
            for ratio in ratios:
                for mp, ma in merges:
                    for repair in repairs:
                        cfgs.append(
                            base_cfg(
                                **st,
                                simplify_ratio=ratio,
                                simplify_error_merge_previous=mp,
                                simplify_error_merge_additive=ma,
                                partition_repair_passes=repair,
                            )
                        )
        # Dedup
        seen = set()
        uniq = []
        for c in cfgs:
            key = tuple(sorted(c.items()))
            if key in seen:
                continue
            seen.add(key)
            uniq.append(c)
        per_mesh[mesh] = uniq
    return per_mesh


def repair_matched_configs() -> list[dict]:
    """True Track G/D2 repair with matched controls on fixed parents."""
    parents = [
        # stock default structural
        dict(partition_size=16, cluster_spatial=False, cluster_fill_weight=0.0, cluster_split_factor=2.0, simplify_ratio=0.5, mp=1.0, ma=0.0),
        # R2 speed
        dict(partition_size=24, cluster_spatial=True, cluster_fill_weight=0.5, cluster_split_factor=2.0, simplify_ratio=0.5, mp=1.0, ma=0.0),
        # mild recovery on speed parent
        dict(partition_size=24, cluster_spatial=True, cluster_fill_weight=0.5, cluster_split_factor=2.0, simplify_ratio=0.505, mp=1.5, ma=0.1),
        dict(partition_size=24, cluster_spatial=True, cluster_fill_weight=0.5, cluster_split_factor=2.0, simplify_ratio=0.5, mp=2.0, ma=0.15),
        # prior Q0 island
        dict(partition_size=16, cluster_spatial=True, cluster_fill_weight=0.5, cluster_split_factor=4.0, simplify_ratio=0.505, mp=2.5, ma=0.3),
        # milder Q0 island
        dict(partition_size=16, cluster_spatial=True, cluster_fill_weight=0.5, cluster_split_factor=2.0, simplify_ratio=0.505, mp=1.75, ma=0.15),
    ]
    out = []
    for p in parents:
        for repair in (0, 1, 2, 4, 8):
            out.append(
                base_cfg(
                    partition_size=p["partition_size"],
                    cluster_spatial=p["cluster_spatial"],
                    cluster_fill_weight=p["cluster_fill_weight"],
                    cluster_split_factor=p["cluster_split_factor"],
                    simplify_ratio=p["simplify_ratio"],
                    simplify_error_merge_previous=p["mp"],
                    simplify_error_merge_additive=p["ma"],
                    partition_repair_passes=repair,
                )
            )
    return out


def pick_q0_rows(rows: list[dict], stock_cost: float) -> list[dict]:
    out = []
    for r in rows:
        if not r.get("accepted_q0"):
            continue
        cost = r.get("proxy_cost")
        if cost is None:
            continue
        cid = (r.get("mutation") or {}).get("candidate_id")
        if cid == 0:
            continue
        out.append(r)
    out.sort(key=lambda x: (0 if (x.get("proxy_cost") or 1e18) < stock_cost else 1, x.get("proxy_cost") or 1e18))
    return out


def candidate_cut_tris(cand: dict, mesh: str | None = None) -> float | None:
    metrics = cand.get("metrics") or {}
    if mesh and mesh in metrics:
        thr = (metrics[mesh] or {}).get("2") or (metrics[mesh] or {}).get(2)
        if isinstance(thr, dict) and "cut_tris" in thr:
            return float(thr["cut_tris"])
    # mean
    if cand.get("score_mean_cut_tris_thr2") is not None:
        return float(cand["score_mean_cut_tris_thr2"])
    return None


def main() -> int:
    DOCS.mkdir(parents=True, exist_ok=True)
    INTERNAL.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    results_path = DOCS / "results.jsonl"
    internal_results = INTERNAL / "results.jsonl"
    research_log_path = DOCS / "research_log.md"

    if not BIN.exists():
        print("missing binary", BIN, file=sys.stderr)
        return 1

    log: list[str] = [
        "",
        "---",
        "",
        "# Converge pass 2 (GPU-aware Q0 + membership repair)",
        f"- Started: {utc_now()}",
        f"- Revision: `{git_sha()}`",
        f"- Evaluator: `{EVAL_V}`",
        "- Agenda: (1) retune Q0 island for stage mix / R2-speed parents;",
        "  (2) mesh-adaptive error-merge under Q0;",
        "  (3) true partition_repair_passes with matched controls;",
        "  accept only hard Q0; promote F2 when proxy suggests non-massive-tri regime.",
        "",
        "## Pass-2 trials",
        "",
    ]

    all_rows: list[dict] = []
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                all_rows.append(json.loads(line))

    disc_slack = 8.0
    trials: list[dict] = []

    gpu_knobs = write_knobs("cv2_gpu_aware", gpu_aware_configs())
    trials.append(
        dict(
            trial_id="CV2-T10-gpu-aware-stock-spot",
            hypothesis="GPU-aware: R2 speed neighborhood + mild error merge/repair recovers Q0 without heavy massive-tri island",
            parent_id="R2-T60-export-f2-multi-stock/cfg2",
            allocation="gpu_aware",
            objs=[MESHES["spot"]],
            method="stock",
            phase="R",
            max_candidates=200,
            knobs_json=gpu_knobs,
            seed=210,
        )
    )

    island_knobs = write_knobs("cv2_q0_island_retune", q0_island_stage_mix_configs())
    trials.append(
        dict(
            trial_id="CV2-T11-q0-island-retune-stock-spot",
            hypothesis="Retune prior Q0 island (split/fill/merge/part/repair) for milder stage mix under hard Q0",
            parent_id="CV-T97-q0-island",
            allocation="q0_island_retune",
            objs=[MESHES["spot"]],
            method="stock",
            phase="R",
            max_candidates=250,
            knobs_json=island_knobs,
            seed=211,
        )
    )

    repair_knobs = write_knobs("cv2_repair_matched", repair_matched_configs())
    trials.append(
        dict(
            trial_id="CV2-T12-repair-matched-stock-spot",
            hypothesis="True membership repair (partition_repair_passes>0) vs matched control on fixed parents",
            parent_id="TrackG/D2",
            allocation="repair_matched",
            objs=[MESHES["spot"]],
            method="stock",
            phase="G",
            max_candidates=80,
            knobs_json=repair_knobs,
            seed=212,
        )
    )

    adaptive = mesh_adaptive_configs()
    for mesh, cfgs in adaptive.items():
        kn = write_knobs(f"cv2_adaptive_{mesh}", cfgs)
        trials.append(
            dict(
                trial_id=f"CV2-T20-adaptive-{mesh}",
                hypothesis=f"Mesh-adaptive error-merge/cut calibration on {mesh} under Q0",
                parent_id="CV2-gpu-aware",
                allocation="mesh_adaptive",
                objs=[MESHES[mesh]],
                method="stock",
                phase="F",
                max_candidates=220,
                knobs_json=kn,
                seed=220 + hash(mesh) % 50,
            )
        )

    # DiffSimp only on best GPU-aware structural parents (small set) — skip if no help later
    ds_knobs = write_knobs(
        "cv2_diffsimp_probe",
        [
            base_cfg(partition_size=24, cluster_spatial=True, cluster_fill_weight=0.5, cluster_split_factor=2.0, simplify_ratio=0.5, simplify_error_merge_previous=1.5, simplify_error_merge_additive=0.1, partition_repair_passes=r)
            for r in (0, 2, 4)
        ]
        + [
            base_cfg(partition_size=16, cluster_spatial=True, cluster_fill_weight=0.5, cluster_split_factor=2.0, simplify_ratio=0.505, simplify_error_merge_previous=1.75, simplify_error_merge_additive=0.15, partition_repair_passes=r)
            for r in (0, 2)
        ],
    )
    trials.append(
        dict(
            trial_id="CV2-T30-diffsimp-gpu-probe-spot",
            hypothesis="DiffSimp on GPU-aware mild-merge parents + repair; only useful if Q0 and cheaper than DiffSimp default",
            parent_id="CV2-T10",
            allocation="diffsimp_probe",
            objs=[MESHES["spot"]],
            method="diffsimp",
            phase="R",
            max_candidates=20,
            knobs_json=ds_knobs,
            seed=230,
        )
    )

    summary_trials = []
    new_rows: list[dict] = []
    raw_ok: list[dict] = []

    for t in trials:
        out_json = RAW_DIR / f"{t['trial_id']}.json"
        print(f"== {t['trial_id']} knobs={t.get('knobs_json')}", flush=True)
        run = run_search(
            trial_id=t["trial_id"],
            objs=t["objs"],
            method=t["method"],
            phase=t["phase"],
            max_candidates=t["max_candidates"],
            q1_eps=Q1_EPS_DEFAULT,
            out_json=out_json,
            seed=t.get("seed"),
            refine_chain=False,
            q1_depth_slack_mult=disc_slack,
            q1_normal_slack_mult=disc_slack,
            knobs_json=t.get("knobs_json"),
        )
        rows = summarize_run(
            t["trial_id"],
            t["hypothesis"],
            t["parent_id"],
            "F1",
            run,
            t["allocation"],
        )
        enrich_rows(rows, {**t, "phase": t["phase"]})
        for row in rows:
            row["round"] = 3
            row["pass"] = 2
            row["evaluator_version"] = EVAL_V
            append_jsonl(results_path, row)
            append_jsonl(internal_results, row)
            new_rows.append(row)
            all_rows.append(row)

        s = {
            "id": t["trial_id"],
            "status": run.get("status"),
            "elapsed_s": run.get("elapsed_s"),
            "hypothesis": t["hypothesis"],
            "knobs": str(t.get("knobs_json")),
        }
        if run.get("status") == "ok":
            data = run["data"]
            raw_ok.append({"trial": t["trial_id"], "data": data, "objs": [str(p) for p in t["objs"]]})
            tracks = Counter(c.get("quality", {}).get("track") for c in data.get("candidates") or [])
            s["tracks"] = dict(tracks)
            s["best_q0"] = data.get("best_proxy") or data.get("best_q0")
            s["best_q1"] = data.get("best_q1")
            s["best_q2"] = data.get("best_q2")
            q0_nondef = []
            for c in data.get("candidates") or []:
                if not c.get("accepted"):
                    continue
                if c.get("id") == 0:
                    continue
                q0_nondef.append(
                    {
                        "id": c.get("id"),
                        "cut": c.get("score_mean_cut_tris_thr2"),
                        "cfg": c.get("config"),
                        "repair": (c.get("config") or {}).get("partition_repair_passes"),
                    }
                )
            q0_nondef.sort(key=lambda x: x["cut"] if x["cut"] is not None else 1e18)
            s["q0_nondefault"] = q0_nondef[:12]
            log.append(f"### {t['trial_id']}")
            log.append(f"- Hypothesis: {t['hypothesis']}")
            log.append(f"- Elapsed: {run.get('elapsed_s', 0):.1f}s; tracks=`{dict(tracks)}`")
            log.append(f"- best_q0/proxy={s.get('best_q0')}; best_q1={s.get('best_q1')}; best_q2={s.get('best_q2')}")
            log.append(f"- Q0 non-default count: {len(q0_nondef)}")
            for q in q0_nondef[:6]:
                log.append(f"  - id={q['id']} cut={q['cut']} repair={q['repair']} cfg={q['cfg']}")
            log.append("")
        else:
            log.append(f"### {t['trial_id']}")
            log.append(f"- FAILED status={run.get('status')} rc={run.get('returncode')}")
            log.append(f"- stderr: {(run.get('stderr_tail') or '')[:500]}")
            log.append("")
        summary_trials.append(s)

    # Multi-mesh confirm: collect promising Q0 configs (prefer mild merge + split≈2 + repair variants)
    stock_spot = 5152.0
    promising: list[dict] = []
    for s in summary_trials:
        for q in s.get("q0_nondefault") or []:
            cfg = q.get("cfg") or {}
            cut = q.get("cut")
            # Prefer GPU-friendly structural signals
            split = float(cfg.get("cluster_split_factor") or 2)
            mp = float(cfg.get("simplify_error_merge_previous") or 1)
            ma = float(cfg.get("simplify_error_merge_additive") or 0)
            score = 0.0
            if cut is not None and cut < stock_spot:
                score += (stock_spot - cut) / stock_spot
            # Prefer milder merge / lower split (less massive-tri risk)
            score += max(0.0, 0.15 - 0.03 * (mp - 1.0) - 0.1 * ma)
            score += 0.05 if split <= 2.0 + 1e-6 else 0.0
            score += 0.02 if int(cfg.get("partition_size") or 16) >= 24 else 0.0
            promising.append({"cut": cut, "cfg": cfg, "score": score, "from": s["id"], "cid": q["id"]})
    promising.sort(key=lambda x: -x["score"])

    # Dedup configs
    seen_cfg = set()
    unique_promising = []
    for p in promising:
        key = tuple(sorted((p["cfg"] or {}).items()))
        if key in seen_cfg:
            continue
        seen_cfg.add(key)
        unique_promising.append(p)

    confirm_cfgs = [p["cfg"] for p in unique_promising[:8]]
    # Always include matched repair pairs if a repair>0 Q0 exists
    for p in unique_promising:
        cfg = dict(p["cfg"] or {})
        if int(cfg.get("partition_repair_passes") or 0) > 0:
            ctrl = dict(cfg)
            ctrl["partition_repair_passes"] = 0
            if ctrl not in confirm_cfgs:
                confirm_cfgs.append(ctrl)
            if cfg not in confirm_cfgs:
                confirm_cfgs.append(cfg)
        if len(confirm_cfgs) >= 12:
            break

    confirm_path = None
    confirm_run = None
    if confirm_cfgs:
        confirm_path = write_knobs("cv2_multi_confirm", confirm_cfgs)
        export_dir = INTERNAL / "cuts_cv2_multi"
        print(f"== CV2-T40-multi-confirm n={len(confirm_cfgs)}", flush=True)
        confirm_run = run_search(
            trial_id="CV2-T40-multi-confirm",
            objs=[MESHES["spot"], MESHES["teapot"], MESHES["bunny"]],
            method="stock",
            phase="R",
            max_candidates=40,
            q1_eps=Q1_EPS_DEFAULT,
            out_json=RAW_DIR / "CV2-T40-multi-confirm.json",
            seed=240,
            q1_depth_slack_mult=disc_slack,
            q1_normal_slack_mult=disc_slack,
            knobs_json=confirm_path,
            export_cut_dir=export_dir / "stock",
        )
        rows = summarize_run(
            "CV2-T40-multi-confirm",
            "Multi-mesh confirm of GPU-aware Q0 candidates + repair matched pairs",
            "CV2-T10/T11/T12/T20",
            "F1",
            confirm_run,
            "multi_confirm",
        )
        enrich_rows(rows, {"phase": "R", "method": "stock"})
        for row in rows:
            row["round"] = 3
            row["pass"] = 2
            row["evaluator_version"] = EVAL_V
            append_jsonl(results_path, row)
            append_jsonl(internal_results, row)
            new_rows.append(row)
            all_rows.append(row)
        s = {
            "id": "CV2-T40-multi-confirm",
            "status": confirm_run.get("status"),
            "elapsed_s": confirm_run.get("elapsed_s"),
            "n_configs": len(confirm_cfgs),
        }
        if confirm_run.get("status") == "ok":
            data = confirm_run["data"]
            tracks = Counter(c.get("quality", {}).get("track") for c in data.get("candidates") or [])
            s["tracks"] = dict(tracks)
            q0 = []
            for c in data.get("candidates") or []:
                if c.get("accepted") and c.get("id") != 0:
                    q0.append({"id": c["id"], "cut": c.get("score_mean_cut_tris_thr2"), "cfg": c.get("config")})
            q0.sort(key=lambda x: x["cut"] if x["cut"] is not None else 1e18)
            s["q0_nondefault"] = q0
            log.append("### CV2-T40-multi-confirm")
            log.append(f"- Elapsed: {confirm_run.get('elapsed_s', 0):.1f}s; tracks=`{dict(tracks)}`; Q0 non-default={len(q0)}")
            for q in q0[:10]:
                log.append(f"  - id={q['id']} mean_cut={q['cut']} cfg={q['cfg']}")
            log.append("")
        summary_trials.append(s)

    stock_default = 5152.0
    q0_stock = pick_q0_rows([r for r in new_rows if "diffsimp" not in r.get("id", "")], stock_default)

    log.append("## Pass-2 aggregate")
    log.append("")
    log.append(f"- New result rows: {len(new_rows)}")
    log.append(f"- Q0 non-default rows (stock-like): {len(q0_stock)}")
    for r in q0_stock[:10]:
        log.append(f"  - `{r['id']}` cost={r.get('proxy_cost')} cfg={r.get('config')}")
    log.append(f"- Finished CPU phase: {utc_now()}")
    log.append("")

    append_log(research_log_path, log)
    append_log(INTERNAL / "research_log.md", log)

    pts = frontier_points(all_rows)
    (INTERNAL / "frontier_points.json").write_text(json.dumps(pts, indent=2) + "\n")
    write_frontier_html(
        DOCS / "frontier.html",
        pts,
        "CLOD Autoresearch frontier (converge2: GPU-aware Q0 + repair)",
    )

    summary = {
        "started": summary_trials[0]["id"] if summary_trials else None,
        "evaluator": EVAL_V,
        "revision": git_sha(),
        "trials": summary_trials,
        "promising_top": unique_promising[:15],
        "confirm_knobs": str(confirm_path) if confirm_path else None,
        "finished": utc_now(),
    }
    (INTERNAL / "converge2_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps({"trials": len(summary_trials), "q0_rows": len(q0_stock), "promising": len(unique_promising)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

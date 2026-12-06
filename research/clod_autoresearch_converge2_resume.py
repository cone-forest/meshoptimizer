#!/usr/bin/env python3
"""Resume converge2 after results.jsonl append flake: remaining adaptive + multi + diffsimp."""
from __future__ import annotations

import json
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
    RAW_DIR,
    append_jsonl,
    frontier_points,
    git_sha,
    summarize_run,
    utc_now,
    write_frontier_html,
)
from clod_autoresearch_round2 import enrich_rows, run_search  # noqa: E402
from clod_autoresearch_converge2 import (  # noqa: E402
    EVAL_V,
    append_log,
    base_cfg,
    mesh_adaptive_configs,
    write_knobs,
)

results_path = DOCS / "results.jsonl"
internal_results = INTERNAL / "results.jsonl"
research_log_path = DOCS / "research_log.md"
disc_slack = 8.0


def safe_append(row: dict) -> None:
    for attempt in range(8):
        try:
            append_jsonl(results_path, row)
            append_jsonl(internal_results, row)
            return
        except BlockingIOError:
            time.sleep(0.25 * (attempt + 1))
    # fall back to internal-only sidecar
    side = INTERNAL / "results_cv2_sidecar.jsonl"
    append_jsonl(side, row)
    append_jsonl(internal_results, row)


def main() -> int:
    log = ["", "---", "", "# Converge pass 2 resume", f"- Started: {utc_now()}", ""]
    summary = []
    new_rows = []

    adaptive = mesh_adaptive_configs()
    for mesh in ("teapot", "bunny"):
        # skip if raw already present
        out_json = RAW_DIR / f"CV2-T20-adaptive-{mesh}.json"
        if out_json.exists():
            print(f"skip existing {out_json.name}", flush=True)
            data = json.loads(out_json.read_text())
            run = {"status": "ok", "elapsed_s": 0, "data": data, "command": "cached"}
        else:
            kn = write_knobs(f"cv2_adaptive_{mesh}", adaptive[mesh])
            print(f"== CV2-T20-adaptive-{mesh}", flush=True)
            run = run_search(
                trial_id=f"CV2-T20-adaptive-{mesh}",
                objs=[MESHES[mesh]],
                method="stock",
                phase="F",
                max_candidates=220,
                q1_eps=Q1_EPS_DEFAULT,
                out_json=out_json,
                seed=220 + (1 if mesh == "teapot" else 2),
                q1_depth_slack_mult=disc_slack,
                q1_normal_slack_mult=disc_slack,
                knobs_json=kn,
            )
        rows = summarize_run(
            f"CV2-T20-adaptive-{mesh}",
            f"Mesh-adaptive error-merge/cut calibration on {mesh} under Q0",
            "CV2-gpu-aware",
            "F1",
            run,
            "mesh_adaptive",
        )
        enrich_rows(rows, {"phase": "F", "method": "stock"})
        for row in rows:
            row["round"] = 3
            row["pass"] = 2
            row["evaluator_version"] = EVAL_V
            safe_append(row)
            new_rows.append(row)
        s = {"id": f"CV2-T20-adaptive-{mesh}", "status": run.get("status"), "elapsed_s": run.get("elapsed_s")}
        if run.get("status") == "ok":
            data = run["data"]
            tracks = Counter(c.get("quality", {}).get("track") for c in data.get("candidates") or [])
            q0 = []
            for c in data.get("candidates") or []:
                if c.get("accepted") and c.get("id") != 0:
                    q0.append({"id": c["id"], "cut": c.get("score_mean_cut_tris_thr2"), "cfg": c.get("config")})
            q0.sort(key=lambda x: x["cut"] if x["cut"] is not None else 1e18)
            s["tracks"] = dict(tracks)
            s["q0_nondefault"] = q0[:12]
            log.append(f"### CV2-T20-adaptive-{mesh}")
            log.append(f"- tracks={dict(tracks)} Q0 non-default={len(q0)}")
            for q in q0[:6]:
                log.append(f"  - id={q['id']} cut={q['cut']} cfg={q['cfg']}")
            log.append("")
        summary.append(s)

    # DiffSimp probe
    ds_out = RAW_DIR / "CV2-T30-diffsimp-gpu-probe-spot.json"
    if not ds_out.exists():
        ds_knobs = write_knobs(
            "cv2_diffsimp_probe",
            [
                base_cfg(
                    partition_size=24,
                    cluster_spatial=True,
                    cluster_fill_weight=0.5,
                    cluster_split_factor=2.0,
                    simplify_ratio=0.5,
                    simplify_error_merge_previous=1.5,
                    simplify_error_merge_additive=0.1,
                    partition_repair_passes=r,
                )
                for r in (0, 2, 4)
            ]
            + [
                base_cfg(
                    partition_size=16,
                    cluster_spatial=True,
                    cluster_fill_weight=0.5,
                    cluster_split_factor=2.0,
                    simplify_ratio=0.505,
                    simplify_error_merge_previous=1.75,
                    simplify_error_merge_additive=0.15,
                    partition_repair_passes=r,
                )
                for r in (0, 2)
            ],
        )
        print("== CV2-T30-diffsimp-gpu-probe-spot", flush=True)
        run = run_search(
            trial_id="CV2-T30-diffsimp-gpu-probe-spot",
            objs=[MESHES["spot"]],
            method="diffsimp",
            phase="R",
            max_candidates=20,
            q1_eps=Q1_EPS_DEFAULT,
            out_json=ds_out,
            seed=230,
            q1_depth_slack_mult=disc_slack,
            q1_normal_slack_mult=disc_slack,
            knobs_json=ds_knobs,
        )
        rows = summarize_run(
            "CV2-T30-diffsimp-gpu-probe-spot",
            "DiffSimp GPU-aware mild-merge probe",
            "CV2-T10",
            "F1",
            run,
            "diffsimp_probe",
        )
        enrich_rows(rows, {"phase": "R", "method": "diffsimp"})
        for row in rows:
            row["round"] = 3
            row["pass"] = 2
            row["evaluator_version"] = EVAL_V
            safe_append(row)
            new_rows.append(row)
        s = {"id": "CV2-T30", "status": run.get("status"), "elapsed_s": run.get("elapsed_s")}
        if run.get("status") == "ok":
            tracks = Counter(c.get("quality", {}).get("track") for c in run["data"].get("candidates") or [])
            s["tracks"] = dict(tracks)
            log.append(f"### CV2-T30-diffsimp tracks={dict(tracks)}")
            log.append("")
        summary.append(s)

    # Multi-confirm: GPU-friendlier Q0 island (split2, mild merge) + prior heavy island + repair matched + R2 speed+mild
    confirm_cfgs = [
        # GPU-friendlier Q0 (best new)
        base_cfg(
            partition_size=16,
            cluster_spatial=True,
            cluster_fill_weight=0.5,
            cluster_split_factor=2.0,
            simplify_ratio=0.505,
            simplify_error_merge_previous=1.75,
            simplify_error_merge_additive=0.15,
            partition_repair_passes=0,
        ),
        base_cfg(
            partition_size=16,
            cluster_spatial=True,
            cluster_fill_weight=0.5,
            cluster_split_factor=2.0,
            simplify_ratio=0.505,
            simplify_error_merge_previous=1.75,
            simplify_error_merge_additive=0.15,
            partition_repair_passes=4,
        ),
        base_cfg(
            partition_size=16,
            cluster_spatial=True,
            cluster_fill_weight=0.5,
            cluster_split_factor=2.0,
            simplify_ratio=0.505,
            simplify_error_merge_previous=2.0,
            simplify_error_merge_additive=0.15,
            partition_repair_passes=0,
        ),
        base_cfg(
            partition_size=16,
            cluster_spatial=True,
            cluster_fill_weight=0.5,
            cluster_split_factor=2.0,
            simplify_ratio=0.51,
            simplify_error_merge_previous=1.75,
            simplify_error_merge_additive=0.15,
            partition_repair_passes=0,
        ),
        # prior heavy Q0 island (control)
        base_cfg(
            partition_size=16,
            cluster_spatial=True,
            cluster_fill_weight=0.5,
            cluster_split_factor=4.0,
            simplify_ratio=0.505,
            simplify_error_merge_previous=2.5,
            simplify_error_merge_additive=0.3,
            partition_repair_passes=0,
        ),
        # R2 speed + mild merge (likely Q1 but confirm)
        base_cfg(
            partition_size=24,
            cluster_spatial=True,
            cluster_fill_weight=0.5,
            cluster_split_factor=2.0,
            simplify_ratio=0.5,
            simplify_error_merge_previous=1.5,
            simplify_error_merge_additive=0.1,
            partition_repair_passes=0,
        ),
        base_cfg(
            partition_size=24,
            cluster_spatial=True,
            cluster_fill_weight=0.5,
            cluster_split_factor=2.0,
            simplify_ratio=0.505,
            simplify_error_merge_previous=2.0,
            simplify_error_merge_additive=0.2,
            partition_repair_passes=0,
        ),
        base_cfg(
            partition_size=24,
            cluster_spatial=True,
            cluster_fill_weight=0.5,
            cluster_split_factor=2.0,
            simplify_ratio=0.505,
            simplify_error_merge_previous=2.5,
            simplify_error_merge_additive=0.3,
            partition_repair_passes=0,
        ),
    ]

    # Add per-mesh adaptive winners if any beat mesh stock floors with different merge
    for mesh in ("spot", "teapot", "bunny"):
        p = RAW_DIR / f"CV2-T20-adaptive-{mesh}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        stock_cut = None
        for c in d.get("candidates") or []:
            if c.get("id") == 0:
                stock_cut = c.get("score_mean_cut_tris_thr2")
        best = None
        for c in d.get("candidates") or []:
            if not c.get("accepted") or c.get("id") == 0:
                continue
            cut = c.get("score_mean_cut_tris_thr2")
            if cut is None:
                continue
            if best is None or cut < best[0]:
                best = (cut, c.get("config"))
        if best and (stock_cut is None or best[0] < stock_cut - 0.5):
            cfg = dict(best[1])
            # strip max_vertices/min if present — knobs loader ignores unknowns? keep only SearchKnobs fields
            slim = base_cfg(
                partition_size=cfg.get("partition_size", 16),
                partition_spatial=cfg.get("partition_spatial", True),
                partition_sort=cfg.get("partition_sort", False),
                partition_repair_passes=int(cfg.get("partition_repair_passes") or 0),
                max_triangles=cfg.get("max_triangles", 128),
                cluster_spatial=cfg.get("cluster_spatial", False),
                cluster_fill_weight=cfg.get("cluster_fill_weight", 0.0),
                cluster_split_factor=cfg.get("cluster_split_factor", 2.0),
                simplify_ratio=cfg.get("simplify_ratio", 0.5),
                simplify_threshold=cfg.get("simplify_threshold", 0.85),
                simplify_error_merge_previous=cfg.get("simplify_error_merge_previous", 1.0),
                simplify_error_merge_additive=cfg.get("simplify_error_merge_additive", 0.0),
            )
            if slim not in confirm_cfgs:
                confirm_cfgs.append(slim)

    kn = write_knobs("cv2_multi_confirm", confirm_cfgs)
    export_dir = INTERNAL / "cuts_cv2_multi"
    print(f"== CV2-T40-multi-confirm n={len(confirm_cfgs)}", flush=True)
    run = run_search(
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
        knobs_json=kn,
        export_cut_dir=export_dir / "stock",
    )
    rows = summarize_run(
        "CV2-T40-multi-confirm",
        "Multi-mesh confirm GPU-aware mild Q0 vs heavy island vs R2+mild",
        "CV2-T10/T11/T12/T20",
        "F1",
        run,
        "multi_confirm",
    )
    enrich_rows(rows, {"phase": "R", "method": "stock"})
    for row in rows:
        row["round"] = 3
        row["pass"] = 2
        row["evaluator_version"] = EVAL_V
        safe_append(row)
        new_rows.append(row)
    s = {"id": "CV2-T40-multi-confirm", "status": run.get("status"), "elapsed_s": run.get("elapsed_s"), "n": len(confirm_cfgs)}
    if run.get("status") == "ok":
        data = run["data"]
        tracks = Counter(c.get("quality", {}).get("track") for c in data.get("candidates") or [])
        q0 = []
        for c in data.get("candidates") or []:
            if c.get("accepted") and c.get("id") != 0:
                q0.append({"id": c["id"], "cut": c.get("score_mean_cut_tris_thr2"), "cfg": c.get("config")})
        q0.sort(key=lambda x: x["cut"] if x["cut"] is not None else 1e18)
        s["tracks"] = dict(tracks)
        s["q0"] = q0
        log.append("### CV2-T40-multi-confirm")
        log.append(f"- tracks={dict(tracks)} Q0 non-default={len(q0)} elapsed={run.get('elapsed_s'):.1f}s")
        for q in q0:
            log.append(f"  - id={q['id']} mean_cut={q['cut']} cfg={q['cfg']}")
        log.append("")
    summary.append(s)

    log.append(f"- Finished resume: {utc_now()}")
    append_log(research_log_path, log)
    append_log(INTERNAL / "research_log.md", log)

    all_rows = []
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                try:
                    all_rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    all_rows.extend(new_rows)
    pts = frontier_points(all_rows)
    (INTERNAL / "frontier_points.json").write_text(json.dumps(pts, indent=2) + "\n")
    write_frontier_html(DOCS / "frontier.html", pts, "CLOD Autoresearch frontier (converge2)")

    (INTERNAL / "converge2_resume_summary.json").write_text(json.dumps({"trials": summary, "finished": utc_now()}, indent=2, default=str) + "\n")
    print(json.dumps({"summary": summary}, indent=2, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
